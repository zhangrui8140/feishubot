"""FeishuBot watchdog: keep gateway + readonly/dev events alive.

Designed to run under Task Scheduler (pythonw.exe, no console):
  - every CHECK_INTERVAL seconds verify each service;
  - missing / zombie service -> restart it (windowless, logs to logs/*.log);
  - a service that stays unhealthy for MAX_FAILURES consecutive checks ->
    one Feishu notification via the dev app, then the counter resets (so a
    still-broken service re-notifies every MAX_FAILURES checks, no spam);
  - single instance enforced via logs/watchdog.lock (PID file).

Console display (daemon mode): a fixed-height status panel redrawn after
every check round -- one line per service with state icon/colour, PID,
uptime, restart count (since this watchdog start) and failure streak, plus
a footer with the last check result and the last logged event. File logging
in logs/watchdog.log is unchanged.

Usage:
  python watchdog_bot.py             # daemon loop
  python watchdog_bot.py --once      # one check round, then exit (testing)
  python watchdog_bot.py --test-notify  # send one test Feishu message, exit
"""

from __future__ import annotations

import argparse
import asyncio
import ctypes
import os
import socket
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

WD = Path(__file__).resolve().parent.parent
PY = WD / ".venv" / "Scripts" / "python.exe"
LOGS = WD / "logs"
LOCK_FILE = LOGS / "watchdog.lock"
WATCHDOG_LOG = LOGS / "watchdog.log"
# The dev bot runs from its own worktree so its code version stays independent
# from this (stable) checkout; override the location via FEISHUBOT_DEV_ROOT.
DEV_ROOT = Path(os.environ.get("FEISHUBOT_DEV_ROOT", str(WD.parent / "feishubot-dev")))

CHECK_INTERVAL = 30          # seconds between checks
STARTUP_GRACE = 90           # after a spawn, wait this long before judging
MAX_FAILURES = 5             # consecutive unhealthy checks -> notify
GATEWAY_PORT = 8000
NOTIFY_THRESHOLD_BYTES = 2 * 1024 * 1024

# CREATE_NO_WINDOW (not DETACHED_PROCESS): the venv python.exe is a uv
# trampoline that re-execs the real console python; with DETACHED the real
# python inherits no console and allocates a new one, which Windows Terminal
# turns into a visible window. A hidden console is inherited instead here.
DETACHED_FLAGS = (
    subprocess.CREATE_NO_WINDOW
    | subprocess.CREATE_NEW_PROCESS_GROUP
    | subprocess.CREATE_BREAKAWAY_FROM_JOB
)

# Daemon mode: the status panel owns the console, log() prints only to file.
CONSOLE_LOG = True
RECENT_EVENTS: list[str] = []  # last few log lines, shown in the panel footer

STATUS_LABELS = {
    "pending": "待检测",
    "starting": "启动中",
    "running": "运行中",
    "unhealthy": "异常",
}
STATUS_STYLE = {
    "pending": ("○", "37"),
    "starting": ("◐", "33"),
    "running": ("●", "32"),
    "unhealthy": ("✗", "31"),
}


def log(message: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    line = f"[{stamp}] {message}"
    RECENT_EVENTS.append(line)
    del RECENT_EVENTS[:-3]
    # Under pythonw (Task Scheduler) sys.stderr may be None; printing would raise.
    if CONSOLE_LOG and sys.stderr is not None:
        print(line, file=sys.stderr, flush=True)
    try:
        LOGS.mkdir(exist_ok=True)
        if WATCHDOG_LOG.exists() and WATCHDOG_LOG.stat().st_size > NOTIFY_THRESHOLD_BYTES:
            rotated = WATCHDOG_LOG.with_suffix(".log.1")
            rotated.unlink(missing_ok=True)
            WATCHDOG_LOG.replace(rotated)
        with WATCHDOG_LOG.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
    except OSError:
        pass


def fmt_duration(seconds: float) -> str:
    total = int(max(0, seconds))
    if total < 60:
        return f"{total}s"
    minutes, secs = divmod(total, 60)
    if minutes < 60:
        return f"{minutes}m{secs:02d}s"
    hours, minutes = divmod(minutes, 60)
    if hours < 24:
        return f"{hours}h{minutes:02d}m"
    days, hours = divmod(hours, 24)
    return f"{days}d{hours:02d}h"


def _display_width(text: str) -> int:
    return sum(2 if ord(ch) > 0x2E7F else 1 for ch in text)


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _parse_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    try:
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = raw.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            key, _, value = line.partition("=")
            values[key.strip()] = value.strip().strip('"').strip("'")
    except OSError:
        pass
    return values


DEV_ENV = _parse_env(WD / ".env.dev")


# --------------------------------------------------------------------------
# Feishu notification (independent of the monitored processes)
# --------------------------------------------------------------------------

async def send_feishu_text(text: str) -> None:
    app_id = DEV_ENV.get("FEISHU_APP_ID", "")
    app_secret = DEV_ENV.get("FEISHU_APP_SECRET", "")
    open_ids = [
        value.strip()
        for value in DEV_ENV.get("QODER_DEV_ALLOWED_OPEN_IDS", "").split(",")
        if value.strip()
    ]
    if not app_id or not app_secret or not open_ids:
        log("notify skipped: missing FEISHU_APP_ID/SECRET or open_id in .env.dev")
        return

    from feishubot.feishu import FeishuClient

    client = FeishuClient(app_id=app_id, app_secret=app_secret)
    for open_id in open_ids:
        try:
            await client.send_text_message(receive_id=open_id, text=text)
            log(f"notify sent to {open_id[-8:]}")
        except Exception as exc:  # noqa: BLE001
            log(f"notify to {open_id[-8:]} failed: {exc}")


def notify(text: str) -> None:
    try:
        asyncio.run(send_feishu_text(text))
    except Exception as exc:  # noqa: BLE001
        log(f"notify crashed: {exc}")


# --------------------------------------------------------------------------
# Process discovery / spawn
# --------------------------------------------------------------------------

def list_python_processes() -> list[tuple[int, str, float | None]]:
    """[(pid, commandline, creation_epoch)] for python/pythonw processes.

    creation_epoch (local time) feeds the uptime column of the status panel.
    """
    result = subprocess.run(
        [
            "powershell.exe", "-NoProfile", "-Command",
            "Get-CimInstance Win32_Process -Filter \"Name='python.exe' OR Name='pythonw.exe'\" "
            "| ForEach-Object { $c = ''; if ($_.CreationDate) "
            "{ $c = $_.CreationDate.ToString('yyyyMMddHHmmss') }; "
            "\"$($_.ProcessId)`t$($_.CommandLine)`t$c\" }",
        ],
        capture_output=True,
        text=True,
        timeout=30,
    )
    processes: list[tuple[int, str, float | None]] = []
    for raw in result.stdout.splitlines():
        parts = raw.strip().split("\t")
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        created: float | None = None
        if len(parts) >= 3 and parts[2]:
            try:
                created = datetime.strptime(parts[2], "%Y%m%d%H%M%S").timestamp()
            except ValueError:
                pass
        processes.append((int(parts[0]), parts[1], created))
    return processes


def _matches(command: str, *needles: str) -> bool:
    return all(needle in command for needle in needles)


def kill_process_tree(pid: int) -> None:
    subprocess.run(
        ["taskkill", "/PID", str(pid), "/T", "/F"],
        capture_output=True,
        timeout=30,
    )
    log(f"killed zombie pid {pid}")


def spawn(command: list[str], env: dict[str, str], log_name: str, cwd: Path | None = None) -> bool:
    """Start a windowless detached child; returns True if Popen succeeded."""
    try:
        LOGS.mkdir(exist_ok=True)
        handle = (LOGS / log_name).open("ab", buffering=0)
    except OSError as exc:
        log(f"cannot open log for {log_name}: {exc}")
        return False
    try:
        subprocess.Popen(
            command,
            cwd=str(cwd or WD),
            stdin=subprocess.DEVNULL,
            stdout=handle,
            stderr=subprocess.STDOUT,
            env=env,
            creationflags=DETACHED_FLAGS,
            close_fds=True,
        )
        return True
    except OSError as exc:
        log(f"spawn {' '.join(command[:3])}... failed: {exc}")
        return False
    finally:
        handle.close()


# --------------------------------------------------------------------------
# Services
# --------------------------------------------------------------------------

class Service:
    def __init__(self, name: str, display: str) -> None:
        self.name = name
        self.display = display
        self.failures = 0
        self.restart_count = 0
        self.last_spawn = 0.0
        self.status = "pending"
        self.pid: int | None = None
        self.process_started: float | None = None

    def command_matches(self, command: str) -> bool:
        raise NotImplementedError

    def healthy(self, processes: list[tuple[int, str, float | None]]) -> bool:
        raise NotImplementedError

    def restart(self, processes: list[tuple[int, str, float | None]]) -> bool:
        raise NotImplementedError

    def find_process(self, processes: list[tuple[int, str, float | None]]) -> None:
        matches = [
            (pid, command, created)
            for pid, command, created in processes
            if self.command_matches(command)
        ]
        self.pid, self.process_started = None, None
        if not matches:
            return
        # Prefer the venv trampoline: it is the PID shown in Task Manager.
        pick = next((m for m in matches if ".venv" in m[1]), matches[0])
        self.pid, self.process_started = pick[0], pick[2]


class GatewayService(Service):
    def __init__(self) -> None:
        super().__init__("gateway", "网关")

    def command_matches(self, command: str) -> bool:
        return "python" in command.lower() and "feishubot.main:app" in command

    def healthy(self, processes: list[tuple[int, str, float | None]]) -> bool:
        try:
            with socket.create_connection(("127.0.0.1", GATEWAY_PORT), timeout=3):
                return True
        except OSError:
            return False

    def restart(self, processes: list[tuple[int, str, float | None]]) -> bool:
        # A uvicorn process that is not listening is a zombie: kill it first.
        for pid, command, _created in processes:
            if self.command_matches(command):
                kill_process_tree(pid)
        env = {k: v for k, v in os.environ.items() if k != "FEISHUBOT_ENV_FILE"}
        ok = spawn(
            [str(PY), "-m", "uvicorn", "feishubot.main:app",
             "--host", "127.0.0.1", "--port", str(GATEWAY_PORT)],
            env,
            "gateway-watchdog.log",
        )
        self.last_spawn = time.time()
        return ok


class EventsService(Service):
    """Readonly (WARNING) or dev (INFO) events process; matched by log level,
    which is the only reliable command-line marker (see start-feishubot.cmd).

    The dev service passes root=DEV_ROOT so it spawns from the dev worktree's
    own venv and .env.dev; readonly stays on this checkout (WD)."""

    def __init__(
        self,
        name: str,
        display: str,
        level: str,
        env_file: str,
        log_name: str,
        root: Path | None = None,
    ) -> None:
        super().__init__(name, display)
        self.level = level
        self.env_file = env_file
        self.log_name = log_name
        self.root = root or WD

    def command_matches(self, command: str) -> bool:
        return _matches(command, "feishubot.cli", "events", self.level)

    def healthy(self, processes: list[tuple[int, str, float | None]]) -> bool:
        return any(self.command_matches(command) for _pid, command, _created in processes)

    def restart(self, processes: list[tuple[int, str, float | None]]) -> bool:
        env = {**os.environ, "FEISHUBOT_ENV_FILE": str(self.root / self.env_file)}
        ok = spawn(
            [str(self.root / ".venv" / "Scripts" / "python.exe"),
             "-m", "feishubot.cli", "events",
             "--no-fallback-webhook", "--log-level", self.level],
            env,
            self.log_name,
            cwd=self.root,
        )
        self.last_spawn = time.time()
        return ok


def build_services() -> list[Service]:
    services: list[Service] = [
        GatewayService(),
        EventsService("readonly", "只读助手", "WARNING", ".env", "readonly-watchdog.log"),
    ]
    dev_python = DEV_ROOT / ".venv" / "Scripts" / "python.exe"
    if dev_python.exists():
        services.append(
            EventsService(
                "dev", "开发助手", "INFO", ".env.dev", "dev-watchdog.log", root=DEV_ROOT
            )
        )
    else:
        log(f"dev service skipped: no venv python at {dev_python}")
    return services


SERVICES: list[Service] = []


# --------------------------------------------------------------------------
# Status panel (console only; file logging is unaffected)
# --------------------------------------------------------------------------

def _write_console(text: str) -> bool:
    """Write via WriteConsoleW (Unicode); immune to legacy console codepages.

    The console created through the pythonw trampoline has a byte-oriented
    stderr whose encoding reconfigure() cannot reliably change, so the panel
    must bypass the TextIOWrapper and write Unicode directly.
    """
    try:
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-12)  # STD_ERROR_HANDLE
        if not handle or handle == -1:
            return False
        written = ctypes.c_ulong(0)
        return bool(kernel32.WriteConsoleW(
            handle, text, len(text), ctypes.byref(written), None
        ))
    except Exception:  # noqa: BLE001
        return False


class StatusPanel:
    """Fixed-height panel redrawn in place via ANSI cursor-up; plain text
    when the stream is not a tty (e.g. redirected)."""

    def __init__(self, stream: object) -> None:
        self.stream = stream
        self.tty = stream is not None and stream.isatty()
        self.lines_rendered = 0

    def render(self, lines: list[str]) -> None:
        if self.stream is None:
            return
        prefix = f"\x1b[{self.lines_rendered}A" if (self.lines_rendered and self.tty) else ""
        body = ""
        for line in lines:
            if self.tty:
                body += "\x1b[2K"
            body += "\r" + line + "\n"
        try:
            if self.tty:
                if not _write_console(prefix + body):
                    self.stream.write(prefix + body)
            else:
                self.stream.write(body)
            self.stream.flush()
            self.lines_rendered = len(lines)
        except (OSError, ValueError):
            self.lines_rendered = 0


def build_panel_lines(panel: StatusPanel, started: float, last_error: str | None) -> list[str]:
    def c(code: str, text: str) -> str:
        return f"\x1b[{code}m{text}\x1b[0m" if panel.tty else text

    now = time.time()
    header = (
        f"FeishuBot 看门狗  PID {os.getpid()}  "
        f"运行 {fmt_duration(now - started)}  检查间隔 {CHECK_INTERVAL}s"
    )
    lines = [c("1;36", header)]

    for service in SERVICES:
        icon, color = STATUS_STYLE[service.status]
        pid_text = str(service.pid) if service.pid else "—"
        if service.status == "running":
            base = service.process_started or service.last_spawn or started
            detail = f"PID {pid_text}  已运行 {fmt_duration(now - base)}"
        elif service.status == "starting":
            detail = (
                f"PID {pid_text}  启动等待 "
                f"{fmt_duration(now - service.last_spawn)}/{STARTUP_GRACE}s"
            )
        elif service.status == "unhealthy":
            detail = f"PID {pid_text}  连续异常 {service.failures}/{MAX_FAILURES}"
        else:
            detail = f"PID {pid_text}"
        line = (
            f"{icon} {_pad(service.display, 10)}"
            f"{_pad(STATUS_LABELS[service.status], 8)}"
            f"{detail}  重启 {service.restart_count} 次"
        )
        lines.append(c(color, line))

    check_stamp = datetime.now().strftime("%H:%M:%S")
    if last_error:
        lines.append(c("31", f"上次检查 {check_stamp}  异常: {last_error[:80]}"))
    else:
        lines.append(c("32", f"上次检查 {check_stamp}  正常"))
    event = RECENT_EVENTS[-1][:100] if RECENT_EVENTS else "事件将记录到 logs\\watchdog.log"
    lines.append(c("90", event))
    return lines


# --------------------------------------------------------------------------
# Single instance lock
# --------------------------------------------------------------------------

def pid_alive(pid: int) -> bool:
    result = subprocess.run(
        ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    return str(pid) in result.stdout


def acquire_lock() -> bool:
    try:
        LOGS.mkdir(exist_ok=True)
        if LOCK_FILE.exists():
            try:
                old_pid = int(LOCK_FILE.read_text(encoding="utf-8").strip())
            except ValueError:
                old_pid = 0
            if old_pid and old_pid != os.getpid() and pid_alive(old_pid):
                log(f"watchdog already running as pid {old_pid}, exiting")
                return False
        LOCK_FILE.write_text(str(os.getpid()), encoding="utf-8")
        return True
    except OSError as exc:
        log(f"lock failed: {exc}")
        return False


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------

def check_round() -> None:
    processes = list_python_processes()
    for service in SERVICES:
        service.find_process(processes)
        if service.healthy(processes):
            if service.failures:
                log(f"{service.name}: healthy again (failures reset from {service.failures})")
            service.failures = 0
            service.status = "running"
            continue

        in_grace = time.time() - service.last_spawn < STARTUP_GRACE
        if in_grace:
            log(f"{service.name}: not healthy yet, within startup grace")
            service.status = "starting"
            continue

        service.failures += 1
        service.status = "unhealthy"
        service.restart_count += 1
        log(f"{service.name}: unhealthy (streak {service.failures}/{MAX_FAILURES}), restarting")
        restarted = service.restart(processes)
        if not restarted:
            log(f"{service.name}: restart attempt failed")

        if service.failures >= MAX_FAILURES:
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            notify(
                f"[FeishuBot 看门狗] {service.name} 服务连续 {MAX_FAILURES} 次检测异常"
                f"（重启未恢复，最后重启 {'成功' if restarted else '失败'}）。"
                f"时间 {stamp}，日志：{WATCHDOG_LOG}"
            )
            service.failures = 0


def main() -> None:
    global CONSOLE_LOG

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true", help="run a single check round")
    parser.add_argument("--test-notify", action="store_true", help="send a test Feishu message")
    args = parser.parse_args()

    if args.test_notify:
        notify("[FeishuBot 看门狗] 测试通知：watchdog 通知链路正常。")
        return

    if not acquire_lock():
        sys.exit(0)

    log(f"watchdog started (pid {os.getpid()}), interval {CHECK_INTERVAL}s")
    SERVICES.extend(build_services())
    # This console is created via the pythonw trampoline: stderr is
    # byte-oriented (ANSI encoding) and the console codepage is a legacy OEM
    # page (cp437) with no CJK. Switch to UTF-8 on both sides so the panel's
    # icons and Chinese render correctly.
    try:
        ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        ctypes.windll.kernel32.SetConsoleCP(65001)
    except Exception:  # noqa: BLE001
        pass
    if sys.stderr is not None:
        try:
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, OSError):
            pass
    started = time.time()
    panel = StatusPanel(sys.stderr)
    if not args.once:
        CONSOLE_LOG = False
        panel.render(build_panel_lines(panel, started, None))

    last_error: str | None = None
    try:
        while True:
            try:
                check_round()
                last_error = None
            except Exception as exc:  # noqa: BLE001
                log(f"check round crashed: {exc!r}")
                last_error = repr(exc)
            if not args.once:
                panel.render(build_panel_lines(panel, started, last_error))
            if args.once:
                break
            time.sleep(CHECK_INTERVAL)
    finally:
        try:
            if LOCK_FILE.exists() and LOCK_FILE.read_text(encoding="utf-8").strip() == str(os.getpid()):
                LOCK_FILE.unlink()
        except OSError:
            pass
    log("watchdog exited")


if __name__ == "__main__":
    main()
