# Restart FeishuBot processes: gateway (web admin, :8000) + readonly events
# (.env) + dev events (.env.dev). Must run OUTSIDE the sandbox so the bots can
# write C:\Users\zhang\.feishubot (handoff / diagnosis store).
param([switch]$SkipDev)
$ErrorActionPreference = 'Stop'
$wd = Split-Path -Parent $MyInvocation.MyCommand.Path
$py = Join-Path $wd '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { throw "python not found: $py" }

# Stop existing feishubot processes (events + gateway). The name filter keeps
# this script's own powershell.exe out of the match.
Get-CimInstance Win32_Process | Where-Object {
    $_.Name -in @('python.exe', 'uv.exe') -and $_.CommandLine -and
    $_.CommandLine -match 'feishubot' -and $_.CommandLine -notmatch 'restart-bots'
} | ForEach-Object {
    Write-Host "Stopping PID $($_.ProcessId)"
    Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue
}
Start-Sleep -Seconds 2

# Archive old logs so redirects start clean.
$stamp = Get-Date -Format 'yyyyMMdd-HHmmss'
foreach ($log in @('logs\readonly-out.log', 'logs\readonly-err.log', 'logs\dev-out.log', 'logs\dev-err.log', 'logs\gateway-out.log', 'logs\gateway-err.log')) {
    $full = Join-Path $wd $log
    if (Test-Path $full) { Move-Item $full "$full.$stamp" -Force }
}

# Gateway: global web admin, default env (.env), no FEISHUBOT_ENV_FILE.
Remove-Item Env:FEISHUBOT_ENV_FILE -ErrorAction SilentlyContinue
Start-Process -FilePath $py `
    -ArgumentList '-m', 'uvicorn', 'feishubot.main:app', '--host', '127.0.0.1', '--port', '8000' `
    -WorkingDirectory $wd -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $wd 'logs\gateway-out.log') `
    -RedirectStandardError (Join-Path $wd 'logs\gateway-err.log')

# Readonly bot (问题助手): WARNING log level is also the liveness marker used
# by start-feishubot.cmd to tell it apart from the dev bot.
$env:FEISHUBOT_ENV_FILE = Join-Path $wd '.env'
Start-Process -FilePath $py `
    -ArgumentList '-m', 'feishubot.cli', 'events', '--no-fallback-webhook', '--log-level', 'WARNING' `
    -WorkingDirectory $wd -WindowStyle Hidden `
    -RedirectStandardOutput (Join-Path $wd 'logs\readonly-out.log') `
    -RedirectStandardError (Join-Path $wd 'logs\readonly-err.log')

# Dev bot (开发助手).
if (-not $SkipDev) {
    $env:FEISHUBOT_ENV_FILE = Join-Path $wd '.env.dev'
    Start-Process -FilePath $py `
        -ArgumentList '-m', 'feishubot.cli', 'events', '--no-fallback-webhook', '--log-level', 'INFO' `
        -WorkingDirectory $wd -WindowStyle Hidden `
        -RedirectStandardOutput (Join-Path $wd 'logs\dev-out.log') `
        -RedirectStandardError (Join-Path $wd 'logs\dev-err.log')
}

Write-Host 'Started. Waiting for long connections...'
Start-Sleep -Seconds 10
Get-CimInstance Win32_Process | Where-Object {
    $_.Name -eq 'python.exe' -and $_.CommandLine -and $_.CommandLine -match 'feishubot'
} | ForEach-Object {
    Write-Host ("PID {0}: {1}" -f $_.ProcessId, $_.CommandLine.Substring(0, [Math]::Min(110, $_.CommandLine.Length)))
}
