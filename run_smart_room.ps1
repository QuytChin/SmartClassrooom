[CmdletBinding()]
param(
    [ValidateRange(1024, 65535)]
    [int]$Port = 8080,

    [ValidateRange(0, 5)]
    [int]$CameraIndex = 0,

    [ValidateSet("DSHOW", "MSMF")]
    [string]$CameraBackend = "MSMF",

    [string]$DatabasePath = "",

    [string]$PythonPath = ".venv\Scripts\python.exe",

    [switch]$HideAdminToken,
    [switch]$OpenDashboard
)

$ErrorActionPreference = "Stop"
$projectRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
if ([IO.Path]::IsPathRooted($PythonPath)) {
    $python = $PythonPath
}
else {
    $python = Join-Path $projectRoot $PythonPath
}
if (-not (Test-Path -LiteralPath $python -PathType Leaf)) {
    throw "Python interpreter not found: $python. Create the project venv or pass -PythonPath."
}

# Do not generate fresh credentials for a port owned by another server. The
# camera process would otherwise use the new token while talking to the old
# server and fail authentication after the launcher's health check succeeds.
$portProbe = New-Object System.Net.Sockets.TcpClient
try {
    $connectAttempt = $portProbe.ConnectAsync("127.0.0.1", $Port)
    if ($connectAttempt.Wait(400) -and $portProbe.Connected) {
        throw "Port $Port is already accepting connections. Close the existing SMART ROOM app/server or choose another port."
    }
}
catch [System.AggregateException] {
    # A refused connection means the port is available.
}
catch [System.Net.Sockets.SocketException] {
    # A refused connection means the port is available.
}
finally {
    $portProbe.Dispose()
}

function New-UrlSafeToken {
    $rng = [System.Security.Cryptography.RandomNumberGenerator]::Create()
    $bytes = New-Object byte[] 32
    try {
        $rng.GetBytes($bytes)
    }
    finally {
        $rng.Dispose()
    }
    return [Convert]::ToBase64String($bytes).TrimEnd("=").Replace("+", "-").Replace("/", "_")
}

$environmentNames = @(
    "SMART_ROOM_DB_PATH",
    "SMART_ROOM_PORT",
    "SMART_ROOM_ADMIN_TOKEN",
    "SMART_ROOM_CAMERA_TOKEN",
    "SMART_ROOM_SERVER_URL",
    "SMART_ROOM_CAMERA_INDEX",
    "SMART_ROOM_CAMERA_BACKEND"
)
$previousEnvironment = @{}
foreach ($name in $environmentNames) {
    $previousEnvironment[$name] = [Environment]::GetEnvironmentVariable($name, "Process")
}

$serverProcess = $null
try {
    if ($DatabasePath) {
        if ([IO.Path]::IsPathRooted($DatabasePath)) {
            $resolvedDatabasePath = $DatabasePath
        }
        else {
            $resolvedDatabasePath = Join-Path $projectRoot $DatabasePath
        }
        $databaseDirectory = Split-Path -Parent $resolvedDatabasePath
        if ($databaseDirectory) {
            New-Item -ItemType Directory -Force -Path $databaseDirectory | Out-Null
        }
        $env:SMART_ROOM_DB_PATH = $resolvedDatabasePath
    }

    $env:SMART_ROOM_PORT = [string]$Port
    $env:SMART_ROOM_ADMIN_TOKEN = New-UrlSafeToken
    $env:SMART_ROOM_CAMERA_TOKEN = New-UrlSafeToken
    $env:SMART_ROOM_SERVER_URL = "http://127.0.0.1:$Port"
    $env:SMART_ROOM_CAMERA_INDEX = [string]$CameraIndex
    $env:SMART_ROOM_CAMERA_BACKEND = $CameraBackend

    $runtimeDirectory = Join-Path $projectRoot ".codex-build\launcher_runtime"
    New-Item -ItemType Directory -Force -Path $runtimeDirectory | Out-Null
    $serverStdout = Join-Path $runtimeDirectory "server-$Port.stdout.log"
    $serverStderr = Join-Path $runtimeDirectory "server-$Port.stderr.log"
    $serverProcess = Start-Process `
        -FilePath $python `
        -ArgumentList @("-B", "server.py") `
        -WorkingDirectory $projectRoot `
        -WindowStyle Hidden `
        -RedirectStandardOutput $serverStdout `
        -RedirectStandardError $serverStderr `
        -PassThru

    $healthUrl = "http://127.0.0.1:$Port/api/health"
    $ready = $false
    for ($attempt = 0; $attempt -lt 40; $attempt++) {
        $serverProcess.Refresh()
        if ($serverProcess.HasExited) {
            throw "SMART ROOM backend exited during startup. Check $serverStderr."
        }
        try {
            $null = Invoke-RestMethod -Uri $healthUrl -TimeoutSec 2
            $ready = $true
            break
        }
        catch {
            Start-Sleep -Milliseconds 500
        }
    }
    if (-not $ready) {
        throw "SMART ROOM backend did not become ready at $healthUrl. Check $serverStderr."
    }

    Write-Host "SMART ROOM backend ready: http://localhost:$Port/dashboard"
    Write-Host "Dashboard username: teacher"
    $teacherPassword = if ($env:SMART_ROOM_TEACHER_PASSWORD) { $env:SMART_ROOM_TEACHER_PASSWORD } else { $env:SMART_ROOM_ADMIN_TOKEN }
    if ($HideAdminToken) {
        Write-Host "Dashboard password: [hidden]"
    }
    else {
        Write-Host "Dashboard password: $teacherPassword"
    }
    Write-Host "Using camera index $CameraIndex ($CameraBackend). Close the SMART ROOM window to stop the backend."
    if ($OpenDashboard) {
        Start-Process "http://127.0.0.1:$Port/dashboard"
    }
    & $python -B (Join-Path $projectRoot "smart_room.py")
    if ($LASTEXITCODE -ne 0) { throw "Camera exited with code $LASTEXITCODE." }
}
finally {
    if ($serverProcess) {
        $serverProcess.Refresh()
        if (-not $serverProcess.HasExited) {
            Stop-Process -Id $serverProcess.Id -Force -ErrorAction SilentlyContinue
        }
    }
    foreach ($name in $environmentNames) {
        [Environment]::SetEnvironmentVariable($name, $previousEnvironment[$name], "Process")
    }
}
