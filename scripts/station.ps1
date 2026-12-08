# Settings of this desk, shared by the launcher scripts. Edit here when a port or camera changes.
$LeaderPort   = "COM20"
$FollowerPort = "COM18"
# Cameras are found by a piece of their USB device path, because Windows renumbers them whenever
# one is plugged in or out. `python scripts\find_cameras.py` lists the paths. The wrist id changes
# when that camera moves to another USB socket.
$TopCameraId   = "pid_9221"      # overhead webcam on the stand
$WristCameraId = "a&721b338"     # camera on the follower's wrist
$TopCamera    = 0        # OpenCV index, used only when the id above is empty
$WristCamera  = 2
$Fps          = 30
$Task         = "Stack the cubes on top of each other."
$HfUser       = ""       # filled in by `hf auth whoami` when empty
$DatasetName  = "nexarm_stack_cubes"

$Root = Split-Path -Parent $PSScriptRoot
$Py   = Join-Path $Root ".venv\Scripts\python.exe"
$Bin  = Join-Path $Root ".venv\Scripts"
if (-not $NoCameras -and $TopCameraId -and $WristCameraId) {
    $found = & $Py (Join-Path $PSScriptRoot "find_cameras.py") "top=$TopCameraId" "wrist=$WristCameraId"
    if ($LASTEXITCODE -ne 0 -or "$found" -notmatch 'top=(\d+) wrist=(\d+)') {
        throw "Camera check failed: plug the missing camera in (or update the ids in scripts\station.ps1) and start again."
    }
    $TopCamera = [int]$Matches[1]; $WristCamera = [int]$Matches[2]
    Write-Host "Cameras: top = index $TopCamera, wrist = index $WristCamera" -ForegroundColor DarkGray
}
# backend 700 = DirectShow: opens fast on Windows and keeps the camera indices stable.
$Cameras = "{ top: {type: opencv, index_or_path: $TopCamera, width: 640, height: 480, fps: $Fps, backend: 700}, wrist: {type: opencv, index_or_path: $WristCamera, width: 640, height: 480, fps: $Fps, backend: 700} }"
$RobotArgs  = @("--robot.type=nexarm_follower", "--robot.port=$FollowerPort", "--robot.id=nexarm_follower_1")
$TeleopArgs = @("--teleop.type=nexarm_leader", "--teleop.port=$LeaderPort", "--teleop.id=nexarm_leader_1")

# The Rerun viewer and other tools of the environment are looked up on PATH.
$env:PATH = "$Bin;$env:PATH"
$env:PYTHONIOENCODING = "utf-8"
