# Settings of this desk, shared by the launcher scripts. Edit here when a port or camera changes.
$LeaderPort   = "COM20"
$FollowerPort = "COM21"
$TopCamera    = 0        # overhead webcam on the stand (OpenCV index)
$WristCamera  = 2        # camera on the follower's wrist (OpenCV index)
$Fps          = 30
$Task         = "Stack the cubes on top of each other."
$HfUser       = ""       # filled in by `hf auth whoami` when empty
$DatasetName  = "nexarm_stack_cubes"

$Root = Split-Path -Parent $PSScriptRoot
$Py   = Join-Path $Root ".venv\Scripts\python.exe"
$Bin  = Join-Path $Root ".venv\Scripts"
# backend 700 = DirectShow: opens fast on Windows and keeps the camera indices stable.
$Cameras = "{ top: {type: opencv, index_or_path: $TopCamera, width: 640, height: 480, fps: $Fps, backend: 700}, wrist: {type: opencv, index_or_path: $WristCamera, width: 640, height: 480, fps: $Fps, backend: 700} }"
$RobotArgs  = @("--robot.type=nexarm_follower", "--robot.port=$FollowerPort", "--robot.id=nexarm_follower_1")
$TeleopArgs = @("--teleop.type=nexarm_leader", "--teleop.port=$LeaderPort", "--teleop.id=nexarm_leader_1")

# The Rerun viewer and other tools of the environment are looked up on PATH.
$env:PATH = "$Bin;$env:PATH"
$env:PYTHONIOENCODING = "utf-8"
