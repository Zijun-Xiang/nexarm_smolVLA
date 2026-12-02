# Leader -> follower teleoperation with a live view (Rerun window). Ctrl+C in this window stops it.
#   scripts\teleop.ps1            both cameras
#   scripts\teleop.ps1 -NoCameras arms only
param([switch]$NoCameras, [double]$Seconds = 0)
. "$PSScriptRoot\station.ps1"
$extra = @()
if (-not $NoCameras) { $extra += "--robot.cameras=$Cameras"; $extra += "--display_data=true" }
if ($Seconds -gt 0) { $extra += "--teleop_time_s=$Seconds" }
Write-Host "The follower first glides slowly to the leader's pose, then follows it. Keep the area clear." -ForegroundColor Yellow
& "$Bin\lerobot-teleoperate.exe" @RobotArgs @TeleopArgs "--fps=$Fps" @extra
