# Run a trained policy on the follower arm. Ctrl+C stops it; the arm then holds its pose.
#   scripts\rollout.ps1 -Policy <hf_user>/smolvla_nexarm_stack -Seconds 60
#   -Rtc switches to real-time chunking (smoother with slow VLA inference)
param(
    [Parameter(Mandatory = $true)][string]$Policy,
    [double]$Seconds = 60,
    [switch]$Rtc
)
. "$PSScriptRoot\station.ps1"
# On Windows lerobot turns "user/model" into a backslash path, so Hub models are downloaded first.
if (-not (Test-Path $Policy)) {
    $local = Join-Path $Root ("models\" + ($Policy -replace '[\\/]', '__'))
    & "$Bin\hf.exe" download $Policy --local-dir $local | Out-Null
    $Policy = $local
}
# Same camera mapping as in training (top -> camera1, wrist -> camera2). The inner quotes are escaped
# for Windows PowerShell 5, which is what the launchers start.
$extra = @('--rename_map={\"observation.images.top\": \"observation.images.camera1\", \"observation.images.wrist\": \"observation.images.camera2\"}')
if ($Rtc) { $extra += "--inference.type=rtc" }
Write-Host "Policy: $Policy   Task: $Task" -ForegroundColor Cyan
Write-Host "Keep a hand near the power switch. Ctrl+C stops the policy." -ForegroundColor Yellow
& "$Bin\lerobot-rollout.exe" --strategy.type=base "--policy.path=$Policy" @RobotArgs "--robot.cameras=$Cameras" `
    "--task=$Task" "--duration=$Seconds" "--fps=$Fps" --device=cuda --display_data=true @extra
