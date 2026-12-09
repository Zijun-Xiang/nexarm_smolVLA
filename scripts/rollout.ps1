# Run a trained policy on the follower arm. Ctrl+C stops it; the arm then holds its pose.
#   scripts\rollout.ps1 -Policy <hf_user>/smolvla_nexarm_stack -Seconds 60
#   -Rtc switches to real-time chunking (smoother with slow VLA inference)
#   -Cubes 3 asks for a three-cube tower (the task text the policy was trained with)
#   -Record <name> also saves what the policy saw and did to data\<name>, to analyse a run afterwards
param(
    [Parameter(Mandatory = $true)][string]$Policy,
    [double]$Seconds = 60,
    [switch]$Rtc,
    [int]$ActionSteps = 0,   # execute only this many steps of each 50-step chunk before looking again (0 = as trained)
    [string]$Record = "",   # dataset name: also record cameras, states and actions to data\<name>
    [ValidateSet(2, 3)][int]$Cubes = 2
)
. "$PSScriptRoot\station.ps1"
if ($Cubes -eq 3) { $Task = "Stack the three cubes on top of each other." }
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
if ($ActionSteps -gt 0) { $extra += "--policy.n_action_steps=$ActionSteps" }
$strategy = "base"
if ($Record) {
    $strategy = "episodic"
    $extra += @("--dataset.repo_id=local/$Record", "--dataset.root=$(Join-Path $Root "data\$Record")", "--dataset.single_task=$Task",
                "--dataset.num_episodes=1", "--dataset.episode_time_s=$Seconds", "--dataset.push_to_hub=false")
}
Write-Host "Policy: $Policy   Task: $Task" -ForegroundColor Cyan
Write-Host "Keep a hand near the power switch. Ctrl+C stops the policy." -ForegroundColor Yellow
& "$Bin\lerobot-rollout.exe" "--strategy.type=$strategy" "--policy.path=$Policy" @RobotArgs "--robot.cameras=$Cameras" `
    "--task=$Task" "--duration=$Seconds" "--fps=$Fps" --device=cuda --display_data=true @extra
