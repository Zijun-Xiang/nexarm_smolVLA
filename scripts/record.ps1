# Record teleoperated demonstrations into a LeRobot dataset (kept locally; upload separately).
#   scripts\record.ps1 -Episodes 10            new dataset, 10 episodes
#   scripts\record.ps1 -Episodes 10 -Resume    add 10 more to the same dataset
# Keys while recording:  Right arrow = episode done   Left arrow = redo this episode   Esc = stop
param(
    [int]$Episodes = 10,
    [double]$EpisodeSeconds = 45,
    [double]$ResetSeconds = 15,
    [string]$Name = "",
    [switch]$Resume
)
. "$PSScriptRoot\station.ps1"
if (-not $HfUser) { $HfUser = (& "$Bin\hf.exe" auth whoami 2>$null | Select-Object -First 1) -replace '^.*?:\s*', '' }
if (-not $HfUser) { $HfUser = "local" }
if (-not $Name) { $Name = $DatasetName }
$repo = "$HfUser/$Name"
$dataRoot = Join-Path $Root "data\$Name"
$extra = @()
if ($Resume) { $extra += "--resume=true" }
Write-Host "Dataset: $repo  ->  $dataRoot" -ForegroundColor Cyan
Write-Host "Right arrow = episode done, Left arrow = redo, Esc = stop." -ForegroundColor Yellow
& "$Bin\lerobot-record.exe" @RobotArgs "--robot.cameras=$Cameras" @TeleopArgs `
    "--dataset.repo_id=$repo" "--dataset.root=$dataRoot" "--dataset.single_task=$Task" `
    "--dataset.fps=$Fps" "--dataset.num_episodes=$Episodes" `
    "--dataset.episode_time_s=$EpisodeSeconds" "--dataset.reset_time_s=$ResetSeconds" `
    "--dataset.push_to_hub=false" "--dataset.no_stamp=true" `
    "--dataset.streaming_encoding=true" "--dataset.encoder_threads=2" `
    "--display_data=true" @extra
