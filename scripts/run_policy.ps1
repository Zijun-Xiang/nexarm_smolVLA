# Run a trained policy with the cameras set up as when route B recorded (see run_policy.py).
#   scripts\run_policy.ps1 -Policy models\smolvla_nexarm_stack_mix [-Cubes 3] [-Seconds 60] [-ActionSteps 25] [-Record name]
param(
    [Parameter(Mandatory = $true)][string]$Policy,
    [ValidateSet(2, 3)][int]$Cubes = 2,
    [double]$Seconds = 60,
    [int]$ActionSteps = 0,
    [string]$Record = ""
)
. "$PSScriptRoot\station.ps1" -NoCameras
$env:PYTHONUNBUFFERED = "1"
$extra = @()
if ($Record) { $extra += @("--record", $Record) }
& $Py (Join-Path $PSScriptRoot "run_policy.py") --policy $Policy --port $FollowerPort --top $TopCameraId --wrist $WristCameraId `
    --cubes $Cubes --seconds $Seconds --action-steps $ActionSteps @extra
