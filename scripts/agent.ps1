# Agentic stacking (route B): Claude plans, coded skills move the follower. Ports and cameras
# come from station.ps1.
#   scripts\agent.ps1 calibrate      teach the camera-to-mat calibration with the leader arm
#   scripts\agent.ps1 skills         try look / hover / pick / place by hand
#   scripts\agent.ps1 run            run the planner, asking before every move
#   scripts\agent.ps1 run -Auto      run the planner without asking
#   scripts\agent.ps1 dry            planner with the camera but without the arm
param(
    [Parameter(Mandatory = $true)][ValidateSet("calibrate", "skills", "run", "dry")][string]$Mode,
    [switch]$Auto,
    [string]$Task = "",
    [string]$Effort = "medium"
)
. "$PSScriptRoot\station.ps1"
$top = $TopCameraId
switch ($Mode) {
    "calibrate" { & $Py "$PSScriptRoot\calibrate_scene.py" --port $FollowerPort --leader $LeaderPort --top $top }
    "skills"    { & $Py "$PSScriptRoot\agent_skills.py" --port $FollowerPort --top $top }
    { $_ -in "run", "dry" } {
        if (-not $env:ANTHROPIC_API_KEY) { throw "Set ANTHROPIC_API_KEY first (see docs\AGENT.md)." }
        $a = @("$PSScriptRoot\agent_stack.py", "--top", $top, "--effort", $Effort)
        if ($Mode -eq "dry") { $a += "--dry-run" } else { $a += @("--port", $FollowerPort) }
        if ($Auto) { $a += "--auto" }
        if ($Task) { $a += @("--task", $Task) }
        & $Py @a
    }
}
