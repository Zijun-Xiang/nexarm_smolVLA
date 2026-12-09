# Agentic stacking (route B): Claude plans, coded skills move the follower. Ports and cameras
# come from station.ps1.
#   scripts\agent.ps1 autocal        camera-to-mat calibration done by the follower alone (no leader)
#   scripts\agent.ps1 calibrate      the same, taught with the leader arm
#   scripts\agent.ps1 skills         try look / hover / pick / place by hand
#   scripts\agent.ps1 run            run the planner, asking before every move
#   scripts\agent.ps1 run -Auto      run the planner without asking
#   scripts\agent.ps1 dry            planner with the camera but without the arm
#   scripts\agent.ps1 collect -Episodes 70   record route B's own runs as LeRobot episodes
param(
    [Parameter(Mandatory = $true)][ValidateSet("autocal", "calibrate", "skills", "run", "dry", "collect")][string]$Mode,
    [switch]$Auto,
    [string]$Task = "",
    [string]$Effort = "medium",
    [int]$Episodes = 70,
    [double]$Fast = 0,
    [int]$Cubes = 2
)
. "$PSScriptRoot\station.ps1"
$top = $TopCameraId
switch ($Mode) {
    "autocal"   { & $Py (Join-Path $PSScriptRoot "auto_calibrate.py") --port $FollowerPort --top $top }
    "calibrate" { & $Py (Join-Path $PSScriptRoot "calibrate_scene.py") --port $FollowerPort --leader $LeaderPort --top $top }
    "skills"    { & $Py (Join-Path $PSScriptRoot "agent_skills.py") --port $FollowerPort --top $top }
    { $_ -in "run", "dry", "collect" } {
        if (-not $env:ANTHROPIC_API_KEY) { $env:ANTHROPIC_API_KEY = [Environment]::GetEnvironmentVariable("ANTHROPIC_API_KEY", "User") }
        if (-not $env:ANTHROPIC_API_KEY) { throw "Set ANTHROPIC_API_KEY first (see docs\AGENT.md)." }
        $env:PYTHONUNBUFFERED = "1"  # print at once, also when the window tees to a log
        $a = @((Join-Path $PSScriptRoot "agent_stack.py"), "--top", $top, "--effort", $Effort)
        if ($Mode -eq "dry") { $a += "--dry-run" } else { $a += @("--port", $FollowerPort) }
        if ($Auto) { $a += "--auto" }
        if ($Task) { $a += @("--task", $Task) }
        if ($Mode -eq "collect") {
            $a = @((Join-Path $PSScriptRoot "collect_routeb.py"), "--port", $FollowerPort, "--top", $top,
                   "--wrist", $WristCameraId, "--episodes", $Episodes, "--effort", $Effort, "--fast", $Fast, "--cubes", $Cubes)
        }
        & $Py @a
    }
}
