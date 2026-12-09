# 01 – merged data, action expert only

| | |
|---|---|
| Data | `zijunxiang/nexarm_stack_mix`: 50 teleoperated + 25 two-cube + 25 three-cube route B episodes |
| Start | `zijunxiang/smolvla_nexarm_stack` (the first NexArm fine-tune, 20000 steps) |
| Trained | action expert only, 16 VLM layers, 20000 steps, batch 64, H100, about 4 h |
| State | 6 joint angles |
| Model | `zijunxiang/smolvla_nexarm_stack_mix` (checkpoints 5000, 10000, 15000, 20000) |

Train: `bash train.sh` on the GPU machine. Run on the arm:
`scripts\run_policy.ps1 -Policy models\smolvla_nexarm_stack_mix [-Cubes 3]`.

## Result (2026-12-09)

Real arm, three cubes, 120 s: reaches for the cubes and closes the gripper next to them, never
holds one. Offline, its actions on training frames differ from the recording by about 0.2
degrees, on the real run by several degrees: it memorised the 100 episodes.
Runs recorded in `data/rollout_mix_2cube_03` and `data/rollout_mix_3cube_01`.
