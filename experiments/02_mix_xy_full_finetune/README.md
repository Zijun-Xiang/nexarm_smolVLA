# 02 – same data plus cube positions, whole model trained

What changes against 01:

| | 01 | 02 |
|---|---|---|
| Start | first NexArm fine-tune | `lerobot/smolvla_base` |
| Trained | action expert | everything (vision encoder, language model, expert) |
| State | 6 joints | 6 joints + pick x, y + place x, y, z |
| Image augmentation | off | on |
| Learning rate, batch, steps | 1e-4, 64, 20000 | 5e-5, 16, 40000 |

Data: `zijunxiang/nexarm_stack_mix_xy`, made by `add_targets.py` from the same 100 episodes.
The five extra numbers come from the arm's motion (where the gripper closes and opens). When the
policy runs, `scripts/run_policy.py` gets them from the cube detector instead.

    python experiments/02_mix_xy_full_finetune/add_targets.py nexarm_stack_mix nexarm_stack_mix_xy
    bash train.sh                      # on the GPU machine
    scripts\run_policy.ps1 -Policy models\smolvla_nexarm_stack_mix_xy -Cubes 3

Model: `zijunxiang/smolvla_nexarm_stack_mix_xy`.

## Result

Not trained yet.
