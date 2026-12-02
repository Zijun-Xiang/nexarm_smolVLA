# nexarm_smolVLA

把 SmolVLA（在 SO-100 数据上预训练的 VLA）迁移到 Hiwonder NexArm 机械臂上，任务是单臂抓方块并竖着堆起来。

## 内容

- `src/lerobot_robot_nexarm/`：LeRobot 插件。提供 `nexarm_follower`（从臂）和 `nexarm_leader`（主臂），可以直接用 `lerobot-teleoperate`、`lerobot-record`、`lerobot-rollout`。
  - `protocol.py`：控制板串口协议（1 Mbps，命令沿用 Hiwonder 官方 lerobot-nexarm 的定义）。
  - `units.py`：把舵机原始计数换成 SO-100 的约定，五个关节用度（以中位为 0），夹爪用 0（闭合）到 100（张开）。数据集和策略只看到这套单位。各关节的方向和范围见 `docs/joint_conventions.md`。
- `scripts/station.ps1`：这张桌子的设置（COM 口、相机的 USB 标识、任务文字）。相机按 USB 标识查找，哪台相机没插好会直接报错，不会录到错的画面。
- `teleop.bat` / `record.bat`：双击运行遥操作和录制。
- `scripts/probe_ports.py`、`scripts/probe_cameras.py`、`scripts/read_arms.py`：只读检查，不会让机械臂动。
- `scripts/find_cameras.py`：列出相机和它们的 USB 标识。`scripts/check_signs.py`：让从臂每个关节小幅动一下并拍照，用来核对方向（会动，人要离开机械臂）。

## 安装

```powershell
powershell -ExecutionPolicy Bypass -File scripts\setup_env.ps1
```

会在仓库里建 `.venv`，装 CUDA 版 PyTorch、LeRobot 0.7.0（含 SmolVLA）和本插件。

## 安全行为

- 连接从臂时先在原地保持，不会跳动。
- 收到第一个目标后，从臂以 30°/s 慢速滑到目标姿态，到位后才按正常速度跟随。
- 所有指令都有速度上限（默认 240°/s），读数里的单帧跳变会被丢弃。
- 某个关节被挡住或舵机失力、持续 1 秒跟不上时，驱动停止推这个关节并给出提示，主臂回到它附近后自动恢复。舵机失力时需要把从臂的 12V 断电重启。
- 目标会被限制在从臂够得到的范围内（例如手腕旋转 ±120 度）。
- 程序结束时从臂保持当前姿态，不会掉下来。

## 训练

- Colab：打开 `notebooks/train_smolvla_colab.ipynb`（由 `scripts/build_notebook.py` 生成），依次运行。
- 相机映射：`top → camera1`、`wrist → camera2`，与 `lerobot/svla_so100_pickplace` 等 SO-100 预训练数据一致，第三路留空（`--policy.empty_cameras=1`）。
- Windows 上 `--policy.path=lerobot/smolvla_base` 会被当成本地路径而报错，需要先 `hf download lerobot/smolvla_base --local-dir models\smolvla_base` 再用本地路径。
