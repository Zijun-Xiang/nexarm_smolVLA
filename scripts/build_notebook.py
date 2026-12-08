"""Writes notebooks/train_smolvla_colab.ipynb (kept as a script so the notebook is easy to review and change)."""

import json
from pathlib import Path


cells: list[tuple[str, str]] = [
    ("md", """# SmolVLA → NexArm 微调（Colab）

在 `lerobot/smolvla_base`（SO-100 预训练）上用 NexArm 的示教数据微调，并跑对照实验。

使用前：`代码执行程序 → 更改运行时类型` 选 GPU（A100 最好，L4 也可以）。从上到下依次运行。"""),
    ("code", "!nvidia-smi --query-gpu=name,memory.total --format=csv"),
    ("code", '!pip install -q "lerobot[smolvla,training]==0.7.0"'),
    ("md", "## 登录 Hugging Face\n需要 write 权限的 token，用来下载数据集和上传模型。"),
    ("code", "from huggingface_hub import notebook_login\nnotebook_login()"),
    ("md", "## 设置"),
    ("code", """from huggingface_hub import whoami

HF_USER = whoami()["name"]
DATASET = f"{HF_USER}/nexarm_stack_cubes_trimmed"   # 去掉每条开头静止段后的数据集（原始数据是 nexarm_stack_cubes）
STEPS = 20000
BATCH = 64                                   # A100 用 64；L4/T4 改成 32 或 16
SAVE_TO_DRIVE = True                         # 断线后可以续训

if SAVE_TO_DRIVE:
    from google.colab import drive
    drive.mount("/content/drive")
    OUT = "/content/drive/MyDrive/nexarm_smolvla"
else:
    OUT = "/content/outputs"
print(HF_USER, DATASET, OUT)"""),
    ("code", """import json, shlex, subprocess

RENAME = json.dumps({
    "observation.images.top": "observation.images.camera1",
    "observation.images.wrist": "observation.images.camera2",
})

def train(name, policy_args, episodes=None, steps=STEPS, batch=BATCH):
    \"\"\"Run lerobot-train for one experiment. Re-running the cell resumes an interrupted run.\"\"\"
    import os
    out = f"{OUT}/{name}"
    if os.path.exists(f"{out}/checkpoints/last/pretrained_model/train_config.json"):
        cmd = ["lerobot-train", f"--config_path={out}/checkpoints/last/pretrained_model/train_config.json", "--resume=true"]
    else:
        cmd = ["lerobot-train", f"--dataset.repo_id={DATASET}", f"--output_dir={out}", f"--job_name={name}",
               f"--steps={steps}", f"--batch_size={batch}", "--save_freq=5000", "--log_freq=100",
               "--policy.device=cuda", f"--policy.repo_id={HF_USER}/{name}", "--policy.push_to_hub=true",
               *policy_args]
        if episodes is not None:
            cmd.append(f"--dataset.episodes={list(episodes)}")
    print(" ".join(shlex.quote(c) for c in cmd))
    subprocess.run(cmd, check=True)

SMOLVLA_BASE = ["--policy.path=lerobot/smolvla_base", "--policy.empty_cameras=1", f"--rename_map={RENAME}"]"""),
    ("md", """## 1. 主实验：从 smolvla_base 微调（跨本体迁移）

`top → camera1`、`wrist → camera2`，和 SO-100 预训练数据的相机顺序一致；第三路相机留空。"""),
    ("code", 'train("smolvla_nexarm_stack", SMOLVLA_BASE)'),
    ("md", """## 2. 对照：不用机器人预训练

同样的 SmolVLA 结构，视觉语言模型用预训练权重，但动作专家从头训练。和主实验的差距就是 SO-100 预训练带来的收益。"""),
    ("code", 'train("smolvla_nexarm_stack_scratch", ["--policy.type=smolvla", "--policy.load_vlm_weights=true"])'),
    ("md", "## 3. 对照：ACT 基线（不含预训练，单任务模仿学习）"),
    ("code", 'train("act_nexarm_stack", ["--policy.type=act"], steps=50000, batch=32)'),
    ("md", "## 4. 数据效率：只用前 10 / 25 条示教微调"),
    ("code", """for n in (10, 25):
    train(f"smolvla_nexarm_stack_{n}ep", SMOLVLA_BASE, episodes=range(n), steps=10000)"""),
    ("md", """## 5. 视觉语言模型用满 32 层

SmolVLA 默认只用视觉语言模型的前 16 层，动作专家的层数和它相同。这里两边都用 32 层：
前 16 层沿用 smolvla_base 的预训练权重，动作专家的后 16 层没有预训练权重，从随机初始化开始学。
层数变了就必须重新微调，不能直接拿主实验的模型改层数部署。可训练参数从约 1 亿变成约 2 亿，训练和推理都更慢。"""),
    ("code", 'train("smolvla_nexarm_stack_32l", SMOLVLA_BASE + ["--policy.num_vlm_layers=32"])'),
    ("md", "训练完成后模型在 `https://huggingface.co/<你的用户名>/<实验名>`，回到笔记本上用 `rollout.bat` 做真机评估。"),
]

nb = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {"accelerator": "GPU", "colab": {"provenance": []}, "kernelspec": {"display_name": "Python 3", "name": "python3"}},
    "cells": [
        {"cell_type": "markdown", "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "md"
        else {"cell_type": "code", "metadata": {}, "execution_count": None, "outputs": [], "source": src.splitlines(keepends=True)}
        for kind, src in cells
    ],
}
out = Path(__file__).resolve().parents[1] / "notebooks" / "train_smolvla_colab.ipynb"
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("wrote", out)
