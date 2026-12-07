# CM-AMP 连续单箱任务

任务 ID 为 `PRCF-Parkour-E1-25DoF-CM-AMP`。训练使用 PRCF 的 E1 视觉 Actor、Critic、相机和 AMP 特征。机器人在同一个回合内接近箱体、上箱、走到后缘、下箱并继续向前。训练从四种位置采样起点，回放从箱前地面起步。默认箱高范围为 0.61–0.65 m，箱长为 2.40 m。

**每个专家 NPZ 对应一种技能。** 训练直接读取专家目录，按文件名前缀把整条轨迹分到对应技能池。操作顺序为 **Mimic 导出 → 检查同步 → 预检与训练 → 回放**。以下命令均在 PRCF 根目录运行。

## 1 从 Mimic 导出配对数据

用训练完成的 Mimic checkpoint 执行参考动作。导出上箱和下箱时传场景 JSON，让机器人在原配箱体上执行。加 `--context-motion` 后，每条 rollout 会在 AMP 数据之外保存同步深度和本体观测。

| 参考动作 | 当前配对数据 |
|---|---|
| I11 上箱 | `logs/exports/cm_amp/expert/I11_0001.npz` 已导出，487 个控制帧、97 张深度图 |
| I12 下箱 | `logs/exports/cm_amp/expert/I12_0001.npz` 已导出，412 个控制帧、82 张深度图 |
| 017 平地行走 | `logs/exports/cm_amp/expert/locomotion_0001.npz` 已导出，4,899 个控制帧、980 张深度图 |

三条现有轨迹可以直接使用。下面是 I11 和 I12 的复现命令。重新采集时给 `--output-file` 换一个编号。

```bash
EXPERT_DIR=logs/exports/cm_amp/expert

uv run --locked python scripts/export_reference.py PRCF-Mimic-E1-25DoF-Reference \
  --motion-file src/prcf/asset/motion/e1/npz/I11.json \
  --checkpoint logs/PRCF-Mimic-E1-25DoF-Reference/20261130_143403_251819/model_6000.pt \
  --device cpu --context-motion --output-file "$EXPERT_DIR/I11_0001.npz"

uv run --locked python scripts/export_reference.py PRCF-Mimic-E1-25DoF-Reference \
  --motion-file src/prcf/asset/motion/e1/npz/I12.json \
  --checkpoint logs/PRCF-Mimic-E1-25DoF-Reference/20261130_154728_751388/model_7000.pt \
  --device cpu --context-motion --output-file "$EXPERT_DIR/I12_0001.npz"
```

平地行走使用 `017.npz` 和对应的 Mimic checkpoint。下面以普通 Mimic 任务为例。如果 checkpoint 来自 Reference 版本，把任务 ID 换成 `PRCF-Mimic-E1-25DoF-Reference`。

```bash
uv run --locked python scripts/export_reference.py PRCF-Mimic-E1-25DoF \
  --motion-file src/prcf/asset/motion/e1/npz/017.npz \
  --checkpoint /path/to/locomotion_mimic/model.pt \
  --device cpu --context-motion \
  --output-file logs/exports/cm_amp/expert/locomotion_0001.npz
```

CM-AMP 的 Router 使用 `logs/exports/cm_amp/expert/locomotion_0001.npz` 中的深度与运动配对数据。原有的 `src/prcf/asset/motion/e1/export_npz/locomotion.npz` 供 Baseline AMP 使用。

## 2 检查导出与时间对齐

| NPZ 字段 | 用途 |
|---|---|
| `depth_raw_m`、`depth_time` | 10 Hz 原始深度与采样时间。单张图为 `36 × 64`，单位为米 |
| `time`、`depth_index`、`reference_frame` | 50 Hz 控制时间、当时最新可用的相机帧索引、原始参考帧编号 |
| `dof_pos`、`dof_vel`、`torso_ang_vel`、`projected_gravity` | 记录实际机器人状态，用于构造 56 维本体观测 |
| `amp_obs`、根部位姿和局部身体位置 | 用于 AMP 判别和运动窗口采样。每帧 `amp_obs` 为 357 维 |
| `episode_id`、`motion_id`、`camera_json`、`termination` | 轨迹来源、相机配置和回合结束原因 |

先回放 I12 的机器人姿态和场景。去掉 `--headless` 可以打开回放界面。想看 Mimic 执行时的深度画面，用 `scripts/play.py` 传同一组动作与 checkpoint，并加 `--depth-camera`。

```bash
uv run --locked python scripts/replay_motion.py \
  --motion-file logs/exports/cm_amp/expert/I12_0001.npz --headless
```

用下面的检查确认回合完整，以及每个控制帧关联到的深度都在该时刻或更早采集。Loader 取 Router 样本时会把最近两张可用深度裁剪和归一化为 `2 × 18 × 32`。

```bash
uv run --locked python - <<'PY'
import numpy as np

path = "logs/exports/cm_amp/expert/I12_0001.npz"
with np.load(path, allow_pickle=False) as data:
    assert data["termination"].item() == "motion_finished"
    assert len(data["time"]) == data["expected_frames"].item()
    valid = data["depth_index"] >= 0
    assert valid.any()
    assert (data["depth_time"][data["depth_index"][valid]] <= data["time"][valid]).all()
    print("原始深度", data["depth_raw_m"].shape)
    print("AMP", data["amp_obs"].shape)
    print("原始参考帧范围", data["reference_frame"][[0, -1]].tolist())
PY
```

## 3 从专家目录分配技能

`--expert-dir` 读取目录内的 `.npz`，并根据文件名前缀给整条轨迹分配技能，包括其中的接近和恢复动作。加载器在内存中使用这个技能，导出的 NPZ 可直接复用。

| 文件名前缀 | 整条轨迹的技能 |
|---|---|
| `locomotion` 或 `017` | `locomotion` |
| `I11` 或 `step_up` | `step_up` |
| `I12` 或 `step_down` | `step_down` |

可以在前缀后加 `_` 和编号，例如 `I11_0002.npz`。要留出验证轨迹，可以为它们使用另一个目录。

## 4 预检与训练

先预检场景与数据。终端会报告三个技能各自的 AMP 四帧窗口和 Router 配对窗口数。然后跑一轮 CPU 联调。

```bash
EXPERT_DIR=logs/exports/cm_amp/expert

uv run --locked python scripts/train_cm_amp.py --expert-dir "$EXPERT_DIR" --num-envs 4 --dry-run

uv run --locked python scripts/train_cm_amp.py \
  --expert-dir "$EXPERT_DIR" --device cpu --num-envs 4 --max-iterations 1
```

只检查场景编译时，可单独传 `--num-envs 4 --dry-run`。正式训练可选择 GPU，默认专家目录为 `logs/exports/cm_amp/expert`。

```bash
uv run --locked python scripts/train_cm_amp.py --device cuda:0
```

续训时使用同一批专家数据并加 `--checkpoint`。默认使用短期未来运动窗口，`--alignment history` 用于历史窗口对照。

## 5 回放训练结果

```bash
uv run --locked python scripts/play_cm_amp.py \
  --checkpoint /path/to/model.pt --device cpu
```

回放默认打开 Viser，使用 `--viewer native` 可打开 MuJoCo 窗口。回放只加载 Actor。用 `--box-height` 和 `--box-length` 指定评估箱体。

## 联合训练流程

三个独立 AMP 判别器分别处理连续 4 帧 × 357 维的运动窗口。每个判别器使用本技能池的专家正样本，以及按对应路由权重加权的策略负样本。Router 用当前两帧深度和 56 维本体观测，在动作执行前计算三个权重。动作执行后，对三个判别器的风格奖励加权并交给 PPO。每轮 rollout 后更新 PPO、VDWL、判别器和双编码器，再用更新后的 Motion Encoder 刷新三个原型。
