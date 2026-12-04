# PRCF

**Perception-Reliability- and Contact-Feasibility-Aware Whole-Body Control for Humanoid Locomotion in Complex Terrain**

面向复杂地形的人形机器人全身运动控制研究。当前使用 **E1 25DoF** 和 **mjlab**，由 Mimic 跟踪生成物理参考轨迹，由 Parkour Baseline 训练视觉越障策略。

[环境配置](#环境配置) · [数据处理](#数据处理) · [Baseline 训练与回放](#baseline-训练与回放) · [Baseline 配置](#baseline-配置) · [日志与测试](#日志与测试)

## 环境配置

在项目根目录执行下文命令。项目使用 **Python 3.13** 和 **mjlab 1.6.0**，依赖版本由 `uv.lock` 固定。本机和训练服务器分别创建自己的 `.venv/`。

首次安装 uv 时执行以下命令。 [uv 安装文档](https://docs.astral.sh/uv/getting-started/installation/)

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$PATH"
```

创建虚拟环境并安装锁定依赖。

```bash
uv venv --python 3.13 --prompt PRCF
uv sync --locked
uv run --locked python --version
uv run --locked python scripts/list_envs.py
```

已有 `.venv/` 时直接运行 `uv sync --locked`。下文通过 `uv run` 使用项目环境，也可以用 `source .venv/bin/activate` 手动激活。

使用 GPU 训练前确认 CUDA 可用。

```bash
nvidia-smi
uv run --locked python -c "import torch; print('CUDA:', torch.cuda.is_available())"
```

## 数据处理

```text
E1 重定向 CSV → 动作 NPZ + 场景 JSON → Mimic 训练 → 导出 AMP NPZ → Baseline 训练
```

动作数据在 `src/prcf/asset/motion/e1/` 下。`raw/` 保存原始动作，`csv/` 保存已重定向到 E1 的动作，`npz/` 保存 Mimic 输入，`export_npz/` 保存 Baseline 默认参考轨迹。使用项目自带参考池时，可直接跳到 [Baseline 训练与回放](#baseline-训练与回放)。

### 1. 转换 CSV

CSV 无表头，共 32 列，依次为根部 XYZ、根部四元数和 25 个关节角。帧率、四元数顺序及关节顺序须与重定向输出一致。

```bash
uv run python scripts/csv_to_npz_e1.py \
  --input-file src/prcf/asset/motion/e1/csv/114_09.csv \
  --output-file logs/exports/kinematics/stairs.npz \
  --input-fps 50 --output-fps 50 --quaternion-order xyzw
```

已有 NPZ 时可跳过转换。转换器会计算身体位姿和速度，输出路径应指向新文件。使用自己的 NPZ 配置障碍场景时，将场景 JSON 的 `motion_file` 指向该 NPZ，路径相对于 JSON 所在目录。

| 动作 | `src/prcf/asset/motion/e1/npz/` 下的输入 |
| --- | --- |
| 平地行走 | `017.npz` |
| 台阶 | `stairs.json` |
| 上箱 | `up_box.json` |
| 下箱 | `down_box.json` |

带障碍的动作使用 JSON，直接传 NPZ 时使用默认平地。JSON 记录障碍几何、摩擦及动作坐标对齐，箱体尺寸为完整长宽高，位置为中心坐标，单位为米。

### 2. 回放动作与编辑场景

```bash
MIMIC_MOTION="src/prcf/asset/motion/e1/npz/stairs.json"

uv run python scripts/replay_motion.py --motion-file "$MIMIC_MOTION"
uv run python scripts/replay_motion.py --motion-file "$MIMIC_MOTION" --headless
```

第一条回放命令打开 Viser 场景编辑器，地址由终端打印，默认 `http://127.0.0.1:8080`。可以逐帧查看、调整障碍物，点「保存场景」写回 JSON，旧文件备份到同目录的 `.scene_backups/`。无界面命令在 CPU 上检查单条动作。使用 `--viewer native` 可打开 MuJoCo 窗口，使用 `--port 8081` 可更换 Viser 端口。

也可以浏览整个动作目录。

```bash
uv run python scripts/replay_motion.py --motion-file src/prcf/asset/motion/e1/npz
```

### 3. 训练、续训与回放 Mimic

| 任务 ID | 动作接口 |
| --- | --- |
| `PRCF-Mimic-E1-25DoF-Reference` | 以参考关节姿态为基准输出残差，含双脚世界位置跟踪奖励 |
| `PRCF-Mimic-E1-25DoF` | 以固定站姿为基准输出关节目标 |

下面使用参考残差任务。每次训练跟踪一条动作。训练、续训、回放和导出使用对应 checkpoint 的任务 ID 与动作，变量请在同一终端设置。

```bash
uv run python scripts/train.py PRCF-Mimic-E1-25DoF-Reference \                                         
  --motion-file src/prcf/asset/motion/e1/npz/I12.json --device cuda:0 \
  --num-envs 4096 --max-iterations 30000
```

将 `RUN_ID` 和模型文件名替换为实际值，以下依次为续训与策略回放。窗口可以选 `--viewer native` 或 `--viewer viser`。

```bash
MIMIC_CKPT="logs/$MIMIC_TASK/RUN_ID/model_1500.pt"

uv run python scripts/train.py "$MIMIC_TASK" \
  --motion-file "$MIMIC_MOTION" --checkpoint "$MIMIC_CKPT" \
  --device cuda:0 --num-envs 4096 --max-iterations 3000

uv run python scripts/play.py PRCF-Mimic-E1-25DoF-Reference \
  --motion-file src/prcf/asset/motion/e1/npz/I11.json \
  --checkpoint logs/PRCF-Mimic-E1-25DoF-Reference/20261130_143403_251819/model_6000.pt \
  --device cpu --depth-camera
```

加 `--depth-camera` 后默认使用 Viser。在 **Controls → Camera Feeds** 查看深度图。50 Hz 的动作每 5 个控制步采一帧深度，即 10 Hz。相机使用独立的 `depth` 观测组，原有 Mimic checkpoint 仍然读取原来的策略输入。

### 4. 导出 AMP 参考

```bash
uv run python scripts/export_reference.py PRCF-Mimic-E1-25DoF-Reference \
  --motion-file src/prcf/asset/motion/e1/npz/I11.json --checkpoint logs/PRCF-Mimic-E1-25DoF-Reference/20261130_143403_251819/model_6000.pt \
  --device cuda:0 --output-file src/prcf/asset/motion/e1/export_npz/I11.npz

uv run python scripts/replay_motion.py --motion-file src/prcf/asset/motion/e1/export_npz/I11.npz
```

导出从参考第 0 帧开始执行策略，每帧保存 357 维 `amp_obs` 和回放所需的位姿。检查 `termination` 和 `expected_frames` 可判断动作是否提前结束。省略 `--output-file` 时默认写入 `logs/exports/<任务 ID>/<运行 ID>/amp_obs.npz`。指定输出时使用新文件名。需要多次独立 rollout 时用 `--attempts N`，并省略 `--output-file`。 [Mimic 与 AMP 数据格式](docs/motion_format.md)

## Baseline 训练与回放

任务 ID 为 `PRCF-Parkour-E1-25DoF-Baseline`。默认用项目自带的 AMP 参考池训练全部八类地形。

### 训练

```bash
uv run python scripts/train_baseline.py --num-envs 8 --dry-run

uv run python scripts/train_baseline.py --device cuda:0 \
  --num-envs 4096 --max-iterations 50000
```

预检在 CPU 上编译场景并校验参考池。实际训练可用 `--seed` 指定随机种子，用 `--terrains` 选地形。比如只训练两种箱体时，在训练命令后加 `--terrains high_box long_high_box`。显存不足时可降低 `--num-envs`。

使用自己导出的 AMP 轨迹时，可复制默认参考池 JSON，修改对应头的文件名、帧区间和权重，并用 `--reference-pools` 指定新清单。相对的 `motion_dir` 从项目根目录解析。

### 续训

将 `RUN_ID` 和模型文件名替换为实际值。使用过地形子集或自定义参考池时，续训命令沿用对应的 `--terrains` 或 `--reference-pools`。

```bash
BASELINE_CKPT="logs/PRCF-Parkour-E1-25DoF-Baseline/RUN_ID/model_1000.pt"

uv run python scripts/train_baseline.py --device cuda:0 --num-envs 4096 \
  --checkpoint "$BASELINE_CKPT" --max-iterations 5000
```

续训恢复 Actor、Critic、优化器和 AMP 判别器状态，额外训练 5,000 轮，并创建新的运行目录。

### 策略回放

```bash
uv run python scripts/play_baseline.py --checkpoint "$BASELINE_CKPT" \
  --device cuda:0 --viewer native

uv run python scripts/play_baseline.py --checkpoint "$BASELINE_CKPT" \
  --device cuda:0 --viewer viser --terrains high_box long_high_box
```

默认从地形等级 0 开始，环境数量默认为选中的地形种类数，可用 `--num-envs` 调整。预览地形使用下一节的 `--preview-terrain`，策略回放需要 checkpoint。

### 地形预览

```bash
uv run python scripts/play_baseline.py --preview-terrain --viewer viser

uv run python scripts/play_baseline.py --preview-terrain --viewer native \
  --terrains high_box long_high_box
```

第一条预览全部地形，Viser 默认地址为 `http://127.0.0.1:8080`。第二条在 MuJoCo 原生窗口只看两列箱体。预览只编译并显示静态地形，在服务器上可加 `--dry-run` 做无界面检查。

## Baseline 配置

| 地形 | AMP 头 | 默认参考 |
| --- | --- | --- |
| `perlin_rough` | `locomotion` | `locomotion.npz` |
| `square_gaps`、`stairs_up`、`stairs_up_high`、`stairs_down`、`stairs_down_high` | `stairs` | `stairs.npz` 的帧区间 `[326, 477)` |
| `high_box`、`long_high_box` | `box` | `up_box.npz` 与 `down_box.npz` 等权采样 |

每种地形占一列，每列十个难度等级。训练初始等级为 0–5，由地形课程调整。`long_high_box` 练习上箱，从地面出发，双脚在箱顶稳定站立后成功。`high_box` 练习下箱，从箱顶出发，在箱后稳定落地后成功。成功即结束回合。箱体任务允许手、膝接触，骨盆或躯干接触地形仍会终止回合。台阶保留斜向通行、下楼后退和 zero-stop 设置。

<details>
<summary>观测、网络与训练参数</summary>

| 模块 | 配置 |
| --- | --- |
| 控制与深度 | 策略频率 50 Hz，相机 10 Hz。原始深度 64×36，裁剪为 32×18，保留最近两次采集 |
| Actor | 单帧本体 86 维，15 帧历史。最近 5 帧与 51 维融合特征组成 481 维策略输入，输出 25 维关节动作 |
| VDWL | 深度编码 1152 → 512 → 256 → 128，本体编码 1290 → 256 → 128 → 64。融合输出包括速度估计和本体、高度重建特征 |
| Critic | 5 帧 93 维观测与 273 维高度扫描，共 738 维 |
| AMP | 连续 4 帧 × 357 维，判别器主干 1428 → 1024 → 512 → 256。三个头按地形路由，窗口在回合结束或路由变化时重新积累 |
| 优化 | 初始学习率 `1e-5`，自适应 KL，镜像损失系数 0.3。任务奖励与 AMP 风格奖励权重为 0.9 和 0.1 |

</details>

任务实现位于 [`src/prcf/tasks/parkour/config/baseline/`](src/prcf/tasks/parkour/config/baseline/)。

| 文件 | 内容 |
| --- | --- |
| [`env_cfgs.py`](src/prcf/tasks/parkour/config/baseline/env_cfgs.py) | 观测、奖励、随机化、终止与课程 |
| [`terrains.py`](src/prcf/tasks/parkour/config/baseline/terrains.py) | 地形生成与 AMP 路由 |
| [`env.py`](src/prcf/tasks/parkour/config/baseline/env.py)、[`sensors.py`](src/prcf/tasks/parkour/config/baseline/sensors.py) | 环境步进与相机采样 |
| [`rl_cfg.py`](src/prcf/tasks/parkour/config/baseline/rl_cfg.py) | 网络与 PPO、AMP、对称损失参数 |
| [`mdp/`](src/prcf/tasks/parkour/config/baseline/mdp/)、[`rl/`](src/prcf/tasks/parkour/config/baseline/rl/) | 任务逻辑、VDWL 网络、PPO 与 AMP |
| [`reference_pools.json`](src/prcf/tasks/parkour/config/baseline/reference_pools.json) | 参考轨迹、帧区间和采样权重 |

## 日志与测试

训练结果默认写入 `logs/<任务 ID>/<运行 ID>/`，可用 `--log-root` 修改。实际运行目录会显示在终端。

| 文件 | 内容 |
| --- | --- |
| `model_*.pt` | 模型和续训状态 |
| `events.out.tfevents.*` | TensorBoard 曲线 |
| `config/env.json`、`config/rl.json` | 环境、模型和算法配置快照 |
| `config/source.json` | 输入数据、运行选项与 checkpoint 来源 |
| `config/reference.npz` | Mimic 对齐后的动作副本 |
| `config/reference_pools.json` | Baseline 参考池快照 |

```bash
uv run tensorboard --logdir logs --port 6006
uv run python -m unittest discover -s tests -v
```

测试覆盖 Baseline 地形和课程、Mimic、参考残差动作、启动脚本和场景回放。

更多细节见 [动作预处理](docs/preprocessing.md)、[数据格式](docs/motion_format.md)、[项目结构](docs/project_structure.md) 和 [Mimic 训练诊断](docs/training_diagnosis.md)。
