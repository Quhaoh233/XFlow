# 论文 Table 6 交叉设定消融实验指南（MNIST + U-Net）

本指南整理了论文 **Table 6** 扩展后的完整 **2 × 2 × 2 × 2 全因子交叉设定实验**（8 组训练配置 × 2 种 30 步采样器 = 16 个 FID 结果），方便在单卡或多卡 Linux 服务器（如公司集群 / 腾讯 GPU 节点 / 云服务器）上直接复现与补跑。

---

## 1. 实验总览与当前进度

所有实验基于统一设定（对齐论文 Appendix E.1.3 与 Table 6）：
- **数据与骨干**：MNIST (`28×28×1`) + U-Net (`hidden_dim=64`, `unet_depth=2`, `unet_num_res_blocks=2`)
- **条件注入**：Classifier-Free Guidance (`conditioner=cfg`, `cond_dim=128`, `drop_ratio=0.1`)
- **优化与早停**：Adam (`lr=1e-3`, `batch_size=128`)，`epochs=200`，`early_stop_patience=100`（按验证 FID 选最佳 checkpoint），`seed=42`
- **评测口径**：训练期验证选优与最终测试集评测（`n=10000`, `fid_real_split=test`）默认均统一使用 **`w=1.0`**（纯条件采样，对齐论文 Fig. 6a MNIST 最优设定与 `config.py` 默认值），分别评测 **`Euler-30`** 与 **`Heun-30`**。（如需额外测其他 `w`，可传 `--guidance-scales "0.7 1.0"`。）
- **因子取值**：
  - `Coupling`：`independent` (`coupling_alpha=0.0`) vs `conditional_gaussian` (`coupling_alpha=0.01`)
  - `Path`：`linear` vs `triangle`
  - `Loss`：`std` (CFM) vs `contrastive` (`contrastive_lambda=0.2`, `contrastive_neg_mode=diff_class`)
  - `Sampler`：`euler` (30 steps) vs `heun` (30 steps)

### 完整交叉设定矩阵（01–15，统一 `w = 1.0`）

| ID | 配置文件 | Coupling | Path | Loss | Euler-30 | Heun-30 | Euler*-30 / 备注 |
|---|---|---|---|---|---:|---:|---|
| `01` | [`01_ind_linear_cfm.yaml`](../configs/ablation_cross/01_ind_linear_cfm.yaml) | Independent | Linear | CFM | 2.70 | 2.35 | 补测 `Euler*-30` 中 |
| `02` | [`02_ind_linear_contrastive.yaml`](../configs/ablation_cross/02_ind_linear_contrastive.yaml) | Independent | Linear | Contrastive | 2.50 | 3.60 | 补测 `Euler*-30` 中 |
| `03` | [`03_cond_linear_cfm.yaml`](../configs/ablation_cross/03_cond_linear_cfm.yaml) | Conditional (`0.01`) | Linear | CFM | 2.51 | 2.40 | 补测 `Euler*-30` 中 |
| `04` | [`04_cond_linear_contrastive.yaml`](../configs/ablation_cross/04_cond_linear_contrastive.yaml) | Conditional (`0.01`) | Linear | Contrastive | 2.44 | 3.50 | 补测 `Euler*-30` 中 |
| `05` | [`05_ind_triangle_cfm.yaml`](../configs/ablation_cross/05_ind_triangle_cfm.yaml) | Independent | Triangle | CFM | 2.53 | 2.52 | 补测 `Euler*-30` 中 |
| `06` | [`06_ind_triangle_contrastive.yaml`](../configs/ablation_cross/06_ind_triangle_contrastive.yaml) | Independent | Triangle | Contrastive | **2.33** | **2.21** | 补测 `Euler*-30` 中 |
| `07` | [`07_cond_triangle_cfm.yaml`](../configs/ablation_cross/07_cond_triangle_cfm.yaml) | Conditional (`0.01`) | Triangle | CFM | 2.71 | 2.59 | 补测 `Euler*-30` 中 |
| `08` | [`08_cond_triangle_contrastive.yaml`](../configs/ablation_cross/08_cond_triangle_contrastive.yaml) | Conditional (`0.01`) | Triangle | Contrastive | 2.48 | 2.34 | 补测 `Euler*-30` 中 |
| `09` | [`09_ot_linear_cfm.yaml`](../configs/ablation_cross/09_ot_linear_cfm.yaml) | OT (`batch_exact_ot`) | Linear | CFM | Run | Run | P0 扩展（含 `Euler*-30`） |
| `10` | [`10_ot_linear_contrastive.yaml`](../configs/ablation_cross/10_ot_linear_contrastive.yaml) | OT (`batch_exact_ot`) | Linear | Contrastive | Run | Run | P0 扩展（含 `Euler*-30`） |
| `11` | [`11_ot_triangle_cfm.yaml`](../configs/ablation_cross/11_ot_triangle_cfm.yaml) | OT (`batch_exact_ot`) | Triangle | CFM | Run | Run | P0 扩展（含 `Euler*-30`） |
| `12` | [`12_ot_triangle_contrastive.yaml`](../configs/ablation_cross/12_ot_triangle_contrastive.yaml) | OT (`batch_exact_ot`) | Triangle | Contrastive | Run | Run | P0 扩展（含 `Euler*-30`） |
| `13` | [`13_ind_linear_sc.yaml`](../configs/ablation_cross/13_ind_linear_sc.yaml) | Independent | Linear | SC (`incorporating_score`) | Run | Run | P1 扩展（含 `Euler*-30`） |
| `14` | [`14_ind_triangle_sc.yaml`](../configs/ablation_cross/14_ind_triangle_sc.yaml) | Independent | Triangle | SC (`incorporating_score`) | Run | Run | P1 扩展（含 `Euler*-30`） |
| `15` | [`15_ind_brownian_cfm.yaml`](../configs/ablation_cross/15_ind_brownian_cfm.yaml) | Independent | Brownian | CFM | Run | Run | 另加 `Euler-1000` / `Euler*-1000` |

> 建议：若希望整张 2 × 2 × 2 × 2 表格在同一代码版本、同一环境与统一 `w` 口径下完全可比，推荐直接用 `--group todo` 补完剩余 6 组（或 `--group all` 在多卡机上一次跑全 8 组，4 卡约 5–6 小时、8 卡约 2.5–3 小时）。

---

## 2. 环境准备

### 2.1 拉取代码与安装依赖

```bash
git clone https://github.com/Quhaoh233/XFlow.git
cd XFlow

# 建议先按服务器 CUDA 版本安装匹配 PyTorch / torchvision，再安装其余依赖
pip install -r requirements.txt
```

核心依赖：`torch>=2.0`、`torchvision>=0.15`、`numpy`、`scipy`（FID 的 `linalg.sqrtm` 必需）、`PyYAML`、`matplotlib`、`tqdm`。（本交叉实验不涉及 OT coupling，无需额外安装 `POT`。）

### 2.2 1 分钟 Smoke Test（正式开跑前强烈建议先测一次）

验证 PyTorch/CUDA、MNIST 加载、U-Net 训练、checkpoint 读写、`Euler` + `Heun` 采样以及 InceptionV3 FID 评测全链路无报错：

```bash
bash scripts/ablation_cross/run_all.sh --smoke --output-root outputs/smoke_test 06
```

看到 `eval_results.json` 和汇总表正常打印即说明环境完全就绪（测试完可删除 `outputs/smoke_test`）。

---

## 3. 内网 / 离线服务器注意事项（如公司内部 GPU 集群）

1. **MNIST 数据集预置（若机器无法访问 AWS S3）**  
   将以下 4 个解压后的原始文件放到 `data/mnist/raw/`（或 `data/mnist/MNIST/raw/`）中：
   - `train-images-idx3-ubyte`
   - `train-labels-idx1-ubyte`
   - `t10k-images-idx3-ubyte`
   - `t10k-labels-idx1-ubyte`  
   `datasets/mnist.py` 会自动检测本地文件并生成 `processed/*.pt` 且跳过联网下载。

2. **InceptionV3 权重预置（用于计算 FID）**  
   `torchvision` 计算 FID 会加载 `Inception_V3_Weights.IMAGENET1K_V1`。如果节点不能访问外网，提前把 `inception_v3_google-0cc3c7bd.pth` 放入缓存目录：
   ```bash
   mkdir -p "${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints"
   cp /path/to/inception_v3_google-0cc3c7bd.pth "${TORCH_HOME:-$HOME/.cache/torch}/hub/checkpoints/"
   ```

3. **多核 CPU 线程数限制（脚本已自动设置，勿轻易删去）**  
   在核心数较多的服务器上，OpenBLAS / OMP 默认拉满全部线程会导致 `scipy.linalg.sqrtm` 严重锁竞争（FID 评测会慢 5–10 倍）。脚本已在 [`scripts/ablation_cross/common.sh`](../scripts/ablation_cross/common.sh) 中默认设置：
   ```bash
   OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 NUMEXPR_NUM_THREADS=8
   ```
   以及 `MPLBACKEND=Agg`（避免无显示器环境下 `matplotlib` 报错）。

---

## 4. 一键批量运行（支持多卡自动调度）

[`scripts/ablation_cross/run_all.sh`](../scripts/ablation_cross/run_all.sh) 支持单卡串行与**多卡动态任务队列**（每张卡同一时间跑 1 组实验，哪张卡先跑完/早停就自动接下一组，并在全部结束后自动汇总 FID 表格）。

### 常用启动命令（建议在 `tmux` 内运行）

```bash
tmux new -s xflow_cross
```

**A. 先补 3 组全新交叉实验（`06`, `07`, `08`）**
```bash
# 3 张卡并行（约 2.5–3 小时全部完成）
bash scripts/ablation_cross/run_all.sh --group new --gpus 0,1,2 --skip-done

# 单卡串行（约 8–9 小时）
bash scripts/ablation_cross/run_all.sh --group new --gpus 0 --skip-done
```

**B. 补完所有剩余 6 组（`06`, `07`, `08`, `02`, `03`, `05`）**
```bash
# 4 张卡并行（约 5–6 小时）
bash scripts/ablation_cross/run_all.sh --group todo --gpus 0,1,2,3 --skip-done

# 6 张卡并行（约 2.5–3 小时）
bash scripts/ablation_cross/run_all.sh --group todo --gpus 0,1,2,3,4,5 --skip-done
```

**C. 在多卡机上完整重跑全部 8 组（统一口径）**
```bash
# 例如 8 卡并行（约 2.5–3 小时出完整 2x2x2x2 表）
bash scripts/ablation_cross/run_all.sh --group all --gpus 0,1,2,3,4,5,6,7 --skip-done

# 或 4 卡并行（约 5–6 小时）
bash scripts/ablation_cross/run_all.sh --group all --gpus 0,1,2,3 --skip-done
```

**D. 仅补缺 `Heun-30` 的 3 组（`02`, `03`, `05`）**
```bash
bash scripts/ablation_cross/run_all.sh --group missing_heun --gpus 0,1,2 --skip-done
```

**E. 先预览执行计划（不实际运行）**
```bash
bash scripts/ablation_cross/run_all.sh --group todo --gpus 0,1,2,3 --dry-run
```

> 退出 `tmux` 但保持后台运行：按 `Ctrl+B`，松开后再按 `D`。重新进入：`tmux attach -t xflow_cross`。
> 如需把模型权重存到独立大容量数据盘，可加 `--output-root /data/xflow_outputs/ablation_cross`。

---

## 5. 各组实验独立命令（01–08）

如需逐个手动运行或分配到不同机器，每组都已整理为独立配置与独立命令（训练结束后会自动在测试集上跑 `Euler-30` 和 `Heun-30`）：

```bash
# [01] Independent + Linear + CFM (Baseline)
GPU=0 bash scripts/ablation_cross/run_one.sh 01_ind_linear_cfm

# [02] Independent + Linear + Contrastive
GPU=0 bash scripts/ablation_cross/run_one.sh 02_ind_linear_contrastive

# [03] Conditional (alpha=0.01) + Linear + CFM
GPU=0 bash scripts/ablation_cross/run_one.sh 03_cond_linear_cfm

# [04] Conditional (alpha=0.01) + Linear + Contrastive (Run first)
GPU=0 bash scripts/ablation_cross/run_one.sh 04_cond_linear_contrastive

# [05] Independent + Triangle + CFM
GPU=0 bash scripts/ablation_cross/run_one.sh 05_ind_triangle_cfm

# [06] Independent + Triangle + Contrastive (New)
GPU=0 bash scripts/ablation_cross/run_one.sh 06_ind_triangle_contrastive

# [07] Conditional (alpha=0.01) + Triangle + CFM (New)
GPU=0 bash scripts/ablation_cross/run_one.sh 07_cond_triangle_cfm

# [08] Conditional (alpha=0.01) + Triangle + Contrastive (New)
GPU=0 bash scripts/ablation_cross/run_one.sh 08_cond_triangle_contrastive
```

也可以直接用 `train.py` 单独训练某组（不带自动评测）：
```bash
python train.py --config configs/ablation_cross/06_ind_triangle_contrastive.yaml
```

---

## 6. 已有 Checkpoint 仅补测 `Heun-30` / `Euler-30`

如果手里保留了之前论文 Table 6 对应实验（如 `02` / `03` / `05`）的 `.pth` 权重，**无需重新训练**，直接评测即可（注意：请确认旧权重包含 `conditioner_state_dict`，否则 `CFGConditioner` 会被随机初始化，此时需要用本仓库修复后的代码重训）：

```bash
# 同时评测 Euler-30 和 Heun-30（默认 w=1.0）
GPU=0 bash scripts/ablation_cross/eval_one.sh 02_ind_linear_contrastive /path/to/checkpoint-best.pth

# 如果只想测 Heun-30
GPU=0 SOLVERS="heun" bash scripts/ablation_cross/eval_one.sh 02_ind_linear_contrastive /path/to/checkpoint-best.pth
```

---

## 7. 结果目录与自动汇总

默认输出在 `outputs/ablation_cross/`（可通过 `--output-root` 或 `OUTPUT_ROOT=...` 修改）：

```text
outputs/ablation_cross/
├── 01_ind_linear_cfm/
│   ├── checkpoints/checkpoint-best-epoch=*.pth
│   ├── plots/samples_e*_b*.png
│   ├── run.log
│   ├── eval_summary.txt
│   └── eval_results.json
├── ...
├── summary.md    # 自动生成的 Markdown 汇总表
└── summary.csv   # 自动生成的 CSV 汇总表
```

随时查看当前已完成的汇总结果：
```bash
python scripts/ablation_cross/summarize.py --output-root outputs/ablation_cross
```

---

## 8. 已修复代码问题与基准复现记录

### 本次同步修复的阻断问题
1. **补齐缺失模块 `solvers/constraints.py`**：修复 `trainer.py` 与 `evaluation/samplers/fm_image.py` 的 `ModuleNotFoundError`。
2. **修复 `CFGConditioner` 权重未保存/未加载**：修改 `utils/io.py`、`trainer.py`、`evaluate.py`、`sample.py`，将 `conditioner_state_dict`（类别 embedding 与 `null_embed`）写入并恢复自 checkpoint。
3. **修复 `HeunSolver` 参数兼容性**：修改 `solvers/heun.py`，正确 `pop` 掉 `pred_target` 与 `extra`，避免 `FMImageSampler` 调用 Heun 采样时报错。
4. **补齐 CLI 参数 `--coupling_alpha`**：修改 `utils/cli.py`，支持命令行覆盖 `conditional_gaussian` 的 `alpha`。
5. **修复新版 `torchvision` MNIST 目录兼容**：修改 `datasets/mnist.py`，同步 raw 文件至 `raw/` 与 `MNIST/raw/`。
6. **补齐本地包 `__init__.py`**（如 `datasets/__init__.py`、`models/__init__.py` 等）：防止预装了 HuggingFace `datasets` 等第三方库的服务器环境遮蔽本地 `datasets/` 包导致 `ModuleNotFoundError: No module named 'datasets.catalog'`。
7. **补齐 `requirements.txt`** 并修正 `.gitignore`。
8. **修复 `BatchExactOTCoupling` 条件标签错位 Bug**：修改 `couplings/batch_ot.py`，保持 `x1` 原序不动、改为重排 `x0`，确保 CFG 类别标签 `label` 与目标图像 `x1` 严格对齐。
9. **修复 `EulerMaruyamaSolver` 参数兼容性**：修改 `solvers/euler maruyama.py`，`pop` 掉 `pred_target` 与 `extra`，避免 `evaluate.py --solver euler_maruyama` 报 `TypeError`。

### 参考基准复现记录（单卡 RTX 4090，MNIST Test `n=10000`）
- **`01_ind_linear_cfm`**（已完成，best epoch = `174/200`，耗时约 2.6h，显存约 3.2 GB）：
  - **`w = 1.0`（主表口径）**：`Euler-30` FID = **`2.70`**，`Heun-30` FID = **`2.35`**（论文 Fig. 6a `w=1` 参考值：`2.64`）
  - 附加参考：`w = 0.7`（`3.76` / `3.69`），`w = 2.0`（`4.01` / `3.36`，与论文 Fig. 6a `w=2` 的 `4.03` 高度一致）
- **`04_cond_linear_contrastive`**（已完成，best epoch = `199/200`，耗时约 3.5h，显存约 3.2 GB）：
  - **`w = 1.0`（主表口径）**：`Euler-30` FID = **`2.44`**，`Heun-30` FID = **`3.50`**
  - 附加参考：`w = 0.7`（`2.91` / `4.03`），`w = 2.0`（`5.63` / `7.57`）
