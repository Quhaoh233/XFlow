# FM_FRAMEWORK

An image generation research framework based on **Flow Matching**. Focused on **MNIST / CIFAR-10**: learn a continuous-time vector field via velocity matching, then integrate an ODE from noise to the data distribution.

---

## Design

- **Config-driven**: switch dataset / model / path / solver via YAML and CLI overrides without code changes.
- **Registry-based**: register new components with `@*_REGISTRY.register("name")` and add one mapping line in the matching `catalog.py`.
- **Separation of concerns**:

```
dataset → dataloader → coupling → path → conditioner → model → loss
                                                    ↘ solver / evaluation
```

| Module | Role |
|--------|------|
| `datasets/` | Sample target `x1` (and optional `label`) |
| `dataloaders/` | `sample_batch` → batch |
| `couplings/` | Build `(x0, x1)` from `x1` |
| `paths/` | Sample `t`, build `xt` and regression target |
| `conditioners/` | Turn labels into conditioning vector `cond` |
| `models/` | Predict vector field / endpoint `pred` |
| `loss/` | Training objective |
| `solvers/` | ODE sampling (no gradients) |
| `evaluation/` | FID pipeline (adapters / samplers / metrics) |
| `trainer.py` | Train / validate / checkpoint / plot |

---

## Layout

```
FM_FRAMEWORK/
├── train.py / sample.py / evaluate.py   # entry points
├── trainer.py / config.py
├── requirements.txt                     # Python dependencies
├── configs/
│   ├── config.yaml                      # default experiment config
│   ├── ablation_mnist_unet.yaml         # Table 6 MNIST U-Net base config
│   └── ablation_cross/                  # 15 YAML configs for Table 6 extended ablations
├── scripts/ablation_cross/              # single / multi-GPU runners & FID table summarizer
├── docs/ABLATION_CROSS.md               # detailed cross-setting ablation guide (CN)
├── conditioners/  couplings/  paths/  loss/  solvers/
├── datasets/                            # mnist, cifar10 (code)
├── dataloaders/                         # image batching
├── models/                              # mlp, conv_image, unet, dit
├── evaluation/                          # FID pipeline + metrics
├── data/                                # download cache (gitignored)
└── utils/                               # build / cli / io / seed ...
```

---

## Quick start

### Install

```bash
pip install -r requirements.txt
```

For GPU, install the matching `torch` / `torchvision` for your CUDA build from the [PyTorch website](https://pytorch.org/get-started/locally/), then run the command above. Optional OT couplings (Sinkhorn, etc.) need `pot` (see comments in `requirements.txt`).

### Train (default: MNIST + UNet)

```bash
python train.py --config configs/config.yaml
```

Common overrides:

```bash
python train.py --config configs/config.yaml --epochs 10 --device cuda --model unet
python train.py --config configs/config.yaml --dataset cifar10 --model dit --output_dir outputs/cifar10_dit
```

Conditional generation (Classifier-Free Guidance):

```bash
python train.py --config configs/config.yaml \
  --conditioner cfg --cond_source label --num_classes 10 --cond_dim 128 \
  --drop_ratio 0.1 --guidance_scale 1.5
```

Checkpoints are saved under `output_dir/checkpoints/`. The best validation checkpoint is named `checkpoint-best-epoch=*.pth`.

### Sample

```bash
python sample.py --config configs/config.yaml \
  --ckpt outputs/exp_mnist_conv/checkpoints/checkpoint-best-epoch=19.pth \
  --save_name demo.png
```

Images are written to `output_dir/samples_from_ckpt/`.

### Evaluate FID

```bash
python evaluate.py --config configs/config.yaml \
  --ckpt outputs/exp_mnist_conv/checkpoints/checkpoint-best-epoch=19.pth \
  --fid_num_samples 5000
```

---

## Cross-Setting Ablation Study (Paper Table 6 Extended)

A complete **2 × 2 × 2 × 2 factorial ablation** on **MNIST + U-Net** (`30`-step sampling, `guidance_scale=1.0`, `seed=42`, `epochs=200`, `early_stop_patience=100`, `CFG cond_dim=128, drop_ratio=0.1`) is organized under `configs/ablation_cross/` and `scripts/ablation_cross/`.

See the detailed Chinese handoff & multi-GPU cluster guide in **[`docs/ABLATION_CROSS.md`](docs/ABLATION_CROSS.md)** (includes intranet/offline MNIST & InceptionV3 setup, `tmux` tips, per-experiment commands, and reference RTX 4090 results).

### Experiment Matrix (Table 6 Extended, `w = 1.0`, `Euler*` uses `sigma = 0.01`)

| ID | Config (`configs/ablation_cross/`) | Coupling | Path | Loss | Euler-30 | Heun-30 | Euler*-30 |
|---|---|---|---|---|---:|---:|---:|
| `01` | `01_ind_linear_cfm.yaml` | Independent | Linear | CFM (`std`) | 2.70 | 2.35 | 4.54 |
| `02` | `02_ind_linear_contrastive.yaml` | Independent | Linear | Contrastive (`λ=0.2`) | 2.50 | 3.60 | 3.26 |
| `03` | `03_cond_linear_cfm.yaml` | Conditional (`α=0.01`) | Linear | CFM (`std`) | 2.51 | 2.40 | 3.45 |
| `04` | `04_cond_linear_contrastive.yaml` | Conditional (`α=0.01`) | Linear | Contrastive (`λ=0.2`) | 2.44 | 3.50 | 3.11 |
| `05` | `05_ind_triangle_cfm.yaml` | Independent | Triangle | CFM (`std`) | 2.53 | 2.52 | **3.09** |
| `06` | `06_ind_triangle_contrastive.yaml` | Independent | Triangle | Contrastive (`λ=0.2`) | **2.33** | **2.21** | 3.33 |
| `07` | `07_cond_triangle_cfm.yaml` | Conditional (`α=0.01`) | Triangle | CFM (`std`) | 2.71 | 2.59 | 3.84 |
| `08` | `08_cond_triangle_contrastive.yaml` | Conditional (`α=0.01`) | Triangle | Contrastive (`λ=0.2`) | 2.48 | 2.34 | 3.87 |
| `09` | `09_ot_linear_cfm.yaml` | OT (`batch_exact_ot`) | Linear | CFM (`std`) | 4.18 | 3.88 | 4.91 |
| `10` | `10_ot_linear_contrastive.yaml` | OT (`batch_exact_ot`) | Linear | Contrastive (`λ=0.2`) | 3.44 | 3.78 | 4.24 |
| `11` | `11_ot_triangle_cfm.yaml` | OT (`batch_exact_ot`) | Triangle | CFM (`std`) | 4.30 | 4.28 | 4.88 |
| `12` | `12_ot_triangle_contrastive.yaml` | OT (`batch_exact_ot`) | Triangle | Contrastive (`λ=0.2`) | 3.40 | 3.20 | 4.14 |
| `13` | `13_ind_linear_sc.yaml` | Independent | Linear | SC (`incorporating_score`) | 3.05 | 2.57 | 3.72 |
| `14` | `14_ind_triangle_sc.yaml` | Independent | Triangle | SC (`incorporating_score`) | 2.49 | 2.35 | 3.73 |
| `15` | `15_ind_brownian_cfm.yaml` | Independent | Brownian | CFM (`std`) | 193.18 (`1000`: 173.84) | 188.66 | 193.04 (`1000`: 198.73) |

### Quick Commands

```bash
# 1. Fast 1-minute environment verification (train 10 steps + Euler/Heun FID)
bash scripts/ablation_cross/run_all.sh --smoke --output-root outputs/smoke_test 06

# 2. Run one experiment (trains + auto-evaluates Euler-30 & Heun-30 at w=1.0)
GPU=0 bash scripts/ablation_cross/run_one.sh 06_ind_triangle_contrastive

# 3. Run the 3 new cross-settings (06, 07, 08) in parallel on 3 GPUs
bash scripts/ablation_cross/run_all.sh --group new --gpus 0,1,2 --skip-done

# 4. Run all 6 remaining experiments (06, 07, 08, 02, 03, 05) across 4 GPUs
bash scripts/ablation_cross/run_all.sh --group todo --gpus 0,1,2,3 --skip-done

# 5. Run the entire 8-row matrix on 8 GPUs for unified-environment comparison
bash scripts/ablation_cross/run_all.sh --group all --gpus 0,1,2,3,4,5,6,7 --skip-done

# 6. Evaluate an existing checkpoint only (no retraining)
GPU=0 bash scripts/ablation_cross/eval_one.sh 02_ind_linear_contrastive /path/to/checkpoint.pth

# 7. Print / export aggregated Markdown & CSV FID tables
python scripts/ablation_cross/summarize.py --output-root outputs/ablation_cross
```

---

## Swappable components

String keys must match the names registered in each package's `catalog.py`.

| Kind | Options |
|------|---------|
| `dataset` | `mnist`, `cifar10` |
| `dataloader` | `image` |
| `model` | `unet`, `dit`, `conv_image`, `mlp` |
| `coupling` | `independent`, `conditional_*`, `batch_*`, `stable`, `heuristic` |
| `path` | `linear`, `triangle`, `riemannian`, `slerp`, `brownian`, `schrodinger`, `discrete_*` |
| `loss` | `std`, `contrastive`, `incorporating_score` |
| `solver` | `euler`, `heun`, `euler_maruyama`, `physics_constrained` |
| `conditioner` | `none`, `cfg` |
| `metrics` | `fid` |

Default linear path:

\[
x_t = (1-t)\,x_0 + t\,x_1,\qquad u_t = x_1 - x_0
\]

`loss: std` applies MSE between `pred` and the path target. Sampling defaults to explicit Euler integration.

---

## Configuration

Main config: `configs/config.yaml`. Load order is **defaults → YAML → CLI**. Unknown keys raise an error.

CIFAR-10 example fields:

```yaml
dataset: cifar10
dataloader: image
model: unet
cifar10_root: data/cifar10
cifar10_train: true
cifar10_download: true
# For mlp set data_dim: 3072 (3*32*32); conv models mainly use dataset.num_channels
```

Datasets download on first run into `data/mnist/` or `data/cifar10/`.

### Dataset links

| Dataset | Homepage | Download |
|---------|----------|----------|
| MNIST | [yann.lecun.com/exdb/mnist](http://yann.lecun.com/exdb/mnist/) | PyTorch mirror used by this repo: [train-images](https://ossci-datasets.s3.amazonaws.com/mnist/train-images-idx3-ubyte.gz), [train-labels](https://ossci-datasets.s3.amazonaws.com/mnist/train-labels-idx1-ubyte.gz), [t10k-images](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-images-idx3-ubyte.gz), [t10k-labels](https://ossci-datasets.s3.amazonaws.com/mnist/t10k-labels-idx1-ubyte.gz) |
| CIFAR-10 | [cs.toronto.edu/~kriz/cifar](https://www.cs.toronto.edu/~kriz/cifar.html) | [cifar-10-python.tar.gz](https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz) |

With `*_download: true` (default), the first run fetches these into `data/`. You can also place the archives/files there manually and set `*_download: false`.

---

## Adding a component

1. Implement the class and register it, e.g. `@MODEL_REGISTRY.register("my_unet")`.
2. Add `"my_unet": "models.my_unet"` to the corresponding `*_MODULES` in `catalog.py`.
3. If new hyperparameters are needed, add fields to `config.Config` and wire them in `utils/build.py`.

One training step matches the code path:

`x1` → coupling `(x0,x1)` → path `(xt,t,target)` → conditioner → model → loss → backward.
