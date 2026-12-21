# ControlPose — SAC-Diffusion (Stage 1)

Official code for the sketch-refinement stage of **ControlPose: Quality-Adaptive Sketch
Refinement and Text-Guided 3D Human Reconstruction** (ACM MM 2026).

This repository releases **Stage 1: SAC-Diffusion (Sketch Adaptive Control Diffusion)**, the
component that refines degraded hand-drawn sketches into clean, high-quality line drawings
before 3D reconstruction. At its core is the **Quality-aware Hierarchical Adaptation (QHA)
Block**, a lightweight predictor that estimates a per-sketch *quality decay factor* ρ and uses
it to modulate ControlNet's control strength across the denoising U-Net layers.

> The second stage (HPM Head with TR-MoE decoder for 3D mesh reconstruction) is not included
> in this release and will be published separately.

---

## Method in brief

User-drawn sketches degrade *hierarchically*: stroke-level irregularities mostly affect
low-level (shallow) features, while global proportion distortions affect high-level (deep)
semantics. Diffusion U-Nets mirror this hierarchy — deep layers govern global structure,
shallow layers refine detail.

The QHA Block exploits this by predicting a quality decay factor ρ from the degraded sketch
and applying a **layer-specific, exponentially decaying control strength**:

```
s_ℓ = τ · ρ^(L - ℓ),   ℓ ∈ {1, …, L}
```

- Deep layers keep strong control → preserve pose semantics and body proportions.
- Shallow layers get relaxed control → freedom to correct strokes and synthesize detail.

ρ is supervised by the structural similarity between the degraded sketch `X_h` and its
high-quality reference `X_s`:

```
L_SAC  = L_diffusion + λ_SSIM · ‖ρ_pred − ρ_target‖²
ρ_target = SSIM(X_h, X_s)
```

A higher SSIM (less degradation) yields a larger ρ, i.e. stronger control preservation.
We use `λ_SSIM = 0.1`.

The predictor is a ~100K-parameter CNN that maps a sketch to ρ ∈ [0.7, 0.9]. See
[`cldm/cldm.py`](cldm/cldm.py) (`ControlLDM.quality_predictor`,
`predict_quality_decay_factor`, `compute_adaptive_control_scales*`).

---

## Repository layout

```
controlpose-release/
├── cldm/
│   ├── cldm.py                           # ControlLDM + QHA Block (quality_predictor, ρ prediction)
│   ├── model.py                          # create_model / load_state_dict helpers
│   ├── ddim_hacked.py                    # DDIM sampler
│   ├── logger.py                         # image logging callback
│   └── hack.py                           # memory / verbosity patches
├── ldm/                                  # Latent-diffusion backbone (from ControlNet / Stable Diffusion)
├── annotator/util.py                     # resize_image / HWC3 helpers used at inference
├── models/cldm_v15.yaml                  # model config (SD1.5 + ControlNet)
├── tutorial_dataset_adaptive_quality.py  # dataset: loads sketch pairs, computes SSIM → ρ_target
├── tutorial_train_adaptive_quality.py    # end-to-end SAC-Diffusion training (joint diffusion + SSIM loss)
├── train_rho_predictor.py                # standalone ρ-predictor training (fast, no diffusion weights)
├── evaluate_rho_predictor.py             # evaluate a trained ρ predictor
├── batch_process_adaptive_quality.py     # batch inference with adaptive ρ
├── convert_original_controlnet.py        # convert official ControlNet weights to this config
├── share.py / config.py                  # global setup (memory saving, verbosity)
├── environment.yaml                      # conda environment
└── requirements.txt                      # pip dependencies
```

---

## Installation

Python 3.8, CUDA 11.3, PyTorch 1.12 (same base as ControlNet). Using conda:

```bash
conda env create -f environment.yaml
conda activate control
```

Or with pip into an existing environment:

```bash
pip install -r requirements.txt
```

---

## Pretrained weights

Model weights are **not** included in this repository (they are several GB). The trained
SAC-Diffusion checkpoint will be uploaded separately; a link will be added here.

To train from scratch you need the base Stable Diffusion 1.5 + ControlNet (scribble) weights
from the official [ControlNet](https://github.com/lllyasviel/ControlNet) release. Place the
ControlNet scribble checkpoint at `./models/control_sd15_scribble.pth`, then convert it to a
config-compatible state dict:

```bash
python convert_original_controlnet.py
# -> writes ./models/control_sd15_scribble_compatible.pth
```

---

## Data format

Training expects a JSONL file, one line per sample, pairing a degraded sketch (`source`) with
its high-quality reference (`target`) plus a text prompt:

```json
{"source": "sketch/0.png", "target": "refined/0.png", "prompt": "a male figure bending"}
```

By default the dataset loader
([`tutorial_dataset_adaptive_quality.py`](tutorial_dataset_adaptive_quality.py)) reads
`./training/sketch/smart_descriptions_simple_wb.json` and resolves image paths relative to
`./training/sketch/`. Adjust `json_path` / `base_path` in that file to match your data.
The ρ target is computed automatically as `SSIM(source, target)` (optionally cached).

---

## Usage

### 1. Train SAC-Diffusion (end-to-end)

Jointly optimizes the diffusion loss and the SSIM-guided ρ loss. The QHA Block predicts ρ
during each forward pass and modulates layer-wise control strength.

```bash
python tutorial_train_adaptive_quality.py
```

Key settings live at the top of the script (`batch_size`, `learning_rate`, `ssim_loss_weight`,
`save_dir`, `subset_size`). Checkpoints are written to
`./checkpoints/adaptive_quality_controlnet/`.

### 2. (Optional) Train the ρ predictor standalone

A fast, diffusion-free supervised regression (`sketch → ρ = SSIM`). The CNN architecture
matches `ControlLDM.quality_predictor`, so the weights can be loaded back into the main model.

```bash
python train_rho_predictor.py --subset_size 10000 --epochs 60
tensorboard --logdir ./rho_predictor_runs     # watch val/loss, val/r2, ρ histograms
python evaluate_rho_predictor.py              # evaluate the trained predictor
```

### 3. Batch inference (adaptive ρ)

Predicts ρ per input sketch and applies the decayed control schedule during DDIM sampling.

```bash
python batch_process_adaptive_quality.py
```

Edit `config_params`, `json_file_path`, and `output_dir` at the bottom of the script. Set
`use_adaptive_rho=False` to fall back to a fixed ρ for comparison. Predicted-ρ statistics are
saved to `rho_statistics.json` in the output directory.

---

## Results (sketch refinement, Stage 1)

On the Sketch3D test set, SAC-Diffusion with the QHA Block attains the lowest FID and highest
CLIP score among conditional-generation baselines (ControlNet, T2I-Adapter, GLIGEN):

| Method        | FID ↓     | CLIP ↑    |
|---------------|-----------|-----------|
| SAC-Diffusion | **19.14** | **0.352** |

See the paper for full quantitative and qualitative comparisons.

---

## Acknowledgements

This code builds on [ControlNet](https://github.com/lllyasviel/ControlNet) by Lvmin Zhang et
al. and [Stable Diffusion](https://github.com/CompVis/stable-diffusion). We thank the authors
for releasing their code.

## Citation

```bibtex
@inproceedings{zhang2026controlpose,
  title     = {ControlPose: Quality-Adaptive Sketch Refinement and Text-Guided 3D Human Reconstruction},
  author    = {Zhang, Jiaxin and Jiang, Junkun and Wang, Fei and Guan, Shanwen and Cai, Hao and Luo, Xiaonan},
  booktitle = {Proceedings of the 34th ACM International Conference on Multimedia (MM '26)},
  year      = {2026},
}
```

## License

Released under the Apache License 2.0, consistent with the upstream ControlNet code. See
[LICENSE](LICENSE).
