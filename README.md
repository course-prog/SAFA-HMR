# SAFA-HMR: Scale-Aware Frequency Attention for Multi-Person 3D Human Mesh Estimation

Official PyTorch implementation of the core modules for **SAFA-HMR** (submitted to *IEEE Transactions on Consumer Electronics*).

SAFA-HMR builds upon the scale-adaptive tokenization framework of **SAT-HMR** and introduces **Scale-Aware Frequency Attention (SAFA)** for high-resolution small-person tokens, paired with a **SAFA 2D FFT magnitude-spectrum regularizer** ($\mathcal{L}_{\text{SAFA}}$) and **homoscedastic task-uncertainty loss weighting** (Kendall *et al.*).

---

## Core Components Added in This Repository

| File | Key Classes / Functions | Paper Reference |
| :--- | :--- | :--- |
| `safa.py` | `ForegroundMaskedChannelLayerNorm`, `SAFAModule` | Section III-C, Eqs. (6)–(8): foreground-masked intra-window ($w \times w$) 2D FFT conjugate cross-correlation with $1\times 1$ pointwise + $3\times 3$ depthwise Q/K/V projections |
| `safa.py` | `SAFASmallTokenRefiner` | Section III-B & III-C: groups variable-length 1-to-4 subdivided high-resolution small-person tokens (`lvl0`) into $w \times w$-aligned ROI crops with binary valid-foreground mask $M_{\text{fg}}$, applies `SAFAModule`, and scatters valid foreground sites back |
| `safa.py` | `SAFALoss` | Section III-D, Eq. (9): SAFA 2D FFT magnitude-spectrum $L_1$ regularizer against stop-gradient pre-SAFA HR reference $\operatorname{sg}(X_{\text{hr}})$ |
| `safa.py` | `HomoscedasticUncertaintyWeighting` | Section III-D, Eq. (11): learnable log-variance weighting over $\{\mathcal{L}_{\text{map}}, \mathcal{L}_{\text{reg}}, \mathcal{L}_{\text{det}}, \mathcal{L}_{\text{SAFA}}\}$ |
| `sat_model.py` | `Model.__init__`, `Model.forward_encoder` | Integrates `SAFASmallTokenRefiner` right after shallow HR encoding of `lvl0_tokens` (`sat_cfg['use_safa']`, default `True`) and exposes `enc_outputs['safa_outputs']` |
| `criterion.py` | `SetCriterion.loss_safa`, `SetCriterion.compute_uncertainty_weighted_loss` | Registers `'safa'` in `SetCriterion` and provides the 4-group homoscedastic uncertainty loss aggregator |
| `tests/test_safa.py` | Standalone PyTorch unit tests | Verifies forward/backward passes, foreground masking, empty-token edge cases, gradient flow, and `SAFAModule` parameter count |

---

## Quick Verification

Run the standalone unit tests (requires PyTorch $\ge 1.12$):

```bash
python tests/test_safa.py
```

### Minimal Usage Example

```python
import torch
from safa import SAFASmallTokenRefiner, SAFALoss, HomoscedasticUncertaintyWeighting

refiner = SAFASmallTokenRefiner(dim=768, attn_dim=768, window_size=8)
safa_loss_fn = SAFALoss()
uncertainty_weighter = HomoscedasticUncertaintyWeighting()

# Example batch of 2 images with 16 and 8 small-person HR tokens
lvl0_tokens = torch.randn(24, 768, requires_grad=True)
lvl0_pos_y = torch.cat([torch.arange(16) // 4, torch.arange(8) // 4])
lvl0_pos_x = torch.cat([torch.arange(16) % 4, torch.arange(8) % 4])
lvl0_token_lens = [16, 8]

enhanced_tokens, safa_aux = refiner(lvl0_tokens, lvl0_pos_y, lvl0_pos_x, lvl0_token_lens)
l_safa = safa_loss_fn(safa_aux)
```

---

## Acknowledgments

This codebase builds upon and adapts components from the following open-source repositories:
- **SAT-HMR** (scale-adaptive tokenization and DETR-based multi-person SMPL decoder)
- **FFTformer** (CVPR 2023 — intra-window frequency-domain conjugate correlation adapted with foreground masking $M_{\text{fg}}$ for sparse small-person ROI crops)
- **DAB-DETR / Conditional DETR / DETR**
