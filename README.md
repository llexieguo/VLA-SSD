<div align="center">

# VLA-SSD

### Stochastic Self-Distillation for Flow-Based Vision-Language-Action Models

Imperial College London

[Installation](docs/installation.md) · [Training & Evaluation](docs/usage.md) · [Implementation](docs/method.md)

</div>

![VLA-SSD overview](assets/overview.png)

VLA-SSD distills a flow-based action generator into a stochastic flow-map policy and supports subsequent reinforcement learning with GRPO. The policy conditions action generation on Brownian noise, allowing sampling depth and exploration strength to be configured separately.

This repository contains method implementations and general-purpose scripts for **distillation → GRPO → evaluation** on LIBERO and MetaWorld. Supply your own model weights, normalization statistics and datasets. No checkpoints or experiment outputs are included.

## Quick start

Install the environment following [the installation guide](docs/installation.md). Replace every quoted `<path>` below with your own location.

```bash
# Distill an SFT model.
python scripts/run.py distill --benchmark libero \
  --model-path '<path>' --norm-stats '<path>' \
  --dataset '<path>' --output '<path>'

# Post-train a distilled model with GRPO.
python scripts/run.py grpo --benchmark libero \
  --model-path '<path>' --norm-stats '<path>' --output '<path>'

# Evaluate a distilled or post-trained model.
python scripts/run.py eval --benchmark libero \
  --model-path '<path>' --norm-stats '<path>' --output '<path>'
```

Use `--benchmark metaworld` for MetaWorld. Add `--dry-run` to inspect the resolved configuration without starting training. The YAML files are editable templates, not a record of paper experiment settings.

## Repository layout

```text
configs/          Generic distillation and GRPO templates
scripts/          Launchers and training entrypoints
rlinf/            RL runtime and integrated VLA-SSD implementation
assets/           Method overview
docs/            Installation, usage and implementation notes
tests/           CPU configuration and launcher checks
```

The core implementation is in [`flowmap_pi0.py`](rlinf/models/embodiment/openpi/flowmap_pi0.py); the model factory is in [`openpi_flowmap`](rlinf/models/embodiment/openpi_flowmap/__init__.py). The inherited `rlinf` package name is retained for compatibility.

## Acknowledgements

Built on [RLinf](https://github.com/RLinf/RLinf) and [OpenPI](https://github.com/Physical-Intelligence/openpi), with [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) and [MetaWorld](https://github.com/Farama-Foundation/Metaworld) as simulation environments. See [third-party notices](THIRD_PARTY_NOTICES.md) and [LICENSE](LICENSE).

## Citation

```bibtex
@article{guo2026stochastic,
  title={Stochastic Self-Distillation for Flow-Based Vision-Language-Action Models},
  author={Guo, Jingru and Russo, Alessandra and Bose, Joey and Ziakas, Christos},
  journal={arXiv preprint arXiv:2611.20460},
  year={2026}
}
```
