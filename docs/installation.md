# Installation

Training requires Linux, NVIDIA GPUs and a compatible CUDA runtime. Install each simulator in its own environment to avoid dependency conflicts. From the repository root:

```bash
bash requirements/install.sh embodied --model openpi --env libero
source .venv/bin/activate
```

For MetaWorld, use `--env metaworld` instead. The inherited installer provides the OpenPI integration, simulator dependencies and required assets. Read `bash requirements/install.sh --help` for environment location and optional component switches. Installation can download large dependencies and compile CUDA extensions.

The Python distribution retains the name `rlinf` because its installation scripts and runtime use that name. Use a dedicated environment, rather than installing over another RLinf checkout.

For CPU-only checks of the release scripts:

```bash
python -m venv .venv-qa
source .venv-qa/bin/activate
pip install hydra-core pyyaml pytest
pytest -q tests
```

These checks do not validate CUDA kernels, model loading or simulator execution.
