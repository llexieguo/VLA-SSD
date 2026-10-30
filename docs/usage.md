# Training and evaluation

## Inputs

Replace `<path>` with an absolute path on your machine. Quote paths containing spaces.

| Argument | Contents |
| --- | --- |
| `--model-path` | A compatible OpenPI model directory containing safetensors, or an RLinf checkpoint containing `actor/model_state_dict/full_weights.pt` or `model_state_dict/full_weights.pt` |
| `--norm-stats` | Matching `norm_stats.json`, or its containing directory |
| `--dataset` | A compatible LeRobot dataset directory or repository ID; required for distillation |
| `--output` | Directory for the resolved configuration, logs and new checkpoints |

Normalization statistics must match the source model's action and state transforms. A distilled checkpoint must retain the gap-time and Brownian-conditioning parameters. Keep the Brownian basis, number of modes and noise convention consistent when moving a model between stages. This repository does not provide or download model checkpoints.

## Configuration

Run `python scripts/run.py --help` for all arguments. Use `--num-gpus` to match the GPUs allocated to this job, and `--steps` to set the training duration. For distillation it counts optimizer steps; for GRPO it sets the runner's iteration/epoch limit.

Pass repeated `--override` arguments for Hydra settings, for example:

```bash
python scripts/run.py distill --benchmark libero \
  --model-path '<path>' --norm-stats '<path>' --dataset '<path>' --output '<path>' \
  --num-gpus 1 --override actor.optim.lr=1e-5 --dry-run
```

The launcher converts the distillation curriculum from optimizer steps into forward-pass counts using the configured batch sizes and GPU count. Changing these values requires a new resolved configuration. The generic schedule uses warmup, consistency annealing and noise ramp phases; edit `scripts/run.py` if a different curriculum is needed.

The LIBERO template uses its spatial suite. Change `configs/env/` and the corresponding defaults for another task suite. MetaWorld uses the MT50 environment. Batch sizes, environment counts, episode horizons and device placement must be tuned together for your hardware; the supplied templates are starting points.

## Stage transitions

Distillation saves weights under the output directory's checkpoint tree. Pass the produced checkpoint directory as `--model-path` for GRPO and keep the same normalization statistics. GRPO outputs can be evaluated with the same launcher and matching model configuration. Evaluation uses a separate `EmbodiedEvalRunner` entrypoint that creates only rollout and environment workers; it does not create an actor or optimizer.

A zero-noise evaluation can be selected with `--override actor.model.flowmap.ito_sigma_max=0.0`. Treat it as a separate sampling condition. Zero noise is rejected for GRPO because its Gaussian likelihood is degenerate.

Always inspect a dry run first, then verify model loading and a short GPU run in the target environment before a larger job.
