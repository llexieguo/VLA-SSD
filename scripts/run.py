#!/usr/bin/env python3
"""Launch distillation, GRPO or evaluation with explicit user-owned paths."""
import argparse
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]

def build_command(args):
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    stage = 'distill' if args.stage == 'distill' else 'grpo'
    name = f'{stage}_{args.benchmark}'
    with initialize_config_dir(config_dir=str(ROOT / 'configs'), version_base='1.1'):
        cfg = compose(config_name=name, overrides=args.override)
    if args.num_gpus < 1:
        raise ValueError('--num-gpus must be positive')
    cfg.cluster.component_placement = {'actor,env,rollout': '0' if args.num_gpus == 1 else f'0-{args.num_gpus-1}'}
    cfg.actor.model.model_path = args.model_path
    cfg.actor.model.openpi_data.norm_stats_path = args.norm_stats
    cfg.runner.logger.log_path = args.output
    if stage == 'distill':
        if not args.dataset:
            raise ValueError('--dataset is required for distillation')
        cfg.data.train_data_paths = args.dataset
        steps = args.steps or cfg.runner.max_steps
        if steps < 4:
            raise ValueError('distillation requires at least four optimizer steps')
        cfg.runner.max_steps = steps
        cfg.actor.optim.total_training_steps = steps
        cfg.actor.optim.lr_warmup_steps = max(1, steps // 20)
        cfg.runner.save_interval = min(cfg.runner.save_interval, steps)
        batch = cfg.actor.global_batch_size
        unit = cfg.actor.micro_batch_size * args.num_gpus
        if batch % unit:
            raise ValueError('global_batch_size must be divisible by micro_batch_size * num_gpus')
        forwards = batch // unit
        fm = cfg.actor.model.flowmap
        fm.flow_map_warmup_steps = max(1, steps // 20) * forwards
        fm.flow_map_anneal_end_step = max(2, steps // 4) * forwards
        fm.ito_sigma_warmup_steps = max(1, steps * 3 // 10) * forwards
    else:
        if args.steps:
            cfg.runner.max_epochs = args.steps
        cfg.runner.only_eval = args.stage == 'eval'
        if cfg.runner.only_eval:
            cfg.runner.val_check_interval = 1
            cfg.runner.task_type = 'embodied_eval'
            cfg.rollout.model = OmegaConf.create(OmegaConf.to_container(cfg.actor.model, resolve=True))
        if cfg.actor.model.flowmap.get('ito_feed_bm', False):
            raise ValueError('ito_feed_bm is a diagnostic mode; use ito_rl_feed_bm for this pipeline')
        if args.stage == 'grpo' and cfg.actor.model.flowmap.ito_sigma_max <= 0:
            raise ValueError('GRPO requires a positive sampling noise scale')
    resolved = OmegaConf.to_container(cfg, resolve=True)
    if not args.dry_run:
        for label, value in [('model', args.model_path), ('normalization statistics', args.norm_stats)]:
            if '<path>' in value or not Path(value).expanduser().exists():
                raise ValueError(f'{label} path does not exist: {value}')
        if '<path>' in args.output:
            raise ValueError('replace the output <path> placeholder')
        if stage == 'distill' and '<path>' in args.dataset:
            raise ValueError('replace the dataset <path> placeholder')
    return cfg, resolved, name

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=['distill', 'grpo', 'eval'])
    parser.add_argument('--benchmark', choices=['libero', 'metaworld'], default='libero')
    parser.add_argument('--model-path', required=True, help='SFT model for distillation; distilled/RL model for GRPO/evaluation')
    parser.add_argument('--norm-stats', required=True, help='norm_stats.json or its containing directory')
    parser.add_argument('--output', required=True)
    parser.add_argument('--dataset', help='LeRobot dataset path or repository ID (distillation only)')
    parser.add_argument('--num-gpus', type=int, default=1)
    parser.add_argument('--steps', type=int)
    parser.add_argument('--override', action='append', default=[], help='Hydra override; repeat to set multiple values')
    parser.add_argument('--dry-run', action='store_true', help='Resolve and print configuration without starting workers')
    args = parser.parse_args()
    try:
        cfg, resolved, name = build_command(args)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    if args.dry_run:
        print(json.dumps(resolved, indent=2))
        return
    from omegaconf import OmegaConf
    output = Path(args.output).expanduser().resolve()
    output.mkdir(parents=True, exist_ok=True)
    # Save only the composed task config: Hydra will add its own runtime section.
    config_file = output / f'{name}.yaml'
    OmegaConf.save(cfg, config_file)
    entry = {'distill': 'train_distill.py', 'grpo': 'train_rl.py', 'eval': 'evaluate.py'}[args.stage]
    command = [sys.executable, str(ROOT / 'scripts' / entry), '--config-path', str(output), '--config-name', name]
    env = os.environ.copy()
    env['PYTHONPATH'] = str(ROOT) + os.pathsep + env.get('PYTHONPATH', '')
    env.setdefault('MUJOCO_GL', 'egl')
    env.setdefault('PYOPENGL_PLATFORM', 'egl')
    print(shlex.join(command), flush=True)
    subprocess.run(command, env=env, cwd=ROOT, check=True)

if __name__ == '__main__':
    main()
