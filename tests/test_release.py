import ast
import importlib.util
from pathlib import Path
from types import SimpleNamespace
import pytest
from omegaconf import OmegaConf

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('launcher', ROOT / 'scripts/run.py')
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)

def args(stage='distill', benchmark='libero', **kw):
    values = dict(stage=stage, benchmark=benchmark, model_path='<path>', norm_stats='<path>',
                  output='<path>', dataset='<path>', num_gpus=1, steps=100,
                  override=[], dry_run=True)
    values.update(kw)
    return SimpleNamespace(**values)

@pytest.mark.parametrize('benchmark', ['libero', 'metaworld'])
@pytest.mark.parametrize('stage', ['distill', 'grpo', 'eval'])
def test_composition(stage, benchmark):
    cfg, resolved, _ = launcher.build_command(args(stage, benchmark))
    assert resolved['actor']['model']['flowmap']['flow_map_steps'] == 1
    if stage == 'eval':
        assert cfg.runner.task_type == 'embodied_eval'
        assert resolved['rollout']['model'] == resolved['actor']['model']
    if stage == 'grpo':
        assert cfg.actor.model.flowmap.ito_rl_feed_bm
        assert resolved['rollout']['model']['model_path'] == resolved['actor']['model']['model_path']

@pytest.mark.parametrize('gpus', [1, 2, 4])
def test_schedule_counts_optimizer_steps(gpus):
    cfg, _, _ = launcher.build_command(args(num_gpus=gpus))
    accumulation = cfg.actor.global_batch_size // (cfg.actor.micro_batch_size * gpus)
    assert cfg.actor.model.flowmap.flow_map_warmup_steps == 5 * accumulation
    assert cfg.actor.model.flowmap.flow_map_anneal_end_step == 25 * accumulation
    assert cfg.actor.model.flowmap.ito_sigma_warmup_steps == 30 * accumulation

def test_bad_batch_is_rejected():
    with pytest.raises(ValueError, match='divisible'):
        launcher.build_command(args(num_gpus=3))

def test_placeholder_cannot_start_training():
    with pytest.raises(ValueError, match='path does not exist'):
        launcher.build_command(args(dry_run=False))

def test_zero_noise_rl_rejected_but_eval_supported():
    override=['actor.model.flowmap.ito_sigma_max=0.0']
    with pytest.raises(ValueError, match='positive'):
        launcher.build_command(args('grpo', override=override))
    cfg, _, _ = launcher.build_command(args('eval', override=override))
    assert cfg.rollout.model.flowmap.ito_sigma_max == 0

def test_eval_entry_has_no_actor_worker():
    tree = ast.parse((ROOT / 'scripts/evaluate.py').read_text())
    names = [n.id for n in ast.walk(tree) if isinstance(n, ast.Name)]
    assert 'EmbodiedEvalRunner' in names
    assert 'EmbodiedRunner' not in names
    assert not any('Actor' in name or 'Optimizer' in name for name in names)

def test_release_contains_no_private_paths_or_weights():
    for directory in ['scripts', 'configs', 'rlinf', 'docs']:
        for path in (ROOT / directory).rglob('*'):
            if path.suffix not in {'.py', '.yaml', '.md'}: continue
            text = path.read_text()
            assert '/home/' not in text and '/Users/' not in text, path
    assert not list(ROOT.rglob('*.safetensors'))
    assert not list(ROOT.rglob('*.pt'))
