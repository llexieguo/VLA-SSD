'Flow-map policies and stochastic self-distillation.'

from omegaconf import DictConfig

from rlinf.models.embodiment.openpi.flowmap_pi0 import (
    FlowMapParams,
    make_rl_flowmap_class,
)

# Parameters that exist in the flow map but not in a stock pi0/pi0.5 checkpoint.
# Zero-initialised on purpose: at gap=0 (and zero Brownian injection) the model
# reproduces the teacher exactly, which is what makes warm-starting from a pi0.5
# SFT checkpoint valid. Mirrors the `missing_regex` on the JAX side's
# FlowMapCheckpointWeightLoader / ItoFlowMapCheckpointWeightLoader.
NEW_PARAM_SUFFIXES = ("gap_time_mlp_in", "gap_time_mlp_out", "bm_mlp_in", "bm_mlp_out")

def _flowmap_node(cfg: DictConfig):
    'The flowmap block, or None when this is a stock openpi build.'
    node = getattr(cfg, "flowmap", None)
    if node is None:
        return None
    node = dict(node)
    family = node.get("objective_family")
    if family in (None, "", "none"):
        return None
    if family not in ("metaflowmap", "itoflowmap"):
        raise ValueError(
            "flowmap.objective_family must be 'metaflowmap' or 'itoflowmap' "
            f"(or omitted to disable); got {family!r}"
        )
    return node

def maybe_flowmap_factory(cfg: DictConfig):
    'Return a model factory for the configured flow map, or None if not enabled.'
    node = _flowmap_node(cfg)
    if node is None:
        return None

    fields = set(FlowMapParams.__dataclass_fields__)
    unknown = set(node) - fields - {"objective_family"}
    if unknown:
        raise ValueError(f"unknown flowmap config keys: {sorted(unknown)}")
    fm = FlowMapParams(**{k: v for k, v in node.items() if k in fields})
    model_cls = make_rl_flowmap_class(ito=node["objective_family"] == "itoflowmap")

    def _factory(model_config):
        return model_cls(model_config, fm)

    return _factory

def assert_flowmap_load_sane(model) -> None:
    'Guard against a silently botched strict=False load.'
    stale = [
        name
        for name, p in model.named_parameters()
        if name.endswith(".weight")
        and not any(s in name for s in NEW_PARAM_SUFFIXES)
        and p.numel() > 1
        and bool((p == 0).all())
    ]
    if stale:
        raise RuntimeError(
            "checkpoint load left non-flow-map weights at zero, so weights were "
            f"silently dropped by the strict=False load: {stale[:8]}"
        )
