'Flow-map policies and stochastic self-distillation.'

import random
from dataclasses import dataclass
from typing import Literal

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn

from openpi.models_pytorch.pi0_pytorch import (
    PI0Pytorch,
    create_sinusoidal_pos_embedding,
    make_att_2d_masks,
    sample_beta,
)

MfmLoss = Literal["mean_flow", "eulerian", "lagrangian", "semigroup", "data_target"]

@dataclass
class FlowMapParams:
    'Flow-map hyperparameters, mirroring Pi0FlowMapConfig / Pi0ItoFlowMapConfig.'

    mfm_loss: MfmLoss = "semigroup"

    esd_teacher: Literal["mc", "network"] = "mc"
    flow_map_steps: int = 1
    flow_map_warmup_steps: int = 1000
    flow_map_anneal_end_step: int = 10000
    flow_map_esd_weight: float = 1.0
    flow_map_endpoint_ratio: float = 0.0

    ito_bm_basis: Literal["kl", "dyadic"] = "kl"
    ito_num_modes: int = 8

    ito_sigma_max: float = 0.1

    freeze_conditioning: bool = False
    ito_sigma_warmup_steps: int = 5000

    ito_sigma_train: float | None = None

    ito_feed_bm: bool = False

    ito_rl_feed_bm: bool = False

def _slice_batch_leading(value, n: int):
    'Keep the first ``n`` rows of every batched leaf; leave metadata alone.'
    if isinstance(value, dict):
        return {k: _slice_batch_leading(v, n) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(value[:n]) if len(value) > n else value
    if hasattr(value, "shape") and getattr(value, "ndim", 0) >= 1:
        return value[:n]
    return value

def sample_su_tau(
    batch_size: int,
    step: int,
    warmup_steps: int,
    anneal_end_step: int,
    device: torch.device,
    generator: torch.Generator | None = None,
    endpoint_ratio: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    "Sample a flow-map time pair (s, u) in pi0's tau space with an annealing curriculum."
    t1 = torch.rand(batch_size, device=device, generator=generator)
    t2 = torch.rand(batch_size, device=device, generator=generator)
    t_min = torch.minimum(t1, t2)
    t_max = torch.maximum(t1, t2)
    mid = (t_min + t_max) / 2
    dist = t_max - t_min

    if endpoint_ratio > 0.0:

        full = torch.rand(batch_size, device=device, generator=generator) < endpoint_ratio
        mid = torch.where(full, torch.full_like(mid, 0.5), mid)
        dist = torch.where(full, torch.ones_like(dist), dist)

    anneal_duration = max(anneal_end_step - warmup_steps, 1)
    progress = min(max((step - warmup_steps) / anneal_duration, 0.0), 1.0)
    max_step_size = 0.0 if step < warmup_steps else progress

    r = mid - max_step_size * dist / 2
    t = mid + max_step_size * dist / 2
    return 1.0 - r, 1.0 - t

def sample_bm_coeffs(
    batch: int,
    action_horizon: int,
    action_dim: int,
    num_modes: int,
    device: torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    'i.i.d. standard-Gaussian basis coefficients xi, shape (b, K, H, D).'
    return torch.randn(
        batch, num_modes, action_horizon, action_dim, device=device, generator=generator
    )

def _schauder_basis(q: torch.Tensor, k: int) -> torch.Tensor:
    'Faber-Schauder / Lévy-Ciesielski triangular basis: phi_0(q)=q, then dyadic tents.'
    cols = [q]
    j = 0
    while len(cols) < k:
        scale = 2.0 ** (-(j / 2.0) - 1.0)
        for shift in range(2**j):
            if len(cols) >= k:
                break
            x = (2**j) * q - shift
            tent = torch.clamp(1.0 - torch.abs(2.0 * x - 1.0), min=0.0)
            cols.append(scale * tent)
        j += 1
    return torch.stack(cols[:k], dim=1)

def _brownian(q: torch.Tensor, xi: torch.Tensor, basis: str) -> torch.Tensor:
    'Truncated Brownian motion B(q; xi) at time q in [0, 1], shape (b, H, D).'
    phi = basis_phi(q, xi.shape[1], basis)
    return torch.einsum("bk,bkhd->bhd", phi.to(xi.dtype), xi)

def basis_phi(q: torch.Tensor, k: int, basis: str) -> torch.Tensor:
    'Basis functions phi_k(q), shape (b, K). Shared by the path construction and\n    by the closed-form martingale variance the RL log-prob needs, so the two can\n    never disagree about the truncation.'
    if basis == "kl":
        ks = torch.arange(1, k + 1, device=q.device, dtype=q.dtype)
        omega = (ks - 0.5) * torch.pi
        return (2.0**0.5) * torch.sin(omega[None, :] * q[:, None]) / omega[None, :]
    if basis == "dyadic":
        return _schauder_basis(q, k)
    raise ValueError(f"ito_bm_basis must be 'kl' or 'dyadic'; got {basis!r}")

def martingale_std(
    s_tau: torch.Tensor,
    u_tau: torch.Tensor,
    num_modes: int,
    basis: str,
    sigma_scale: float | torch.Tensor,
) -> torch.Tensor:
    'Std of M[s, u] = sigma_scale * (B(s^2) - B(u^2)) under the TRUNCATED basis.'
    phi_s = basis_phi(torch.square(s_tau), num_modes, basis)
    phi_u = basis_phi(torch.square(u_tau), num_modes, basis)
    var = torch.sum((phi_s - phi_u) ** 2, dim=-1)
    return sigma_scale * torch.sqrt(torch.clamp(var, min=1e-12))

def martingale_increment(
    xi: torch.Tensor,
    s_tau: torch.Tensor,
    u_tau: torch.Tensor,
    basis: str,
    sigma_scale: float | torch.Tensor,
) -> torch.Tensor:
    'M[s, u] = sigma_scale * (B(s^2) - B(u^2)), exactly additive across s >= m >= u.'
    return sigma_scale * (
        _brownian(torch.square(s_tau), xi, basis)
        - _brownian(torch.square(u_tau), xi, basis)
    )

def _require_forward_ad_support(kind: str) -> None:
    'Fail loudly and early on the JVP-based families rather than mid-training.'
    if not hasattr(torch.func, "jvp"):
        raise RuntimeError(
            f"mfm_loss selects the {kind} residual, which needs torch.func.jvp "
            "(torch>=2.0). Use mfm_loss='semigroup' instead."
        )

class FlowMapMixin:
    'Zero-init flow-map gap pathway + mean-flow/ESD/LSD/PSD self-distillation.'

    def __init__(self, config, fm: FlowMapParams | None = None):
        super().__init__(config)
        self.fm = fm or FlowMapParams()

        self._fm_forward_count = 0

        width = self.action_in_proj.out_features

        self.gap_time_mlp_in = nn.Linear(width, width)
        self.gap_time_mlp_out = nn.Linear(width, width)

        self._tag_fsdp_wrap_names()
        nn.init.zeros_(self.gap_time_mlp_out.weight)
        nn.init.zeros_(self.gap_time_mlp_out.bias)

    @property
    def head_dtype(self) -> torch.dtype:
        'dtype of the action-side projections.'
        return self.action_in_proj.weight.dtype

    def _gap_term(self, gap: torch.Tensor) -> torch.Tensor:
        'Zero-init gap embedding; contributes 0 at init (so gap=0 => the teacher).'
        gap_emb = create_sinusoidal_pos_embedding(
            gap,
            self.action_in_proj.out_features,
            min_period=4e-3,
            max_period=4.0,
            device=gap.device,
        ).to(dtype=self.head_dtype)
        return self.gap_time_mlp_out(F.silu(self.gap_time_mlp_in(gap_emb)))

    def _tag_fsdp_wrap_names(self) -> None:
        "Mark every module named in _no_split_names so FSDP's lambda policy can find it."
        targets = set(getattr(self, "_no_split_names", ()) or ())
        for name, module in self.named_modules():
            if not name:
                continue
            leaf = name.rsplit(".", 1)[-1]
            if leaf in targets:
                module._fsdp_wrap_name = leaf

    def embed_suffix_flowmap(
        self,
        state: torch.Tensor,
        noisy_actions: torch.Tensor,
        timestep: torch.Tensor,
        gap: torch.Tensor | None = None,
        extra_cond: torch.Tensor | None = None,
    ):
        'PI0Pytorch.embed_suffix with an additive, zero-init gap (Delta = s - u).'

        embs, pad_masks, att_masks, adarms_cond = self.embed_suffix(
            state.to(dtype=self.head_dtype),
            noisy_actions.to(dtype=self.head_dtype),
            timestep.to(dtype=self.head_dtype),
        )

        extra = None
        if gap is not None:
            extra = self._gap_term(gap)
        if extra_cond is not None:
            extra = extra_cond if extra is None else extra + extra_cond
        if extra is None:
            return embs, pad_masks, att_masks, adarms_cond

        if self.pi05:

            adarms_cond = adarms_cond + extra.to(adarms_cond.dtype)
        else:

            embs = embs.clone()
            embs[:, -self.config.action_horizon :, :] = (
                embs[:, -self.config.action_horizon :, :] + extra[:, None, :].to(embs.dtype)
            )
        return embs, pad_masks, att_masks, adarms_cond

    def embed_prefix_pack(self, observation, *, train: bool = True):
        'Encode images/language once so every velocity evaluation can reuse it.'
        images, img_masks, lang_tokens, lang_masks, state = self._preprocess_observation(
            observation, train=train
        )
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks
        )
        return prefix_embs, prefix_pad_masks, prefix_att_masks, state

    def _velocity(
        self,
        prefix,
        x: torch.Tensor,
        start_time: torch.Tensor,
        end_time: torch.Tensor,
        extra_cond: torch.Tensor | None = None,
    ) -> torch.Tensor:
        "Flow-map velocity v_{s,u}(x | prefix) in pi0's time convention."
        prefix_embs, prefix_pad_masks, prefix_att_masks, state = prefix

        suffix_embs, suffix_pad_masks, suffix_att_masks, adarms_cond = (
            self.embed_suffix_flowmap(
                state, x, start_time, gap=start_time - end_time, extra_cond=extra_cond
            )
        )

        backbone_dtype = self.paligemma_with_expert.paligemma.language_model.layers[
            0
        ].self_attn.q_proj.weight.dtype
        if prefix_embs.dtype != backbone_dtype:
            prefix_embs = prefix_embs.to(dtype=backbone_dtype)
        if suffix_embs.dtype != backbone_dtype:
            suffix_embs = suffix_embs.to(dtype=backbone_dtype)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)
        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        (_, suffix_out), _ = self.paligemma_with_expert.forward(
            attention_mask=att_2d_masks_4d,
            position_ids=position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, suffix_embs],
            use_cache=False,
            adarms_cond=[None, adarms_cond],
        )

        suffix_out = suffix_out[:, -self.config.action_horizon :].to(
            dtype=self.head_dtype
        )
        return self.action_out_proj(suffix_out).to(dtype=torch.float32)

    def compute_loss(
        self,
        observation,
        actions: torch.Tensor,
        *,
        train: bool = True,
        step: int = 0,
        generator: torch.Generator | None = None,
        diag_weight: float = 1.0,
    ) -> torch.Tensor:
        'Diagonal CFM + gated consistency residual. Returns (b, action_horizon).'
        device = actions.device
        bsize = actions.shape[0]
        fm = self.fm

        noise = torch.randn(actions.shape, device=device, generator=generator)
        time = sample_beta(1.5, 1.0, bsize, device) * 0.999 + 0.001
        time = time.to(dtype=torch.float32)

        prefix = self.embed_prefix_pack(observation, train=train)

        t = time[:, None, None]
        x_t = t * noise + (1 - t) * actions
        v_diag = self._velocity(prefix, x_t, time, time)
        diag_sq = torch.square(v_diag - (noise - actions))

        s_tau, u_tau = sample_su_tau(
            bsize,
            step,
            fm.flow_map_warmup_steps,
            fm.flow_map_anneal_end_step,
            device,
            generator=generator,
            endpoint_ratio=fm.flow_map_endpoint_ratio,
        )
        noise_distill = torch.randn(actions.shape, device=device, generator=generator)
        s_e = s_tau[:, None, None]
        i_s = s_e * noise_distill + (1 - s_e) * actions

        consistency_sq = self._consistency_residual(
            prefix, actions, i_s, s_tau, u_tau, noise_distill, generator
        )

        weight = fm.flow_map_esd_weight if step > fm.flow_map_warmup_steps else 0.0

        import os as _os
        if _os.environ.get("RLINF_LOSS_PROBE"):
            self._fm_probe_n = getattr(self, "_fm_probe_n", 0) + 1
            if self._fm_probe_n % 20 == 1:
                _line = (
                    f"LOSSPROBE step={step} diag={float(diag_sq.mean()):.6f} "
                    f"cons={float(consistency_sq.mean()):.6f} weight={weight}"
                )

                _pp = _os.environ.get("RLINF_LOSS_PROBE_FILE")
                if _pp:
                    try:
                        with open(f"{_pp}.rank{_os.getpid()}", "a") as _fh:
                            _fh.write(_line + "\n")
                    except Exception:
                        pass
                print(_line, flush=True)
        return torch.mean(diag_weight * diag_sq + weight * consistency_sq, dim=-1)

    def _consistency_residual(
        self, prefix, actions, i_s, s_tau, u_tau, noise_distill, generator
    ) -> torch.Tensor:
        kind = {
            "mean_flow": "esd",
            "eulerian": "esd",
            "lagrangian": "lsd",
            "semigroup": "psd",
            "data_target": "data",
        }[self.fm.mfm_loss]

        def vsu_fn(s, u, x):
            return self._velocity(prefix, x, s, u)

        if kind == "data":

            v_su = self._velocity(prefix, i_s, s_tau, u_tau)
            return torch.square(v_su - (noise_distill - actions))

        if kind == "esd":

            _require_forward_ad_support("Eulerian/mean-flow (ESD)")
            if self.fm.esd_teacher == "mc":
                v_ss = noise_distill - actions
            else:
                v_ss = self._velocity(prefix, i_s, s_tau, s_tau).detach()
            tangents = (torch.ones_like(s_tau), torch.zeros_like(u_tau), v_ss)
            v_su, jvp_val = torch.func.jvp(vsu_fn, (s_tau, u_tau, i_s), tangents)
            teacher = (v_ss + (u_tau - s_tau)[:, None, None] * jvp_val).detach()
            return torch.square(v_su - teacher)

        if kind == "lsd":

            _require_forward_ad_support("Lagrangian (LSD)")
            tangents = (torch.zeros_like(s_tau), torch.ones_like(u_tau), torch.zeros_like(i_s))
            v_su, dv_du = torch.func.jvp(vsu_fn, (s_tau, u_tau, i_s), tangents)
            dX_du = v_su + (u_tau - s_tau)[:, None, None] * dv_du
            x_su = (i_s + (u_tau - s_tau)[:, None, None] * v_su).detach()
            teacher = self._velocity(prefix, x_su, u_tau, u_tau).detach()
            return torch.square(dX_du - teacher)

        gamma = torch.rand(s_tau.shape[0], device=s_tau.device, generator=generator)
        m_tau = gamma * s_tau + (1 - gamma) * u_tau
        v_su = self._velocity(prefix, i_s, s_tau, u_tau)
        v_sm = self._velocity(prefix, i_s, s_tau, m_tau).detach()
        x_sm = i_s + (m_tau - s_tau)[:, None, None] * v_sm
        v_mu = self._velocity(prefix, x_sm, m_tau, u_tau).detach()
        teacher = (
            (1 - gamma)[:, None, None] * v_sm + gamma[:, None, None] * v_mu
        ).detach()
        return torch.square(v_su - teacher)

    def curriculum_step(self) -> int:
        'Step fed to the (s, u) curriculum and the Itô sigma ramp.'
        return int(self._fm_forward_count)

    def set_curriculum_step(self, step: int) -> None:
        'Override the internal counter with a real optimizer step.'
        self._fm_forward_count = int(step)

    def sft_forward(self, data, use_action_chunk_loss: bool = False, **kwargs):
        'Distillation step: same batch contract as the stock openpi SFT forward.'
        from torch.utils._pytree import tree_map

        from rlinf.utils.pytree import register_pytree_dataclasses

        if getattr(self.config, "use_rlt", False):
            raise NotImplementedError("flow-map distillation does not support use_rlt")

        if hasattr(self, "gradient_checkpointing_disable"):
            self.gradient_checkpointing_disable()

        if isinstance(data, tuple):
            observation, actions = data
        else:
            observation, actions = data["observation"], data["actions"]

        device = next(self.parameters()).device
        register_pytree_dataclasses(observation)
        observation = tree_map(
            lambda x: (
                torch.as_tensor(x, device=device).contiguous().clone()
                if x is not None
                else x
            ),
            observation,
        )
        actions = (
            actions.to(device=device)
            if isinstance(actions, torch.Tensor)
            else torch.as_tensor(actions, device=device)
        ).to(dtype=torch.float32)

        loss = self.compute_loss(
            observation, actions, train=True, step=self.curriculum_step()
        )
        self._fm_forward_count += 1

        if use_action_chunk_loss:
            loss = loss[:, : self.config.action_chunk]
        return loss.mean()

    def gap_consistency_forward(
        self,
        forward_inputs: dict,
        *,
        fixed_step: int = 1_000_000,
        mfm_loss: str | None = None,
        diag_weight: float = 1.0,
        endpoint_ratio: float | None = None,
        sub_batch_size: int | None = None,
        **kwargs,
    ) -> torch.Tensor:
        'Mixed-interval consistency regulariser for GRPO. Returns a scalar.'
        from dataclasses import replace as _dc_replace

        from openpi.models import model as _model
        from torch.utils._pytree import tree_map

        from rlinf.utils.pytree import register_pytree_dataclasses

        if sub_batch_size is not None and sub_batch_size > 0:
            forward_inputs = _slice_batch_leading(forward_inputs, sub_batch_size)

        chains = forward_inputs["chains"]
        device = chains.device

        actions = chains[:, -1].detach().to(dtype=torch.float32)

        observation = self.input_transform(forward_inputs, transpose=False)
        observation = _model.Observation.from_dict(observation)

        register_pytree_dataclasses(observation)
        observation = tree_map(
            lambda x: (
                x.to(device)
                if isinstance(x, torch.Tensor)
                else torch.as_tensor(x, device=device)
                if hasattr(x, "__array__")
                else x
            ),
            observation,
        )

        saved_fm = self.fm
        if mfm_loss is not None or endpoint_ratio is not None:
            self.fm = _dc_replace(
                saved_fm,
                mfm_loss=saved_fm.mfm_loss if mfm_loss is None else mfm_loss,
                flow_map_endpoint_ratio=(
                    saved_fm.flow_map_endpoint_ratio
                    if endpoint_ratio is None
                    else endpoint_ratio
                ),
            )
        try:
            loss = self.compute_loss(
                observation,
                actions,
                train=False,
                step=int(fixed_step),
                diag_weight=diag_weight,
            )
        finally:
            self.fm = saved_fm
        return loss.mean()

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=None):
        'K-step flow-map rollout; K=1 is the one-step jump this whole thing is for.'
        k = num_steps if num_steps is not None else self.fm.flow_map_steps
        bsize = observation.state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (bsize, self.config.action_horizon, self.config.action_dim), device
            )

        prefix = self.embed_prefix_pack(observation, train=False)

        x = noise

        edges = torch.linspace(1.0, 0.0, k + 1, device=device)
        for i in range(k):
            s = edges[i].expand(bsize)
            u = edges[i + 1].expand(bsize)
            v = self._velocity(prefix, x, s, u)
            x = x + (u - s)[:, None, None] * v
        return x

class ItoFlowMapMixin(FlowMapMixin):
    'Itô flow map: a Brownian-path-conditioned stochastic map with an explicit martingale.'

    def __init__(self, config, fm: FlowMapParams | None = None):
        super().__init__(config, fm)
        if self.fm.ito_bm_basis not in ("kl", "dyadic"):
            raise ValueError(
                f"ito_bm_basis must be 'kl' or 'dyadic'; got {self.fm.ito_bm_basis!r}"
            )
        if self.fm.mfm_loss not in ("lagrangian", "semigroup", "data_target"):
            raise ValueError(
                "Itô flow map supports mfm_loss in ('lagrangian', 'semigroup', "
                f"'data_target'); got {self.fm.mfm_loss!r}"
            )

        width = self.action_in_proj.out_features

        self.bm_mlp_in = nn.Linear(width, width)
        self.bm_mlp_out = nn.Linear(width, width)
        self.bm_mlp_in._fsdp_wrap_name = "bm_mlp_in"
        self.bm_mlp_out._fsdp_wrap_name = "bm_mlp_out"
        nn.init.zeros_(self.bm_mlp_out.weight)
        nn.init.zeros_(self.bm_mlp_out.bias)

        if self.fm.ito_sigma_train is None:
            print(
                "[flowmap] ito_sigma_train unset -- drift used as-is. Correct for a "
                "stock pi0.5 warm start. For a distilled Ito student, set it to the "
                "run's fully-annealed ito_sigma_max IF that student actually fitted "
                "the corrected target (verify that the "
                "coefficient of x_t in g_student - g_sft should be ~sigma_train^2).",
                flush=True,
            )
        else:
            print(
                f"[flowmap] drift recalibration ON: sigma_train="
                f"{self.fm.ito_sigma_train} -> sigma_eval={self.fm.ito_sigma_max}; "
                f"subtracting {self.fm.ito_sigma_train**2 - self.fm.ito_sigma_max**2:.4f}"
                " * n_hat from the sampled drift",
                flush=True,
            )

        if self.fm.freeze_conditioning:
            n_frozen = 0
            for mod in (self.gap_time_mlp_in, self.gap_time_mlp_out,
                        self.bm_mlp_in, self.bm_mlp_out):

                mod.to(torch.bfloat16)
                for prm in mod.parameters():
                    prm.requires_grad_(False)
                    n_frozen += 1
            print(f"[flowmap] freeze_conditioning: {n_frozen} conditioning params "
                  "frozen (gap_time_mlp_*, bm_mlp_*) -- forward still injects M; "
                  "only gradients are withheld", flush=True)

    def _sigma_scale(self, step: int) -> float:
        'Brownian-injection strength, ramped 0 -> ito_sigma_max over the warmup.'
        warmup = max(int(self.fm.ito_sigma_warmup_steps), 1)
        return min(max(step / warmup, 0.0), 1.0) * self.fm.ito_sigma_max

    def _recalibrate_drift(
        self,
        g: torch.Tensor,
        x_t: torch.Tensor,
        t: torch.Tensor,
        sigma_eval: float,
    ) -> torch.Tensor:
        'Re-express a drift distilled at ``ito_sigma_train`` at ``sigma_eval``.'
        sigma_train = self.fm.ito_sigma_train
        if sigma_train is None:
            return g
        delta = float(sigma_train) ** 2 - float(sigma_eval) ** 2
        if delta == 0.0:
            return g
        out_dtype = g.dtype

        g32 = g.to(dtype=torch.float32)
        x32 = x_t.to(dtype=torch.float32)
        one_minus_t = (1.0 - t.to(dtype=torch.float32))[:, None, None]
        n_hat = (x32 + one_minus_t * g32) / (
            1.0 + one_minus_t * float(sigma_train) ** 2
        )
        return (g32 - delta * n_hat).to(dtype=out_dtype)

    def _bm_term(self, m_inc: torch.Tensor, gap: torch.Tensor) -> torch.Tensor:
        'Encode the Brownian path via the martingale increment it induces (zero-init out).'
        width = self.action_in_proj.out_features
        m_pooled = self.action_in_proj(m_inc.to(dtype=self.head_dtype)).mean(dim=1)
        gap_emb = create_sinusoidal_pos_embedding(
            gap, width, min_period=4e-3, max_period=4.0, device=gap.device
        ).to(dtype=m_pooled.dtype)
        return self.bm_mlp_out(F.silu(self.bm_mlp_in(m_pooled + gap_emb)))

    def _drift(self, prefix, x, start_time, end_time, m_inc):
        'Drift G_{s,u}(x; W), conditioned on the Brownian path via a *passed* increment.'
        bm = self._bm_term(m_inc, start_time - end_time)
        return self._velocity(prefix, x, start_time, end_time, extra_cond=bm)

    @property
    def _no_split_names(self) -> list[str]:
        'Modules FSDP should wrap on their own (read by hybrid_engines/fsdp/utils.py).'

        try:
            base = list(super()._no_split_names)
        except AttributeError:
            base = []
        extra = [
            "gap_time_mlp_in",
            "gap_time_mlp_out",
            "bm_mlp_in",
            "bm_mlp_out",
            "value_head",
        ]
        return base + [n for n in extra if n not in base]

    def sample_mean_var_val(
        self,
        x_t,
        idx,
        state,
        prefix_pad_masks,
        past_key_values,
        sample_method,
        denoise_steps,
        compute_values=True,
        m_inc_cond=None,
    ):
        "Gaussian transition kernel of ONE flow-map step, for RLinf's GRPO log-prob."
        bsize = state.shape[0]
        device = state.device
        if isinstance(idx, int):
            idx = torch.full((), idx, device=device).expand(bsize)

        s_tau, u_tau = self._timestep_pair(idx, denoise_steps, device)

        sigma_scale = self.fm.ito_sigma_max

        gap = s_tau - u_tau
        std_pre = martingale_std(
            s_tau, u_tau, self.fm.ito_num_modes, self.fm.ito_bm_basis, sigma_scale
        )
        if m_inc_cond is not None:

            m_inc = None
            bm_cond = self._bm_term(m_inc_cond.to(x_t.dtype), gap)
        elif getattr(self.fm, "ito_feed_bm", False):

            m_inc = torch.randn_like(x_t) * std_pre[:, None, None]
            bm_cond = self._bm_term(m_inc, gap)
        else:

            m_inc = None
            bm_cond = self._bm_term(torch.zeros_like(x_t), gap)
        suffix = self.embed_suffix_flowmap(
            state, x_t, s_tau, gap=gap, extra_cond=bm_cond
        )
        suffix_out = self.get_suffix_out(
            state, prefix_pad_masks, past_key_values, x_t, s_tau, suffix=suffix
        )

        g = self.action_out_proj(suffix_out.to(dtype=self.head_dtype))

        g = self._recalibrate_drift(g, x_t, s_tau, sigma_scale)
        x_t_mean = x_t + (u_tau - s_tau)[:, None, None] * g

        if m_inc is not None:

            x_t_mean = x_t_mean + m_inc
            x_t_std = torch.zeros_like(x_t)
        else:
            x_t_std = std_pre[:, None, None].expand_as(x_t)

        if (
            self.config.add_value_head
            and compute_values
            and not self.config.value_after_vlm
        ):
            value_t = self._compute_value_from_suffix(suffix_out)
        else:
            value_t = torch.zeros((bsize), device=device)

        return x_t_mean, x_t_std, value_t, g

    def compute_loss(
        self,
        observation,
        actions: torch.Tensor,
        *,
        train: bool = True,
        step: int = 0,
        generator: torch.Generator | None = None,
        diag_weight: float = 1.0,
    ) -> torch.Tensor:
        'L_SI diagonal anchor + gated stochastic consistency residual. Returns (b, ah).'
        device = actions.device
        bsize = actions.shape[0]
        a = actions
        fm = self.fm
        sigma_scale = self._sigma_scale(step)

        prefix = self.embed_prefix_pack(observation, train=train)

        xi = sample_bm_coeffs(
            bsize,
            self.config.action_horizon,
            self.config.action_dim,
            fm.ito_num_modes,
            device,
            generator=generator,
        )

        def m_of(s, u):
            return martingale_increment(xi, s, u, fm.ito_bm_basis, sigma_scale)

        noise = torch.randn(a.shape, device=device, generator=generator)
        time = torch.rand(bsize, device=device, generator=generator)
        t = time[:, None, None]
        x_t = t * noise + (1 - t) * a

        g_diag = self._drift(prefix, x_t, time, time, torch.zeros_like(a))

        diag_target = (noise - a) + (sigma_scale**2) * noise
        diag_sq = torch.square(g_diag - diag_target)

        s_tau, u_tau = sample_su_tau(
            bsize,
            step,
            fm.flow_map_warmup_steps,
            fm.flow_map_anneal_end_step,
            device,
            generator=generator,
            endpoint_ratio=fm.flow_map_endpoint_ratio,
        )
        noise_distill = torch.randn(a.shape, device=device, generator=generator)
        s_e = s_tau[:, None, None]
        i_s = s_e * noise_distill + (1 - s_e) * a

        if fm.mfm_loss == "data_target":

            v_su = self._drift(prefix, i_s, s_tau, u_tau, m_of(s_tau, u_tau))
            target = (noise_distill - a) + (sigma_scale**2) * noise_distill
            consistency_sq = torch.square(v_su - target)
        elif fm.mfm_loss == "lagrangian":

            _require_forward_ad_support("Itô Lagrangian (LSD)")
            m_su = m_of(s_tau, u_tau)
            m_frozen = m_su.detach()

            def gfn_u(s, u, x):
                return self._drift(prefix, x, s, u, m_frozen)

            tangents = (torch.zeros_like(s_tau), torch.ones_like(u_tau), torch.zeros_like(i_s))
            g_su, dg_du = torch.func.jvp(gfn_u, (s_tau, u_tau, i_s), tangents)
            dx_du = g_su + (u_tau - s_tau)[:, None, None] * dg_du
            x_su = (i_s + (u_tau - s_tau)[:, None, None] * g_su + m_su).detach()

            with torch.no_grad():
                teacher = self._drift(prefix, x_su, u_tau, u_tau, torch.zeros_like(a))
            consistency_sq = torch.square(dx_du - teacher)
        else:

            gamma = torch.rand(bsize, device=device, generator=generator)
            m_tau = gamma * s_tau + (1 - gamma) * u_tau
            v_su = self._drift(prefix, i_s, s_tau, u_tau, m_of(s_tau, u_tau))
            m_sm = m_of(s_tau, m_tau)

            with torch.no_grad():
                v_sm = self._drift(prefix, i_s, s_tau, m_tau, m_sm)
                x_sm = i_s + (m_tau - s_tau)[:, None, None] * v_sm + m_sm
                v_mu = self._drift(prefix, x_sm, m_tau, u_tau, m_of(m_tau, u_tau))
                teacher = (1 - gamma)[:, None, None] * v_sm + gamma[:, None, None] * v_mu
            consistency_sq = torch.square(v_su - teacher)

        weight = fm.flow_map_esd_weight if step > fm.flow_map_warmup_steps else 0.0

        self._fm_last_diag = diag_sq.detach().mean()
        self._fm_last_cons = consistency_sq.detach().mean()
        self._fm_last_esd_weight = weight

        import os as _os

        if _os.environ.get("RLINF_LOSS_PROBE"):
            self._fm_probe_n = getattr(self, "_fm_probe_n", 0) + 1
            if self._fm_probe_n % 20 == 1:
                _d = float(self._fm_last_diag)
                _c = float(self._fm_last_cons)
                _line = (
                    f"LOSSPROBE ito step={step} diag={_d:.6f} cons={_c:.6f} "
                    f"weight={weight} eff_cons={weight * _c:.6f} "
                    f"ratio={(weight * _c) / (_d + 1e-12):.4f} sigma={float(sigma_scale):.4f}"
                )
                _pp = _os.environ.get("RLINF_LOSS_PROBE_FILE")
                if _pp:
                    try:
                        with open(f"{_pp}.rank{_os.getpid()}", "a") as _fh:
                            _fh.write(_line + "\n")
                    except Exception:
                        pass
                print(_line, flush=True)

        return torch.mean(diag_weight * diag_sq + weight * consistency_sq, dim=-1)

    @torch.no_grad()
    def sample_actions(self, device, observation, noise=None, num_steps=None, step=None):
        'K-step stochastic rollout: x <- x + (u-s) G_{s,u}(x; W) + M[s, u].'
        k = num_steps if num_steps is not None else self.fm.flow_map_steps
        bsize = observation.state.shape[0]
        if noise is None:
            noise = self.sample_noise(
                (bsize, self.config.action_horizon, self.config.action_dim), device
            )

        sigma_scale = (
            self.fm.ito_sigma_max if step is None else self._sigma_scale(step)
        )
        xi = sample_bm_coeffs(
            bsize,
            self.config.action_horizon,
            self.config.action_dim,
            self.fm.ito_num_modes,
            device,
        )

        prefix = self.embed_prefix_pack(observation, train=False)

        x = noise
        edges = torch.linspace(1.0, 0.0, k + 1, device=device)
        for i in range(k):
            s = edges[i].expand(bsize)
            u = edges[i + 1].expand(bsize)
            m_inc = martingale_increment(xi, s, u, self.fm.ito_bm_basis, sigma_scale)
            g = self._drift(prefix, x, s, u, m_inc)
            g = self._recalibrate_drift(g, x, s, sigma_scale)
            x = x + (u - s)[:, None, None] * g + m_inc
        return x

class PI0FlowMapPytorch(FlowMapMixin, PI0Pytorch):
    'Deterministic flow map on the plain openpi model -- the distillation target.'

class PI0ItoFlowMapPytorch(ItoFlowMapMixin, PI0Pytorch):
    'Itô flow map on the plain openpi model -- the distillation target.'

def _rl_base():
    'Import the RL action model lazily; it pulls in a lot of RLinf machinery.'
    from rlinf.models.embodiment.openpi.openpi_action_model import (
        OpenPi0ForRLActionPrediction,
    )

    return OpenPi0ForRLActionPrediction

def _rl_sample_actions_path_open(
    self,
    state,
    prefix_output,
    prefix_pad_masks,
    past_key_values,
    noise=None,
    mode="train",
    compute_values=True,
):
    'Path-open TRAIN rollout (ito_rl_feed_bm): draw m first, let the drift see it, record it.'
    assert not self.config.joint_logprob, "ito_rl_feed_bm: joint_logprob unsupported"
    assert not getattr(self.config, "is_nft", False), "ito_rl_feed_bm: NFT unsupported"
    bsize = state.shape[0]
    device = state.device
    num_steps = (
        self._rollout_num_steps() if mode == "train" else self.config.num_steps
    )
    if noise is None:
        noise = self.sample_noise(
            (bsize, self.config.action_horizon, self.config.action_dim), device
        )
    else:
        noise = noise.to(self.action_in_proj.weight.dtype)

    x_t = noise
    chains = [x_t]
    log_probs = []
    values = []
    m_incs = []
    if self.use_vlm_value:
        values_vlm = self.get_value_from_vlm(prefix_output)

    if mode == "train":
        if self.config.ignore_last:
            denoise_inds = torch.tensor([random.randint(0, num_steps - 2)] * num_steps)
        else:
            denoise_inds = torch.tensor([random.randint(0, num_steps - 1)] * num_steps)
    else:
        denoise_inds = torch.tensor([-1] * num_steps)
    denoise_inds = denoise_inds[None].repeat(bsize, 1)

    sigma_scale = self.fm.ito_sigma_max
    for idx in range(num_steps):
        idx_b = torch.full((), idx, device=device).expand(bsize)
        s_tau, u_tau = self._timestep_pair(idx_b, num_steps, device)
        std_pre = martingale_std(
            s_tau, u_tau, self.fm.ito_num_modes, self.fm.ito_bm_basis, sigma_scale
        )
        m_inc = self.sample_noise(x_t.shape, device) * std_pre[:, None, None].to(
            x_t.dtype
        )
        x_t_mean, x_t_std, value_t, _ = self.sample_mean_var_val(
            x_t,
            idx,
            state,
            prefix_pad_masks,
            past_key_values,
            self.config.noise_method,
            num_steps,
            compute_values,
            m_inc_cond=m_inc,
        )
        x_t = x_t_mean + m_inc

        log_prob = self.get_logprob_norm(x_t, x_t_mean, x_t_std)
        values.append(value_t)
        chains.append(x_t)
        log_probs.append(log_prob)
        m_incs.append(m_inc)

    x_0 = x_t
    chains = torch.stack(chains, dim=1)
    log_probs = torch.stack(log_probs, dim=1)[
        :, :, : self.config.action_chunk, : self.config.action_env_dim
    ]
    log_probs = log_probs[
        torch.arange(log_probs.shape[0], device=device), denoise_inds[:, 0]
    ]
    if self.use_vlm_value:
        values = values_vlm[:, None]
    else:
        values = torch.stack(values, dim=1).mean(dim=-1, keepdim=True)
    return {
        "actions": x_0,
        "chains": chains,
        "prev_logprobs": log_probs,
        "prev_values": values,
        "denoise_inds": denoise_inds,
        "m_incs": torch.stack(m_incs, dim=1),
    }

def make_rl_flowmap_class(ito: bool = False):
    "Build the GRPO-side class: flow-map loss/sampler over RLinf's RL action model."
    base = _rl_base()
    mixin = ItoFlowMapMixin if ito else FlowMapMixin
    name = "OpenPi0ItoFlowMapForRL" if ito else "OpenPi0FlowMapForRL"

    base_prefix_cache_loop = base._sample_actions_with_prefix_cache

    def _dispatch_prefix_cache_loop(
        self,
        state,
        prefix_output,
        prefix_pad_masks,
        past_key_values,
        noise=None,
        mode="train",
        compute_values=True,
    ):

        if (
            ito
            and mode == "train"
            and getattr(self.fm, "ito_rl_feed_bm", False)
        ):
            return _rl_sample_actions_path_open(
                self,
                state,
                prefix_output,
                prefix_pad_masks,
                past_key_values,
                noise=noise,
                mode=mode,
                compute_values=compute_values,
            )
        return base_prefix_cache_loop(
            self,
            state,
            prefix_output,
            prefix_pad_masks,
            past_key_values,
            noise=noise,
            mode=mode,
            compute_values=compute_values,
        )

    overrides = {
        "sample_actions": base.sample_actions,
        "_sample_actions_with_prefix_cache": _dispatch_prefix_cache_loop,
    }
    return type(name, (mixin, base), overrides)
