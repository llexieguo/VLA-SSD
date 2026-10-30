# Implementation guide

| Component | Entry point |
| --- | --- |
| Time-pair sampling and curriculum | `sample_su_tau`, `FlowMapMixin.curriculum_step` |
| Brownian bases and increments | `basis_phi`, `martingale_std`, `martingale_increment` |
| Stochastic distillation | `ItoFlowMapMixin.compute_loss` |
| One-step action generation | `ItoFlowMapMixin.sample_actions` |
| RL policy construction | `make_rl_flowmap_class` |
| RL rollout and likelihood recomputation | `_rl_sample_actions_path_open` and `OpenPi0ForRLActionPrediction.get_log_prob_value` |

These implementations live under `rlinf/models/embodiment/openpi/`. The model factory in `openpi_flowmap/` selects the stochastic flow-map class from `actor.model.flowmap`.

Distillation supports the Lagrangian and semigroup objectives. The Lagrangian objective uses forward-mode differentiation, which requires compatible attention kernels. The semigroup objective provides an alternative without that derivative path.

The GRPO template enables `ito_rl_feed_bm`: sampling records the Brownian increment and recomputation conditions on that recorded increment. The current likelihood implementation uses a Gaussian approximation and omits the change-of-variables log-determinant correction. It should not be interpreted as an exact normalized action density. The diagnostic `ito_feed_bm` mode is distinct and is not used for GRPO.

The runtime and model interfaces retain their upstream names to preserve compatibility with RLinf's distributed workers and OpenPI preprocessing.
