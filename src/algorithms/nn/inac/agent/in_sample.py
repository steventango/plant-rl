from functools import partial

import chex
import jax.numpy as jnp
import optax
from flax import nnx

from algorithms.nn.inac.network.network_architectures import (
    DoubleCriticDiscrete,
    DoubleCriticNetwork,
    FCNetwork,
)
from algorithms.nn.inac.network.policy_factory import (
    MLPCont,
    MLPDirichlet,
    MLPDiscrete,
    MLPMixtureDirichlet,
)


@nnx.jit
def polyak_update(new, old, step_size):
    new_params = nnx.state(new)
    old_params = nnx.state(old)
    polyak_params = optax.incremental_update(new_params, old_params, step_size)
    nnx.update(old, polyak_params)
    return old


class ActorCritic(nnx.Module):
    def __init__(
        self,
        state_dim: int,
        action_dim: int,
        hidden_units: int,
        discrete_control: bool,
        policy_type: str,
        use_layernorm: bool,
        rngs: nnx.Rngs,
    ) -> None:
        if discrete_control:
            self.pi = MLPDiscrete(
                state_dim,
                action_dim,
                [hidden_units] * 2,
                use_layernorm=use_layernorm,
                rngs=rngs,
            )
            self.beh_pi = MLPDiscrete(
                state_dim,
                action_dim,
                [hidden_units] * 2,
                use_layernorm=use_layernorm,
                rngs=rngs,
            )
            self.q = DoubleCriticDiscrete(
                state_dim,
                [hidden_units] * 2,
                action_dim,
                use_layernorm=use_layernorm,
                rngs=rngs,
            )
        else:
            # Choose policy based on policy_type
            if policy_type == "dirichlet":
                self.pi = MLPDirichlet(
                    state_dim,
                    action_dim,
                    [hidden_units] * 2,
                    offset=1.0,
                    use_layernorm=use_layernorm,
                    rngs=rngs,
                )
                self.beh_pi = MLPDirichlet(
                    state_dim,
                    action_dim,
                    [hidden_units] * 2,
                    offset=1.0,
                    use_layernorm=use_layernorm,
                    rngs=rngs,
                )
            elif policy_type == "mixture_dirichlet":
                self.pi = MLPMixtureDirichlet(
                    state_dim,
                    action_dim,
                    [hidden_units] * 2,
                    num_components=5,
                    offset=0,
                    use_layernorm=use_layernorm,
                    rngs=rngs,
                )
                self.beh_pi = MLPMixtureDirichlet(
                    state_dim,
                    action_dim,
                    [hidden_units] * 2,
                    num_components=5,
                    offset=0,
                    use_layernorm=use_layernorm,
                    rngs=rngs,
                )
            else:
                self.pi = MLPCont(
                    state_dim,
                    action_dim,
                    [hidden_units] * 2,
                    use_layernorm=use_layernorm,
                    rngs=rngs,
                )
                self.beh_pi = MLPCont(
                    state_dim,
                    action_dim,
                    [hidden_units] * 2,
                    use_layernorm=use_layernorm,
                    rngs=rngs,
                )

            self.q = DoubleCriticNetwork(
                state_dim,
                action_dim,
                [hidden_units] * 2,
                use_layernorm=use_layernorm,
                rngs=rngs,
            )
        self.value_net = FCNetwork(
            jnp.prod(state_dim),
            [hidden_units] * 2,
            1,
            use_layernorm=use_layernorm,
            rngs=rngs,
        )
        self.pi_target = nnx.clone(self.pi)
        self.q_target = nnx.clone(self.q)


@chex.dataclass
class Optimizers:
    beh_pi: nnx.Optimizer
    pi: nnx.Optimizer
    q: nnx.Optimizer
    value: nnx.Optimizer


@chex.dataclass
class Hypers:
    batch_size: int
    eps: float
    exp_threshold: float
    gamma: float
    polyak: float
    target_network_update_freq: int
    tau: float
    use_target_network: bool


@nnx.jit
def _update_beta(beh_pi, beh_pi_optimizer: nnx.Optimizer, batch):
    def loss_fn(pi):
        log_probs = pi.get_logprob(
            batch.experience.first["state"], batch.experience.first["action"]
        )
        return -log_probs.mean()

    loss, grads = nnx.value_and_grad(loss_fn)(beh_pi)
    beh_pi_optimizer.update(beh_pi, grads)
    return loss


@nnx.jit
def _update_value(
    value_net, value_optimizer: nnx.Optimizer, pi, q_target, tau, batch, rngs: nnx.Rngs
):
    def loss_fn(value_net, rngs):
        v_phi = value_net(batch.experience.first["state"]).squeeze(-1)
        actions, log_probs = pi(batch.experience.first["state"], rngs=rngs)
        min_Q, _, _ = q_target(batch.experience.first["state"], actions)
        target = min_Q - tau * log_probs
        value_loss = (0.5 * (v_phi - target) ** 2).mean()
        return value_loss, (v_phi, log_probs)

    (loss, (v_phi, log_probs)), grads = nnx.value_and_grad(loss_fn, has_aux=True)(
        value_net, rngs
    )
    value_optimizer.update(value_net, grads)
    return loss, v_phi, log_probs


@nnx.jit
def _update_q(
    q_net: nnx.Module,
    q_optimizer: nnx.Optimizer,
    pi: nnx.Module,
    q_target: nnx.Module,
    gamma: float,
    tau: float,
    batch,
    rngs: nnx.Rngs,
):
    def loss_fn(q_net, rngs):
        next_actions, log_probs = pi(batch.experience.second["state"], rngs=rngs)
        min_Q, _, _ = q_target(batch.experience.second["state"], next_actions)
        q_target_values = batch.experience.first["reward"] + gamma * (
            1 - batch.experience.first["termination"]
        ) * (min_Q - tau * log_probs)

        min_q, q1, q2 = q_net(
            batch.experience.first["state"], batch.experience.first["action"]
        )

        critic1_loss = (0.5 * (q_target_values - q1) ** 2).mean()
        critic2_loss = (0.5 * (q_target_values - q2) ** 2).mean()
        loss_q = (critic1_loss + critic2_loss) * 0.5
        return loss_q, min_q

    (loss, q_info), grads = nnx.value_and_grad(loss_fn, has_aux=True)(q_net, rngs)
    q_optimizer.update(q_net, grads)
    return loss, q_info


@nnx.jit
def _update_pi(
    pi,
    pi_optimizer: nnx.Optimizer,
    q,
    value_net,
    beh_pi,
    eps: float,
    exp_threshold: float,
    tau: float,
    batch,
):
    def loss_fn(pi):
        log_probs = pi.get_logprob(
            batch.experience.first["state"], batch.experience.first["action"]
        )
        min_Q, _, _ = q(
            batch.experience.first["state"], batch.experience.first["action"]
        )
        value = value_net(batch.experience.first["state"]).squeeze(-1)
        beh_log_prob = beh_pi.get_logprob(
            batch.experience.first["state"], batch.experience.first["action"]
        )

        clipped = jnp.clip(
            jnp.exp((min_Q - value) / tau - beh_log_prob),
            eps,
            exp_threshold,
        )
        pi_loss = -(clipped * log_probs).mean()
        return pi_loss

    loss, grads = nnx.value_and_grad(loss_fn)(pi)
    pi_optimizer.update(pi, grads)
    return loss


@partial(nnx.jit, static_argnums=(2,))
def _policy(pi, o, deterministic, rngs):
    a, _ = pi(o, deterministic=deterministic, rngs=rngs)
    return a
