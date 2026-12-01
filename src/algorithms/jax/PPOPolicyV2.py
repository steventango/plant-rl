"""E25/P1 PPO agents on the mbrl_v2 stack (see scripts/sync_mbrl_v2.py).

The checkpoint directory carries ``train_config.json``, written by
model-uncertainty-exploration's main.py, with the resolved model / PPO /
model-env config of the run. Both agents build their networks from it rather
than from hand-kept defaults, so the deployed policy and the nightly retrain
match what was trained:

    <checkpoint_path>/
        train_config.json
        model/                      ENN world model (orbax)
        ppo_eval/{network,obs_norm} exploit head
        ppo_explore/{network,obs_norm}
"""

import json
import logging
import os
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import orbax.checkpoint as ocp
from flax import nnx

from algorithms.jax.AdaptivePPOPolicy import AdaptivePPOPolicy, _unstack
from algorithms.jax.mbrl import hparams
from algorithms.jax.mbrl_v2 import chunked
from algorithms.jax.mbrl_v2.enn import _make_batched_model, _train_model
from algorithms.jax.mbrl_v2.model_env import ModelEnvironment, reset_weights
from algorithms.jax.mbrl_v2.networks import ActorCritic
from algorithms.jax.mbrl_v2.normalization import NormalizeVecObs
from algorithms.jax.mbrl_v2.plant_env import PlantEnv, PlantEnvParams
from algorithms.jax.mbrl_v2.ppo import Transition, make_train_state
from algorithms.jax.mbrl_v2.world_model import head_out_features
from algorithms.jax.mbrl_v2.wrappers import ClipAction, LogWrapper, VecEnv
from algorithms.jax.PPOPolicy import _CPU, PPOPolicy

logger = logging.getLogger("plant_rl.PPOPolicyV2")


def load_train_config(checkpoint_path: str) -> dict:
    path = os.path.join(os.path.abspath(checkpoint_path), "train_config.json")
    with open(path) as f:
        return json.load(f)


def restore_policy_v2(
    checkpoint_path: str, policy_dir: str, obs_dim: int, action_dim: int, seed: int
) -> tuple[ActorCritic, NormalizeVecObs]:
    """Restore a PPO head built exactly as main.py's make_train_state builds it."""
    ppo = load_train_config(checkpoint_path)["ppo"]
    root = os.path.abspath(checkpoint_path)
    with jax.default_device(_CPU):
        network = ActorCritic(
            obs_dim,
            action_dim,
            ppo["HIDDEN_DIM"],
            activation=ppo["ACTIVATION"],
            use_layer_norm=ppo["USE_LAYER_NORM"],
            num_layers=ppo["NUM_LAYERS"],
            rngs=nnx.Rngs(seed),
        )
        # clip is a static attribute, not checkpointed state: it must come from
        # the training config or normalize() silently stops clipping.
        obs_norm = NormalizeVecObs(jnp.zeros(obs_dim), clip=ppo["CLIP_OBS"])
        checkpointer = ocp.StandardCheckpointer()
        for module, name in ((network, "network"), (obs_norm, "obs_norm")):
            _, state = nnx.split(module)
            state = checkpointer.restore(
                os.path.join(root, policy_dir, name), target=state
            )
            nnx.update(module, state)
    return network, obs_norm


class PPOPolicyV2(PPOPolicy):
    """PPOPolicy for checkpoints from the current training code (E25/P1+).

    Same params as PPOPolicy; hidden_dim / activation are ignored in favour of
    the checkpoint's train_config.json.
    """

    def _restore_policy(
        self, checkpoint_path, policy_dir, obs_dim, action_dim, _hidden, _act, seed
    ):
        return restore_policy_v2(
            checkpoint_path, policy_dir, obs_dim, action_dim, seed
        )


class AdaptivePPOPolicyV2(AdaptivePPOPolicy):
    """AdaptivePPOPolicy for checkpoints from the current training code.

    The nightly cycle is AdaptivePPOPolicy's (state machine, slicing, deadline,
    per-plant collection, archiving, checkpointing); only the training stack
    differs. Everything that shapes the retrain -- ENN architecture and head,
    weight decay, PPO network and normalisation, model-env prediction mode,
    bonus, reset source and the explore head's alpha / beta -- comes from the
    checkpoint's train_config.json, as main.py ran it offline.
    """

    def __init__(
        self, observations: Any, actions: Any, params: dict, collector: Any, seed: int
    ):
        self._train_config = load_train_config(params["checkpoint_path"])
        # "mbrl" overrides (case-insensitive keys) merge over the trained config,
        # as AdaptivePPOPolicy's do over its defaults. Tests use them to shrink
        # the budgets; deployments should leave them out. Resolved before
        # super().__init__, which builds the model through _build_model.
        mbrl_params = params.get("mbrl", {})
        self._v2_model_config = hparams.merged(
            self._train_config["model"], mbrl_params.get("model")
        )
        self._v2_ppo_config = chunked.derive_config(
            hparams.merged(self._train_config["ppo"], mbrl_params.get("ppo"))
        )
        super().__init__(observations, actions, params, collector, seed)
        run = self._train_config["run"]
        if run.get("reward_mode") not in (None, self._reward_mode):
            raise ValueError(
                f"config reward_mode {self._reward_mode!r} but the checkpoint was "
                f"trained with {run['reward_mode']!r}"
            )
        if int(run["dyn_dim"]) != self._dyn_dim:
            raise ValueError(
                f"checkpoint dyn_dim {run['dyn_dim']} != buffer dyn_dim {self._dyn_dim}"
            )
        self._ppo_config = self._v2_ppo_config
        self._enn_config = self._v2_model_config
        self._chunk_updates = mbrl_params.get("chunk_updates", 8)
        if self._ppo_config["NUM_UPDATES"] % self._chunk_updates:
            raise ValueError(
                f"chunk_updates {self._chunk_updates} must divide NUM_UPDATES "
                f"{self._ppo_config['NUM_UPDATES']} or the retrain overshoots it"
            )

    def _restore_policy(
        self, checkpoint_path, policy_dir, obs_dim, action_dim, _hidden, _act, seed
    ):
        return restore_policy_v2(
            checkpoint_path, policy_dir, obs_dim, action_dim, seed
        )

    # --- world model -------------------------------------------------------

    def _build_model(self, key: jax.Array):
        """Fresh (model, optimizer, metrics) exactly as main.py builds them."""
        cfg = self._v2_model_config
        head = cfg.get("HEAD", "deterministic")
        action_dim = int(self._buffer_action.shape[1])
        out_features = head_out_features(head, self._dyn_dim, False)
        models, (optimizer, metrics) = _make_batched_model(
            cfg,
            self._obs_dim + action_dim,
            self._obs_dim,
            out_features,
            None,
            jax.random.split(key, 1),
            predict_reward_terminated=False,
            head=head,
            dyn_dim=self._dyn_dim,
        )
        # Unstack the three together: the optimizer holds a reference to the
        # model, which a separate split per object would break.
        return _unstack((models, optimizer, metrics), 0)

    def _restore_model(self, checkpoint_path: str) -> None:
        model, _, _ = self._build_model(jax.random.PRNGKey(self.seed))
        graphdef, state = nnx.split(model)
        state = ocp.StandardCheckpointer().restore(
            os.path.join(os.path.abspath(checkpoint_path), "model"), target=state
        )
        self._model = nnx.merge(graphdef, state)

    def _dataset(self) -> Transition:
        zeros = jnp.zeros(self._buffer_obs.shape[0])
        obs = jnp.asarray(self._buffer_obs)
        action = jnp.asarray(self._buffer_action)
        reward = jnp.asarray(self._buffer_reward)
        return Transition(
            terminated=jnp.asarray(self._buffer_terminated),
            truncated=jnp.asarray(self._buffer_truncated),
            action=action,
            value=zeros,
            next_value=zeros,
            reward=reward,
            log_prob=zeros,
            obs=obs,
            info={
                "final_observation": jnp.asarray(self._buffer_next_obs),
                "dyn_target": jnp.asarray(self._buffer_dyn_target),
            },
            raw_obs=obs,
            raw_action=action,
            raw_reward=reward,
        )

    # --- nightly cycle -----------------------------------------------------

    def _setup_retrain(self, now) -> None:
        logger.debug(
            "Starting nightly retrain (%s, %d transitions: %d offline + %d online)",
            self._reward_mode,
            self._pointer,
            self._offline_count,
            self._pointer - self._offline_count,
        )
        with jax.default_device(_CPU):
            base_key = jax.random.fold_in(
                jax.random.PRNGKey(self.seed), now.date().toordinal()
            )
            model_key, ppo_key, train_key, build_key = jax.random.split(base_key, 4)
            # Warm start: a fresh optimizer (as main.py's model_train_state at
            # its first update) over the current model's parameters.
            model, optimizer, metrics = self._build_model(build_key)
            nnx.update(model, nnx.state(self._model))
            self._model = model
            self._retrain = {
                "dataset": self._dataset(),
                "optimizer": optimizer,
                "metrics": metrics,
                "rngs": nnx.Rngs(model_key),
                "model_steps_done": 0,
                "ppo_key": ppo_key,
                "train_key": train_key,
                "updates_done": 0,
            }
        self._phase = "model"

    def _model_slice(self) -> None:
        assert self._retrain is not None
        r = self._retrain
        total = int(self._enn_config["UPDATE_STEPS"])
        steps = min(self._model_steps_per_slice, total - r["model_steps_done"])
        minibatch_size = min(self._pointer, int(self._enn_config["MINIBATCH_SIZE"]))
        history = _train_model(
            self._model,
            r["optimizer"],
            r["metrics"],
            r["dataset"],
            steps,
            self._pointer,
            minibatch_size,
            r["rngs"],
        )
        r["model_steps_done"] += steps
        if r["model_steps_done"] >= total:
            loss = float(np.asarray(history["loss"])[-1])
            logger.debug("Model update done (%d steps, loss %.5f)", total, loss)
            self._setup_ppo()

    def _setup_ppo(self) -> None:
        assert self._retrain is not None
        r = self._retrain
        menv = self._train_config["model_env"]
        env = PlantEnv(
            int(self._buffer_action.shape[1]),
            reward_mode=self._reward_mode,
            include_time=self._obs_dim == 2,
            ctl_growth=jnp.asarray(self._ctl_growth),
            ctl_energy=jnp.asarray(self._ctl_energy),
            dyn_dim=self._dyn_dim,
        )
        if env.obs_dim != self._obs_dim:
            raise ValueError(
                f"retrain env obs_dim {env.obs_dim} != agent obs_dim {self._obs_dim}"
            )
        env_params = PlantEnvParams(
            area_min=self._area_min,
            area_max=self._area_max,
            act_low=jnp.asarray(self._act_low),
            act_high=jnp.asarray(self._act_high),
            max_steps_in_episode=self._max_ep_len,
        )
        # main.py hands ModelEnvironment env params with a leading seed axis and
        # works on default_params.unbatched(); mirror that with a seed axis of 1.
        seeded_env_params = jax.tree_util.tree_map(
            lambda x: jnp.asarray(x)[None], env_params
        )
        model_env = VecEnv(
            ClipAction(
                LogWrapper(
                    ModelEnvironment(
                        env,
                        seeded_env_params,  # pyright: ignore[reportArgumentType]
                        prediction_mode=menv["prediction_mode"],
                        explore_bonus=menv["explore_bonus"],
                        oracle_reward_terminated=True,
                        reset_source=menv["reset_source"],
                        max_steps_in_episode=menv["rollout_length"],
                        uncertainty_threshold=menv["uncertainty_threshold"],
                    )
                )
            )
        )
        dataset = r["dataset"]
        model_env_params = model_env.default_params.unbatched().replace(
            model=self._model,
            alpha=jnp.float32(menv["alpha"]),
            beta=jnp.float32(menv["beta"]),
            init_obs=dataset.obs,
            init_weights=reset_weights(
                dataset.terminated,
                dataset.truncated,
                self._pointer,
                menv["reset_source"],
            ),
        )
        train_state = make_train_state(
            self._ppo_config, model_env, model_env_params, nnx.Rngs(params=r["ppo_key"])
        )
        r["model_env_params"] = model_env_params
        r["runner_state"] = chunked.make_train_init(model_env, self._ppo_config)(
            train_state, model_env_params, r["train_key"]
        )
        r["train_chunk"] = nnx.jit(
            chunked.make_train_chunk(model_env, self._ppo_config, self._chunk_updates)
        )
        self._phase = "ppo"

    def _ppo_slice(self) -> None:
        assert self._retrain is not None
        r = self._retrain
        r["runner_state"] = r["train_chunk"](r["runner_state"], r["model_env_params"])
        r["updates_done"] += self._chunk_updates
        if r["updates_done"] >= self._ppo_config["NUM_UPDATES"]:
            self._phase = "swap"

    def _swap(self) -> None:
        # The retrained head acts through normalize(); put it in eval mode so a
        # direct __call__ could never update the running statistics either.
        assert self._retrain is not None
        self._retrain["runner_state"][0][2].eval()
        super()._swap()
