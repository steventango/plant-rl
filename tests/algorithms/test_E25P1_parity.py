"""Config, parity and retrain tests for the E25/P1 deployment agents.

E25/P1 moves to the current training code (Gaussian-head ENN + EIG bonus,
vendored as ``algorithms.jax.mbrl_v2``) on plant-data v31 (E18+E21-E24):

    Z1  PPOPolicyV2          standard (absolute) reward, exploit
    Z2  PPOPolicyV2          differential reward, exploit
    Z3  AdaptivePPOPolicyV2  standard, pure-bonus explore, Gaussian head
    Z4  AdaptivePPOPolicyV2  differential, pure-bonus explore, DETERMINISTIC head
    Z5  PPOPolicyV2          gated reward on the mean Z11 curve, exploit
    Z11 ConstantAgent        constant white (the differential reference)

Golden values: tests/test_data/E25P1/golden_actions.json, dumped by
model-uncertainty-exploration scripts/dump_golden_actions.py --experiment E25.
Checkpoints are staged (gitignored) under checkpoints/E25/P1 -- run
experiments/online/E25/P1/ship_checkpoints.sh first.
"""

import datetime as _datetime
import json
from pathlib import Path
from typing import TypeVar

import numpy as np
import pandas as pd
import pytest

from algorithms.jax.PPOPolicy import PPOPolicy
from algorithms.jax.PPOPolicyV2 import (
    AdaptivePPOPolicyV2,
    PPOPolicyV2,
    load_train_config,
)
from algorithms.registry import getAgent
from experiment.ExperimentModel import load as load_experiment

ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = ROOT / "checkpoints" / "E25" / "P1"
CONFIG_DIR = ROOT / "experiments" / "online" / "E25" / "P1"
GOLDEN_PATH = ROOT / "tests" / "test_data" / "E25P1" / "golden_actions.json"

pytestmark = pytest.mark.skipif(
    not CKPT_ROOT.exists(),
    reason="E25/P1 checkpoints not staged; run "
    "experiments/online/E25/P1/ship_checkpoints.sh",
)

# zone -> (checkpoint dir, head, agent class, trained reward mode, model head)
ZONES = {
    "Z1": ("standard", "ppo_eval", PPOPolicyV2, "analytic", "gaussian"),
    "Z2": ("differential", "ppo_eval", PPOPolicyV2, "analytic_diff", "gaussian"),
    "Z3": ("standard", "ppo_explore", AdaptivePPOPolicyV2, "analytic", "gaussian"),
    "Z4": (
        "det_differential",
        "ppo_explore",
        AdaptivePPOPolicyV2,
        "analytic_diff",
        "deterministic",
    ),
    "Z5": ("gated", "ppo_eval", PPOPolicyV2, "masked_log_z11mean", "gaussian"),
}
ADAPTIVE = ("Z3", "Z4")
CKPT_NAMES = ("det_differential", "differential", "standard", "gated")
ATOL = 1e-4
# Retrain budgets small enough for a unit test; production uses train_config.
SMALL_BUDGET = {
    "model": {"update_steps": 40},
    "model_steps_per_slice": 20,
    "ppo": {"num_envs": 64, "total_timesteps": 64 * 10 * 4},
    "chunk_updates": 2,
}


def golden() -> dict:
    return json.loads(GOLDEN_PATH.read_text())


def raw_params(zone: str) -> dict:
    return json.loads((CONFIG_DIR / f"{zone}.json").read_text())["metaParameters"]


def _ckpt_dir(params: dict) -> str:
    for name in CKPT_NAMES:
        if f"/{name}/" in params["checkpoint_path"]:
            return name
    raise AssertionError(f"unrecognised checkpoint_path {params['checkpoint_path']!r}")


def zone_params(zone: str) -> dict:
    params = raw_params(zone)
    name = _ckpt_dir(params)
    params["checkpoint_path"] = str(CKPT_ROOT / name / "checkpoint")
    if "dataset_npz" in params:
        params["dataset_npz"] = str(CKPT_ROOT / name / "offline_transitions.npz")
    # Never let a test retrain archive into the live /data/plant-rl tree: it
    # would collide with (and suppress) that night's genuine archive.
    params.pop("retrain_archive_dir", None)
    return params


AgentT = TypeVar("AgentT", bound=PPOPolicy)


def make_agent(zone: str, seed: int = 0, **overrides) -> PPOPolicy:
    cls = ZONES[zone][2]
    return cls((1,), 1, {**zone_params(zone), **overrides}, None, seed)


def plant_extra(areas, ids=None) -> dict:
    ids = list(range(len(areas))) if ids is None else ids
    return {"df": pd.DataFrame({"pot_id": ids, "clean_area": list(areas)})}


def grid_actions(agent, grid) -> list[float]:
    actions = []
    for obs in grid:
        agent._day = int(obs[1])
        actions.append(agent._select_action(np.asarray(obs[:1], dtype=np.float32)))
    return actions


class _FrozenDate(_datetime.datetime):
    ordinal = 0

    @classmethod
    def now(cls, tz=None):
        d = _datetime.date.fromordinal(cls.ordinal)
        return _datetime.datetime(d.year, d.month, d.day, 9, 0, tzinfo=tz)


@pytest.fixture
def frozen_date(monkeypatch):
    def freeze(ordinal: int):
        _FrozenDate.ordinal = ordinal
        monkeypatch.setattr("algorithms.jax.PPOPolicy.datetime", _FrozenDate)

    return freeze


class TestConfigs:
    @pytest.mark.parametrize("zone", sorted(ZONES))
    def test_matches_ops_conventions(self, zone):
        p = raw_params(zone)
        assert (p["action_min"], p["action_max"]) == (0.4, 1.3)
        assert p["action_timestep"] == 720
        assert p["environment"]["observation"] == "log_area"
        assert p["environment"]["action"] == "intensity"
        assert p["environment"]["zone"] == f"alliance-zone0{zone[1]}"
        assert p["obs_dim"] == 2, "every arm carries the day"

    @pytest.mark.parametrize("zone", sorted(ZONES))
    def test_real_loader_resolves_the_v2_agent(self, zone):
        """V2 names must not fall through to the old PPOPolicy prefix rules.

        "PPOPolicyV2_1".startswith("PPOPolicy") is True, so registry order is all
        that stops a V2 checkpoint loading into the old network layout.
        """
        exp = load_experiment(str(CONFIG_DIR / f"{zone}.json"))
        assert exp.numPermutations() == 1
        assert getAgent(exp.agent) is ZONES[zone][2]

    @pytest.mark.parametrize("zone", sorted(ZONES))
    def test_head_selection_matches_the_role(self, zone):
        p = raw_params(zone)
        name, head, *_ = ZONES[zone]
        assert _ckpt_dir(p) == name
        assert p["policy"] == ("eval" if head == "ppo_eval" else "explore")
        assert p["action_selection"] == ("mean" if head == "ppo_eval" else "sample")
        assert ("reward_mode" in p) == (zone in ADAPTIVE)
        assert ("dataset_npz" in p) == (zone in ADAPTIVE)

    @pytest.mark.parametrize("zone", ADAPTIVE)
    def test_archive_dir_is_keyed_by_agent_and_zone(self, zone):
        exp = json.loads((CONFIG_DIR / f"{zone}.json").read_text())
        p = exp["metaParameters"]
        assert p["retrain_archive_dir"] == (
            f"/data/plant-rl/online/E25/P1/{exp['agent']}/"
            f"{p['environment']['zone']}/retrain_archive"
        )

    def test_z11_is_the_constant_white_control(self):
        cfg = json.loads((CONFIG_DIR / "Constant11.json").read_text())
        assert cfg["agent"].startswith("Constant")
        m = cfg["metaParameters"]
        assert m["constant_action"] == 1.0
        assert m["environment"]["zone"] == "alliance-zone11"
        assert m["flash_photography"] is True and m["enforce_night"] is True
        assert m["environment"].get("enable_cv_pipeline") is True

    def test_z11_continues_its_p0_policy(self):
        a = json.loads((CONFIG_DIR / "Constant11.json").read_text())
        b = json.loads((CONFIG_DIR.parent / "P0" / "Constant11.json").read_text())
        assert a["metaParameters"]["environment"].pop("enable_cv_pipeline") is True
        assert b["metaParameters"]["environment"].pop("enable_cv_pipeline") is False
        assert a == b


class TestStagedCheckpoints:
    @pytest.mark.parametrize("zone", sorted(ZONES))
    def test_train_config_matches_the_zone_design(self, zone):
        name, _, _, mode, head = ZONES[zone]
        cfg = load_train_config(str(CKPT_ROOT / name / "checkpoint"))
        assert cfg["run"]["reward_mode"] == mode
        assert cfg["run"]["obs_includes_time"] is True
        assert cfg["run"]["dyn_dim"] == 1, "the day is set by the env, not predicted"
        assert cfg["model"]["HEAD"] == head
        assert cfg["ppo"]["GAMMA"] == 0.8
        # The explore head is pure bonus: alpha 0 (no reward), beta 1, EIG.
        menv = cfg["model_env"]
        assert (menv["alpha"], menv["beta"]) == (0.0, 1.0)
        assert menv["explore_bonus"] == "eig"

    @pytest.mark.parametrize("zone", ADAPTIVE)
    def test_buffer_matches_the_policy_and_the_data(self, zone):
        name = ZONES[zone][0]
        npz = np.load(CKPT_ROOT / name / "offline_transitions.npz")
        assert npz["obs"].shape[1] == 2
        assert 0.38 <= float(npz["act_low"][0]) <= 0.4
        assert 1.29 <= float(npz["act_high"][0]) <= 1.3
        assert npz["dyn_target"].shape[1] == 1
        assert npz["ctl_growth"].shape == npz["ctl_energy"].shape == (15,)
        assert str(npz["reward_mode"]) == ZONES[zone][3]
        # The buffer embeds the run's config: it must be the shipped checkpoint's.
        embedded = json.loads(str(npz["train_config_json"]))
        assert embedded == load_train_config(str(CKPT_ROOT / name / "checkpoint"))

    def test_only_the_adaptive_arms_ship_a_buffer(self):
        adaptive = {ZONES[z][0] for z in ADAPTIVE}
        for name in CKPT_NAMES:
            npz = CKPT_ROOT / name / "offline_transitions.npz"
            assert npz.exists() == (name in adaptive), name


class TestGoldenParity:
    @pytest.mark.parametrize("zone", sorted(ZONES))
    def test_mean_actions_match_golden(self, zone):
        g = golden()
        name, head, *_ = ZONES[zone]
        agent = make_agent(zone, action_selection="mean")
        actions = grid_actions(agent, g[name]["grid"])
        np.testing.assert_allclose(actions, g[name][head]["mean_actions"], atol=ATOL)

    @pytest.mark.parametrize("zone", ADAPTIVE)
    def test_sampled_actions_match_golden(self, zone, frozen_date):
        """The deployed explore arms sample; the key comes from the local date."""
        g = golden()
        name, head, *_ = ZONES[zone]
        agent = make_agent(zone)
        for ordinal in g["day_ordinals"]:
            frozen_date(ordinal)
            actions = grid_actions(agent, g[name]["grid"])
            np.testing.assert_allclose(
                actions, g[name][head]["sampled_actions"][str(ordinal)], atol=ATOL
            )

    @pytest.mark.parametrize("zone", sorted(ZONES))
    def test_actions_stay_inside_ops_bounds(self, zone):
        g = golden()
        agent = make_agent(zone, action_selection="mean")
        actions = np.asarray(grid_actions(agent, g[ZONES[zone][0]]["grid"]))
        assert np.all(actions >= 0.4) and np.all(actions <= 1.3)


class TestNightlyRetrain:
    @pytest.mark.parametrize("zone", ADAPTIVE)
    def test_retrain_completes_and_swaps(self, zone):
        """plan() swallows exceptions and still returns to "idle"; only the swap
        counter proves a retrain actually ran on the mbrl_v2 stack."""
        agent = make_agent(zone, retrain_after_hour=0, mbrl=SMALL_BUDGET)
        areas0 = np.full(20, 12.0)
        agent.start(np.array([0.5], dtype=np.float32), plant_extra(areas0))
        agent.step(0.0, np.array([0.55], dtype=np.float32), plant_extra(areas0 * 1.05))
        assert agent._pointer == agent._offline_count + 20
        before = np.asarray(agent._network.actor.mlp.out.kernel[...]).copy()

        phases = []
        for _ in range(100):
            agent.plan()
            phases.append(agent._phase)
            if phases[-1] == "idle" and len(phases) > 1:
                break
        assert "model" in phases and "ppo" in phases
        assert agent._phase == "idle" and agent._retrain is None
        assert agent._retrain_count == 1
        after = np.asarray(agent._network.actor.mlp.out.kernel[...])
        assert not np.allclose(before, after), "the swapped-in policy is new"

        action, _ = agent.step(
            0.0, np.array([0.6], dtype=np.float32), plant_extra(areas0 * 1.1)
        )
        assert 0.4 <= action <= 1.3

    @pytest.mark.parametrize("zone", ADAPTIVE)
    def test_retrain_builds_the_trained_head(self, zone):
        agent = make_agent(zone, retrain_after_hour=0, mbrl=SMALL_BUDGET)
        assert agent._model.head == ZONES[zone][4]
        assert agent._enn_config["UPDATE_STEPS"] == 40, "test overrides apply"
        cfg = load_train_config(zone_params(zone)["checkpoint_path"])
        assert agent._enn_config["HIDDEN_DIM"] == cfg["model"]["HIDDEN_DIM"]

    def test_restored_model_matches_the_checkpoint(self):
        """Restore must load the trained weights, not keep the fresh init."""
        a = make_agent("Z3", seed=0)
        b = make_agent("Z3", seed=1)
        x = np.asarray([0.0, 3.0, 0.8], dtype=np.float32)
        ya = np.asarray(a._model.predict_mean(a._model.normalize_input(x)))
        yb = np.asarray(b._model.predict_mean(b._model.normalize_input(x)))
        np.testing.assert_allclose(ya, yb, atol=1e-6)

    def test_online_rows_get_the_differential_target(self):
        agent = make_agent("Z4")
        areas0 = np.full(20, 12.0)
        agent.start(np.array([0.5], dtype=np.float32), plant_extra(areas0))
        agent.step(0.0, np.array([0.55], dtype=np.float32), plant_extra(areas0 * 1.05))
        n, p = agent._offline_count, agent._pointer
        rows = agent._buffer_dyn_target[n:p]
        assert rows.shape == (20, 1) and np.all(np.isfinite(rows))
        growth = agent._buffer_next_obs[n:p, 0] - agent._buffer_obs[n:p, 0]
        assert not np.allclose(rows[:, 0], growth, atol=1e-3)

    def test_online_rows_get_the_growth_target(self):
        agent = make_agent("Z3")
        areas0 = np.full(20, 12.0)
        agent.start(np.array([0.5], dtype=np.float32), plant_extra(areas0))
        agent.step(0.0, np.array([0.55], dtype=np.float32), plant_extra(areas0 * 1.05))
        n, p = agent._offline_count, agent._pointer
        growth = agent._buffer_next_obs[n:p, 0] - agent._buffer_obs[n:p, 0]
        np.testing.assert_allclose(agent._buffer_dyn_target[n:p, 0], growth, atol=1e-6)

    @pytest.mark.parametrize("zone", ADAPTIVE)
    def test_checkpoint_roundtrip_after_a_retrain(self, zone):
        agent = make_agent(zone, retrain_after_hour=0, mbrl=SMALL_BUDGET)
        areas0 = np.full(20, 12.0)
        agent.start(np.array([0.5], dtype=np.float32), plant_extra(areas0))
        agent.step(0.0, np.array([0.55], dtype=np.float32), plant_extra(areas0 * 1.05))
        for _ in range(100):
            agent.plan()
            if agent._retrain_count:
                break
        obs = np.asarray([0.3], dtype=np.float32)
        agent._day = 3
        expected = agent._policy_action(agent._assemble_obs(obs))

        state = agent.__getstate__()
        restored = make_agent(zone, retrain_after_hour=0, mbrl=SMALL_BUDGET)
        restored.__setstate__(state)
        restored._day = 3
        assert restored._retrain_count == 1
        assert restored._policy_action(restored._assemble_obs(obs)) == pytest.approx(
            expected, abs=1e-6
        )
