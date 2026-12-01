"""Run the E25/P1 Z1-Z5 + Z11 deploy configs through the same Problem + Env +
RLGlue path that main_real uses, but against the mock chamber (no wandb, no
hardware, no checkpointing) — purely as a pre-deploy smoke test.

We:
  1. Load each deploy JSON via `ExperimentModel` (same loader main_real uses).
  2. Swap the environment to the mock backend replaying a real 14-day chunk of
     E17 data from `/data/plant-rl/offline/v27/mixed-v27.parquet`, keeping the
     configs' own `log_area` observation and `intensity` action specs.
  3. Point `checkpoint_path` / `dataset_npz` at the locally staged
     `checkpoints/E25/P1` tree (run ship_checkpoints.sh first) and push
     `retrain_after_hour` out of range so AdaptivePPOPolicyV2's nightly retrain
     stays quiescent (the retrain path is covered by
     tests/algorithms/test_E25P1_parity.py).
  4. Drive `AsyncRLGlue` and render one PDF per zone showing the action
     channels over wall-clock time — the sequence that would reach the lightbar.

Run:
    python experiments/online/E25/P1/test_via_main_real.py
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import tempfile
import types
from datetime import timedelta
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# Repo paths --------------------------------------------------------------
REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

# Disable wandb so the loader doesn't try to start a run.
os.environ.setdefault("WANDB_MODE", "disabled")
os.environ.setdefault("WANDB_DISABLED", "true")

from experiment.ExperimentModel import ExperimentModel  # noqa: E402  (after sys.path edit)
from problems.registry import getProblem  # noqa: E402
from utils.constants import BALANCED_ACTION_100  # noqa: E402
from utils.RlGlue.rl_glue import AsyncRLGlue  # noqa: E402

HERE = Path(__file__).parent
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)

CKPT_ROOT = REPO_ROOT / "checkpoints" / "E25" / "P1"

MOCK_DATASET = Path("/data/plant-rl/offline/v27/mixed-v27.parquet")
MOCK_EXPERIMENT = 17
MOCK_ZONE_ID = 1  # only used for filtering the mock dataset

CONFIGS = [
    ("Z1 standard exploit", HERE / "Z1.json"),
    ("Z2 differential exploit", HERE / "Z2.json"),
    ("Z3 standard explore (adaptive, Gaussian)", HERE / "Z3.json"),
    ("Z4 differential explore (adaptive, deterministic)", HERE / "Z4.json"),
    ("Z5 gated mean-Z11 exploit", HERE / "Z5.json"),
    ("Z11 constant white (control)", HERE / "Constant11.json"),
]

CHANNEL_NAMES = ["blue", "cool_white", "warm_white", "orange_red", "red", "far_red"]
CHANNEL_COLORS = [
    "tab:blue",
    "tab:cyan",
    "goldenrod",
    "tab:orange",
    "tab:red",
    "tab:brown",
]

# Simulate the full 14-day deploy window at 1-min env-step granularity. The
# flash is a 1-min event (wrapper checks `minute == 59`), so coarser sim
# steps would *miss* the flash entirely - 1-min ticks match the real
# chamber. 14 days = 20160 env steps per zone.
SIM_STEP_MIN = 1
SIM_DAYS = 14
N_STEPS = SIM_DAYS * 24 * 60 // SIM_STEP_MIN


def _mocktest_exp(src_path: Path) -> ExperimentModel:
    """Load the deploy JSON, swap to the mock backend, retarget the checkpoint
    paths at the locally staged tree, and return an in-memory ExperimentModel."""
    d = json.loads(src_path.read_text())
    d["problem"] = "PlantGrowthChamber"
    d["total_steps"] = N_STEPS
    meta = d["metaParameters"]
    env = meta["environment"]
    env["backend"] = "mock"
    env["dataset_path"] = str(MOCK_DATASET)
    env["experiment"] = MOCK_EXPERIMENT
    env["zone_id"] = MOCK_ZONE_ID
    env["mock_area"] = True

    # Z11 is a ConstantAgent: no checkpoint to retarget.
    if "checkpoint_path" in meta:
        name = next(
            n
            for n in ("det_differential", "differential", "standard", "gated")
            if f"/{n}/" in meta["checkpoint_path"]
        )
        meta["checkpoint_path"] = str(CKPT_ROOT / name / "checkpoint")
        if "dataset_npz" in meta:
            meta["dataset_npz"] = str(CKPT_ROOT / name / "offline_transitions.npz")
        meta["retrain_after_hour"] = 25  # never fires in the mock run
        meta.pop("retrain_archive_dir", None)
    return ExperimentModel(d, str(src_path))


def _promote_to_six_channel(a_raw) -> np.ndarray:
    """Mirror intensity action spec scalar -> 6-channel scaling.

    The PPO agents emit scalar s; the env multiplies by BALANCED_ACTION_100.
    Wrapper-enforced (night/flash) actions are already 6-vectors and pass
    through unchanged.
    """
    arr = np.asarray(a_raw, dtype=float)
    if arr.shape == (6,):
        return arr
    if arr.ndim == 0 or arr.size == 1:
        return float(arr.ravel()[0] if arr.size == 1 else arr) * BALANCED_ACTION_100
    raise ValueError(f"unexpected action shape {arr.shape!r}")


async def _run_one(label: str, src_path: Path):
    print(f"  running {label} via main_real path...")
    exp = _mocktest_exp(src_path)
    Problem = getProblem(exp.problem)
    problem = Problem(exp, 0, None)
    env = problem.getEnvironment()
    agent = problem.getAgent()

    # Make the mock env tick at SIM_STEP_MIN granularity instead of jumping
    # to the next dataset record (calendar days apart). Plant data goes stale
    # across the tick - we're testing action emission, not plant dynamics.
    env.duration = timedelta(minutes=SIM_STEP_MIN)

    async def _fast_sleep_until(self, wake_time):  # type: ignore[no-untyped-def]
        self.current_time = wake_time

    env.sleep_until = types.MethodType(_fast_sleep_until, env)

    with tempfile.TemporaryDirectory() as save_dir:
        dataset_path = Path(save_dir)
        env.set_dataset_path(dataset_path)
        glue = AsyncRLGlue(agent, env, dataset_path, images_save_keys=None)

        t_secs, actions = [], []
        interaction = await glue.start()
        t_secs.append(env.time.timestamp())
        actions.append(_promote_to_six_channel(interaction.a))
        for _ in range(N_STEPS - 1):
            interaction = await glue.step()
            a = _promote_to_six_channel(interaction.a)
            if not np.all(np.isfinite(a)):
                # Mock dataset has run out of valid samples; stop cleanly.
                break
            t_secs.append(env.time.timestamp())
            actions.append(a)

    return {
        "t_secs": np.array(t_secs),
        "actions": np.stack(actions),
    }


def _plot(label: str, data: dict):
    actions = data["actions"]  # already normalised to 6-channel by _run_one
    t_hours = (data["t_secs"] - data["t_secs"][0]) / 3600.0

    fig, ax = plt.subplots(figsize=(10, 5))
    for i, (name, color) in enumerate(zip(CHANNEL_NAMES, CHANNEL_COLORS, strict=False)):
        if actions[:, i].max() < 1e-6:
            continue
        ax.plot(
            t_hours,
            actions[:, i],
            color=color,
            marker="o",
            markersize=4,
            linewidth=1.2,
            label=name,
        )
    ax.set_xlabel("hours from first step  (env tick = " + str(SIM_STEP_MIN) + " min)")
    ax.set_ylabel("per-channel PPFD (µmol m⁻² s⁻¹)")
    ax.set_title(
        f"{label} — actions emitted via main_real path "
        f"({SIM_DAYS} sim-days at {SIM_STEP_MIN}-min env steps, {N_STEPS} total)"
    )
    ax.grid(alpha=0.3)
    ax.legend(loc="best", fontsize=9, ncol=2)
    fig.tight_layout()
    out = FIG_DIR / f"actions_via_main_real_{label.split()[0].lower()}.pdf"
    fig.savefig(out)
    plt.close(fig)
    print(f"    -> {out.name}")


async def _main():
    results = {}
    for label, src in CONFIGS:
        results[label] = await _run_one(label, src)
    print("\nRendering action-over-time PDFs...")
    for label, data in results.items():
        _plot(label, data)

    print("\nPer-step action summary (PPFD totals over first 5 channels):")
    for label, data in results.items():
        actions = data["actions"]
        ppfd = actions[:, :5].sum(axis=1)
        lights_on = ppfd > 0.5
        print(
            f"  {label}: lights_on fraction = {lights_on.mean():.2%}; "
            f"min/max lights-on PPFD = {ppfd[lights_on].min():.1f}/{ppfd[lights_on].max():.1f}; "
            f"unique daytime PPFD levels ≈ {sorted({round(float(x)) for x in ppfd[lights_on]})}"
        )


if __name__ == "__main__":
    asyncio.run(_main())
