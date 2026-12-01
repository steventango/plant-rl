"""Time a production-budget nightly retrain of the E25/P1 adaptive arms on CPU.

The mbrl_v2 ENN (200x4 silu) is much larger than the E20-E23 one (64-wide),
so this checks two budgets on the deploy path, with the configs' own
(unshrunk) train_config.json budgets:

  * total retrain time must fit comfortably in the 21:00 -> 08:00 window;
  * the longest single plan() slice holds the lock step() needs, so it bounds
    how late a 09:00 poll can be served while a retrain is running.

Run (from the repo root, staged checkpoints required):
    JAX_PLATFORMS=cpu uv run python experiments/online/E25/P1/time_full_retrain.py
"""

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT / "src"))

from algorithms.jax.PPOPolicyV2 import AdaptivePPOPolicyV2  # noqa: E402

HERE = Path(__file__).parent
CKPT_ROOT = REPO_ROOT / "checkpoints" / "E25" / "P1"


def params(zone: str) -> dict:
    p = json.loads((HERE / f"{zone}.json").read_text())["metaParameters"]
    name = p["checkpoint_path"].split("/E25/P1/")[1].split("/")[0]
    p["checkpoint_path"] = str(CKPT_ROOT / name / "checkpoint")
    p["dataset_npz"] = str(CKPT_ROOT / name / "offline_transitions.npz")
    p.pop("retrain_archive_dir", None)
    p["retrain_after_hour"] = 0
    return p


def extra(areas):
    return {"df": pd.DataFrame({"pot_id": range(len(areas)), "clean_area": areas})}


for zone in ("Z3", "Z4"):
    agent = AdaptivePPOPolicyV2((1,), 1, params(zone), None, 0)
    areas = np.full(60, 12.0)
    agent.start(np.array([0.5], dtype=np.float32), extra(areas))
    agent.step(0.0, np.array([0.55], dtype=np.float32), extra(areas * 1.05))
    slices: dict[str, list[float]] = {}
    t0 = time.perf_counter()
    while True:
        phase = agent._phase
        s = time.perf_counter()
        agent.plan()
        slices.setdefault(phase, []).append(time.perf_counter() - s)
        if agent._phase == "idle" and phase != "idle":
            break
    total = time.perf_counter() - t0
    assert agent._retrain_count == 1, "retrain did not swap (see logs)"
    print(f"{zone}: total {total:.0f}s, retrain_count {agent._retrain_count}")
    for phase, ts in slices.items():
        print(
            f"   {phase:6s} {len(ts):4d} slices, max {max(ts):6.1f}s, "
            f"sum {sum(ts):7.1f}s"
        )
