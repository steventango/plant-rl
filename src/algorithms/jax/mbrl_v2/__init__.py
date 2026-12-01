"""Model-based RL stack for E25/P1 onward (see scripts/sync_mbrl_v2.py).

Everything except ``chunked.py`` is generated from model-uncertainty-exploration
by scripts/sync_mbrl_v2.py. The older ``algorithms.jax.mbrl`` port stays for
the E20-E23 agents, whose checkpoints use the previous network layouts.
"""

# Registers the "enn" model factories with the world-model registry.
from algorithms.jax.mbrl_v2 import enn  # noqa: F401
