from typing import Type

from algorithms.BaseAgent import BaseAgent
from algorithms.BernoulliAgent import BernoulliAgent
from algorithms.ConstantAgent import ConstantAgent
from algorithms.ContinuousRandomAgent import ContinuousRandomAgent
from algorithms.ContinuousRandomSimplexAgent import ContinuousRandomSimplexAgent
from algorithms.DirichletAgent import DirichletAgent
from algorithms.DiscreteRandomAgent import DiscreteRandomAgent
from algorithms.linear.ESARSA import ESARSA as LinearESARSA
from algorithms.linear.linearDQN.LinearDynamicBatchDQN import LinearDynamicBatchDQN
from algorithms.linear.LinearQL import LinearQL
from algorithms.nn.DQN import DQN
from algorithms.nn.DynamicBatchDQN import DynamicBatchDQN
from algorithms.nn.GreedyAC.GreedyACDiscrete import GreedyAC as GreedyACDiscrete
from algorithms.nn.GreedyAC.GreedyACContinuous import GreedyAC as GreedyACContinuous
from algorithms.nn.inac.InAC import InAC
from algorithms.PoissonAgent import PoissonAgent
from algorithms.SequenceAgent import SequenceAgent
from algorithms.SpreadsheetAgent import SpreadsheetAgent
from algorithms.tc.batch.ESARSA import ESARSA as BatchESARSA
from algorithms.tc.batch.QL import QL as BatchQL
from algorithms.tc.ESARSA import ESARSA
from algorithms.tc.QL import QL
from algorithms.tc.SoftmaxAC import SoftmaxAC
from algorithms.tc.tc_replay.ESARSA import ESARSA as ReplayESARSA
from algorithms.tc.tc_replay.QL import QL as QLReplay
from algorithms.jax.AdaptivePPOPolicy import AdaptivePPOPolicy
from algorithms.jax.PPOPolicy import PPOPolicy
from algorithms.jax.PPOPolicyV2 import AdaptivePPOPolicyV2, PPOPolicyV2


def getAgent(name) -> Type[BaseAgent]:
    if name.startswith("DQN"):
        return DQN

    if name == "DynamicBatchDQN":
        return DynamicBatchDQN

    if name == "LinearDynamicBatchDQN":
        return LinearDynamicBatchDQN

    if name.startswith("ESARSA"):
        return ESARSA

    if name == "QL":
        return QL

    if name == "ReplayESARSA":
        return ReplayESARSA

    if name.startswith("Bernoulli"):
        return BernoulliAgent

    if name.startswith("Poisson"):
        return PoissonAgent

    if name == "QLReplay":
        return QLReplay

    if name.startswith("LinearESARSA"):
        return LinearESARSA

    if name.startswith("BatchESARSA"):
        return BatchESARSA

    if name.startswith("BatchQL"):
        return BatchQL

    if name == "LinearQL":
        return LinearQL
    """
    if name == 'LinearBatchQL':
        return LinearBatchQL
    """
    if name == "SoftmaxAC":
        return SoftmaxAC

    if name.startswith("Constant"):
        return ConstantAgent

    if name.startswith("DiscreteRandom"):
        return DiscreteRandomAgent

    if name.startswith("ContinuousRandom"):
        return ContinuousRandomAgent

    if name.startswith("ContinuousRandomSimplex"):
        return ContinuousRandomSimplexAgent

    if name.startswith("Dirichlet"):
        return DirichletAgent

    if name.startswith("Sequence"):
        return SequenceAgent

    if name.startswith("Spreadsheet"):
        return SpreadsheetAgent

    if name.startswith("GreedyACDiscrete"):
        return GreedyACDiscrete

    if name.startswith("GAC"):
        return GreedyACContinuous

    if name.startswith("InAC"):
        return InAC

    # V2 (E25/P1+, mbrl_v2 checkpoints) before the bare prefixes, which would
    # otherwise match "PPOPolicyV2..." and restore it with the old network.
    if name.startswith("AdaptivePPOPolicyV2"):
        return AdaptivePPOPolicyV2

    if name.startswith("PPOPolicyV2"):
        return PPOPolicyV2

    if name.startswith("AdaptivePPOPolicy"):
        return AdaptivePPOPolicy

    if name.startswith("PPOPolicy"):
        return PPOPolicy

    raise Exception("Unknown algorithm")
