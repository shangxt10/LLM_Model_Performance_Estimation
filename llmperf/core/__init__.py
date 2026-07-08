"""Core engine: strategy validation, parallel mapping, compute graph, simulator."""

from llmperf.core.compute_graph import (
    ComputeGraph,
    ComputeNode,
    build_dense_graph,
    build_graph,
)
from llmperf.core.parallel_mapper import StagedGraph, map_strategy
from llmperf.core.sim_result import SimulationResult
from llmperf.core.strategy_search import AutoStrategyResult, auto_pick
from llmperf.core.strategy_validator import StrategyValidationResult, validate_strategy

__all__ = [
    "StrategyValidationResult",
    "validate_strategy",
    "ComputeGraph",
    "ComputeNode",
    "build_dense_graph",
    "build_graph",
    "StagedGraph",
    "map_strategy",
    "SimulationResult",
    "AutoStrategyResult",
    "auto_pick",
]
