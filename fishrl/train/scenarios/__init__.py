"""Scenario-based curriculum: short, targeted start-states mixed INTO self-play so
terminal win/loss reward lands close to the skill it teaches. Reward stays terminal
±1; scenarios shape only the initial-state distribution + termination.

Public API:
  get_scenario(name)            -> cached Scenario instance (pool built once, lazily)
  scenario_names()              -> registered names
  ScenarioEnv                   -> the FishAEC subclass that runs a scenario
"""
from __future__ import annotations

from fishrl.train.scenarios.base import (episode_profile, scenario_selfplay,
                                          selfplay_mode, set_scenario_selfplay)
from fishrl.train.scenarios.board_presence import BoardPresenceScenario
from fishrl.train.scenarios.constructed import CONSTRUCTED
from fishrl.train.scenarios.deckout import DeckoutScenario
from fishrl.train.scenarios.env import ScenarioEnv
from fishrl.train.scenarios.known_threat import (KnownThreatScenario,
                                                  KnownThreatRandomScenario)
from fishrl.train.scenarios.survive_lethal import (SurviveLethalScenario,
                                                   SurviveLethalSingleScenario,
                                                   SurviveLethalVisionScenario)

_REGISTRY = {c.name: c for c in (KnownThreatScenario, KnownThreatRandomScenario,
                                 BoardPresenceScenario, DeckoutScenario,
                                 SurviveLethalScenario, SurviveLethalVisionScenario,
                                 SurviveLethalSingleScenario, *CONSTRUCTED)}
_INSTANCES: dict = {}


def scenario_names() -> list:
    return list(_REGISTRY)


def get_scenario(name: str):
    """Cached singleton per name, so each scenario's snapshot pool is built once."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown scenario {name!r}; have {scenario_names()}")
    if name not in _INSTANCES:
        _INSTANCES[name] = _REGISTRY[name]()
    return _INSTANCES[name]


__all__ = ["ScenarioEnv", "get_scenario", "scenario_names"]
