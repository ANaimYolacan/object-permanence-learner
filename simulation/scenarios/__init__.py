"""Scenario definitions: sample concrete SceneSpecs from configuration."""

from simulation.scenarios.base_scenario import Scenario
from simulation.scenarios.cup_screen import CupScreenScenario
from simulation.scenarios.rolling_screen import RollingScreenScenario
from simulation.scenarios.shell_game import ShellGameScenario
from simulation.scenarios.sliding_screen import SlidingScreenScenario

SCENARIOS: dict[str, type[Scenario]] = {
    s.name: s
    for s in (ShellGameScenario, RollingScreenScenario, CupScreenScenario, SlidingScreenScenario)
}

__all__ = [
    "SCENARIOS",
    "CupScreenScenario",
    "RollingScreenScenario",
    "Scenario",
    "ShellGameScenario",
    "SlidingScreenScenario",
]
