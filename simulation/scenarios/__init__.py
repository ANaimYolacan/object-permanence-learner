"""Scenario definitions: sample concrete SceneSpecs from configuration."""

from simulation.scenarios.base_scenario import Scenario
from simulation.scenarios.shell_game import ShellGameScenario

SCENARIOS: dict[str, type[Scenario]] = {ShellGameScenario.name: ShellGameScenario}

__all__ = ["SCENARIOS", "Scenario", "ShellGameScenario"]
