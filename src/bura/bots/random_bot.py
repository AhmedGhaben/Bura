"""The deliberately simple Easy opponent."""

from collections.abc import Sequence
from random import Random

from bura.actions import Action
from bura.view import PlayerView

from .base import MemoryBot


class RandomBot(MemoryBot):
    """Choose randomly from legal non-suicidal actions."""

    name = "Easy · Random"

    def __init__(self, rng: Random | None = None) -> None:
        super().__init__(rng)

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Choose a random legal action, claiming only when known safe."""

        return self._rng.choice(self._safe_actions(view, legal_actions))
