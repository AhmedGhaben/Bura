"""The deliberately simple Easy opponent."""

from collections.abc import Sequence
from random import Random

from bura.actions import Action, Claim, Lead, Respond
from bura.view import PlayerView

from .base import MemoryBot


class RandomBot(MemoryBot):
    """Choose randomly and sometimes misjudge a near-threshold claim."""

    name = "Easy · Random"

    def __init__(self, rng: Random | None = None) -> None:
        super().__init__(rng)

    @staticmethod
    def claim_probability(points: int) -> float:
        """Return Easy's chance of claiming for a remembered point total.

        The Easy bot can miscount by one or two points and may hesitate after
        reaching 31. It never makes a wildly incorrect claim far below the
        threshold.
        """

        if points < 29:
            return 0.0
        if points == 29:
            return 0.03
        if points == 30:
            return 0.08
        if points <= 33:
            return 0.45
        if points <= 35:
            return 0.75
        return 1.0

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Choose randomly, with intentionally imperfect claim timing."""

        self._ensure_started(view)
        actions: list[Action] = list(legal_actions)
        if not actions:
            raise ValueError("A bot needs at least one legal action")

        claim: Claim | None = next(
            (action for action in actions if isinstance(action, Claim)), None
        )
        points: int = self.known_points(view.seat)
        probability: float = self.claim_probability(points)
        if claim is not None and (
            probability >= 1.0
            or (probability > 0.0 and self._rng.random() < probability)
        ):
            return claim

        card_actions: list[Action] = [
            action for action in actions if isinstance(action, Lead | Respond)
        ]
        return self._rng.choice(card_actions if card_actions else actions)
