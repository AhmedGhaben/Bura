"""Minimal example of the public external-bot API."""

from collections.abc import Sequence

from bura.actions import Action, Claim, Lead, Respond
from bura.dealing import Seat
from bura.rules import TrickResult
from bura.view import PlayerView


class ExampleExternalBot:
    """A tiny classmate-style bot that always spends the fewest card points."""

    name = "Example external bot"

    def on_deal_started(self, view: PlayerView) -> None:
        """Receive the first public view of a new hand."""

        self._seat = view.seat

    def on_trick_finished(self, trick: TrickResult, winner: Seat) -> None:
        """Observe a completed public trick; this simple bot ignores it."""

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Choose a legal card play with the lowest immediate point spend."""

        card_actions = [
            action for action in legal_actions if isinstance(action, Lead | Respond)
        ]
        if not card_actions:
            return next(action for action in legal_actions if isinstance(action, Claim))
        return min(card_actions, key=lambda action: sum(card.points for card in action.cards))
