"""A fast rule-based Bura opponent used for Medium and as an AI fallback."""

from collections.abc import Sequence
from random import Random

from bura.actions import Action, Claim, Lead, Respond
from bura.cards import Card, trick_points
from bura.rules import resolve_trick
from bura.view import PlayerView

from .base import MemoryBot


def card_spend_cost(card: Card, view: PlayerView) -> float:
    """Estimate how painful it is to spend a card right now."""

    cost: float = float(card.points * 2 + int(card.rank))
    if card.suit is view.trump_card.suit:
        cost += 9.0
    return cost


def hand_strength(cards: Sequence[Card], view: PlayerView) -> float:
    """Give a small value to valuable cards retained in hand."""

    return sum(
        card.points * 0.8
        + int(card.rank) * 0.15
        + (2.5 if card.suit is view.trump_card.suit else 0.0)
        for card in cards
    )


class HeuristicBot(MemoryBot):
    """Use Bura-specific heuristics without search."""

    name = "Medium · Strategic"

    def __init__(self, rng: Random | None = None) -> None:
        super().__init__(rng)

    def action_score(self, view: PlayerView, action: Action) -> float:
        """Return a larger-is-better tactical score for one legal action."""

        if isinstance(action, Claim):
            return 100_000.0 if self.known_points(view.seat) >= 31 else -100_000.0

        spend: float = sum(card_spend_cost(card, view) for card in action.cards)
        remaining: list[Card] = [card for card in view.hand if card not in action.cards]
        retained: float = hand_strength(remaining, view)

        if isinstance(action, Lead):
            # Multi-card leads can convert matching suits into a strong tempo play,
            # but avoid throwing away lots of points or trump without compensation.
            group_bonus: float = 2.8 * (len(action.cards) - 1)
            cheap_pressure: float = sum(1.0 for card in action.cards if card.points == 0)
            trump_penalty: float = sum(
                2.5 for card in action.cards if card.suit is view.trump_card.suit
            )
            return retained + group_bonus + cheap_pressure - 0.55 * spend - trump_penalty

        result = resolve_trick(view.table_lead, action.cards, view.trump_card.suit)
        if result.responder_wins:
            captured: int = trick_points(view.table_lead) + trick_points(action.cards)
            # Winning is especially attractive when the table contains points.
            return 35.0 + 2.2 * captured + retained - 0.45 * spend

        # When losing, shed the cheapest cards and preserve trump/high-value cards.
        return retained - 0.9 * spend - trick_points(action.cards) * 1.5

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Choose the highest-scoring heuristic action."""

        actions: list[Action] = self._safe_actions(view, legal_actions)
        best_score: float = max(self.action_score(view, action) for action in actions)
        best: list[Action] = [
            action for action in actions if self.action_score(view, action) == best_score
        ]
        return self._rng.choice(best)
