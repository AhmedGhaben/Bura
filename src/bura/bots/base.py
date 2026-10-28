"""Shared interfaces and public-memory tracking for Bura opponents."""

from __future__ import annotations

from collections.abc import Sequence
from random import Random
from typing import Protocol

from bura.actions import Action, Claim, Lead, Respond
from bura.cards import Card
from bura.dealing import Seat
from bura.rules import TrickResult
from bura.view import PlayerView


class Bot(Protocol):
    """A player that chooses one of the legal engine-generated actions."""

    name: str

    def on_deal_started(self, view: PlayerView) -> None:
        """Reset public memory at the beginning of a hand."""

    def on_trick_finished(self, trick: TrickResult, winner: Seat) -> None:
        """Observe one completed public trick."""

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Return one action from ``legal_actions``."""


class MemoryBot:
    """Base class that remembers only information a human could observe."""

    name: str = "Bot"

    def __init__(self, rng: Random | None = None) -> None:
        self._rng: Random = rng if rng is not None else Random()
        self._seat: Seat | None = None
        self._seen_cards: set[Card] = set()
        self._captured_points: dict[Seat, int] = {Seat.ONE: 0, Seat.TWO: 0}

    @property
    def seat(self) -> Seat | None:
        """Return the seat used in the current hand, if one is known."""

        return self._seat

    @property
    def seen_cards(self) -> frozenset[Card]:
        """Return cards seen in completed tricks."""

        return frozenset(self._seen_cards)

    def known_points(self, seat: Seat) -> int:
        """Return points captured in the public tricks observed this hand."""

        return self._captured_points[seat]

    def on_deal_started(self, view: PlayerView) -> None:
        """Forget the previous hand and remember which seat this bot occupies."""

        self._seat = view.seat
        self._seen_cards.clear()
        self._captured_points = {Seat.ONE: 0, Seat.TWO: 0}

    def on_trick_finished(self, trick: TrickResult, winner: Seat) -> None:
        """Remember public cards and the points won with them."""

        self._seen_cards.update(trick.cards)
        self._captured_points[winner] += trick.points

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Subclasses must choose one action."""

        raise NotImplementedError

    def _ensure_started(self, view: PlayerView) -> None:
        """Initialise memory for direct/test use when no callback was sent."""

        if self._seat is not view.seat:
            self.on_deal_started(view)

    def _safe_actions(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> list[Action]:
        """Avoid a knowingly false 31-point claim.

        A correct claim is always preferred. Otherwise a bot chooses among card
        plays and never throws the hand away by making an obviously false claim.
        """

        self._ensure_started(view)
        actions: list[Action] = list(legal_actions)
        if not actions:
            raise ValueError("A bot needs at least one legal action")

        claim: Claim | None = next(
            (action for action in actions if isinstance(action, Claim)), None
        )
        if claim is not None and self.known_points(view.seat) >= 31:
            return [claim]

        card_actions: list[Action] = [
            action for action in actions if isinstance(action, Lead | Respond)
        ]
        return card_actions if card_actions else actions


def action_cards(action: Action) -> tuple[Card, ...]:
    """Return cards played by an action, or an empty tuple for a claim."""

    if isinstance(action, Lead | Respond):
        return action.cards
    return ()


def action_label(action: Action) -> str:
    """Return a compact label suitable for prompts, hints and logs."""

    if isinstance(action, Claim):
        return "Claim 31"
    verb: str = "Lead" if isinstance(action, Lead) else "Respond"
    cards: str = ", ".join(str(card) for card in action.cards)
    return f"{verb} [{cards}]"
