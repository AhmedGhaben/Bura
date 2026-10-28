"""Card-counting Monte Carlo opponent for imperfect-information Bura."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import combinations
from random import Random

from bura.actions import Action, Claim, Lead, Respond
from bura.cards import Card, Rank, Suit, trick_points
from bura.dealing import HAND_SIZE, Seat
from bura.game import Phase
from bura.rules import is_valid_lead, resolve_trick
from bura.view import PlayerView

from .base import MemoryBot


@dataclass
class _SimState:
    """A small private determinization used only for Monte Carlo rollouts."""

    hands: dict[Seat, list[Card]]
    stock: list[Card]
    trump_suit: Suit
    phase: Phase
    leader: Seat
    lead: tuple[Card, ...]
    points: dict[Seat, int]
    winner: Seat | None = None
    finished: bool = False

    @property
    def to_act(self) -> Seat | None:
        """Return the actor in this sampled state, or ``None`` when finished."""

        if self.finished:
            return None
        return self.leader if self.phase is Phase.LEAD else self.leader.other

    def legal_actions(self, seat: Seat) -> list[Action]:
        """Return legal actions for this simulated state."""

        if self.to_act is not seat:
            return []
        if self.points[seat] >= 31:
            return [Claim()]

        hand: list[Card] = self.hands[seat]
        actions: list[Action] = []
        if self.phase is Phase.LEAD:
            for size in range(1, min(3, len(hand)) + 1):
                for cards in combinations(hand, size):
                    if is_valid_lead(cards):
                        actions.append(Lead(cards))
        else:
            for cards in combinations(hand, len(self.lead)):
                actions.append(Respond(cards))
        return actions

    def apply(self, seat: Seat, action: Action) -> None:
        """Apply one already-legal simulated action."""

        if isinstance(action, Claim):
            self.winner = seat if self.points[seat] >= 31 else seat.other
            self.finished = True
            self.phase = Phase.FINISHED
            return

        if isinstance(action, Lead):
            for card in action.cards:
                self.hands[seat].remove(card)
            self.lead = action.cards
            self.phase = Phase.RESPOND
            return

        for card in action.cards:
            self.hands[seat].remove(card)
        result = resolve_trick(self.lead, action.cards, self.trump_suit)
        trick_winner: Seat = seat if result.responder_wins else seat.other
        self.points[trick_winner] += result.points
        self.lead = ()
        self.leader = trick_winner
        self._refill(trick_winner, len(action.cards))
        self.phase = Phase.LEAD

        if not self.hands[Seat.ONE] and not self.hands[Seat.TWO]:
            self.finished = True
            self.phase = Phase.FINISHED
            return
        self._check_bura()

    def _refill(self, winner: Seat, count: int) -> None:
        if len(self.stock) < 2 * count:
            self.stock.clear()
            return
        for _ in range(count):
            for seat in (winner, winner.other):
                self.hands[seat].append(self.stock.pop(0))

    def _check_bura(self) -> None:
        for seat in (self.leader, self.leader.other):
            hand: list[Card] = self.hands[seat]
            if len(hand) == HAND_SIZE and all(card.suit is self.trump_suit for card in hand):
                self.winner = seat
                self.finished = True
                self.phase = Phase.FINISHED
                return


def _all_cards() -> set[Card]:
    return {Card(suit, rank) for suit in Suit for rank in Rank}


def _card_cost(card: Card, trump: Suit) -> float:
    return card.points * 1.3 + int(card.rank) * 0.35 + (4.0 if card.suit is trump else 0.0)


def _rollout_action(state: _SimState, seat: Seat, rng: Random) -> Action:
    """Choose a quick Bura-aware action during a sampled rollout."""

    actions: list[Action] = state.legal_actions(seat)
    if len(actions) == 1:
        return actions[0]

    if state.phase is Phase.RESPOND:
        responses: list[Respond] = [a for a in actions if isinstance(a, Respond)]
        winning: list[Respond] = [
            a
            for a in responses
            if resolve_trick(state.lead, a.cards, state.trump_suit).responder_wins
        ]
        if winning:
            best_cost: float = min(
                sum(_card_cost(card, state.trump_suit) for card in action.cards)
                for action in winning
            )
            best: list[Respond] = [
                action
                for action in winning
                if sum(_card_cost(card, state.trump_suit) for card in action.cards)
                == best_cost
            ]
            return rng.choice(best)
        return min(
            responses,
            key=lambda action: sum(
                _card_cost(card, state.trump_suit) for card in action.cards
            ),
        )

    leads: list[Lead] = [a for a in actions if isinstance(a, Lead)]

    def _lead_score(action: Lead) -> float:
        spend: float = sum(_card_cost(card, state.trump_suit) for card in action.cards)
        same_suit_pressure: float = (len(action.cards) - 1) * 2.0
        cheap_cards: float = sum(1.2 for card in action.cards if card.points == 0)
        return same_suit_pressure + cheap_cards - 0.55 * spend

    best_score: float = max(_lead_score(action) for action in leads)
    best_leads: list[Lead] = [a for a in leads if _lead_score(a) == best_score]
    return rng.choice(best_leads)


class MonteCarloBot(MemoryBot):
    """Sample hidden cards and roll complete hands forward before choosing."""

    name = "Hard · Card Counter"

    def __init__(self, rng: Random | None = None, simulations: int = 80) -> None:
        super().__init__(rng)
        if simulations < 1:
            raise ValueError("simulations must be positive")
        self.simulations: int = simulations

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Choose the action with the highest sampled rollout value."""

        scores: dict[Action, float] = self.evaluate_actions(view, legal_actions)
        best_score: float = max(scores.values())
        best: list[Action] = [action for action, score in scores.items() if score == best_score]
        return self._rng.choice(best)

    def evaluate_actions(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> dict[Action, float]:
        """Return Monte Carlo values for every safe legal action.

        Each rollout samples a plausible opponent hand and stock from cards the
        player has not seen. The sampled hand is then played to completion with
        a cheap tactical rollout policy. No real hidden hand is ever supplied.
        """

        actions: list[Action] = self._safe_actions(view, legal_actions)
        scores: dict[Action, float] = {action: 0.0 for action in actions}
        for action in actions:
            total: float = 0.0
            for _ in range(self.simulations):
                state: _SimState = self._sample_state(view)
                state.apply(view.seat, action)
                self._roll_to_end(state)
                total += self._utility(state, view.seat)
            sampled: float = total / self.simulations
            # Do not let noisy long-horizon sampling overlook a guaranteed
            # point-rich capture that is visible right now.
            if isinstance(action, Respond):
                immediate = resolve_trick(
                    view.table_lead, action.cards, view.trump_card.suit
                )
                if immediate.responder_wins:
                    sampled += 350.0 + immediate.points * 8.0
            scores[action] = sampled
        return scores

    def _sample_state(self, view: PlayerView) -> _SimState:
        known: set[Card] = set(view.hand) | set(self.seen_cards) | set(view.table_lead)
        unseen: list[Card] = sorted(
            _all_cards() - known, key=lambda card: (card.suit.value, int(card.rank))
        )
        self._rng.shuffle(unseen)

        reserved_trump: Card | None = None
        if view.trump_card_in_stock and view.trump_card in unseen:
            unseen.remove(view.trump_card)
            reserved_trump = view.trump_card

        need_opponent: int = view.opponent_hand_size
        if len(unseen) < need_opponent:
            raise RuntimeError("Public card memory is inconsistent with the deck")
        opponent_hand: list[Card] = unseen[:need_opponent]
        cursor: int = need_opponent

        unknown_stock_count: int = view.stock_size - (1 if reserved_trump is not None else 0)
        unknown_stock_count = max(0, min(unknown_stock_count, len(unseen) - cursor))
        stock: list[Card] = unseen[cursor : cursor + unknown_stock_count]
        if reserved_trump is not None:
            stock.append(reserved_trump)  # known face-up trump is drawn last

        hands: dict[Seat, list[Card]] = {
            view.seat: list(view.hand),
            view.seat.other: opponent_hand,
        }
        leader: Seat = view.seat if view.phase is Phase.LEAD else view.seat.other
        return _SimState(
            hands=hands,
            stock=stock,
            trump_suit=view.trump_card.suit,
            phase=view.phase,
            leader=leader,
            lead=view.table_lead,
            points={
                view.seat: self.known_points(view.seat),
                view.seat.other: self.known_points(view.seat.other),
            },
        )

    def _roll_to_end(self, state: _SimState) -> None:
        for _ in range(100):
            if state.finished:
                return
            seat: Seat | None = state.to_act
            if seat is None:
                return
            actions = state.legal_actions(seat)
            if not actions:
                state.finished = True
                state.phase = Phase.FINISHED
                return
            state.apply(seat, _rollout_action(state, seat, self._rng))
        # Defensive guard: a legal Bura hand should finish well before this.
        state.finished = True
        state.phase = Phase.FINISHED

    @staticmethod
    def _utility(state: _SimState, perspective: Seat) -> float:
        if state.winner is perspective:
            return 1000.0 + state.points[perspective] - state.points[perspective.other]
        if state.winner is perspective.other:
            return -1000.0 + state.points[perspective] - state.points[perspective.other]
        return float(state.points[perspective] - state.points[perspective.other])
