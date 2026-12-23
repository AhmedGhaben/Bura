"""Two-player tournament Durak. Uses only public snapshots and the start hook."""

from __future__ import annotations

from random import Random

from durak_bot.bot import (
    RANKS, SUITS, AttackMove, Card, DefendMove, DurakBot, GameState,
    Move, PassMove, TakeMove,
)

# Bit order is rank-major. The lowest set bit is a cheapest legal reply.
_CARDS: tuple[Card, ...] = tuple(Card(r, s) for r in RANKS for s in SUITS)
_BIT: dict[Card, int] = {c: 1 << i for i, c in enumerate(_CARDS)}
_SUIT: dict[str, int] = {s: sum(_BIT[c] for c in _CARDS if c.suit == s) for s in SUITS}
_HIGHER: dict[Card, int] = {c: _SUIT[c.suit] & ~(_BIT[c] * 2 - 1) for c in _CARDS}
_ALL: int = (1 << len(_CARDS)) - 1


def _cover(
    hand: int,
    targets: tuple[Card, ...],
    trump: str,
    pairs: list[tuple[Card, Card]] | None = None,
) -> int:
    """Return the number of consecutive cards an optimal defender can cover.

    Use the smallest higher card of the same suit before any off-suit trump.
    This is exact by exchange: a higher alternative can replace the smaller
    card later, and a saved trump can cover anything the suited card could.
    """
    for i, card in enumerate(targets):
        options: int = hand & _HIGHER[card]
        if not options and card.suit != trump:
            options = hand & _SUIT[trump]
        if not options:
            return i
        bit: int = options & -options
        hand ^= bit
        if pairs is not None:
            pairs.append((card, _CARDS[bit.bit_length() - 1]))
    return len(targets)


class _History:
    """Track certain opponent cards and visible discards, allowing unseen covers."""

    def __init__(self) -> None:
        self.known: set[Card] = set()
        self.out: set[Card] = set()
        self.table: set[Card] = set()
        self.pending: tuple[Card, ...] = ()
        self.round: int = 0
        self.attacking: bool = False
        self.took: bool = False

    def observe(self, state: GameState) -> None:
        """Resolve the last table by who leads next, then process visible cards."""
        if self.round and self.round != state.round_number:
            if self.attacking and state.is_attacking:
                self.known.update(self.table)
            elif not self.took:
                self.out.update(self.table)
                # A final defense is invisible when no addition was possible.
                # Any known card able to beat a pending attack may have gone.
                if self.pending:
                    self.known = {
                        c for c in self.known
                        if not any(c.beats(a, state.trump_suit) for a in self.pending)
                    }
        self.round = state.round_number
        self.attacking = state.is_attacking
        self.table = {c for pair in state.table for c in pair if c is not None}
        self.known.difference_update(self.table, state.hand)
        self.pending = ()
        self.took = False

    def record(self, move: Move) -> None:
        """Include our own move even if this round produces no more callbacks."""
        if isinstance(move, AttackMove):
            self.pending = move.cards
            self.table.update(move.cards)
        elif isinstance(move, DefendMove):
            self.table.update(d for _, d in move.beats)
        self.took = isinstance(move, TakeMove)

    def possibilities(self, state: GameState) -> int:
        """Upper bound on the opponent's cards, including uncertain discards."""
        return _ALL ^ sum(_BIT[c] for c in self.out.union(state.hand, self.table))

    def samples(self, state: GameState, rng: Random, count: int) -> list[int]:
        """Draw plausible hands without replacement, conditioning on known cards."""
        certain: int = sum(_BIT[c] for c in self.known)
        pool: int = self.possibilities(state) & ~certain
        slots: int = min(pool.bit_count(), max(0, state.opponent_card_count - len(self.known)))
        if not slots or slots == pool.bit_count():
            return [certain | (pool if slots else 0)]
        bits: list[int] = [b for b in _BIT.values() if b & pool]
        # The first draw is a trump in this engine. Its rank is private.
        reserved: list[int] = []
        if state.deck_size == 24:
            reserved = [b for b in bits if b & _SUIT[state.trump_suit]]
        hands: list[int] = []
        for _ in range(count):
            choices: list[int] = bits
            if reserved:
                choices = bits.copy()
                choices.remove(rng.choice(reserved))
            hands.append(certain | sum(rng.sample(choices, slots)))
        return hands


class MyDurakBot(DurakBot):
    """Choose pressure attacks by sampling replies, and defend by exact matching."""

    _SAMPLES: int = 32
    _SWING: float = 0.50
    _LATE: int = 6
    _COST: float = 1.30
    _GAIN: float = 0.04

    def __init__(self) -> None:
        self._history: _History = _History()
        self._rng: Random = Random(197)

    def get_name(self) -> str:
        """Return the standings name."""
        return "Tempo"

    def on_game_start(self, trump_suit: str, hand: tuple[Card, ...]) -> None:
        """Clear all observations and make simulations independently repeatable."""
        self._history = _History()
        self._rng.seed(197)

    def make_move(self, state: GameState) -> Move:
        """Decide from this snapshot. The runner never reports opponent moves."""
        self._history.observe(state)
        move: Move = self._attack(state) if state.is_attacking else self._defend(state)
        self._history.record(move)
        return move

    def _attack(self, state: GameState) -> Move:
        """Compare batches on identical sampled hands, keeping costly trumps back."""
        trump: str = state.trump_suit
        ranks: set[str] = {a.rank for a, _ in state.table}
        cards: tuple[Card, ...] = tuple(sorted(
            (c for c in state.hand if not ranks or c.rank in ranks),
            key=lambda c: (c.suit == trump, c),
        ))
        room: int = max(0, 6 - len(state.table))
        if not ranks and len(cards) > 6 and len(cards) + state.deck_size <= 12:
            # One successful pickup leaves a single batch to go out.
            cards = cards[-6:]
        else:
            cards = cards[:room]
        if not cards:
            return PassMove()
        n: int = len(cards)
        other: int = state.opponent_card_count
        if not state.deck_size and n == len(state.hand):
            # A simultaneous finish stalls the runner. With equal counts,
            # go out only if no possible hand covers the entire attack.
            if n != other or _cover(self._history.possibilities(state), cards, trump) < n:
                return AttackMove(cards)
            if n == 1 and ranks:
                return PassMove()
            cards = cards[1:] or cards
            n = len(cards)
        if not state.deck_size and n > other:
            return AttackMove(cards)
        if n == 1 and not ranks:
            return AttackMove(cards)
        # With one refill left, exhausting the stock and keeping the lead
        # dominates trump conservation. Skip simulations for forced choices.
        if n < other and (state.deck_size <= self._LATE or cards[-1].suit != trump):
            return AttackMove(cards)
        return self._rank_batches(state, cards)

    def _rank_batches(self, state: GameState, cards: tuple[Card, ...]) -> Move:
        """Estimate pickup frequencies with paired one-reply Monte Carlo trials."""
        trump: str = state.trump_suit
        other: int = state.opponent_card_count
        n: int = len(cards)
        adding: bool = bool(state.table)
        hands: list[int] = self._history.samples(state, self._rng, self._SAMPLES)
        lengths: list[int] = [_cover(h, cards, trump) for h in hands]
        best: int = 0 if adding else 1
        score: float = 0.0 if adding else -float("inf")
        cost: float = 0.0
        for k, card in enumerate(cards, 1):
            if card.suit == trump and state.deck_size > self._LATE:
                cost += self._COST * (0.5 + RANKS.index(card.rank) / 8)
            # A failed cover means a forced pickup and another lead.
            success: float = sum(x < k for x in lengths) / len(lengths)
            value: float = success + self._GAIN * k - cost
            if k == other and state.deck_size <= max(0, 6 - len(state.hand) + k):
                value -= 1 - success
            if value > score:
                best, score = k, value
        # Bridge the last refill with a forcing trump if the ordinary batch
        # would give the opponent control just as the stock runs out.
        if (not adding and 6 < state.deck_size <= 12 and best < n
                and state.deck_size - best <= 6 and cards[-1].suit == trump):
            forcing: tuple[Card, ...] = cards[:best] + (cards[-1],)
            swing: float = sum(x >= best and _cover(h, forcing, trump) < len(forcing)
                        for h, x in zip(hands, lengths)) / len(hands)
            if swing >= self._SWING:
                return AttackMove(forcing)
        return AttackMove(cards[:best]) if best else PassMove()

    def _defend(self, state: GameState) -> Move:
        """Reserve scarce trumps and avoid leaving two empty hands."""
        targets: tuple[Card, ...] = state.undefended_cards
        left: int = len(state.hand) - len(targets)
        if not targets or left < 0:
            return TakeMove()
        if not state.deck_size and state.opponent_card_count == left == 0:
            return TakeMove()
        hand: int = sum(_BIT[c] for c in state.hand)
        trump: str = state.trump_suit
        pairs: list[tuple[Card, Card]] = []
        if _cover(hand, targets, trump, pairs) < len(targets):
            return TakeMove()
        # Avoid leading a potentially coverable last card against one card.
        if not state.deck_size and state.opponent_card_count == left == 1:
            remaining: int = hand ^ sum(_BIT[d] for _, d in pairs)
            last: Card = _CARDS[remaining.bit_length() - 1]
            if _cover(self._history.possibilities(state), (last,), trump):
                return TakeMove()
        # Buy a high trump when the opponent still has a large backlog.
        if (state.deck_size > 6 and state.opponent_card_count >= 7
                and len(state.table) == 1 and targets[0].suit == trump
                and targets[0].rank in ("J", "Q", "K")):
            return TakeMove()
        return DefendMove(tuple(pairs))
