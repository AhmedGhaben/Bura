"""Two-player tournament Durak for the course's 36-card Python engine.

Only the public state and the game-start hook supply information. Each deal
resets memory and the private random generator. Reusable caches store pure
card and neural network functions. The embedded numbers are quantized model
parameters, decoded as data. No training files are needed during play.

Openings may mix up to six cards. Additions use attacking ranks only.
Because the outgoing attacker refills first, a forced pickup as the stock
runs out often permits a winning whole-hand lead on the next turn.

GameTracker reconstructs pickups, visible plays and possible hidden covers.
BeliefModel estimates hands using weighted histories and the guaranteed first
trump draw. Strategist tests forced endings first, then compares candidate
attacks or a full defense against taking, on the same sampled hands. A pair
of fine-tuned value networks score positions left after each round.

A shared empty finish stalls the official loop. Avoid it when possible,
including against unknown but feasible defenses. Every returned defense
must cover all pending cards. Partial replies are modeled only as possible
opponent behavior.
"""

from __future__ import annotations

import base64
import functools
import itertools
import logging
import math
import random
import struct
import time
import zlib
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from enum import Enum, auto
from typing import Final, NamedTuple

from durak_bot.bot import (
    RANKS,
    SUITS,
    AttackMove,
    Card,
    DefendMove,
    DurakBot,
    GameState,
    Move,
    PassMove,
    TakeMove,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
#  Bit-mask card model
# ---------------------------------------------------------------------------
#
#  Sets of cards are 36-bit integers: four blocks of nine rank bits.  The trump
#  suit always occupies the top block, whatever its symbol, so the rest of the
#  code never needs to ask "which suit is trump?".

RANK_COUNT: Final[int] = 9
SUIT_BITS: Final[int] = 0x1FF
PLAIN_SHIFTS: Final[tuple[int, int, int]] = (0, 9, 18)
TRUMP_SHIFT: Final[int] = 27
TRUMPS: Final[int] = SUIT_BITS << TRUMP_SHIFT
FULL_DECK: Final[int] = (1 << 36) - 1
EVERY_SUIT: Final[int] = 1 | 1 << 9 | 1 << 18 | 1 << 27  # x * EVERY_SUIT copies x to all suits
HAND_LIMIT: Final[int] = 6
TABLE_LIMIT: Final[int] = 6
INITIAL_DECK: Final[int] = 24

# Card groups from cheap to valuable: plain cards by rank, then trumps by rank.
_CHEAPNESS_ORDER: Final[tuple[int, ...]] = tuple(
    (1 << rank | 1 << rank + 9 | 1 << rank + 18) for rank in range(RANK_COUNT)
) + tuple(1 << rank + TRUMP_SHIFT for rank in range(RANK_COUNT))


@functools.lru_cache(maxsize=1 << 15)
def bits(mask: int) -> tuple[int, ...]:
    """Split a card set into its single-card masks, lowest bit first."""
    result: list[int] = []
    while mask:
        low = mask & -mask
        result.append(low)
        mask ^= low
    return tuple(result)


def same_ranks(mask: int) -> int:
    """Return every card of the deck sharing a rank with a card in *mask*."""
    return ((mask | mask >> 9 | mask >> 18 | mask >> 27) & SUIT_BITS) * EVERY_SUIT


@functools.lru_cache(maxsize=1 << 15)
def lowest(mask: int, count: int) -> int:
    """Return the *count* cheapest cards: plain suits by rank, trumps last."""
    chosen = 0
    for rank_group in _CHEAPNESS_ORDER:
        for card in bits(mask & rank_group):
            if count <= 0:
                return chosen
            chosen |= card
            count -= 1
    return chosen


def _cheaper_cards() -> dict[int, int]:
    """Map every card to the set of strictly cheaper cards."""
    table: dict[int, int] = {}
    cheaper = 0
    for group in _CHEAPNESS_ORDER:
        for card in bits(group):
            table[card] = cheaper
        cheaper |= group
    return table


CHEAPER: Final[dict[int, int]] = _cheaper_cards()


class _SuitCover(dict[int, tuple[int, int]]):
    """Lazy table of how well the cards of one suit beat attacks in that suit.

    The key packs two 9-bit rank sets, ``attack << 9 | defence``.  The value is
    ``(number of attacks left unbeaten, defence ranks used)`` for the matching
    that beats as many attacks as possible with the lowest possible cards.
    """

    def __missing__(self, key: int) -> tuple[int, int]:
        attack, available = key >> 9, key & SUIT_BITS
        unbeaten = used = 0
        for card in bits(attack):  # ascending: nested neighbourhoods make greedy optimal
            higher = available & ~(2 * card - 1)
            if higher:
                beater = higher & -higher
                available ^= beater
                used |= beater
            else:
                unbeaten += 1
        self[key] = unbeaten, used
        return unbeaten, used


_COVER: Final[_SuitCover] = _SuitCover()


def cheapest_defence(attack: int, hand: int) -> int:
    """Return the cheapest cards of *hand* that beat all of *attack* (0 if impossible).

    "Cheapest" means as few trumps as possible, then the lowest ranks.
    """
    trumps = hand >> TRUMP_SHIFT
    used = 0
    trump_attack = attack >> TRUMP_SHIFT
    if trump_attack:
        unbeaten, beaters = _COVER[trump_attack << 9 | trumps]
        if unbeaten:
            return 0
        trumps ^= beaters
        used = beaters << TRUMP_SHIFT
    missing = 0
    for shift in PLAIN_SHIFTS:
        suit_attack = attack >> shift & SUIT_BITS
        if suit_attack:
            unbeaten, beaters = _COVER[suit_attack << 9 | hand >> shift & SUIT_BITS]
            missing += unbeaten
            used |= beaters << shift
    if missing:
        if missing > trumps.bit_count():
            return 0
        for _ in range(missing):
            low = trumps & -trumps
            trumps ^= low
            used |= low << TRUMP_SHIFT
    return used


def partial_defence(attack: int, hand: int) -> tuple[int, int]:
    """Predict an opponent who beats only *some* cards, which the rules forbid.

    The engine lets such a player pick up just the unbeaten cards and even
    attack next.  Our bot never does this, but it has to anticipate it.
    Returns the beating cards and the attacking cards they beat.
    """
    used = beaten = 0
    for group in _CHEAPNESS_ORDER:
        for card in bits(attack & group):
            options = beaters_of(card) & hand & ~used
            if options:
                used |= lowest(options, 1)
                beaten |= card
    return used, beaten


def beaters_of(card: int) -> int:
    """All cards of the deck that beat *card*."""
    shift = (card.bit_length() - 1) // RANK_COUNT * RANK_COUNT
    higher = (SUIT_BITS << shift) & ~(2 * card - 1)
    return higher if shift == TRUMP_SHIFT else higher | TRUMPS


def pair_defence(attack: int, beaters: int) -> list[tuple[int, int]]:
    """Match a set returned by :func:`cheapest_defence` to the attacking cards."""
    pairs: list[tuple[int, int]] = []
    spare = beaters
    unmatched: list[int] = []
    for card in reversed(bits(attack)):  # trumps first, so that they keep their beaters
        suit = SUIT_BITS
        while not suit & card:
            suit <<= RANK_COUNT
        higher = spare & suit & ~(2 * card - 1)
        if higher:
            beater = 1 << higher.bit_length() - 1
            spare ^= beater
            pairs.append((card, beater))
        else:
            unmatched.append(card)
    pairs.extend(zip(unmatched, bits(spare & TRUMPS)))
    return pairs


class CardCodec:
    """Translate between the engine's ``Card`` objects and single-bit masks."""

    def __init__(self, trump_suit: str) -> None:
        self.trump_suit: str = trump_suit
        ordered = [suit for suit in SUITS if suit != trump_suit] + [trump_suit]
        self._bit: dict[Card, int] = {
            Card(rank, suit): 1 << RANK_COUNT * block + value
            for block, suit in enumerate(ordered)
            for value, rank in enumerate(RANKS)
        }
        self._card: dict[int, Card] = {bit: card for card, bit in self._bit.items()}

    def mask(self, cards: Iterable[Card]) -> int:
        """Encode a collection of cards as one integer."""
        result = 0
        for card in cards:
            result |= self._bit[card]
        return result

    def cards(self, mask: int) -> tuple[Card, ...]:
        """Decode a card set, plain cards first, then trumps in ascending order."""
        order = sorted(bits(mask), key=lambda c: (c >= (1 << TRUMP_SHIFT), (c.bit_length() - 1) % RANK_COUNT))
        return tuple(self._card[bit] for bit in order)

    def card(self, bit: int) -> Card:
        """Decode a single-card mask."""
        return self._card[bit]


# ---------------------------------------------------------------------------
#  History reconstruction
# ---------------------------------------------------------------------------


class EventKind(Enum):
    """What the opponent was observed (or deduced) to do."""

    DRAW = auto()
    ATTACK = auto()
    ADD = auto()
    TAKE = auto()
    BEAT = auto()
    HIDDEN_BEAT = auto()


@dataclass(frozen=True, slots=True)
class OpponentEvent:
    """One entry of the opponent's public history.

    Attributes:
        kind: Type of the event.
        cards: Cards the opponent played, or received by taking the table.
        context: Cards that had to be beaten, or the ranks that could be added.
        count: Cards drawn, free table slots, or number of unseen beaters.
        trump_first: The first card of this draw was the trump indicator.
    """

    kind: EventKind
    cards: int = 0
    context: int = 0
    count: int = 0
    trump_first: bool = False


class _OwnAction(Enum):
    """Our own previous move, needed to interpret the next snapshot."""

    NONE = auto()
    ATTACK = auto()
    PASS = auto()
    BEAT = auto()
    TAKE = auto()


class GameTracker:
    """Rebuild everything a careful player may legitimately know.

    The engine never calls ``on_opponent_move``, so the opponent's actions are
    deduced by comparing consecutive :class:`GameState` snapshots.  One thing
    stays invisible: if the opponent beats our attack and we hold no card to
    add, the round closes before we see which cards were used.  Such rounds are
    logged as ``HIDDEN_BEAT`` and resolved statistically by the belief model.
    """

    def __init__(self, trump_suit: str) -> None:
        self.codec: CardCodec = CardCodec(trump_suit)
        self.events: list[OpponentEvent] = [OpponentEvent(EventKind.DRAW, count=HAND_LIMIT)]
        self.known: int = 0  # certainly in the opponent's hand
        self.uncertain: int = 0  # still in that hand unless spent in a hidden beat
        self.discarded: int = 0  # seen going to the discard pile
        self.hidden: int = 0  # number of discarded cards we never saw
        self.hand: int = 0
        self.attack: int = 0
        self.defence: int = 0
        self.fresh: int = 0  # attacking cards that still have to be beaten
        self.deck: int = INITIAL_DECK
        self.opponent_count: int = HAND_LIMIT
        self.round_number: int = 0
        self.last_opening: int = 0  # size of the opponent's latest opening attack
        self.rule_breaker: bool = False  # partial defence seen in this game?
        self._opponent_opened: bool = False
        self._first_draw_done: bool = False
        self._last_action: _OwnAction = _OwnAction.NONE

    # -- public API ---------------------------------------------------------

    @property
    def table(self) -> int:
        """All cards lying on the table."""
        return self.attack | self.defence

    @property
    def unseen(self) -> int:
        """Cards whose location is unknown (deck, opponent, or hidden discards)."""
        visible = self.hand | self.table | self.discarded | self.known | self.uncertain
        return FULL_DECK & ~visible

    @property
    def style(self) -> int:
        """Opponent style as seen by the value network (one of 14 categories)."""
        return min(self.last_opening, TABLE_LIMIT) + (TABLE_LIMIT + 1) * self.rule_breaker

    def is_new_game(self, state: GameState) -> bool:
        """Tell whether *state* cannot belong to the game tracked so far."""
        return (
            state.trump_suit != self.codec.trump_suit
            or state.round_number < self.round_number
            or state.deck_size > self.deck
        )

    def observe(self, state: GameState) -> None:
        """Digest the snapshot passed to ``make_move``."""
        hand = self.codec.mask(state.hand)
        attack = self.codec.mask(card for card, _ in state.table)
        defence = self.codec.mask(card for _, card in state.table if card is not None)
        fresh = self.codec.mask(state.undefended_cards)

        if self.round_number == 0:
            self._opponent_opened = not state.is_attacking
        elif state.round_number == self.round_number:
            self._continue_round(state.is_attacking, defence, fresh)
        else:
            self._close_round(state, hand)

        self.hand, self.attack, self.defence, self.fresh = hand, attack, defence, fresh
        if not state.is_attacking and state.round_number != self.round_number:
            self._log_play(OpponentEvent(EventKind.ATTACK, cards=attack))
            self.last_opening = attack.bit_count()
        self.round_number = state.round_number
        self.deck = state.deck_size
        self.opponent_count = state.opponent_card_count
        if not self._is_consistent():
            self._resynchronise()

    def record(self, move: Move) -> None:
        """Remember our own move so that the next snapshot can be interpreted."""
        if isinstance(move, AttackMove):
            cards = self.codec.mask(move.cards)
            self.hand &= ~cards
            self.attack |= cards
            self.fresh = cards
            self._last_action = _OwnAction.ATTACK
        elif isinstance(move, DefendMove):
            cards = self.codec.mask(beater for _, beater in move.beats)
            self.hand &= ~cards
            self.defence |= cards
            self._last_action = _OwnAction.BEAT
        elif isinstance(move, TakeMove):
            self._last_action = _OwnAction.TAKE
        else:
            self._last_action = _OwnAction.PASS

    # -- interpretation of snapshots ----------------------------------------

    def _log_play(self, event: OpponentEvent) -> None:
        """Log an event in which the opponent openly plays ``event.cards``."""
        self.events.append(event)
        self.known &= ~event.cards
        self.uncertain &= ~event.cards

    def _continue_round(self, attacking: bool, defence: int, fresh: int) -> None:
        """Same round: the opponent has beaten our cards or added new ones."""
        if attacking:
            beaters = defence & ~self.defence
            self._log_play(OpponentEvent(EventKind.BEAT, beaters, self.fresh))
        else:
            room = TABLE_LIMIT - self.attack.bit_count()
            self._log_play(OpponentEvent(EventKind.ADD, fresh, same_ranks(self.attack), room))

    def _close_round(self, state: GameState, hand: int) -> None:
        """The previous round is over: deduce how, then account for the draws."""
        kept = self.hand
        table = self.table
        if self._last_action is _OwnAction.TAKE:
            kept |= table
        own_draw = (hand & ~kept).bit_count()
        drawn = max(0, self.deck - state.deck_size - own_draw)
        on_table = 0 if state.is_attacking else len(state.table)
        before_draw = state.opponent_card_count + on_table - drawn

        if self._last_action is _OwnAction.ATTACK:
            if state.is_attacking:  # the attacker only stays on if the defender took
                self.events.append(OpponentEvent(EventKind.TAKE, table, self.fresh))
                self.known |= table
            else:
                self._close_unseen_defence(before_draw)
        elif self._last_action is not _OwnAction.TAKE:
            self.discarded |= table
            room = TABLE_LIMIT - self.attack.bit_count()
            if self._last_action is _OwnAction.BEAT and room and before_draw:
                self.events.append(OpponentEvent(EventKind.ADD, 0, same_ranks(self.attack), room))
        if drawn:
            trump_first = self._opponent_opened and not self._first_draw_done
            self.events.append(OpponentEvent(EventKind.DRAW, count=drawn, trump_first=trump_first))
        self._first_draw_done = True

    def _close_unseen_defence(self, before_draw: int) -> None:
        """Our attack was answered, but the round closed before we saw how."""
        size = self.fresh.bit_count()
        surplus = before_draw - (self.opponent_count - size)
        picked_up = min(size, max(0, surplus // 2))
        taken = 0
        if picked_up:  # partial defence: presumably the hardest cards were kept
            self.rule_breaker = True
            taken = self.fresh & ~lowest(self.fresh, size - picked_up)
        beaten = self.fresh & ~taken
        if beaten:
            count = beaten.bit_count()
            self.events.append(OpponentEvent(EventKind.HIDDEN_BEAT, context=beaten, count=count))
            self.hidden += count
            self.uncertain |= self.known
            self.known = 0
        if taken:
            self.events.append(OpponentEvent(EventKind.TAKE, cards=taken))
            self.known |= taken
        self.discarded |= self.table & ~taken

    # -- safety net ---------------------------------------------------------

    def _is_consistent(self) -> bool:
        """Check that every card is accounted for exactly once."""
        held = self.known | self.uncertain
        visible = self.hand | self.table
        spare = self.unseen.bit_count() + held.bit_count()
        return (
            not visible & (self.discarded | held)
            and not self.discarded & held
            and self.known.bit_count() <= self.opponent_count
            and spare == self.deck + self.opponent_count + self.hidden
        )

    def _resynchronise(self) -> None:
        """Fall back to what the current snapshot alone proves."""
        self.discarded &= ~(self.hand | self.table)
        self.known = self.uncertain = 0
        self.hidden = self.unseen.bit_count() - self.deck - self.opponent_count
        if self.hidden < 0:  # an earlier deduction about discards was wrong
            self.discarded = 0
            self.hidden = max(0, self.unseen.bit_count() - self.deck - self.opponent_count)
        self.events = [OpponentEvent(EventKind.DRAW, count=self.opponent_count)]


# ---------------------------------------------------------------------------
#  Belief about the opponent's hidden cards
# ---------------------------------------------------------------------------


@dataclass(slots=True)
class World:
    """A hypothetical placement of all unseen cards.

    Attributes:
        opponent: The opponent's complete hand.
        deck: Cards still in the draw pile in an unordered set.
        weight: How many posterior samples agree on this placement.
    """

    opponent: int
    deck: int
    weight: int = 1


@dataclass(frozen=True, slots=True)
class HabitModel:
    """Likelihoods linking a hand to the actions observed from it.

    Each value is the relative probability of an action that contradicts the
    usual habits of Durak players (lead low, beat cheaply, add what you can,
    take only when forced).  ``1.0`` would mean "carries no information".
    """

    takes_although_able: float = 0.11
    beats_expensively: float = 0.15
    leads_with_cheaper_left: float = 0.55
    keeps_plain_add: float = 0.40
    keeps_trump_add: float = 0.80


@dataclass(frozen=True, slots=True)
class _Step:
    """An event together with values precomputed for the sampling loop."""

    event: OpponentEvent
    cards: tuple[int, ...]  # the cards played, one by one
    cheaper: list[int]  # for each of them, all cheaper cards of the deck
    seen_later: int  # cards that turned up afterwards, so were not spent here


_PLAYS: Final[frozenset[EventKind]] = frozenset({EventKind.ATTACK, EventKind.ADD, EventKind.BEAT})


class BeliefModel:
    """Sample opponent hands from the posterior given everything observed.

    A sample is a complete alternative history: which card arrived with which
    draw, and which unseen cards were spent in hidden beats.  Replaying the
    history shows what the opponent held at every decision, so each decision
    contributes a likelihood factor.  The weighted samples are then
    resampled to equally likely worlds (importance sampling).
    """

    def __init__(self, rng: random.Random, samples: int, habits: HabitModel) -> None:
        self._rng: random.Random = rng
        self._samples: int = samples
        self._habits: HabitModel = habits

    def worlds(self, tracker: GameTracker, size: int) -> list[World]:
        """Return worlds whose weights add up to (about) *size*."""
        unseen = tracker.unseen
        fixed = tracker.known | tracker.uncertain
        unknown = tracker.opponent_count - tracker.known.bit_count()
        if not tracker.hidden and unknown == unseen.bit_count():
            return [World(fixed | unseen, 0)]
        if not tracker.hidden and unknown <= 0:
            return [World(fixed, unseen)]

        script = self._compile(tracker.events)
        drawn: list[tuple[int, int, float]] = []
        total = 0.0
        for _ in range(self._samples):
            sample = self._simulate(tracker, script)
            if sample is not None:
                drawn.append(sample)
                total += sample[2]
        if total <= 0.0:
            return self._uniform_worlds(tracker, size)
        return self._resample(drawn, total, size)

    # -- one hypothetical history -------------------------------------------

    @staticmethod
    def _compile(events: list[OpponentEvent]) -> list[_Step]:
        """Precompute what the inner loop needs from each event."""
        script: list[_Step] = []
        seen_later = 0
        for event in reversed(events):
            cards = bits(event.cards) if event.kind in _PLAYS else ()
            script.append(_Step(event, cards, [CHEAPER[card] for card in cards], seen_later))
            seen_later |= event.cards
        return script[::-1]

    def _simulate(self, tracker: GameTracker, script: list[_Step]) -> tuple[int, int, float] | None:
        """Sample one history and return (opponent hand, deck, weight)."""
        pick = self._rng.random
        available = tracker.unseen | tracker.uncertain
        spent: list[int] = []
        if tracker.hidden:
            for step in script:
                if step.event.kind is EventKind.HIDDEN_BEAT:
                    beaters = self._guess_beaters(step.event.context, available & ~step.seen_later)
                    if not beaters:
                        return None
                    available ^= beaters
                    spent.append(beaters)

        # Forward pass: every card the opponent played came from a random earlier draw.
        batches: list[int] = []
        slots: list[int] = []  # draw number of each unidentified card in that hand
        known = 0
        hidden_beats = iter(spent)
        for step in script:
            event = step.event
            kind = event.kind
            if kind is EventKind.DRAW:
                slots.extend([len(batches)] * event.count)
                batches.append(0)
                continue
            if kind is EventKind.TAKE:
                known |= event.cards
                continue
            played = step.cards if kind is not EventKind.HIDDEN_BEAT else bits(next(hidden_beats))
            for card in played:
                if known & card:
                    known ^= card
                    continue
                if not slots:
                    return None
                index = int(pick() * len(slots))
                batches[slots[index]] |= card
                slots[index] = slots[-1]
                slots.pop()

        deck = tracker.unseen & available
        if len(slots) != tracker.opponent_count - known.bit_count():
            return None
        pool = list(bits(deck))
        # Normally zero, positive if a rule breaker forced us to drop the history.
        lost = len(pool) - len(slots) - tracker.deck
        if lost < 0:
            return None
        for position in range(len(slots) + lost):
            index = position + int(pick() * (len(pool) - position))
            card = pool[index]
            pool[index] = pool[position]
            deck ^= card
            if position < len(slots):
                batches[slots[position]] |= card
        weight = self._replay(script, batches, spent)
        # With the opening stock intact its first card is a trump. Conditional
        # on this unordered deck, any one of its cards could be first.
        if tracker.deck == INITIAL_DECK:
            weight *= (deck & TRUMPS).bit_count()
        return known | self._remaining(script, batches, spent), deck, weight

    def _guess_beaters(self, attack: int, available: int) -> int:
        """Pick random cards that could have beaten *attack* unseen."""
        pick = self._rng.random
        chosen = 0
        for card in reversed(bits(attack)):
            options = bits(beaters_of(card) & available & ~chosen)
            if not options:
                return 0
            chosen |= options[int(pick() * len(options))]
        return chosen

    def _replay(self, script: list[_Step], batches: list[int], spent: list[int]) -> float:
        """Multiply the likelihoods of all decisions in this history."""
        habits = self._habits
        likelihood = 1.0
        hand = 0
        draw = hidden = 0
        for step in script:
            event = step.event
            kind = event.kind
            cards = event.cards
            if kind is EventKind.DRAW:
                batch = batches[draw]
                draw += 1
                hand |= batch
                if event.trump_first:  # P(first card of the draw is a trump | cards drawn)
                    likelihood *= (batch & TRUMPS).bit_count() / event.count
                continue
            if kind is EventKind.ATTACK:
                rest = hand & ~cards
                # A non-trump batch smaller than the opening limit often
                # means that the other player saved just their trumps.
                if (rest and not (cards & TRUMPS) and not (rest & ~TRUMPS)
                        and 2 <= cards.bit_count() < 6):
                    likelihood *= min(8, 3 ** rest.bit_count())
                cheaper = 0
                for mask in step.cheaper:
                    cheaper += (rest & mask).bit_count()
                if cheaper:
                    likelihood *= habits.leads_with_cheaper_left ** min(cheaper, 6)
            elif kind is EventKind.ADD:
                rest = hand & event.context & ~cards
                if rest and cards.bit_count() < event.count:
                    trumps = (rest & TRUMPS).bit_count()
                    plain = rest.bit_count() - trumps
                    likelihood *= habits.keeps_plain_add ** min(plain, 4)
                    likelihood *= habits.keeps_trump_add ** min(trumps, 4)
            elif kind is EventKind.TAKE:
                if event.context and cheapest_defence(event.context, hand):
                    likelihood *= habits.takes_although_able
                hand |= cards
                continue
            else:
                if kind is EventKind.HIDDEN_BEAT:
                    cards = spent[hidden]
                    hidden += 1
                if cheapest_defence(event.context, hand) != cards:
                    likelihood *= habits.beats_expensively
            hand &= ~cards
        return likelihood

    @staticmethod
    def _remaining(script: list[_Step], batches: list[int], spent: list[int]) -> int:
        """Cards the opponent drew from the deck and still holds."""
        hand = 0
        for batch in batches:
            hand |= batch
        for beaters in spent:
            hand &= ~beaters
        for step in script:
            if step.event.kind in _PLAYS:
                hand &= ~step.event.cards
        return hand

    # -- turning samples into worlds ----------------------------------------

    def _resample(
        self, drawn: list[tuple[int, int, float]], total: float, size: int
    ) -> list[World]:
        """Systematic resampling, merging identical worlds."""
        merged: dict[tuple[int, int], World] = {}
        stride = total / size
        if stride == 0.0:
            # Tiny positive weights may underflow when divided into strata.
            opponent, deck, _ = max(drawn, key=lambda x: x[2])
            return [World(opponent, deck, size)]
        position = self._rng.random() * stride
        accumulated = 0.0
        for opponent, deck, weight in drawn:
            accumulated += weight
            copies = 0
            while position < accumulated:
                copies += 1
                position += stride
            if copies:
                world = merged.get((opponent, deck))
                if world is None:
                    merged[opponent, deck] = World(opponent, deck, copies)
                else:
                    world.weight += copies
        result = list(merged.values())
        self._rng.shuffle(result)
        return result

    def _uniform_worlds(self, tracker: GameTracker, size: int) -> list[World]:
        """Fallback that ignores the history: any unseen cards are possible."""
        pool = list(bits(tracker.unseen))
        fixed = tracker.known | tracker.uncertain
        need = tracker.opponent_count - fixed.bit_count()
        if need < 0:
            fixed = tracker.known
            pool = list(bits(tracker.unseen | tracker.uncertain))
            need = tracker.opponent_count - fixed.bit_count()
        need = min(max(need, 0), len(pool))
        result: list[World] = []
        for _ in range(size):
            self._rng.shuffle(pool)
            opponent = fixed + sum(pool[:need])
            result.append(World(opponent, sum(pool[need : need + tracker.deck])))
        return result


# ---------------------------------------------------------------------------
#  Learned position evaluation
# ---------------------------------------------------------------------------

Vector = tuple[float, ...]

# Layout of the one-hot "count" features (one embedding row per feature value).
_MAX_COUNT: Final[int] = 30
_ATTACKER_OFFSET: Final[int] = INITIAL_DECK + 1  # rows 0..24: deck size after the draw
_DEFENDER_OFFSET: Final[int] = _ATTACKER_OFFSET + _MAX_COUNT + 1
_ATTACKER_DRAW_OFFSET: Final[int] = _DEFENDER_OFFSET + _MAX_COUNT + 1
_DEFENDER_DRAW_OFFSET: Final[int] = _ATTACKER_DRAW_OFFSET + HAND_LIMIT + 1
_TOOK_OFFSET: Final[int] = _DEFENDER_DRAW_OFFSET + HAND_LIMIT + 1
_STYLE_OFFSET: Final[int] = _TOOK_OFFSET + 2
_COUNT_FEATURES: Final[int] = _STYLE_OFFSET + 2 * (TABLE_LIMIT + 1)
_CACHE_LIMIT: Final[int] = 20_000  # a suit has at most 3**9 legal states


class _WeightReader:
    """Sequential reader for zlib-compressed, 8-bit quantised weights.

    Every matrix is stored as a float32 scale followed by int8 values.
    """

    def __init__(self, blob: str) -> None:
        self._data: bytes = zlib.decompress(base64.b85decode(blob))
        self._offset: int = 0

    def matrix(self, rows: int, columns: int) -> list[Vector]:
        """Read a ``rows x columns`` matrix as a list of row tuples."""
        (scale,) = struct.unpack_from("<f", self._data, self._offset)
        start = self._offset + 4
        self._offset = start + rows * columns
        values = struct.unpack_from(f"<{rows * columns}b", self._data, start)
        return [
            tuple([scale * value for value in values[row * columns : (row + 1) * columns]])
            for row in range(rows)
        ]

    def exhausted(self) -> bool:
        """Tell whether the whole blob has been consumed."""
        return self._offset == len(self._data)


class _SuitTable(dict[int, Vector]):
    """Memoised output of a small two-layer network applied to one suit.

    The key packs the rank bits fed to the network, the value is its output
    vector.  Entries are pure functions of the key: keeping them between games
    is an optimisation, not a memory of past games.
    """

    def __init__(self, reader: _WeightReader, inputs: int, hidden: int, width: int) -> None:
        super().__init__()
        self._first: list[Vector] = reader.matrix(inputs, hidden)
        self._bias: Vector = reader.matrix(1, hidden)[0]
        self._second: list[Vector] = reader.matrix(hidden, width)

    def __missing__(self, key: int) -> Vector:
        levels = list(self._bias)
        for index, row in enumerate(self._first):
            if key >> index & 1:
                levels = [level + weight for level, weight in zip(levels, row)]
        output = [0.0] * len(self._second[0])
        for level, row in zip(levels, self._second):
            if level > 0.0:
                output = [value + level * weight for value, weight in zip(output, row)]
        if len(self) >= _CACHE_LIMIT:
            self.clear()
        self[key] = result = tuple(output)
        return result


class ValueNetwork:
    """Probability that the player who attacks next wins the game.

    It judges the position *between* two rounds, before the players draw.
    Each suit is embedded by a small shared network (plain suits are
    interchangeable, trumps have their own weights).  The embeddings are summed
    with terms for the undrawn cards, the hand sizes and the opponent's style,
    then read out as ``sum(v * (linear + quadratic * v))`` over all positive
    components ``v``.  The weights come from self-play against a league of bots.
    """

    HIDDEN: Final[int] = 48
    DECK_HIDDEN: Final[int] = 16
    WIDTH: Final[int] = 48

    def __init__(self, blob: str) -> None:
        reader = _WeightReader(blob)
        self.plain: _SuitTable = _SuitTable(reader, 2 * RANK_COUNT, self.HIDDEN, self.WIDTH)
        self.trump: _SuitTable = _SuitTable(reader, 2 * RANK_COUNT, self.HIDDEN, self.WIDTH)
        self._plain_deck: _SuitTable = _SuitTable(reader, RANK_COUNT, self.DECK_HIDDEN, self.WIDTH)
        self._trump_deck: _SuitTable = _SuitTable(reader, RANK_COUNT, self.DECK_HIDDEN, self.WIDTH)
        self._counts: list[Vector] = reader.matrix(_COUNT_FEATURES, self.WIDTH)
        self.linear: Vector = reader.matrix(1, self.WIDTH)[0]
        self.quadratic: Vector = reader.matrix(1, self.WIDTH)[0]
        self.bias: float = reader.matrix(1, 1)[0][0]
        self._count_vectors: dict[tuple[RoundSizes, bool], Vector] = {}
        if not reader.exhausted():
            raise ValueError("weight blob does not match the network layout")

    def deck_vector(self, deck: int, style: int) -> Vector:
        """Contribution of the undrawn cards and the opponent's attacking style."""
        rows = zip(
            self._plain_deck[deck & SUIT_BITS],
            self._plain_deck[deck >> 9 & SUIT_BITS],
            self._plain_deck[deck >> 18 & SUIT_BITS],
            self._trump_deck[deck >> TRUMP_SHIFT],
            self._counts[_STYLE_OFFSET + style],
        )
        return tuple([sum(row) for row in rows])

    def count_vector(self, sizes: RoundSizes, took: bool) -> Vector:
        """Contribution of the hand sizes before and after the draw (memoised)."""
        known = self._count_vectors.get((sizes, took))
        if known is not None:
            return known
        rows = zip(
            self._counts[sizes.deck],
            self._counts[_ATTACKER_OFFSET + min(sizes.attacker, _MAX_COUNT)],
            self._counts[_DEFENDER_OFFSET + min(sizes.defender, _MAX_COUNT)],
            self._counts[_ATTACKER_DRAW_OFFSET + sizes.attacker_draw],
            self._counts[_DEFENDER_DRAW_OFFSET + sizes.defender_draw],
            self._counts[_TOOK_OFFSET + took],
        )
        result = tuple([sum(row) for row in rows])
        self._count_vectors[sizes, took] = result
        return result


class RoundSizes(NamedTuple):
    """Hand and deck sizes at the start of the next round."""

    attacker: int
    defender: int
    deck: int
    attacker_draw: int
    defender_draw: int

    @classmethod
    def after_draw(cls, attacker: int, defender: int, deck: int, took: bool) -> RoundSizes:
        """Apply the engine's draw rule.

        The player who attacked in the finished round always draws first, and
        attacks again only if the defender *took* the cards.
        """
        first, second = (attacker, defender) if took else (defender, attacker)
        first_draw = min(max(0, HAND_LIMIT - first), deck)
        second_draw = min(max(0, HAND_LIMIT - second), deck - first_draw)
        attacker_draw, defender_draw = (
            (first_draw, second_draw) if took else (second_draw, first_draw)
        )
        return cls(
            attacker + attacker_draw,
            defender + defender_draw,
            deck - first_draw - second_draw,
            attacker_draw,
            defender_draw,
        )


# ---------------------------------------------------------------------------
#  One-round look-ahead
# ---------------------------------------------------------------------------


_SHOWDOWN: Final[float] = -1.0  # marks "depends on whether the last cards match"


@functools.lru_cache(maxsize=1 << 15)
def ways_to_add(matching: int, room: int) -> tuple[int, ...]:
    """A few representative additions: all matching cards, all plain ones, one."""
    options = [lowest(matching, room), lowest(matching & ~TRUMPS, room), lowest(matching, 1)]
    return tuple(cards for cards in dict.fromkeys(options) if cards)


class WorldEvaluator:
    """Evaluate our options in one fully specified world.

    The rest of the current round is searched explicitly (beat or take, add or
    stop).  The position after the round is judged by the rules when they
    already decide the game, and by the value network otherwise.  Every value
    is the probability that *we* win.
    """

    def __init__(
        self,
        world: World,
        networks: tuple[ValueNetwork, ValueNetwork],
        deck_size: int,
        style: int,
        settings: Settings,
    ) -> None:
        self.weight: int = world.weight
        self._opponent: int = world.opponent
        self._undrawn: int = world.deck
        self._networks: tuple[ValueNetwork, ValueNetwork] = networks
        self._deck_size: int = deck_size
        self._style: int = style
        self._rule_breaker: bool = style > TABLE_LIMIT
        self._settings: Settings = settings
        self._deck_vectors: dict[bool, Vector] = {}
        self._contexts: dict[int, Vector | float] = {}

    # -- our options ----------------------------------------------------------

    def attack(self, hand: int, cards: int, table: int, placed: int, ranks: int) -> float:
        """We play *cards*, either opening the round or adding to *table*."""
        return self._reply(
            hand & ~cards,
            self._opponent,
            table | cards,
            cards,
            placed + cards.bit_count(),
            ranks,
            True,
        )

    def stop(self, hand: int) -> float:
        """We add nothing: the round ends and the opponent attacks next."""
        return self._outcome(self._opponent, hand, False, False)

    def take(self, hand: int, table: int) -> float:
        """We pick up the table and the opponent attacks again."""
        return self._outcome(self._opponent, hand | table, True, False)

    def beat(self, hand: int, beaters: int, table: int, placed: int, ranks: int) -> float:
        """We beat everything with *beaters* and the opponent may add cards."""
        return self._continuation(
            self._opponent, hand & ~beaters, table | beaters, placed, ranks, False
        )

    # -- search within the round ------------------------------------------------

    def _reply(
        self,
        attacker: int,
        defender: int,
        table: int,
        fresh: int,
        placed: int,
        ranks: int,
        i_attack: bool,
    ) -> float:
        """The defender must take the table or beat the *fresh* cards."""
        beaters = cheapest_defence(fresh, defender)
        if self._rule_breaker and i_attack and not beaters:
            used, stopped = partial_defence(fresh, defender)
            if used:  # the rest is picked up, yet the defender attacks next
                return self._outcome(defender & ~used | fresh & ~stopped, attacker, False, False)
        taken = self._outcome(attacker, defender | table, True, i_attack)
        if not beaters:
            return taken
        beaten = self._continuation(
            attacker, defender & ~beaters, table | beaters, placed, ranks, i_attack
        )
        if self._rule_breaker and i_attack:
            return beaten
        if not i_attack:
            return max(taken, beaten)
        if beaten <= taken:
            return beaten
        # Many opponents beat whenever they can, even when taking is better.
        return taken + self._settings.eager_defender * (beaten - taken)

    def _continuation(
        self, attacker: int, defender: int, table: int, placed: int, ranks: int, i_attack: bool
    ) -> float:
        """Everything is beaten: the attacker stops or adds matching cards."""
        best = self._outcome(defender, attacker, False, not i_attack)
        room = TABLE_LIMIT - placed
        matching = attacker & ranks
        if room and matching:
            for cards in ways_to_add(matching, room):
                value = self._reply(
                    attacker & ~cards,
                    defender,
                    table | cards,
                    cards,
                    placed + cards.bit_count(),
                    ranks,
                    i_attack,
                )
                if value > best if i_attack else value < best:
                    best = value
        return best

    # -- evaluation between rounds ------------------------------------------------

    def _outcome(self, attacker: int, defender: int, took: bool, i_attack: bool) -> float:
        """P(we win) when the round is over. The roles are those of the next round."""
        key = attacker.bit_count() << 8 | defender.bit_count() << 2 | took << 1 | i_attack
        context = self._contexts.get(key)
        if context is None:
            context = self._contexts[key] = self._context(attacker, defender, took, i_attack)
        if isinstance(context, float):
            if context == _SHOWDOWN:
                beatable = cheapest_defence(attacker, defender)
                return self._settings.matched_finish if beatable else 1.0
            return context
        network = self._networks[i_attack]
        plain = network.plain
        total = network.bias
        for a, b, c, d, e, linear, quadratic in zip(
            plain[(defender & SUIT_BITS) << 9 | attacker & SUIT_BITS],
            plain[(defender >> 9 & SUIT_BITS) << 9 | attacker >> 9 & SUIT_BITS],
            plain[(defender >> 18 & SUIT_BITS) << 9 | attacker >> 18 & SUIT_BITS],
            network.trump[defender >> TRUMP_SHIFT << 9 | attacker >> TRUMP_SHIFT],
            context,
            network.linear,
            network.quadratic,
        ):
            level = a + b + c + d + e
            if level > 0.0:
                total += level * (linear + quadratic * level)
        chance = 1.0 / (1.0 + math.exp(-total))
        return chance if i_attack else 1.0 - chance

    def _context(self, attacker: int, defender: int, took: bool, i_attack: bool) -> Vector | float:
        """Decide the game by rule if possible, else prepare the network input."""
        sizes = RoundSizes.after_draw(
            attacker.bit_count(), defender.bit_count(), self._deck_size, took
        )
        if sizes.deck == 0:
            if not sizes.attacker and not sizes.defender:
                return self._settings.stalemate
            if not sizes.attacker or not sizes.defender:
                return float(i_attack == (not sizes.attacker))
            if i_attack and sizes.attacker <= TABLE_LIMIT:
                # We play our whole hand at once: only a full beat with the
                # opponent's very last cards could spoil it.
                if sizes.attacker != sizes.defender:
                    return 1.0
                if self._deck_size == 0:
                    return _SHOWDOWN
                return self._settings.blind_finish
        network = self._networks[i_attack]
        base = self._deck_vectors.get(i_attack)
        if base is None:
            base = self._deck_vectors[i_attack] = network.deck_vector(self._undrawn, self._style)
        return tuple([a + b for a, b in zip(base, network.count_vector(sizes, took))])


# ---------------------------------------------------------------------------
#  Decision making
# ---------------------------------------------------------------------------


@dataclass(frozen=True, slots=True)
class Settings:
    """Tunable constants of the strategy.

    Attributes:
        histories: Monte Carlo histories sampled per decision.
        race: ``(worlds, survivors)`` stages: all candidate moves are compared
            in the first few worlds, only the best ones in the later worlds.
        eager_defender: Chance that an opponent beats an attack although taking
            would hurt us more.
        stalemate: Value of both hands running out together.  The official
            engine then loops forever and freezes the whole tournament, so the
            bot avoids it at almost any price.  Set it to ``0.5`` if the
            organisers fix the engine to score a draw.
        matched_finish: Value of attacking with an empty deck when the opponent
            has equally many cards and can beat all of ours.
        blind_finish: Same position when freshly drawn cards are still unknown.
        time_limit: Soft CPU budget in seconds, checked between sampled hands.
        habits: Behavioural model used for inferring the opponent's hand.
    """

    histories: int = 300
    race: tuple[tuple[int, int], ...] = ((10, 16), (32, 6), (88, 1))
    eager_defender: float = 0.75
    stalemate: float = -5.0
    matched_finish: float = 0.1
    blind_finish: float = 0.97
    time_limit: float = 0.24
    habits: HabitModel = HabitModel()


_Score = Callable[[WorldEvaluator, int], float]
_ENUMERATION_LIMIT: Final[int] = 7  # larger hands use selected batches and swaps


def possible_holdings(t: GameTracker) -> int:
    """Superset of the opposing hand, deliberately including hidden discards."""
    return FULL_DECK & ~(t.table | t.hand | t.discarded)


def risky_exit(t: GameTracker) -> bool:
    """Can playing our last cards let both hands empty together?"""
    return (not t.deck and t.hand.bit_count() == t.opponent_count
            and bool(cheapest_defence(t.hand, possible_holdings(t))))


@functools.lru_cache(maxsize=8192)
def strong_batches(hand: int, limit: int = 6) -> tuple[int, ...]:
    """Maximal attacks under the harder-to-cover partial order.

    Each trump dominates any plain card. Within a suit, replacing a lower
    rank by a higher one never gives the defender additional options.
    Enumerate allocations of the remaining slots among the three suits.
    """
    if hand.bit_count() <= limit:
        return (hand,)
    power = sum(bits(hand & TRUMPS)[-limit:])
    room = limit - power.bit_count()
    if not room:
        return (power,)
    piles: list[list[int]] = []
    for shift in PLAIN_SHIFTS:
        pile = [0]
        for c in reversed(bits(hand & (SUIT_BITS << shift))[-room:]):
            pile.append(pile[-1] | c)
        piles.append(pile)
    x, y, z = piles
    return tuple(power | a | b | z[room-i-j]
                 for i, a in enumerate(x) for j, b in enumerate(y)
                 if 0 <= room-i-j < len(z))


def closing_lead(t: GameTracker) -> int:
    """Look for a sure finish on this lead or immediately after a pickup."""
    n = t.hand.bit_count()
    if not t.deck and n <= 6:
        if n == 1 or not risky_exit(t):
            return t.hand
        return 0
    if n + t.deck <= 12 and n >= 6:
        pool = possible_holdings(t)
        for attack in strong_batches(t.hand):
            if t.opponent_count < 6 or not cheapest_defence(attack, pool):
                return attack
    return 0


def two_pickups(t: GameTracker, leads: list[int]) -> int:
    """Certify a win through two pickups without assuming particular draws.

    Each pickup subtracts its batch size from our hand plus the stock. Even
    after giving every unknown card to the defender, we require an unbeatable
    first batch and an unbeatable reserve. The reserve can be padded to six
    on the second turn. More cards cannot make a forced take defendable.
    """
    pool = possible_holdings(t)
    burden = t.hand.bit_count() + t.deck
    for lead in leads:
        k = lead.bit_count()
        if burden - k > 12 or lead == t.hand:
            continue
        if k <= t.opponent_count and cheapest_defence(lead, pool):
            continue
        for reserve in strong_batches(t.hand ^ lead):
            if not cheapest_defence(reserve, pool | lead):
                return lead
    return 0


class Strategist:
    """Choose moves by comparing their average value over sampled worlds."""

    def __init__(
        self,
        networks: tuple[ValueNetwork, ValueNetwork],
        settings: Settings,
        rng: random.Random,
    ) -> None:
        self._networks: tuple[ValueNetwork, ValueNetwork] = networks
        self._settings: Settings = settings
        self._deadline: float = 0.0
        self._belief: BeliefModel = BeliefModel(rng, settings.histories, settings.habits)

    # -- the three kinds of decisions -------------------------------------------

    def start_search(self) -> None:
        """Begin the soft CPU budget before sampling and generating moves."""
        self._deadline = time.process_time() + self._settings.time_limit

    def open_round(self, tracker: GameTracker) -> int:
        """Choose the opening attack (never empty)."""
        hand = tracker.hand
        size = hand.bit_count()
        finish = closing_lead(tracker)
        if finish:
            return finish
        if size <= _ENUMERATION_LIMIT:
            candidates = self._all_attacks(hand)
            if hand in candidates and risky_exit(tracker):
                candidates.remove(hand)
        else:
            candidates = self._large_attacks(hand)
        if 12 < size + tracker.deck <= 18:
            forced = two_pickups(tracker, candidates)
            if forced:
                return forced
        evaluators = self._evaluators(tracker)

        def score(evaluator: WorldEvaluator, cards: int) -> float:
            return evaluator.attack(hand, cards, 0, 0, same_ranks(cards))

        if size > _ENUMERATION_LIMIT:
            # One local pass on the most promising large-hand attack.
            sample = evaluators[:3]
            best = self._best(candidates, sample, score)
            seen = set(candidates)
            for out in bits(best):
                for card in bits(hand ^ best):
                    trial = best ^ out ^ card
                    if trial not in seen:
                        candidates.append(trial)
        return self._race(candidates, evaluators, score)

    def add_cards(self, tracker: GameTracker) -> int:
        """Choose cards to add after a successful defence (0 = stop)."""
        hand, table = tracker.hand, tracker.table
        placed = tracker.attack.bit_count()
        ranks = same_ranks(tracker.attack)
        matching = hand & ranks
        room = TABLE_LIMIT - placed
        if not matching or room <= 0:
            return 0
        options = bits(lowest(matching, _ENUMERATION_LIMIT))
        candidates = [0] + [
            sum(subset)
            for size in range(1, min(room, len(options)) + 1)
            for subset in itertools.combinations(options, size)
        ]

        def score(evaluator: WorldEvaluator, cards: int) -> float:
            if not cards:
                return evaluator.stop(hand)
            return evaluator.attack(hand, cards, table, placed, ranks)

        if hand in candidates and risky_exit(tracker):
            candidates.remove(hand)
        return self._race(candidates, self._evaluators(tracker), score)

    def defend(self, tracker: GameTracker) -> int:
        """Choose the beating cards (0 = take the table)."""
        hand, table = tracker.hand, tracker.table
        beaters = cheapest_defence(tracker.fresh, hand)
        if not beaters:
            return 0
        if not tracker.deck:
            left = (hand ^ beaters).bit_count()
            if not tracker.opponent_count:
                return 0
            if left <= 6 and left != tracker.opponent_count:
                return beaters
            if left == 1 and tracker.opponent_count == 1:
                return 0 if cheapest_defence(hand ^ beaters, possible_holdings(tracker)) else beaters
        placed = tracker.attack.bit_count()
        ranks = same_ranks(tracker.attack)

        def score(evaluator: WorldEvaluator, cards: int) -> float:
            if not cards:
                return evaluator.take(hand, table)
            return evaluator.beat(hand, cards, table, placed, ranks)

        return self._race([0, beaters], self._evaluators(tracker), score)

    # -- candidate generation -----------------------------------------------------

    @staticmethod
    def _all_attacks(hand: int) -> list[int]:
        """Every legal opening attack, largest first."""
        cards = bits(hand)
        return [
            sum(subset)
            for size in range(min(TABLE_LIMIT, len(cards)), 0, -1)
            for subset in itertools.combinations(cards, size)
        ]

    @staticmethod
    def _large_attacks(hand: int) -> list[int]:
        """Mix cheap batches, suit concentrations and pressure by trumps."""
        options: dict[int, None] = {}
        for n in range(6, 0, -1):
            options[lowest(hand, n)] = None
        for shift in PLAIN_SHIFTS:
            suit = hand & (SUIT_BITS << shift)
            if suit:
                for n in (6, 4):
                    for pile in (sum(bits(suit)[:n]), sum(bits(suit)[-n:])):
                        options[pile | lowest(hand ^ pile, n - pile.bit_count())] = None
                        options[pile] = None
        for trump in bits(hand & TRUMPS):
            for n in (1, 4, 6):
                options[trump | lowest(hand ^ trump, n - 1)] = None
        for batch in strong_batches(hand):
            options[batch] = None
        for shift in PLAIN_SHIFTS:
            suit = hand & (SUIT_BITS << shift)
            if suit:
                anchor = sum(bits(suit)[-1:])
                options[anchor | lowest(hand ^ anchor, 5)] = None
        return list(options)

    # -- comparing candidates -------------------------------------------------------

    def _evaluators(self, tracker: GameTracker) -> list[WorldEvaluator]:
        """Sample worlds and wrap them for evaluation."""
        worlds = self._belief.worlds(tracker, self._settings.race[-1][0])
        return [
            WorldEvaluator(world, self._networks, tracker.deck, tracker.style, self._settings)
            for world in worlds
        ]

    @staticmethod
    def _best(candidates: list[int], evaluators: list[WorldEvaluator], score: _Score) -> int:
        """Return the candidate with the highest average value."""
        totals = [0.0] * len(candidates)
        for evaluator in evaluators:
            weight = evaluator.weight
            for index, cards in enumerate(candidates):
                totals[index] += weight * score(evaluator, cards)
        return candidates[max(range(len(candidates)), key=totals.__getitem__)]

    def _race(self, candidates: list[int], evaluators: list[WorldEvaluator], score: _Score) -> int:
        """Successive halving: spend most evaluations on the best candidates."""
        if len(candidates) == 1:
            return candidates[0]
        deadline = self._deadline
        totals = dict.fromkeys(candidates, 0.0)
        done = 0
        for worlds, survivors in self._settings.race:
            for evaluator in evaluators[done:worlds]:
                for cards in candidates:
                    totals[cards] += evaluator.weight * score(evaluator, cards)
                if time.process_time() > deadline:
                    return max(candidates, key=totals.__getitem__)
            done = worlds
            candidates = sorted(candidates, key=totals.__getitem__, reverse=True)[:survivors]
        return candidates[0]


# ---------------------------------------------------------------------------
#  Rules at the engine boundary
# ---------------------------------------------------------------------------


def is_legal(state: GameState, move: Move) -> bool:
    """Check a move against the documented rules of the ``durak_bot`` API."""
    if state.is_attacking:
        if isinstance(move, PassMove):
            return bool(state.table) or not state.hand
        if not isinstance(move, AttackMove) or len(set(move.cards)) != len(move.cards):
            return False
        ranks = {card.rank for card, _ in state.table}
        return (
            set(move.cards) <= set(state.hand)
            and len(state.table) + len(move.cards) <= TABLE_LIMIT
            and (not ranks or all(card.rank in ranks for card in move.cards))
        )
    if isinstance(move, TakeMove):
        return True
    if not isinstance(move, DefendMove):
        return False
    attacked = [card for card, _ in move.beats]
    beaters = [card for _, card in move.beats]
    return (
        len(attacked) == len(state.undefended_cards)
        and set(attacked) == set(state.undefended_cards)
        and len(set(beaters)) == len(beaters)
        and set(beaters) <= set(state.hand)
        and all(beater.beats(card, state.trump_suit) for card, beater in move.beats)
    )


def simple_move(state: GameState) -> Move:
    """A legal rule-of-thumb move that needs no memory (used as a safety net)."""
    codec = CardCodec(state.trump_suit)
    hand = codec.mask(state.hand)
    if not state.is_attacking:
        fresh = codec.mask(state.undefended_cards)
        beaters = cheapest_defence(fresh, hand)
        if not beaters or (not state.deck_size and not state.opponent_card_count):
            return TakeMove()
        pairs = pair_defence(fresh, beaters)
        return DefendMove(tuple((codec.card(card), codec.card(by)) for card, by in pairs))
    if state.table or not hand:
        return PassMove()
    size = TABLE_LIMIT if state.deck_size <= HAND_LIMIT else 3
    if not state.deck_size and len(state.hand) == state.opponent_card_count:
        size = min(size, max(1, len(state.hand) - 1))
    return AttackMove(codec.cards(lowest(hand, size)))


# ---------------------------------------------------------------------------
#  The bot
# ---------------------------------------------------------------------------


@functools.cache
def _load_networks() -> tuple[ValueNetwork, ValueNetwork]:
    """Decode the networks once per process: (opponent attacks, we attack)."""
    return ValueNetwork(_OPPONENT_ATTACKS_WEIGHTS), ValueNetwork(_WE_ATTACK_WEIGHTS)


class MyDurakBot(DurakBot):
    """Card-counting Monte Carlo bot with a self-play trained evaluation."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._rng: random.Random = random.Random(0)
        self._strategist: Strategist = Strategist(
            _load_networks(), settings or Settings(), self._rng
        )
        self._tracker: GameTracker | None = None
        self.emergency_moves: int = 0  # times the safety net was needed (should stay 0)

    def get_name(self) -> str:
        """Return the display name used in the tournament table."""
        return "Peak"

    def on_game_start(self, trump_suit: str, hand: tuple[Card, ...] = ()) -> None:
        """Forget the previous game completely.

        Reseeding from the deal makes every game reproducible on its own.
        """
        self._tracker = GameTracker(trump_suit)
        self._rng.seed(f"{trump_suit}:{' '.join(map(str, hand))}")

    def make_move(self, state: GameState) -> Move:
        """Return the move with the best estimated winning chances."""
        if state.is_attacking and not state.hand:
            return PassMove()  # only happens in the engine's endless loop
        if not state.is_attacking and not state.undefended_cards:
            return TakeMove()  # likewise: there is nothing to beat
        try:
            tracker = self._tracker_for(state)
            tracker.observe(state)
            move = self._decide(state, tracker)
            if not is_legal(state, move):
                raise RuntimeError(f"illegal move {move} in {state}")
            tracker.record(move)
            return move
        except Exception:
            self.emergency_moves += 1
            logger.warning("falling back to a simple move", exc_info=True)
            self._tracker = None  # rebuilt from the next snapshot
            return simple_move(state)

    # -- internals -------------------------------------------------------------------

    def _tracker_for(self, state: GameState) -> GameTracker:
        """Return the tracker of the current game.

        ``on_game_start`` normally provides it.  The checks also cover runners
        that skip the hook, or a tracker dropped after an error.
        """
        if self._tracker is None or self._tracker.is_new_game(state):
            self._tracker = GameTracker(state.trump_suit)
        return self._tracker

    def _decide(self, state: GameState, tracker: GameTracker) -> Move:
        """Translate the strategist's card sets into engine moves."""
        self._strategist.start_search()
        codec = tracker.codec
        if state.is_attacking:
            if state.table:
                cards = self._strategist.add_cards(tracker)
                return AttackMove(codec.cards(cards)) if cards else PassMove()
            return AttackMove(codec.cards(self._strategist.open_round(tracker)))
        beaters = self._strategist.defend(tracker)
        if not beaters:
            return TakeMove()
        pairs = pair_defence(tracker.fresh, beaters)
        return DefendMove(tuple((codec.card(card), codec.card(by)) for card, by in pairs))


# ---------------------------------------------------------------------------
#  Trained weights (zlib + base85, produced by training/export_weights.py)
# ---------------------------------------------------------------------------

_WE_ATTACK_WEIGHTS: Final[str] = (
    "c-mFEX^ds*c^>v{XTSSa)!o(G^z>|8hoMZ7Gm=Q#h~foK5CpM>AVB;l@SgzrVIaQ@ViF(@62wS?#FF47f}=R17E&}tc_"
    "?wy3}<?#*|YRsU0vO^Z+BnLJ<GSgd2crf*j3%P>fU?qcfRlap7&YKDfnl9{mm{sY#uM|7dD3c(q8Y#H^Y%^hQ)AvW3%d"
    "x?dTi4PkG-$sRr2~+bYf3r{3nh;&azW_g}qd4oH3q^bG7De01&!Z$3KkHbE8hLq&IpOCQG4knKhOX!7{;uZ?!Uy=#t7*"
    "on_vq|=iNAH`b!`02U(O-ANtWG|Z>7O7osw%61C^x!iuOn0L_HOp`BPQ9lQ=xN6l56R;*|9+oL1IlN)8}2oH{c(0h<>Q"
    "AhUmWb4@n42xvzZIUWEWcA9Y!`9WbS*a@8F3Y4sH$R6QB4D(mOBq&W`zM$>-IFMf;B3+l}I%Up<g7Ea`iFGkKbtr)E;J"
    "CvhLPmb&wiw-L_w<@Wb>rlZ^LvRq{MUkH<A0P)ZsPPWI(^zp7&m%Z6kJfWrW$=AAsKCw^U9;@_U$(Os!)0=H}*KcuhK>"
    "FMFyj}IJ(?|AWUM^!|sOLz%qS?)I{DZUE;WE4S(e16w`(HNcrxXU+2b(j&Pv6@8qr(&XptNVa{<8h4pm6v>zWmAT!HNA"
    "F7l$)*_uSumTz$H*FKnJGx!HUCWM@W{Opb%R>|NsyD3iw@W>3#{44id7od<_4b*FN7NVfjAhO{^tp6t(#KQiGk*wf8(_"
    "0+*KxcB$wKkWv)F0JY;{b8lpp8n*_+&i<&!Qp=M$zpC#DwDIaJaOkcb4EX!RZq@JN2*lvL2<BP^Cz1>_Wsr|o2WcjcSn"
    "7deV7hP&D>vfJNvPCr|>eK>iwzT=a1~L>Sf!%_Lr9I<Ui{dC!^ECTiP2UBmLw4{RX*tk=>TWjDP)5p4H0ovFexPN89;#"
    "*~5d$ds?TvL>;*KO@GhOf<9_)|LpVpUb>Y}(?LXf(?ZcLkPjZ*|Mq+*bq@}rp(ual^xNqNvmGUp-TmYbe@whP<wqV%kA"
    "su-?=R1eI<3j?KfV9{=y-2>Ya+d6cDetx#fSGS867&0Jbdsz8yvi!#>?$pv-a*k_5Y*dPk+@u$kz{toAUM%f%!~7ZL%v"
    "5PmUjc?yLPbe)4eq|6Th0TcgJ0@qd4G<K`!KFW=4n{N1}h{6GG?*8ljsqyPE$|F`<q-tcI*Uu+(*@4Rz->mU8r%{RR=V"
    "4leZ_XM4(iUQw)v3x-(At0Rzed3jdiK<WK3xXPt8YQf9!t*@qYLpY>aY1BBMPQ`1j2K%A<1E$MqrfT0AL2xCBWXfCFOi"
    "<6MwF$Mt`y+v($~~!nnE*l_=c&>9p~1+C0O2JUWxA=Bp_<++~=tJ0thQRl*DuUmT5{nH?_Vm%LXx}PtvMnP?K~JDiKQ>"
    "kkYy^8d9#Tg#|m;GQM%8?HY0}TgKMu^KgS1Mp#YxrRUWo6jZrs-7A$+GH>+q8F;o`YEw;@wLnLaskt?7HbHx?fUYtpB("
    "IITDhs$fqA#xzW3=r*NU6xm**v$0XSto_3!%sWtJLb`gp8NC$YBR)yHM%0luKO~PR6OPW5`}e!Cj-8N4g=|bd-|Nj(z5"
    "r^Sk*XFDq+<go9E=$(%OI5$&mfYbJyR8YnBNM-`W;1<4Y@smDMQ<*9@V;NqciLa?fvGj_9P@;a**1%JY9D?ioFtJ$ZfR"
    "=ZO1o!sZl_+hTbbD4Wo&s5pq*y4IU3Y5m36*Cf@6PmG^-AI|r+mdqQ>(uBBWMnl~xbT8rY4cJN%D^p|WkzP!qa~LzZ`Q"
    "f-M*eA8`m`3=dx0c{Su%)s=6Wn-aaJ%Lw$h=u7qol>`ND$|CiY_Km66xgNhp@F=Y~3|gwk-~T<jYmEn%@=WlSPK1qqC2"
    "r1O}vJSU3T(t6rQz#+y%0f;gm2=|yE9yn@^(}+0&TpDE%s33faWzC83lm>(QPr!g)f-t4XnJrw+rLscvn!I2-wEQloN#"
    "evcu1~3iel4VgyMIYvS_2<wF{cI87I6X)R0GQFVp*%%_}f1I;yO&VWTil~!uPOUytG7Y@8>+3&U8>@(LBa;Sfi}ac8(+"
    "XdLHsP9~oIP)u>FRHm2mdEYeD8iabx+v|e~jThA&e78HBURnxhLppg7HTwteSqZ`^k36H4_W<hFpa7{A;b>|OoeKMnS9"
    "+Rd=cInozngG>S0#%}#7Sfm4_uzmNpD@UZslf_apX8KLSF+Mouy~ZW7+FZtFY<*S6><o~r(hLff#SGP`Pg|fj_8=>hQy"
    "NS){arZa^A4oz(QDT)rkfYJ0=p6lsYg?XW3khSW~DvGxo`Xk>0Q!zgkK`iB><9IfzQhxbyjv6)X;`$#u=|nuuMQa!uA>"
    "G@KeZqM2#FbS#f8U9Tf2dF_rS#H8kqYl&uoP%_EJF|$}UUw6PEd(1nFKx22WRdi>@D9F-j4h136OqVSYSG&?O`6v{uG_"
    "{2%C#?=;4eb)m)>|-BxKcv%l<-L{M{3N}B~LQJ0I8Blg545m$xEsO+!SV!fQ6(b^??zE6+?N)#&jx@5~@}sbS9m$ZO>;"
    "gTadN_OEW59R>>1ROr4HZyQULEjh%axWeayzvZXOD8JLA~Zfx3AsLZLFhKZ<KZ$YR%ht#aj=2nKG>2pi_5vZ|LLMq5vu"
    "R?U&m42gSVFxr<C#sqWlOJ}7YA;zJb=ryd%`);YRT(KYF;X#>?C*PP(IQh3QTBX}-53as`bu);loH$tCc@Qdnj1%~@$8"
    "wRwse$2I|zYc%Q+%F&Jn?~z(asz(H)eAlt4Vk06CUYXMh1QgitMo;#PpdSFx3`QCI&oE}4sxGEZdqDiS8K689LCtXiUh"
    "`$1ZI$|yxV!I2s8N9K^%6@wy>iGacc8kcJfQ0Es~GeANmkw!LAl52`B;0v@ztdQJ#L<*a6=P92B0Vf%WKQQIghN?XBbr"
    "n^G>0l=>heCTpEg(*ceS5U@1PM(g0<TC}W~m~<gwBkxG3ulYYEx4wbH3fAb?s{f!)diFm82-K6BTajaHPVyI?@?uj0h#"
    "RmqbeyWIPttaCzJ7FRG#SMZl!sKBK-s8WY5554n<t$P6Cx1NNnd`~nCitN|E8ub(#*8}U<>nqHWp8BiBvvX<GNd~DkyU"
    "0a?PHQ|X;d0|CU9Gig!bykTA#H5yyGS)%t8RLbh79?=4;?an<@I{OL;v#DqGHfMY=@Ekv)d^Wa;kLD5L@3V1VD-h4$tB"
    "NAq-|5mf-shsh0X9#oG>RP_6@;ZW+i?Qw+~y#E-5t*iCb!96<0)Z#Z}HHNbx1hr4?3dyXqTssoDjOR0>t<e;EJHn{tXC"
    "roG_Hz|XQp{;^<kgxnCZ^z4;sMv6pD^dA!#*QcZiutT~7EBwy1q7ve8TA$R6-7^lwCUfV(cdaTL&k@pTW#A@^92U#rBn"
    "hfT1PS}_G?(`y%lo7t7LfBrWP1_s4;=}M%FtghIL?z1sZ@E|;l8pbMm-KnaeBXC3l{|As+{-%^dBW8>P3fUZpq$M9FBw"
    "7EZU@sYsl<Qu*A)sp)V>XpEkz@@u&TR28q||o5E1m*?V+~B$<~D-FQ2jR_$3h3D0hhyeB!e?`{YyD*EU%b$iZlZDKO3U"
    "OJc_W^v=BXt8sbHuDxNVMzkDSsN|>F#W6g%p<WqzI5Iews$E5+t;=DkKk%$#Bjwwy!<rgkIR!Fw*8k5hreAunMGMe&?i"
    "ORe5mUi`V6H%IQyGs^L{bw;^g->Qr8)cuRO`$ihsCO-}}z-Nol^;zY)Li(93(|=|?Z_XQb*JDXVR-HPzlp<?~djsR;;6"
    "s*xXdJZOs2`eEg$8HeWw$2*#8nrX>8UgbC>XN}L$IZJIQcr6JEf^K9zD8Tn>@2n;9`sUs-@HSzp9JIq`-}_{zehqG#nF"
    ";(bZZ*}@?$nmCHNI><y_$%IJU})DHnHyhxv+j1+%d^z`WMk)(F=pHR$ZEUf3Y2dNp$yNBWB6wQNP)%gqiaC=Vaw}LvHr"
    "g$-_H+|7Jsk%?fv+TP|utyOCcY_Zp48ozuw+7w@w|dHIEpgWZP9D-H9ga&~s5?S-wnYIq02R;So9mueq2TbuN#aqtql="
    "nq@`>aF(ty}<pe%INW<Bl**wt93fd<mPRcbqqOVSKDcT+;bYgf2kJDKa7KOr0!oG=(jz0Pa$A8?ljN+jye6q+vvC#MDm"
    "w9*$-|6$*4Ar?*#e9D_4H-$$IC(1-k(|Q+~QwUVQt~E5X^xw+@gD)%ic@f7N!szuS8<Fu4kYFTeT2(dhV}4gST!@8sY9"
    "(eMZPqc7i9TYpdu-a37FvUTHwvmbva|NH;zyUE)>ethtw!GH1g-QWKw|J9$p8Q2S@zf^{&kh1H4O$Dty>X=Sx&Nrjth}"
    "+=mfk$7n%6I2aUPRqgmzYp!Q>G;p?Jx8wTKWh@p1RI3x9gJi!&yQD>s>CXx_gY9E^;Zn(zD=~WNCfwQ4b9WMi#__5G68"
    "}K-;E~(tHd>XklW;`B)@uNkF|o{i$@y_e%}C2h{UPEr4*N5fpth3chn8=R9d(lCZ}7zqHKc6WA-DfufVT34V_X&ve~Dj"
    "`H%1I`yssDdPnyrSx5}IAy<f1%*+Up&?#gLqjI%sJ7oo)`_!$cUk?%rcmrE5=ces<3mR4m#=WC!bXdu3%MqH+=qGj$J5"
    "H^BZ@20)0&6$SbE5y18;n8UYJv*A~P+QHqvrS9@&x6A~N*Vp;wkVr8QTk=toPwU+Ry~PlqRVQO?H&+b-oyOB{1z=9Bi_"
    "nH<bjJ3s4$b6c?Bz(^QoW1}+Sw*hnaR8YknJ%o~5Qy;WWu19GB@@09yg*+Ta9xo{Ey{Z<`p%5a-H88aIkP<Z9kOh5yQg"
    "=*xqviW0isEHapbZHY-BO45HAF(kIjJ=T`!{*HCB5!p!Y*SRh=XJvJLBoC(yDda+rMm;_r*tKN_ZPd`<h_kKd_16vu=m"
    "K_69d`c~<>GTw49QD(!rk^D`mC`pee$NF^leiPt;o5#sak2*m5Ep(3c7n(<YMkhAhk-V4;(sIslMS(y})3~6#y#Y8gq<"
    "A*Yag|4Z`qwv^dx}wo1Evs23ji1b*o$wsfw@>N~&s5256eZQ*TuU`j&?;ji?Y$P}kWBy8XXuDMxdZ1x`(D00@ePaB9DU"
    "hWf~CC8U0dH;dobf^h_a4wk9)pXazO3#f<m(*r40$51C~$iw8V%s3wXJT4c?D1m{tA8dyB%qUdvn=FZ!3Y6TbH5-hs>5"
    "ON{>qql@XhytVPAt4ym7gfdU^m6HmhDypu{e2!mwfJU*@^Lkxaj*1Jh6qtGmuA|JvVt5G67;{mq@FV5SiZ!BnsYjEWLX"
    "N2LFipTCPblZ3TvM|c+WbJgyMsD3Y6Z>|W$k8N#cKLKhp6AkWL}KuTdE|bOKcew)O6Xh5>AU+M2ooWMfwbmAk%ZXZldN"
    "bo6CH!UL}m%bYX=_KPFteAEl2CS`Bktjt@w`92yPFZE+Othr9U)b|)|DDwCCYX%}h!7jxdX$LK=!gjsTQB%?`#j3J$_$"
    "wldMUBYPbbct2L1~b#Zk7p@(uq<suVpNSQruL}jMG^+_h2``LPpby(5|6MPeJp06%vnQ~1i*O8N=yTBoj~c9WXu!hc`i"
    "p#E}Z3j$44?K>%$_`)h|Xgx>7#CH0$y1x=<KwH~S5@K%+&=3*<kWFi)TKt@%u@lU_2a5aKXSU#8`nlAYE$O>$9wIcZcK"
    "*v2gO+B3E==UL8U-AYl3C$bwPOXo_$(lWugIMso@7M@Q&Ml;IO{2B&lwX}>I?UbSD$prq_rFE*W$U>DRg`6U5I*ibMVF"
    "h)CU0wA+k;dROXGv662)a_BHQFcXl3BAPb9Mbx6r+6PnmOjdSK<POs+?v48)<Y)+PjvE8mQTFp$_%pB0E7Bn5w;EtH?U"
    "E2($ykECzbY1TO_xhSuC?jFp&9Jn$C|qpKfie2M|V7bz>ubsD7geA#(7$!iC4qmH{G>aQAkP6m5NS!L3(3|nITt}QLO9"
    "}*0N>&Huywydv?7cQ<Tv@-j(k=4jr-9_*GP36bMvih5^fh)apiWQiQ*g`vuEh9P$h4X}*kVWAzTL@+9PxykHnTop%R6P"
    "^f&B^4}dnTXEW-v{4tzY0K2Dhw9m0q;6fhv`=dba;*NSUq?A)=*HryeDBqc1<;gp<~gAJ0xOHqq+UK`c5-9e4@<k|?86"
    "I4Yum#cfjB>sK8}q-GW)vMO9*YGe;o<=TvEG|+J+UOC_<LyAkXE|iNSjFv6m&dO^bkJ-?S1x4o{cB5#9DWxn>qd`YbSJ"
    "3o3Tj9R~DoCk|X<4@vVG<R5PIJLW4%$v8Uk$Y}sR(hmz|Zv3bB=ik(u%7%c1aQ%fv9a)8A`arjFZM3(_*^FZN+qtW>$*"
    "fz!!55gGO@M%~@YZL0N9`_z2d;OgGi9Xs=j)AC!%WoOPFj{=u$Z%*unN(y6^YdT37zCt7~?U|*Ie_F+4XWr^Os^pdQ|G"
    "LhF}MQW*8#5|tcDR$Qob&40WxF&#kiz4@l@J&W&FU#SonXp$f0;qmQA>osm^f6Z<S6430u;^&v&s+4&If~%gftXcM!#0"
    "eM);w^$MewX1gtY7q2H{I|;X8T~e+{GLm+tMqF=ubpDw`9#^XZ*-F%rMk^}jpgTWOWO`@>Ck|Kv9&jUOE6n_Fe`#-9d@"
    "pNrRB@1p~~eO7(+vkzwMR`KHK!pYO%>7;!6)BT;by}gU<^7IMc;py<k2OkfcS^M^N`X}+7m<`s4<Hlw!{N&a4+uf&+qy"
    "9~=`6GHm!}TkBf9LK(p4@8bl!TLi{Ga~D8z275zyHmD`qjN}-FfGO-~H{6|MLI(Pt4zX6J56QFkMIu1@)OkGUvW?(py~"
    "{;8GwTxDb;#hWJ<$OleO-N9DnV-&5(+quc*`ez&?XiQ9#u`au`2NsCA2KkhSCEf>4{i7oO+HL1v9=?zu8>rdfpZ2nqRH"
    ">fvw&FK3?Ki*ASpW7>oP|0R8&?u}CFJiU%x>(F!=>+4;>GsR*$rod}_JSzJZg>09_3*mC$PeaQm&P+WTx`{xB&V(249?"
    "8xagMw)76w8U464}%huITW{n=9wqLh{SRSovY%Dk8Dyz%7pwDOIHGFRk(cs+yLt`U9{<3jqA_n784MvHCuvv2&h2Z#@k"
    "a9LPK5~D(^(X&#F9W+3qB9sCxECdyY0oG|<IM4aEEIejn&hxySVuBHvURM`dIoc9UImxuqF-nId0>2CHgkdx%6u|eXG3"
    "bh8Yn`!zQ;ycsqnu&VE&zF%VtB`%XYz1xgdE5H3&3A*n$H??`Kb)PWV7p~Ns@D~yd=}*sh)0JI9*LWHIhxT@p#^?usyO"
    "~*Oj{DkNib*E(5=aQcpL%7WVJqaBZRV9PLY<7v-2uO{_Adgky0YYgGG;E|d#~&K5IQ6kvjG1-%is1<BD9M#v^}osT?an"
    "G$O@DRqfqnxogYBz6m0$a6YZ8aJX4_+3{f^J{jUnZ)?DZQ>UT!*W2cR<ABF4yeV9F@Y3>p^lZTEYa_K9ubUtF;Q517bw"
    "m#y<<JI(8(2$1<lR+4C!$i{|jf%7L(!Z|Cvwj$D<SJzA)-$S8Va?wRrwuBQ5UbWI0sX=+FOi@}_jnb?rXjlff6iyASWs"
    "53;ToAKw%M`<4Iu4$J5bc}+C)kHyU=FMjWE_HT}kXRqaQc8lHKy8N%-d-v_Z<mAgpavuigAGGI3|L6Q5-}+S~`FA%aq?"
    "wKXWccp%_kJy7U%&Zc(g{y){K>oD34Z%4A^G};zrNq`w>~|5c>ml#{|D#aJNw|9^Ktg?e{%K8w_o^&fAq%3-~9eRzw>*"
    "4_vb%*=iV{gyrpmbqd$F91=2dCC06)lAQQHbkkmA-ST1XhAW*c;EAzx@GF}ENxjB>A2{KGkup42iTfzzH4!B|=1)?Xq#"
    "nZR01@^E=YsE}Cy~Nn%vidzTH`B>};cpaT?k-VtlCEH+r^CJT?K{41l;O#24P>zd6!(avYC`qF6H-kS(HcRlkW%YFMyE"
    "N$42T;{RZ4ZqOB4fZF^oAt8^vXe?P809c#>PC2|@=+pIGNeVOINUJSEE<`H9%c>k^je20~p$699xvh^sxy%NOr>iW-?;"
    "!^QK1fSLA`l(&n7M*{Ab><I0}Il=eW?Gd%Ru+iE2`b+S>h`-puGb&$7lAN)oCCa@2SVde)ke7g*+6<GUJNlVjUw>${Eo"
    "<}d_$9V+#W~=PMovM{Wti2fxR8)w36M2_kGS6ujOCV9Edk9ObEIxvfkw;33+!XeLN*|VhJnjSB<9sdqKqLBWRWBm78PY"
    "?VfB4emicl7$)yzEJuN_hGjq)q9MGc&iR|jK4?b?ywSu_(SmetxB`<nz^GuCnns}Nu1;)doz29x>r&ddSp}v7W5vkn~%"
    "sm*HjOW*AdFIcSiUNmRQQ>6DDtxOQphcKemcp*C<^v=WL<Do(A#%{?r`kowP|<bkGuzpPdgF1z<~$vk1qQ#3keG^rZqr"
    "7lM(uH_7TEjfGDQ^{wp!ofT{6fWR?;q}jH_i?sKjcRg01q@1(3P~MqH;J5YA^_+gtv;O-;te0V{0wU;j71`D+e_7*on1"
    "Tta#2Y7^WQleM83k^QCbLZa#>x*9;wEMcOn1vm?jz*cOnap*kOYmj=Op=si6G~5z{2suux?v<XU0(M9^z%{h*0x})U@s"
    "ouopo>wi3(@LM(wN{pgES5<1SOfn_dTRG;L&Xgh29zyZNrvw%_b2VdLwX24mlJmkMZ++7z=(k!l>YE?GtRV^7t^et98&"
    "?V8Vu5*DzV0z?7I`ERtSOVB!CyMlf+(_mIMwRl}+#7cU(_^`5DY-DLnfnNW-?E6QB+Cq$FoTH#}g^sw=kZgCPQ=w3M^d"
    "`i2@U9fOE8#|89I;}yqK8Mtf+Nk*yW+9LsE5|~3=_dl>0~%5yf%wrAq*>QUL}6+j1pOaDXNI9;5LtUsj8wwR>_LSDOH9"
    "~MqMFe?qQF$wm?&b@Teu<5PjUR9L7>9xk}9nxZQ`Y-#C8_Y5<ek1xEObRX+zK?rRPvo(0u|_FfJ!Xz|lHYQ#G_!`Y3@5"
    "Vu*>o@1kghuqG_K>=6u2O-I_O&OX)p=_$c<zlYPtjSB?D5G2&QwwPK{1w}uL=ACw`fX3b{QE4CCFDUBB7-7>Q^<+ld;3"
    "j@e$)zT~y9m4l$NCk3v}BNAkU2<UX5BCWTat#~p$Uj3+)<OV3LQ6>XbDycpSd!qf)9H9U_$qaBLji}@+()UCCtV{yF`P"
    "MK#g@e;NZ4LU_rUT^xi)U$h>MA?bUs^R)t~p&`@wFPXo;6y?hO`AaKqQiB)7tQXJ1=DIgj^R#K5)r410=-gUE5kcn$J)"
    "+Wv!pqtQGROuPp&xo$Wa);!Ha6t>IK{ZBu?CEic1K#4Z1dpF0h?X+aj*yv42={s2ti~^MMr%Y(Q*<~34h3w_yJ)H1pIJ"
    "*dCN;}k;FUlcfGPl-#9<66fg<O|4jAgq&!V9KV(-b7k#SsUqasUiVY3NtEIj~AEOG2M*L_N833pP(36NuLA#$1JlqMUB"
    "RD6g%qIyW8k_>UYL+v3$!7kjE7Xp0VnL60PzNuN{OF=FP2oj=?VGAY%Z9ja@*B34?h=!fvXA$~@I!Zj!Ljpjn5l|G;JV"
    "EZphQgCm+khtDps(N)%U%l!;M6d?0=|V~t^Tc!TK&Km@IO3%bG5AJuRMELy?_s^gXyy&o_%U{4A5sUkmtjYXMepxo}FS"
    "f`f8Y8jQz_o;rW28kK$X;9_i}v)f>-FOrAY|Haqg~%<I`8^x3(7IlI*e&j+UD-#QyUuFn2!*wx6tnC|o8;FqU=b}I7Au"
    "Yc#*XQz0+mglRX&!0ap7<s<%XQ#&JV4YF{25nPsom%YE&ccO^)J{%Tckd?yMS~=8L$hF^K~k<5M?)9q4Tn8SNx}ps-Wu"
    "kx$$$h%chh;CL_n8xrEs{-GD2V$K-L_2bk-p;hTJx(M3fiQ^<edv5>ZkCBnlg>It3QU^@(%gnuD$M0%6qlJ(47Z<t2E;"
    "`in;5dP}I&CejiD_gE09Iu-QXN^wZZ<+ScxO0vSI7XeK_bUd|7vDJ+y(4~z!==9y9Tr*m;h-99gBk(htWRC0;Q=3;B(e"
    "@PWk+L<7l~R|nM8-rN%mmTuPM@{h1$S2$(NKhRD61i#4M~Mm*m;5;0xlqWG0DYDxx9&F4wD$vfP{i#`mjBpRlB1BFv9J"
    "n2=}0R1<PmSL^znGJ}`7%jJkpz@C$SuOtZ>ucBr8QQ@)5aL@e@iqEw99bY$A#6(&zyIwK~EX#sG)QqL=k)%Gg$nP)KeR"
    "=5<kBaG9!M%bA}+vFHIYxDrud;UVzzH-!dW2l#3QYd@vHVTT%Q7hHFeF1cC&m?S*sYq%Fmhe*89w$SzwPXy}S1lCxC^2"
    "rv3PJ}Rpkjk9J;xKeU8|8L*5fiwU!pIO2&DhI0!Le~62jc{UI}!SH)@fgu{%B@#|_j}w4iIQc<tv`NeAxLz7Zi-YY}nW"
    "gtlPitUD#pbTLMvF=ZW1M$~RHI`}M{Ln*$^Uq`^vb1@}L^YU$UZLAW~-HR^pNwEXVXhu$PjuA|*jCwF6+tF8Q*a1zC5J"
    "l^spkXYp$3!+5^{grJL?y`yA6*EZ{ChVdyAO}`-|69e>ex)$Bo7R!od1n0WYGaG5VqiI5_u0J^2EEo*`Na$m)Hk{21uf"
    "*yZmWLIQ-^1wQYz-W;TV^r2-8#%&%o<;ocM{G7?@u96gVAw4^WW_K558gj51BXmbQkY)A))_qK_WQ&fDi6cqWEVnl->d"
    "ucNyE=D0fAJce9^N>dI015(=ZUKHD+W`!kPsGEk*k20b{RRnM6=S+yr9}Xhj0$y1&xm_rV^)ac5c*UHbj2B~4`~pm>p("
    "W_19&xeL7jA#l&(F*+1P5Qujm*R3g%Uw!!tUB3Yzp6fpOZTod#7AY+zzg8ub@C?Hc-We??XviXM3u;wuQ#Rc)b4x-oTi"
    "8d$1Lj(SAG7n?q{E&Ns1u=dZm8lKbHb6$H+-oK#wXFut4h9=Kg6a{hRF{t+l;G@bT_@u_hJ+h+--+l-EBw=frw{R^Oft"
    ")Dx`SjXX(0-vQFA2H7aZE^JPdvA@pmw)b3|g$o=;BtF8Xy>Q@PxKbksdnUfZC%g84`#)Y7jjo#pzE7c1-Kny(HXjp<GT"
    "{q=A!r{U!SB+ThBtZeZQk$UgS!oS6O}(-}bHbCkUDX_s&^IltzEg_r(1_6tJ&fQT`k@M+VWdf<;>DsN&vRQ+oSUHhw*k"
    "nUZIee@?7;=s2w1S>B@k$KMtFM+-fk)FFHB7K~g&D9lT3(W<?kL{xW32bXJU|!uIm)2;9L#0ZJ^9BxqEHb|`4(f0P9@W"
    "bfv^{AuqWs#y!l{}Nh;JL9Ih&DrN21AN>^MwDQG$^SQGm#CCvEHvQaPDpz9gJhLs!=jG3eJyoWJK~AuE#_VEp2-Li~(d"
    "9H=agkqnxVM;ZaaBoq*m^VLOKQ6E&24AY&$-R7|RLq;U^QbEJ4_C16uhQt;`KL?3{aEexT=EVx@UO1&IK4L=1mHM6S`D"
    "lMC2{b*2)#aObfPrJ6$=s{STIx;-QxO_LJ4a%+(wj!ctbBE?ba9PTGE$;YmBi9{&b%f^C}Z@+Ud2GdL6&-%D5iQL>1Bp"
    "(L*<P4XtIY0`ZVCeqog!T(nG$*NR69r<(Xw<5Tb2kI!Eey0D9)r9JLug;#G27uhP8`%<4-0>U!(##FC=hAYEst6W~usa"
    "#AIG#P}Fp1G7MRT9~fH4sZ($O^O|c)}6&IQc?Oi1GWqNq(XLy7LYDOdy0u8E<4U?Qdz)?;O=lOvUVLB1!NBiyHDet9y|"
    "n3l)enj43|Dxtj`I9<$w_3s(ohcPy|>II5;BZA>lhqI7QOoBVF}I2xNcx$`0-?Oc>2bZ`2S%c9HOieK;rT39TQ;<P`n5"
    "-OlQ40+jzqZS3QEml@8-@nJ9EXE7(5o5MYdd@lM09fBS615;rm1oEdP#w|<I5;%s()2?%QcY`c*b5KIIL!13RJwVqU_G"
    "JV61IV}Ji&$R*>)10kSZrv1Tn%BNR=1n8BdDL0bh?s<O}@HX<H!%p>#Jp879b4Ec*Vi|QjJVUZlQsnlHOs2e%QShoYI="
    "CBL6&)e=|cqiC<vkqV1NS!~E_w;4q<SMo0?hvjdt^^5yVp6>Sqv<Ye~7k~$J}iTxt2nhR!ix19Df7_=ZnWh_GU#4fBnT"
    "#~q4(VO`a`gORphQKq-zG~Rns6x+B57sFgLt`{SvqG-ek76lf<iTb64HSOT`4wtjbT7Mg3fa{V4%@&QBtfFW1c!V}xvZ"
    "+vUy-ZN7*6Y=NA1-hfej0rA4>?U#P1M6NSuZ%dkNjNZW%+yb)-vv;d|j1#Qcnn$-iY%pRx9HYW@Xr8-}FE4aO+zAY@P}"
    "F>N^XC!9r&g01svw3}uw#KeXpJ0|oh8Wp;t44}KBtGh73Dp31&Nw$$lsS^_EI@Jr$)A$LEByDUlt~f0??uRm=KprBMpU"
    "xm~Fi-;zogF-JdrUBE9F`VY3)0n+I2I6N=NX6{V!n^h36T;XYYADnGvPc34m|?lu3BKUvviyIo?fJm-zMzV0pi5a@j$c"
    "M>aV?@0OYu`JOWpkhC+-=mk}O1-6UiH<i<T>0Cq>aGHkX;&L%d?Ft4J>L+Q?w2hNmw7qYh7X=2+^yZ;H&9nq&_8@DqO^"
    "V`$aJxPn(0kQR6#pnQyT&=#k3|tS<a2mI=SXmT{TI5QX3)!=PDb2Z9`r&QoBG!h(RSqzPMZ?x40;gQ~O1IF6+1Nt{!wK"
    "C&y<@KL@IZY8yV#s)+BuT@Hk?4IYIUoQ1ccBa;S#CeyJN}1W@g}Ap^+JuE)Luh-@zPeLC42bs{;mwMe-jYU&W}b%8trY"
    "XHs(Nj`lDW+Wwpb=w?b_HC&DVqou<rugpI7doo0A&=#Y(O%XqL??WYp5h{CDKowlr$Yk@w9akme;<MX`%xnip-_j)qJz"
    "g8q2lreugA-0JnN9TPD$i4TVLwMKXLGuTSitQ92>~-J?mc#u4hC&^yt+es;(S-Ii4j>navaOCjGT45E4eF*xiy#|5@1t"
    "<@gf;QZCN7^9jFqa?M+~bOHGGZ|HlP|NM)vrQK?eHPBhz7qCOzwosY>0amDzlu2lPI42LGXfzHjmh?vu@1f@gQjpG+xa"
    "X^BCO#g?#VJo#0(bVDvmqD-9ZegPGTj*g_a6h$L)cw`v8XKW&B(=9B*56gNJtr`nQRjEMZS1U&SrRL$B1B#@AXFN40oW"
    "~w-qmz<=d-BvJkFi8tiFNV0Wp$TrGQV6Vw#Qa>c+LV2FXLhKN8RIKq}Rsw#qMes~556;LR;`S;5fTbXw0Y*3l{ipOE0u"
    "2DuH)jXOSOEkyYHjmv1K2<j*FTzVTNaII0GSH~?S*l5k2$M8OwUONmL=PZoqM{C*XieG-=2cIY8=T!5{-&SA0NZRC=w("
    ")!K1HBUj@%MoK#i#Gl<hzz0F@&$K=X6f^-uF-LjBme<)+Ybx{qJLty8A;Qk6qON7UK`@J_Yg6b5B-{Tj>p{0-+8cJs94"
    "<;V!`G=DqK%Y}|(ysfF906S=dE=YE@sdsLLPd&$r>X5FJ~OFg&=4eD(@{s_tQ`~%8=>>MB)e6Wjhuthc=fUCpxji=Nje"
    "tL52?m_<{Ux&f1@k3n4aEHQQy2JSqRX-aG>K;Pl3BeLwj1I^vB$&z3M^b-E*U9la;t?KSe?Z-B`($<sa3@`-^ABxxm&C"
    "tHI;xL0n0(lnp7H7)QdjK*{s|#p`tv`2<8k{dWc+pZTOTG+O~{wMjju2JZ_fYA56Sj_d-Gs(e^~pC>fd<t?4OXM;GJ)l"
    "pW*(?pZmvejH>=#1nJ}G;u`(xH@jiY_^A#0rP2xb)c2e9-fnNcc}`QB|5i1sw%_@m-gxW(2a|?Pt^"
)

_OPPONENT_ATTACKS_WEIGHTS: Final[str] = (
    "c-l?6X{;sLeIIt#+VA@ATl)3h&7Osvp@$Sngyc{H1Y1F3K!{+QHiW?b5(G#f1W5AL05dThL^fc<3KD3cAX~C1i6W_yIK"
    "vqZXWwVKr}y>k`+Il4xAr<~{?$VSnYsPmyLIbUo%3IQOP%vC{{5xrcmDiF`5^!J7s)2FrMENNJG^}`I{HW7x!Es*$?$0"
    "JpMANlo1-_L-T1He+?Rjlhr7p*Wb68cSN!ey+cS|q`Z6Ef+nv1q4_?ae`n}!Z!6e&dqg!i@?`(Z(K!5*iJ2%M5)=s_AU"
    "OZfwn%Ca{X|=cZUh>-W?{_wfg-mRloA01}+P?d>2T$%Ee_xF6|50=A?v2*<)%ASw{(t_jfB0i(M5ep^ndWThoEo)6<Gt"
    "zr;pFcY&t1R3i{G2r7yiQ$t0qic=5nw>AE>M|$zI+3!_%H;&Dnq69?_R)@op74r|+IJ<9|P#y!p>o`KRk-|Jibg?v7q-"
    "M-l6jZN7Y)Oy}o*za!}UgW<va=wajLGQ)rLN4hwEb?~8;@0^|=PJggDXq)SccX6!!gY_G-#hx75aCYz+)}Mx-HK+YQ{I"
    "jLAKYXJ6%&HF;?v|;3@m+iJC##QU9$`P-i;i9L?A)}>`j4B5-+0*k?g;(lFB>;Qb5KTK4Q~Zk%MV23_}^VVIkRzG9Hrx"
    "N@t0pb!Y%K?+k9X9kNp3;|IcqSKYTb?7&l*=+*$M8*E>%9lk4eE!k6)Ny6})yX7(g=0telh{nn${2JXUjKe#vhs3@FS="
    "FQ0`G{67WgNK{tp=D;_ph1~`$@^f-t;FDH_fxS+Kl@`s_|#?xY$tLsAAhiz{P@LLJilRYjo%t^WhXu7HO%(jB@fqcIEV"
    "D53X?a@LVW*BHl7lG{q`5LNBi_}ZJWI4n@lVcw@<Dse{guXv3AEP+@T~m?a#g2RdH=<eYAK9d7?<}e`?Yy9!&nG;G^I`"
    "@T^Go<F!`q{U~;?I(TEe|DxK3Q2%U}hG)FoBwJXeKkuzAVX;Tw&mB7V*6d+8miteAr}IQ{uh_rG-tMDCE{^3Df9<CInD"
    "(?hz8wf%xevF!y`kEA*zXi!e6<YT9StUfTdhy`lJ-)*jtg|RR}M*xKHk0oAv>ZscRRTE@Y+`YwsX4decbzwLC1qh>)<H"
    "c?Je#ei1_;L$=`DtqZ?~C!wr;{AE(b%Q~S|Izdieyto;1&cgXYq=1(TC=F5-nEbhG<IzK#q<@Qv)b+VIO{rH``U;5w0z"
    "WJ-s;m*zXe)ht}mw*50`_<0-i`RbVJH&8;Zxja2af2F$QC^~qBAsKTts+$GR9O>PMK?IN0%Ocjg<VM<&a7f23$asCgf;"
    "OAyk`~(Q5lJ>M8tDZWsyY~SBMx(2+<gRB5UBv0%?s5LWm%02wWE-Z49Xo!6+=VBr-@MB$VXVDD5~#VpaLpMN}JZC=8rh"
    "7^K#U7)&*?+DdEThV^ZXf(u#;_oD<`1S6!_DhW5OVpHM3FcTA=J1)n{kqpy043t~RrNbCS$WT(w4HgIs*L5n+9E2IEBH"
    "K{#AxD-<#|G9>$aj?n6rfV4F~LSrtA<JvZ8Sm>f@GO?DuZDp2I6V0fq58<y_wQdY4}euH-|F`Wk@kka~&wFLMbZh_();"
    "wz+AAho*yFyUsjr6VKlXx8Cze@P)oR~V8jYBL}2h3CJj--3Swaiga2(EW(WklLsCOpDYXW{Ff5F+4wQvIXq`uCY=)47k"
    "$`jMi1Lg_2%D5(E{#Br!kl5H6yX|6C=|;Pq{|B#@(tp-LZoC^NaH11Vas5Q#vmmvrEcgVqzrY~j43Xq8wGBzT@KfR(7;"
    "F95GGKPC`c_b!-zwUCDalG3d*OhBt<bUA?(Ob1cvJq4Kw2&7I2)vsZb9@MHns!_x5A}S>X_R2Wdw_Wm!xWfr>#ek@_eM"
    "91$orRXPlU26xfQ+WJ&WAvQ!)xIEJpBnmMPl5VNCA+!l~J&RkG6GA=6uSLd1!qFC*!#LC+PZ`g*DAU&H65;_>2zi1&zz"
    "F{4mSU#i1_o=Ym}NvjkgUN{V<S0a&(jQ!V3L@EyO264X-%Pm>&*HvaR*)wRIYN2wnA!y2!>f12!nx?z`w#O=p=05UeFk"
    "D7+!S@G2u;$!{tVSj51hx1p7=U)+1WrP~j38CQQX`L-<+XP{<eOe+*%js!3cUq^n%PAP3ZuCPz*QGlb$Pw0?nB$Y`vY$"
    "M9+h<RuKWkQ77*rn0Vu9!N3fhKPz3NV9p+s2f%z4MlEYYJeSxK)oWwiRKC#8m58`6bA-;Kv2xIKF?|e4QO%*sDN;Yl1c"
    "`H&mfhYX+)F>w53WJ0Y?C^0A^t7xXvkuHxL7eZC!Fu;s8pB*FXWtqd$+Fm5I%bC$UZeAB+br6O@2fnNpfj<!S^$LDXWM"
    "rx}DCbIcQgd0~AnIh2znfLb!;1+k^ZIYczK5rpWF0m?!p+LF8~P$~7Cx<gV`+F<|!Bx3?sw1n|6Y9&CTt!8sA>k5Jbs3"
    "U_(ol#UkxiM1+7&LS*v@Dc9L=N%{tqdKmT&M*DqeWWO@k||Vu^JQ#dJl$cE4WhKQxF%35TFlH6?FkQedS?Aje=PM+)9Y"
    "JV=y2Nt80-M*M;6<sxAT3;BJWK9&~)*KywPN8YxV@QP0A6JQR7_2Bd`Sz=)tK(c=^Y3`6k~UB?+<+txFH2oi`oR5+?@w"
    "Elq#*JChbiYVTKxe*tjb5y}?jb)+Y5HC@{MFDvL^6I{^+&oSz%pR_Q4NM=90Z<m$rlucL1Fn4>F9R0^=<{4?4VVjr2#N"
    "!aGQSQoRGKZZON<ZzQBa7`I<^7i2G|c@w5G;af`DLz0D^(TCE$FGp%fL4VUH7~Qq0pzn;A-)tb#V=fY(_|a^)fi;Hs`?"
    "PdT||8~}^Nv>|al&Im}%;e|sxNvS=OOqIvss}yR{D64rp1{#FB`qrZ?b@72kvso7g&np7dXaf|IiW?IEv{l5}o5e#5SB"
    "A29uMRe%fgrppR7tU+sS1E-rNA|jS_H@pWn*;(c`!9nz@z}&AcA#p08~)@XU)^5CPyeCQ!_Obnvu<Xpc7!AyooB6G58I"
    "oSn?*Es&Zd?#K$v$z^E#4O)XR36%MAACXQ_;(7&ZqdC;i^%zz@ND(gx>SaQ!2IF2~YiHD&sp?e)vLe<n=YU-k>;mrag!"
    "t@O^zXPFFwu*8nYGY*ygpV03%Mhx1o&!`8A%GY_mO!SsBPyZQzx?fg`#df-4FDnI)lv5hl1H<ty|=@?Y<XPjDUMd!d@o"
    "Z2Z+(MjPxEmhrNJ}F40iEk`JrAo==<sQ+ip-UAC)3?g5|}M%xx(**Q&{w=Eo;-77Gz+%39^hhx+dQ{!w0BbE332$jCHt"
    "yNebL$ee$Aos1`*PS$3RT%$t4c(ZJMVviq;$WHbdZlvv_bhM+qg(ZsD-H?z^{3%>?a5UdP#DdR&-FWnYv-{y#?tSv9YR"
    "sDbk?!~1g(W`Q3W+`aN^>sUpua!(kW%gUK~zkLT$%j5Kh8cH6s?gnPVKp4ui4e(PD>uPe$bs2PJ~9U{B3b;yl32r#Ip}"
    "N^66=u;Pfr`Kp(ymw|7jhd!m-lxvqKl)cj+wy>oK8H=UI3*)+*#GCj4qI-M<&+4aT#@%FdV{R6kXAlH{Kc!%x<^@48mz"
    "?hF@dmpp+AM*U;?k{G_Zgku!y7C8a|LliD|Ky|2#lu!`C7I-_^y|eJeB=AR*1bF!pIR9fNi(7&v=z8_ft#rZnl7C?W*5"
    "wfXfdySxXZF;)XMZy%12AhU|u#k8{&<CY+?qIWa<eqW^_N`#i&EWsJG=zNuwRG#nj*ERq?J4yZ)Td2%Q=SF*<iWG+{Un"
    "LB#Y}(DrwHL>gYAP8H#xyKP3Trq5$GVfH`<*g7UGaLmX_!>!UTX*S$#%0xR*Xm!>ZMw<-TRhPw&?jf9&k&E24E20^1fu"
    "&hx8$4`^ZGY~zd|95GuEvd_U|!g2rmp<3ZnFjC()OqsLp-|pv+`}S6~4Elo$c=5NPKp_bkayzVE=UfKyTi>ns*Pni#SS"
    "O-0mjfQ#%VCcQ|jo;TG$9q!zDD=+om@Cax7d{AX{zhfIGXUU}HM(A*~L;~olMufpLf9eap=aP6EPymHR8{{C10^Hzk2e"
    ">c1*J$3h^tDU_Dy8P$;pUs}Lzx$N@=+9Os<VQDlKX`Rn(0}`d&hsz*@x4#B7Jlzn?pJqT`{dvK#q0m=jcMms@0@=6y>o"
    "vOKU)8TU;pbD9{r#1zVhDHqdRZD^Q9j?dh37Nx%E6&0_e-|)&fp>unb})SlI-~2~Kshk}c&bcXh>%+q&uYg5@GtmYrU?"
    "-5NEHiI~xLlIBi&B1@XBb^$$n??{%Sp$1JlwQoFVNy&f!F;1xOa3KZYo^D71&`X&G^$*17AlDGEt)QfBX*}RLjN(JbMF"
    "pXiqB0i%o7jjEVj!3+B1izBDFJ;v*FlaZdgi9%%#M(k%z1ILetLe;CZf%XQ0%mOBe8eVm#J5tB4yQH4GrHSS)8!>OeUa"
    "^N;1NY$ZJexx)sy3l`-x&L9|5Wgp7g25<<`WUhjzkc(prZ*(=({6O)IMl*925w<elu5NHx5a~;veVm8Co@=e}3-8l}V*"
    "KBQK%63ukL}k6r<1@%P@+e}wLpqtg(;L1XfcQcFfoJ;jDk>|S`v$;zZ3|?zcHJ183bcCJr#YfdYn)ZUaUi`FZuwps*`#"
    "t;+_=!3#42HtRh8pvZawY_f{UyQCMl5)1yQXybEPpQa2%4#I>h%?3er{sH*+wW;8YNEO9AGMpe&Nn*{8rH`5*`4)XafG"
    "KnN{uJ9^P`l}V#ofa%l47Z+?2Vw*m3^5f?M9lN0IkeHj(=R7OQmS3dQ&%9L4B8l6xyht1O6mMCyHF8MrN-ovJBVC?$qf"
    "=2rNux2ED|>O|n;^)_q**<1+i@q)O5QuYP<pJN3+I$)w;Xk<CHnI@^;Y)_q1fWI;fMT`RIL%(NI@`5&%^E$7h6j<j`U)"
    "vSmqTojf419Q!YJGwNwQV8?<bH>73ihJSct<4KFqZK%Vo)$%U0}rh@q-wJNHNkJzH$jBK8o`~+2eJj=k=88)3(j%F_SD"
    ";Rk>b7@p^;R{+y8uNy5z#i$4C(_py5`({Y?)=IZS8Q>**<oK2jgYr|Eid7tBj(-@Xz5q68aM)b?YF<KDk<9SrT(DPPAy"
    "(0>U2cXgfB8C55e@&vO#6aq?|TE>QC1~b4F0Pq29*>GXqQ9EqymSBEjjoRB}1PJ9)-TJEB^If`(33Weduzg#Lo=NlZJo"
    "yD%iCy%OY9FR-jKQ7biW04xd+k8N`WBuG)Z5})$cTLIdkVZ#jdl-P~3N@o?ep{$BB0DHE2NQR)=*VDALZpyuM&jqD1<k"
    "J%TR&3f@h|X#tcEMs+6I(FQd0zH6jdsN<&^MyE5A!w|8^?uNZybQ$g6R#3J_PlS2NeO)B^zj$IZh6ilN8<OoUpCKg6|I"
    "9LUlU}Dpjpk4~LMf61iRxYNz47aMp1hi(fp8wjX|DpDXkvB%WmRvX>!S+yTr0=xdggE#Y_welqykh1~@VI*C@kb*!LZ`"
    "dx6U^}_%LjtztyMqp5l*5Ft`MrsFR$u2c`ClZct_s0H0*Vmx%_pLx4j?5{iazXaPF|gf1fLaGmZI~!Oz@3OV9tA6mOe!"
    "2&#->OCOd`i~Era`LHJ*V{^+eSW;Rg>u_@eB5KHB5EU_LZ1CesaB9%Fo>?>A$)kfJa?ppIve%*R<dPn@LMLw1yCmItgf"
    ";&^bkD22=%3H7X+qMEi;{7E@Ov}uaPIjB%x$R%4;DQ%pnJX<-uWvU`R_UlI}C>!EYL|i!o*%+Pox4J>(TirQ+bl{EH0C"
    "yu@=4&g}j&97vm>#1hE0(b77QKK2pvclGz^N)9+&-8SP<1TFdWM9~96)giO(ks%!qy}pEti^d`Dvw}m2uGw{Z<vBS=g3"
    "2>doX8T!r)Qgle~&pffzE;#A;X7+zi+dChEE&=sA5MValF#3^Sp5sj3a(HQ5=k-pPKEhR@~X)oH{95p@85K4$TrezeeG"
    "}=_2N#hQ}b5rIZenNXQYOO><)nyQ&NDv^Z30Q3pSq4_J_Kdk8r3;+JTrGW<Fw8qCvJr1JJ2M{-EB9=u3gj0<nD7~;s;D"
    "Phx`B+UxIAHaKS&L(&YV%jis32kA9)SqhXR3z$!z0t7k$AdM)ST>N1bYN{*s@~n#TA{wcBaR*r;+B@*Js34=O0%s8HTS"
    "x@ClX;R-W1QD{{m%-ts1O0M*j@>lafoPgmR$FBD9mDG--Vv;!{ZTFT;>_l7G<3-h2nZJC_3;OQ)Go;|DcTN`j%1a+KM4"
    "9F;<pq0S&Jr`h&1s0IroKD#TYOnNUl>udxU$*m9E7&N>gA|0C_UM87YsDPhbq5wRtl9hQ_CDzR=~CbHS_({0p(}4h(R2"
    "*M#_Zc%qHL+yhf}laGj-t2aKem0#nF*n-j3wU<ONS9qpoFX))850vds~z#Q7&hQRDH&m(ZNKxmolN9DZob<=7lBC%BVu"
    "xNwh4KelDZ@%;Dw>O$we|F|WR~$6{)zUv!_}5p0rB}~>;G9{w`LFK(3eiXVcJ~KQeRx0?KKk9Q%eUMIzThuC^^48uh`!"
    "KY8l%@^JN}a^Ysbm(t)steSNm^3hyUrb@86X9jmC-J*!!#ZNnbqo&Y6=m;##gPzyAJ;K6&cHtNsC7=J}(wmunw({_VFW"
    "pAMgX|G;N=f9D^b|Mp+~A3yo-_rLdhzx(HZ$KKri;72n2>FV=|EGiEt33MZ{jnFA;gTB&9>v4Yp1!Y0Wp}92kF|rl4xy"
    "j4n%g5Cujm>N?6`e^-E`+l?zK#^3{^49^CrQ{etQgKWx{bLanVA34D9ZtjffEd+fn-eyhM!50Ah{A5%`l#pWr`rXnfS$"
    "%AD{WHRrC+VsWVredFD4>d2p+>Ki#_cA9r^r>tDRiN8;;mPhNca@cq%XxA5i7Ns_-Xc;o;2`QC=Q)4KWnLOr+jYxka7&"
    "VIgkX=UU$(5rd!P?Wu<+B!ab|NmKja+dz}!t}rYAD%n6GJDc2{x4s*cL&Gc%F)fIe*SM>&x&szer+#&YGd{vn&lgn9W4"
    "SO`D2Ps2H7cHQ4^$SB5+%@MqxH?hB%a_1p7KRGOSjjrm#-v5;C;;A0&D<PqU0wxt|4vL-MV8={q4Xt*#8kk!DbK!v=L-"
    "?FiRC07OO+b1KkIryZbxoK3mQD=nSMaiq(t3UlnxDvYJ!#@wttBXHm&r}T?u0sL4Y8fBICnB+8IOk>X$!jdv3lM5GiTB"
    "q{1d~|jZT|PVJYv)U6bm{L_8_Cou1wQ!7r^f8q@tA*d&)PW6u(h|X-$)%v+(7Yi*`1+$u_6KGsEnpy^96-6r;G*iXsYO"
    "u&5HQS?(}Q%!{MVhp4k2_Yv=k0Pi>qVw8M@p7WTZDBXMfA(>&V&4S+)-^UTA7G?Ae?R9Xj0wGt=LUV)Xdq{XNZ27$x?>"
    "t+?u{kt}w<}8K&1l>+mV0eF~eE|`f&#F>Je!a9XPi%m2`I}FF<D0k6N4Ki(z&`OCDr0B=M?chu_p*C<{=jKwgCP~kMR#"
    "lU;`~}P`~G{`w{>AJ9XZW*`tCE6mY2JOMRr-Xy^cQkYCp%c^|16;X01*#-hcYI^zn3KGrCAmjR(^kD@O;7w3>?Em1H?_"
    "&>Owu&T^jWt?Kf@+1K)D7JQnXkz)0xyfQuaGRPHk=jL;7KV0}sKEqn?b&hEK$$P)4$lm+O6B~CvDhwmv9ewYgymjBZ{q"
    "0W<KY1b7H{aNNDAgl<cmIFg{PpLhL<8)2vaQ)T2re-fb6wnb(}IMoMACSroJW~a8jmwt2)8t+l#f1|xJx8x6oWXHdXfX"
    "cHGnG|nMn|oc%sflOgD`-sgp^R(qvssyi$e0qO4+hT+wk~a|bEPax3elA#CM*K21F~6xTP1x19d`QROVe^x0e9H`Zjll"
    "#SdhuH?PevHr!Yx8vjz`dDngeQgXP#v??|btnNOg@zg}Dhhrm0->PYlGYE~a|k%+^-2lB^ZdzQWRv&9j}!UX#l>e-uYc"
    "*}C3``1e}6FaM%^5HM?OkM(k4f<M=!S)HR^25%!|oV*PIFFpWQv&Gf6{!In9@z_B_)`Mnx~(Nt}{l9i7LtovO00GCiGm"
    "G>$yiw}oF#M(rd{WCnQaRlwz;fEpc*ht;U+($o>4p^P9vAVFmq&Wi#eX$!7c%f(h9k7H8XA_nKmkaduAW}y65smqJ2e$"
    "$z^<h-qhSI1p3s;Wi0DzYM<iKT;nu0^G)<v%>$c<Ih&n*H4qAxO9FrR^K#6SLVpf2TNZP43|j7b`hM<;ni`)mu>ykq6y"
    "FHcGGbhE*gRuiW7`FPz?Ga$b6U()^!VqBx@`@~vTEr@!{@6X|KD+YD8+*!LV}MD8SxGX-c5JShoCNw2Uius>ae+%N!bz"
    "dTlt_D9YeH}B8oo6RTx$#SoIdH3U=O1bir-Jc~MJLs7=qCDMtm|ma!{AaBpD(8P4AFtfl-p%t3LOaL8iH&n|O!G(4Re8"
    "L^QoFB$adnt%b>4pAYefqSH?b<4U;s0MrhQ^a=5Q1F4nUyOqC)kmoP-W;dLGG{`eOIH-!axfWf?BL?5g|I`4e=WKdOQY"
    "&uVu?e`Jk)KR^p~(SCJ?jykjbZ~o|~00=l&R9*LN$7!raRsVR<*;%VJn^&4l4=a4q+_(J(%ojK1V9VN*z$prSwNDmBYb"
    "jFw*`T$zuQ`uFP2L(Kqgz9pV(Yt3SWNb`k%WT`tx6K$AY{f|P5nbuIW*2t{BS}PgA(t11`C+Tao?b+!a8vtFw<ZSKhXY"
    "-B0AwDjN%Cju9l7<YGRWa=7#e;UNd;y?Ao{sE`xi*<*vWQnn!Kwh4}!7ugrZzY-pzwZ1qY6>X+cY0>JKu6uDr)ne>kW|"
    "AcA3)lbl=zGztHwoy??Tb}7u>jPwxlS3>%yudX_6)@OI&;!Sd^;l4QfI%RK&CGNpJ`(+r_EKw$hez4){iOn&8mcVijRi"
    "0kNY>BrjcI$Ju9QKN^oxmi+zO0s%+e^l*8_1>T9r4lbip(gLZG}5#x1Q}#z-T#I!kYkb3$li-#E!lU+6H`Wf1|PmaLMr"
    "UR=iYQ^3G?uqY8HC(&KkT68MLbo&}&+8HUSntp`eb`e#vU^pb9kEvlOuRy|~TM34DP7=A}Yi5KkDazExjp7xOAv&inR@"
    "^1Je)s|WN!i=OeH<bpBLBf;H%k~`8enVHoc_WE$F7J^Fkur6{f#|I8uofv)-J2mSg+pgQ#7oS%(9psybEfc=oYaphOAA"
    "&+Y$$d^uc6<`?y}d|Mc1UaR(ivOc~M&_7kuQ!fytI`D%)A?4bG)54#r*IJ0Qq4`gpWm*|j-k^v*mK6EibX){2?6?1bew"
    "h;}iYX;=R3#^sG`}9(ohsXw?-x8#^4g$pn;K^~}qXKQ_A;t{TYGWy7&3au&jolq_2>2{#T)OV0A0R1O9UqFmq=*+O@&i"
    "Pz4SCQ(;9ge`?TOzus9DV%>o!FiQoDxzrd1B3_#|#3?pPfhf}4kgZ7XMlif}-@AUJ5x$~<C$LAy&8MN4gRKt}UTRJ4o}"
    "^c`IrqlNlWQL36Opx%jh2o{kBp?!ERn4q$$_bD(Rnp0%G5}`$80gp4!&X*#xYSX>ekSkicu03`Fg8HUCGew)Cy%t$$PZ"
    "?^K2v-Ouq?Sw4Gr08cwipIr$1W}*T;7=}1~f<O7@4+0#t$%hyg$LBdPTT?J>Dk)zv|=Y@j9oqk5}eDKl1p8eY{p*|EfR"
    "#{1T5BvEj|*1L*SusNPL+*3<6y7Ied^?i1~F;e!6ve+t&*P}WPJT07{p?x8O!D|LYWWxX`qIQyYnttCt5-qL8PNG`3N#"
    "&0Z{-Gje~(fRwk9oKCxAb%bG_|f3lomUu<_M3zL1UT%YCpT5x_~yPFZ7kRuFaE`*J+-k3X6(!*R6R5w9lAxcUxMbp@KT"
    "yrNlU-#ff5M#E#cnLI(}zzY%iT`gL;M7?`@(@k?*v|nMK8gpB(zF*|PZsH`&!*wdOK^1cu+)MeOeVh*@TBr*Ag>qTk#b"
    "fx}8bzjPcdJ%e27TX)Cdj?sPz#@+yLgR4*;)d}lhw+4+c2Z3Q5271}|NeCd$k;0~}rA?7;0vvbA;i2)R^Y8{D7)1^(*r"
    "r%R%n1TeN^%B7r{#*`_2vpheY<BJMtm{ef30HH#E9&AaREAnMA#7%CK^y9YA00KkFBzv6<Ewnw@MD*baM>4D?AS8ajv<"
    "A&Mx!HHURRCgEL$x4%!@nZt}IK(eMt?1DQ61!>|}b-W79^tgMV22ubGEi;yg{F3a=;bgmM!vR*5*EuMCR<3hUvG}zqnx"
    "N#f=d~Hz%ItjOA1;CAo<axp+#pxoh8q@I%kjA6ok^FoGp0{B{n9x3tEJqUu@r=j=jExPVKsO)kmeh%r!2?=3fOML6AT!"
    "KOrJdmsu0rb;RJ}EGk)67cX-@aov5UMW*&9|MipC<~Xoef}a)N0=EeE@jG-?na7%(4s_lDA3l(>cVN$is{x8Qp~H|c35"
    "H|Jx!h)fVKW3)9zrY|DX81~!fjKK|dFqsljc8rI0fuc%O5RrymnkYW$STg1YKyO}j4ibx=iSwo2ftW<d6UsMMpk)Lk3<"
    "kndiSoe``ci_333G(Q@sQiq0<W}(!=bBis6E@Y=(IgKp}Ed%JH^??B1&Qn-6=}bzA0T4q<QF0nyq%tbxys=xl--)WhFA"
    "yJZ&cT+Gteokpi4W{>dF5i3L#P^DrQ#T>;B-2BQm&{y?W?XnRnr^Hroq(DtrVP=8|r(VP#TZpV^!(Sjjf$u&CN7yutt("
    "k_(f?yy@gdsy3QHn0?<CEN+1xMFItbQghxmKeIyJ_j_ee7i(!2XRa4b@hd&!VgbWj>*CZw|6d>1q*cHWpiYoTv=E}=^|"
    "92X6NgT2#{WUhc-=>W(71ys+$9;dF-_@G0PaQM*O_yx@|SU2&y+>0M0FHN11^Q5yM-hdt(W+f+WZ{6_i2C86eN^q6Q&u"
    "y_OH&(Oz-~&KZL)Ae<5`%X8R~$~A|m06(ybzNLB3u}Yhj8e!{}a4;<wpygmTM&bS$m@kvosrP|^)(foX1NJ}OCI)BJxQ"
    "p#CF}dEBfPeY+F$6zG;>Um5UxIRtz!v`!#y^K<jDGn-pTjr)9M%8-NRA%^H^%?pS@xGu|M>Uka9-cDzO@~P+s;!2MaT@"
    "Eb8g3x`A1}e(N+6_MZa>#j%_7Nl$O@)Q5)C!vZvSVQe+?-@qf{{oiFESW*aM}cja}9uUxaY%X9?9Iz_YBC_1cfGwyzj0"
    "`TC-44=`H*>WDRo4Z(UzG2Z<-qe9LIkq!{#7o~oYxVdKmNs^sL&)~5{POnkG#rM(XV~PAb~JwW1L;|x7_`+#C&@E*6N("
    "w#TX?5xP0Y+D@{7lt{dQ97-3~h98^T_>pXR)PqG3Zj_~5Jd7N`d_!Fa4aU)ss&lZoR>u0dRzCYUXI0(#1#(5bgD<w}Vi"
    "2LOG#7-hM$)Ixb_CdM^ON3GNcBPAx*aLS1$M=19o-g8mmU5mCBoTO-~IR=MVVnRA6EXSP57>K-P0N;jWCZX;1)HjaBMJ"
    "p(U6O9Q6K}}E-q>mI9Z0Cp+2F%@Zk)yKSA3+tZA4@sS+yFr_085&>ShprNvlUlHp;o;?5y6a%ryb0?q~2ITLjuMVC@3g"
    "h!z*s*BDbI*9ScAJ>YNcufVMd?txQsD+(1>Rk-EyYO!*C@=QKAO6TtO7BwQN+`ZHSZjC7oGZjE$8%<88hk#dL*qnR{NE"
    "pr~$TYDG>zGx#O4EG#rL}dwfBIA40F?^sPn<s#Uy28g9LS)(3ksi7|;3VVlMnqJFNw5UN!xDqvXATe39f>Q2N^3njHrh"
    "2tYg6wj;sMvBE(l~e2*~r$-PUs|uQVP~WZL&BYA~m!<qZ^B<b{p<4&>aX;T(7l$|~p*7D_Wgi7quNYi;O-fvuss<se9$"
    "%aCJG?l`JPoMUhfxf6x=4<qa<IT`ql-7ST%mJSU>lheg+<igw2z65aTx~AE7gHo!2og#;2*rPV0?gXGZKus_-Nx(@9(D"
    "GcHw<6YA2Vp>Z+;RGN7L4%bj?c*Qu2YkjLbSqk8qFflMX2{QL1znqChljxzk6Ar!q@Wpv10bsL=~oDDXPUaO9`+qbmVe"
    "RETh>r0ptRid@#eJF+%r_!CzgBW2%nuCDh^wP}pg+1%yPe$1WOE5w9IZ3ykKdAGOhgJ?i5pr<{X<4bdXS;fZZvKeR|MC"
    ";W_atFqqAxS??u(N_Bu`diX-@ZV1C$etrz<X0LSkbOxTgzEx1da@dVt6ykAtW{`7;Sybsx)_hX0MT6O_G}nqCL26lI)m"
    "`3i_$(dD-;r-P1t1iH8eZbL;Kf4gDy{vpeLbkPsb<|Q$oQGT7G^WpDz2g<`KeYi<j_Z@iJ8s)XV+0FY#H&wf@)?GQlQ;"
    "`SwC}e70yT<Cv(aa#j(ZELr3{Y{98(#xobqlURFZwzp__y^mM*mam?h_ETI)TpIQ*hWd*oqJ^aBDM1zaHhmU+m?>s%fZ"
    "Yn=_W8Yj!<|gb2dk-j(CzopSGG>!j~=uObn(sG=ke^>Q?_vjy}{DHv!8&X7SYfFL5o}xPCQ$9is)Rk*k$I}rB-=vVdBg"
    "Lwvkv4T30QBH^^zdDCA=<L`dtIlZ0VVwh(T@rq*{YWu5C_5bG_V#6=>Hj3Ywg0P>{<WP8M<L{o=4D%VZG6F`^7J;Ok+Q"
    "fAzbC>)_6d^w+%V*z$EXaHpS;L}jOV;a5&V)MAhIioFkwC-?W7)#LD4+^2NOL$wA2wn^%@Vo{?ML@(ca1wcIKg+@5127"
    "eSO5Hw;9~1ze3lakoLLr6-WR;W!*CjA&<>u3lEtF;Bv?1A&dFV-wwtcwt7lzP(Gn<;FJuJp$fC)I1dKb5JHC93WNMXSY"
    "UI7jV1q@11=fXF0tSk|59)L<w8ROZ>=6#1329wE2<h0O`l|D=l&@jwsS}75MRmWY)LH_3mRZXD^LgRWj+swn2mtf%;l0"
    "mJsglFpwUI?WaobJ^1wM8-L_e|h1k#m8)Vbg_T!J3Z1+HAoI#BryXyEYrLxIuhtE8+UZh##Aiq)MCzf`y2r$XgdK3f-u"
    "p1oVuQcI(z@v5bRydp2@$4kA1sHHmy@Huq#WH?8ZX0WWNGvSd$Cqp4@xr}f!ZgitfE&3r7C7F4c0dVME4TRa%*rAMt6-"
    "jC@CiP8eiB0Il(MLg}TXwxQgdaZCl{Iq_o5`Ts(sv#&XLv2w25dl*mD~&piX(9`w;*tZMRE6>~#=08Kjug<~%7(4Cj?x"
    "l7gHow?T7rhNM1e%ovOR^w2O!68-`?tHSu@ka#nOUtpamB3BRe^=es__e&|s4WpqD*1x6aK^8|TB>Dw{S#Gs*}-ej{q>"
    "WW0lev&c&)NOnSu;#Ihj1J&GkbUo^{(@q05iH*|*;5gz(Xbt*}t{4+nm1w%a7u|qyW)F3s=YeZI*797V^Wtn5wH=TH8("
    "_3%O)Zfa<aNgtORM`;;P^PmI)zR_XmlCWeF8>pod*<me2tRIFxP9auw${OTCwtiscB6bGUL;|@e0dmlw};;V?&t>SR!b"
    "IR<jiXqZt$wkt~BIG2K~!^5piT=4mlNjqRM+QMU_TmgIIeF<sK(Gyw5u(2mwBp(cqC-Hk-qp921L^!5Ap?EN*)i}QsI_"
    "syd@2<WSy8Pmq|LJrn4^mgZ`Y+UNQH*Re86iz?8j`C|WB1Q|!G!E_e)AgLb6a%rkyX9bePoqzkKLKshTHkrF6<9}X9N_"
    "Wps3awjOK(s8r!1xB!zu6!zuHLVgMhxiw9kj;^w#0VI&>@^-$V<yH#UjkJ-d>VAEcA?q&|Onq3~py_0amt<-HkQ7*6?Z"
    "quaeZSJCdZ*C)`g++Ir2o1V{`M>jy}I`>oBmvcN{xESZ>hbyzzXN+8ET>lh{wU0A>QJl6NX+P^Vb?=Q0WL)is!c<S|(d"
    "AI=G)8B(x~;SJ%)%!pc40rM(2D)0b+^#RUpPbj{q>8#^{>BuGWzm2K6TaexBeUP&U1hNAN;8OUw-!WXI}X4(nmkt{!#k"
    "eYk%-B+Q0ETzsi2~U+ZfR&R+eW|MWlo?pvq6y;??JPXFVt{r16A!F|4RY4<67uk*~gTjBOrzxkCG`^HAcKZuv<sb-vfZ"
    "~eDdzw+F7fAX#G{lE25T1@"
)
