"""Drawing the Bura table from a player's point of view."""

from collections.abc import Collection

import pygame

from bura.cards import Card
from bura.dealing import Seat
from bura.game import Phase
from bura.presentation import seat_name, sort_hand
from bura.rules import TrickResult
from bura.view import PlayerView

from .widgets import (
    CARD_SIZE,
    CREAM,
    FELT,
    FELT_DARK,
    FELT_LIGHT,
    GOLD,
    MUTED,
    SMALL_CARD_SIZE,
    Fonts,
    draw_card_back,
    draw_card_face,
    draw_empty_slot,
    draw_suit,
)

WINDOW_SIZE: tuple[int, int] = (960, 700)
CENTER_X: int = WINDOW_SIZE[0] // 2
HAND_GAP: int = 16
HAND_Y: int = 492
RAISE: int = 18
OPPONENT_Y: int = 128
ROW_GAP: int = 12
OPPONENT_PLAY_Y: int = 252
YOUR_PLAY_Y: int = 354
PLAY_CENTER_X: int = 570
PLAY_LABEL_X: int = 360


def centered_row(
    count: int, size: tuple[int, int], center_x: int, y: int, gap: int
) -> list[pygame.Rect]:
    """Return rectangles for ``count`` cards laid out in a centred row."""

    width, height = size
    total: int = count * width + max(count - 1, 0) * gap
    left: int = center_x - total // 2
    return [pygame.Rect(left + i * (width + gap), y, width, height) for i in range(count)]


class TableRenderer:
    """Draw the table for one player, keeping ownership visually obvious."""

    def __init__(self, screen: pygame.Surface, fonts: Fonts) -> None:
        """Remember the surface to draw on and the fonts to use."""

        self._screen: pygame.Surface = screen
        self._fonts: Fonts = fonts

    @staticmethod
    def hand_rects(count: int) -> list[pygame.Rect]:
        """Return where a hand of ``count`` cards is drawn (not raised)."""

        return centered_row(count, CARD_SIZE, CENTER_X, HAND_Y, HAND_GAP)

    def _text(
        self,
        message: str,
        center: tuple[int, int],
        font: pygame.font.Font,
        color: tuple[int, int, int] = CREAM,
    ) -> None:
        rendered: pygame.Surface = font.render(message, True, color)
        self._screen.blit(rendered, rendered.get_rect(center=center))

    def draw_table(
        self,
        view: PlayerView,
        *,
        scores: tuple[int, int],
        target: int,
        deal_number: int,
        selected: Collection[Card] = (),
        message: str = "",
        trick: TrickResult | None = None,
        trick_leader: Seat | None = None,
        trick_winner: Seat | None = None,
        player_one_name: str | None = None,
        player_two_name: str | None = None,
    ) -> None:
        """Draw everything the player may see.

        Played cards are always oriented by ownership: the opponent's cards
        stay on the opponent side of the table and the viewer's cards stay on
        the viewer side. A completed trick highlights the winning side.
        """

        screen: pygame.Surface = self._screen
        screen.fill(FELT)
        panel: pygame.Rect = pygame.Rect(24, 24, 912, 652)
        pygame.draw.rect(screen, FELT_LIGHT, panel, border_radius=28)
        pygame.draw.rect(screen, GOLD, panel, 3, border_radius=28)

        self._text(
            f"BURA   Hand {deal_number}   First to {target}",
            (CENTER_X, 52),
            self._fonts.title,
        )
        one_name: str = player_one_name or seat_name(Seat.ONE)
        two_name: str = player_two_name or seat_name(Seat.TWO)
        self._text(
            f"{one_name}: {scores[0]}      {two_name}: {scores[1]}",
            (CENTER_X, 90),
            self._fonts.label,
            GOLD,
        )

        opponent_name: str = two_name if view.seat is Seat.ONE else one_name
        self._draw_opponent(view, opponent_name)
        self._draw_stock_and_trump(view)
        self._draw_piles(view, opponent_name)
        self._draw_played_cards(
            view,
            opponent_name,
            trick=trick,
            trick_leader=trick_leader,
            trick_winner=trick_winner,
        )
        self._draw_hand(view, selected)

        if trick is not None and trick_winner is not None:
            self._draw_trick_result(view, trick_winner, opponent_name)
        elif message:
            self._text(message, (CENTER_X, 456), self._fonts.small, MUTED)

    def _draw_opponent(self, view: PlayerView, opponent_name: str) -> None:
        count: int = view.opponent_hand_size
        noun: str = "card" if count == 1 else "cards"
        self._text(f"{opponent_name}: {count} {noun}", (CENTER_X, 124), self._fonts.small)
        for rect in centered_row(count, CARD_SIZE, CENTER_X, OPPONENT_Y + 6, HAND_GAP):
            draw_card_back(self._screen, rect)

    def _draw_stock_and_trump(self, view: PlayerView) -> None:
        stock: pygame.Rect = pygame.Rect(70, 270, *CARD_SIZE)
        trump: pygame.Rect = pygame.Rect(170, 270, *CARD_SIZE)
        if view.stock_size:
            draw_card_back(self._screen, stock)
        else:
            draw_empty_slot(self._screen, stock)
        self._text(f"Stock: {view.stock_size}", (stock.centerx, stock.bottom + 18), self._fonts.small)

        if view.trump_card_in_stock:
            draw_card_face(self._screen, trump, view.trump_card, self._fonts)
            self._text("Trump", (trump.centerx, trump.bottom + 18), self._fonts.small, GOLD)
        else:
            draw_empty_slot(self._screen, trump)
            draw_suit(self._screen, view.trump_card.suit, trump.center, 22, CREAM)
            self._text("Trump suit", (trump.centerx, trump.bottom + 18), self._fonts.small, GOLD)

    def _draw_piles(self, view: PlayerView, opponent_name: str) -> None:
        mine: int = view.own_captured_count
        theirs: int = view.opponent_captured_count
        self._text("Your tricks", (850, 282), self._fonts.small, MUTED)
        self._text(f"{mine} cards", (850, 306), self._fonts.small)
        self._text(f"{opponent_name}'s tricks", (850, 352), self._fonts.small, MUTED)
        self._text(f"{theirs} cards", (850, 376), self._fonts.small)

    def _draw_played_cards(
        self,
        view: PlayerView,
        opponent_name: str,
        *,
        trick: TrickResult | None,
        trick_leader: Seat | None,
        trick_winner: Seat | None,
    ) -> None:
        """Draw played cards on the side belonging to the player who played them."""

        own_cards: tuple[Card, ...] = ()
        opponent_cards: tuple[Card, ...] = ()
        expected_own_cards: int = 0

        if trick is None:
            # While the viewer is responding, the current table lead was
            # necessarily played by the opponent.
            opponent_cards = view.table_lead
            expected_own_cards = len(opponent_cards)
        else:
            leader: Seat = trick_leader if trick_leader is not None else view.seat.other
            if leader is view.seat:
                own_cards = trick.lead
                opponent_cards = trick.response
            else:
                opponent_cards = trick.lead
                own_cards = trick.response

        opponent_won: bool = trick_winner is view.seat.other
        viewer_won: bool = trick_winner is view.seat

        self._text(
            f"{opponent_name.upper()} PLAYED",
            (PLAY_LABEL_X, OPPONENT_PLAY_Y + SMALL_CARD_SIZE[1] // 2),
            self._fonts.small,
            GOLD if opponent_won else MUTED,
        )
        opponent_rects = centered_row(
            len(opponent_cards), SMALL_CARD_SIZE, PLAY_CENTER_X, OPPONENT_PLAY_Y, ROW_GAP
        )
        for card, rect in zip(opponent_cards, opponent_rects, strict=True):
            draw_card_face(self._screen, rect, card, self._fonts, highlight=opponent_won)

        own_label: str = "YOUR PLAY"
        if trick is None and expected_own_cards:
            noun: str = "card" if expected_own_cards == 1 else "cards"
            own_label = f"YOUR PLAY · choose {expected_own_cards} {noun}"
        self._text(
            own_label,
            (PLAY_LABEL_X, YOUR_PLAY_Y + SMALL_CARD_SIZE[1] // 2),
            self._fonts.small,
            GOLD if viewer_won else MUTED,
        )

        own_rects = centered_row(
            len(own_cards) if own_cards else expected_own_cards,
            SMALL_CARD_SIZE,
            PLAY_CENTER_X,
            YOUR_PLAY_Y,
            ROW_GAP,
        )
        for index, rect in enumerate(own_rects):
            if index < len(own_cards):
                draw_card_face(
                    self._screen,
                    rect,
                    own_cards[index],
                    self._fonts,
                    highlight=viewer_won,
                )
            else:
                draw_empty_slot(self._screen, rect)

    def _draw_trick_result(
        self, view: PlayerView, winner: Seat, opponent_name: str
    ) -> None:
        """Draw a large, explicit banner naming the trick winner."""

        viewer_won: bool = winner is view.seat
        text: str = "YOU WON THIS TRICK" if viewer_won else f"{opponent_name.upper()} WON THIS TRICK"
        box: pygame.Rect = pygame.Rect(CENTER_X - 205, 442, 410, 38)
        pygame.draw.rect(self._screen, FELT_DARK, box, border_radius=12)
        pygame.draw.rect(self._screen, GOLD, box, 2, border_radius=12)
        self._text(text, box.center, self._fonts.small, GOLD if viewer_won else CREAM)

    def _draw_hand(self, view: PlayerView, selected: Collection[Card]) -> None:
        cards: list[Card] = sort_hand(view.hand)
        self._text("YOUR CARDS", (190, HAND_Y + 56), self._fonts.label, GOLD)
        self._text(f"{seat_name(view.seat)}", (190, HAND_Y + 82), self._fonts.small, MUTED)
        for card, rect in zip(cards, self.hand_rects(len(cards)), strict=True):
            raised: bool = card in selected
            if raised:
                rect = rect.move(0, -RAISE)
            draw_card_face(self._screen, rect, card, self._fonts, selected=raised)

    def card_at(self, view: PlayerView, position: tuple[int, int]) -> Card | None:
        """Return the hand card under a mouse position, if any."""

        if view.phase is Phase.FINISHED:
            return None
        cards: list[Card] = sort_hand(view.hand)
        for card, rect in zip(cards, self.hand_rects(len(cards)), strict=True):
            if rect.move(0, -RAISE).union(rect).collidepoint(position):
                return card
        return None
