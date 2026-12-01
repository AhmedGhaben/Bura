"""The Bura application: local play, bots, AI, hints, stats and results."""

from __future__ import annotations

import logging
import os
from concurrent.futures import Future
from enum import Enum
from pathlib import Path
from random import Random
from threading import Thread

import pygame

from bura.actions import Action, Claim, Lead, Respond
from bura.bots import Bot, ExternalBotError, LLMBot, MonteCarloBot, action_label, load_external_bot
from bura.cards import Card
from bura.dealing import Seat
from bura.game import Deal, Phase
from bura.log_config import configure_logging
from bura.match import Match
from bura.opponents import OpponentMode, make_bot
from bura.presentation import find_action, result_lines, seat_name, selection_hint
from bura.replay import ReplayRecord, ReplayStore
from bura.rules import TrickResult
from bura.stats import GameStats, StatsStore
from bura.view import PlayerView, view_for

from .table_view import CENTER_X, WINDOW_SIZE, TableRenderer
from .widgets import (
    CREAM,
    FELT,
    FELT_DARK,
    FELT_LIGHT,
    GOLD,
    MUTED,
    Button,
    Fonts,
    make_fonts,
)

logger: logging.Logger = logging.getLogger(__name__)

MAX_SELECTED: int = 3
HUMAN_SEAT: Seat = Seat.ONE
BOT_SEAT: Seat = Seat.TWO


class Screen(Enum):
    """Which screen the application is showing."""

    MENU = "menu"
    BOT_SELECT = "bot select"
    HANDOFF = "handoff"
    PLAY = "play"
    AI_THINKING = "AI thinking"
    TRICK = "trick"
    HAND_RESULT = "hand result"
    MATCH_RESULT = "match result"
    STATS = "stats"
    REPLAY = "replay"


def wide_button(key: str, label: str, y: int, *, enabled: bool = True) -> Button:
    """Return a centred button of the standard menu size."""

    return Button(key, label, pygame.Rect(CENTER_X - 170, y, 340, 52), enabled)


def corner_menu_button() -> Button:
    """Return the compact in-game button that abandons play for the menu."""

    return Button("menu", "Menu", pygame.Rect(46, 46, 104, 38))


def info_button() -> Button:
    """Return the circular rules/info button used by menus and game screens."""

    return Button("info", "i", pygame.Rect(866, 48, 42, 42), circular=True)


class BuraApp:
    """Graphical Bura with local PvP, built-in bots and trusted external bots.

    Every rule remains inside the engine. Bots receive ``PlayerView`` plus
    actions returned by ``Deal.legal_actions`` and therefore cannot inspect
    the opponent's real hidden hand.
    """

    def __init__(
        self,
        rng: Random | None = None,
        *,
        stats_path: Path | None = None,
        replay_path: Path | None = None,
    ) -> None:
        """Open the window. ``rng`` makes shuffles reproducible in tests."""

        pygame.init()
        self._screen: pygame.Surface = pygame.display.set_mode(WINDOW_SIZE)
        pygame.display.set_caption("Bura Card Game")
        self._clock: pygame.time.Clock = pygame.time.Clock()
        self._fonts: Fonts = make_fonts()
        self._renderer: TableRenderer = TableRenderer(self._screen, self._fonts)
        self._rng: Random | None = rng

        self._kind: Screen = Screen.MENU
        self._match: Match | None = None
        self._viewer: Seat | None = None
        self._pending: Seat = Seat.ONE
        self._selected: set[Card] = set()
        self._confirm_claim: bool = False
        self._trick: TrickResult | None = None
        self._trick_leader: Seat | None = None
        self._trick_winner: Seat | None = None
        self._quit: bool = False
        self._show_rules: bool = False

        self._mode: OpponentMode = OpponentMode.LOCAL
        self._bot: Bot | None = None
        self._ai_request: tuple[Deal, Future[Action]] | None = None
        self._bot_status: str = ""
        self._hint_message: str = ""
        self._trick_history: list[tuple[TrickResult, Seat]] = []

        self._stats_store = StatsStore(stats_path)
        self._stats: GameStats = self._stats_store.load()
        self._stats_recorded: bool = False

        self._replay_store = ReplayStore(replay_path)
        self._replay_record: ReplayRecord | None = None
        self._loaded_replay: ReplayRecord | None = None
        self._replay_index: int = 0
        self._menu_message: str = ""

    # --- information for the main loop and for tests -------------------

    @property
    def kind(self) -> Screen:
        """Return which screen is showing."""

        return self._kind

    @property
    def match(self) -> Match | None:
        """Return the match in progress, if any."""

        return self._match

    @property
    def viewer(self) -> Seat | None:
        """Return the player currently looking at the screen, if any."""

        return self._viewer

    @property
    def selected(self) -> frozenset[Card]:
        """Return the cards currently raised in the player's hand."""

        return frozenset(self._selected)

    @property
    def wants_quit(self) -> bool:
        """Return whether the player chose to quit."""

        return self._quit

    @property
    def renderer(self) -> TableRenderer:
        """Return the table renderer (used to locate cards on screen)."""

        return self._renderer

    @property
    def opponent_mode(self) -> OpponentMode:
        """Return the selected opponent mode."""

        return self._mode

    @property
    def bot_status(self) -> str:
        """Return the last computer-opponent status message."""

        return self._bot_status

    @property
    def hint_message(self) -> str:
        """Return the currently displayed move recommendation, if any."""

        return self._hint_message

    # --- running --------------------------------------------------------

    def run(self) -> None:
        """Keep the window open until it is closed, or Escape is pressed."""

        try:
            while not self._quit:
                for event in pygame.event.get():
                    if event.type == pygame.QUIT or (
                        event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                    ):
                        self._quit = True
                    elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                        self.click(event.pos)
                    if self._quit:
                        break
                if self._quit:
                    break
                self.update()
                self.draw()
                pygame.display.flip()
                self._clock.tick(60)
        finally:
            self._ai_request = None
            pygame.quit()

    def update(self) -> None:
        """Poll the AI worker and apply a current decision on the GUI thread."""
        if self._quit:
            return
        if self._ai_request is not None:
            deal, result = self._ai_request
            if not result.done():
                return
            self._ai_request = None
            if (
                self._kind is Screen.AI_THINKING
                and self._match is not None
                and self._match.deal is deal
                and deal.to_act is BOT_SEAT
                and isinstance(self._bot, LLMBot)
            ):
                try:
                    action = result.result()
                except Exception:
                    self._opponent_error("AI could not finish its turn.")
                else:
                    self._bot_status = self._bot.last_status
                    self._apply_bot_action(action)
                return
        if self._kind is Screen.AI_THINKING:
            self._bot_take_turn()

    # --- buttons and clicks ---------------------------------------------

    def buttons(self) -> list[Button]:
        """Return the buttons of the current screen."""

        if self._show_rules:
            return [wide_button("rules_close", "Got it", 518)]
        if self._kind is Screen.MENU:
            return [
                wide_button("new_game", "Play PvP", 214),
                wide_button("bot_menu", "Play vs Bot", 282),
                wide_button("stats", "Statistics", 382),
                wide_button("replay", "Replay last match", 450),
                wide_button("quit", "Quit", 536),
                info_button(),
            ]
        if self._kind is Screen.BOT_SELECT:
            return [
                wide_button("easy", "Easy · Random", 190),
                wide_button("medium", "Medium · Strategic", 252),
                wide_button("hard", "Hard · Card Counter", 314),
                wide_button("ai", "AI · LLM", 376),
                wide_button("external", "External bot", 438),
                wide_button("bot_back", "Back", 522),
                info_button(),
            ]
        if self._kind is Screen.STATS:
            return [wide_button("menu", "Back to menu", 610)]
        if self._kind is Screen.REPLAY:
            replay = self._loaded_replay
            has_previous: bool = replay is not None and self._replay_index > 0
            has_next: bool = (
                replay is not None and self._replay_index + 1 < len(replay.frames)
            )
            return [
                Button("replay_prev", "Previous", pygame.Rect(250, 588, 150, 44), has_previous),
                Button("replay_next", "Next", pygame.Rect(560, 588, 150, 44), has_next),
                Button("menu", "Menu", pygame.Rect(420, 588, 120, 44)),
            ]
        if self._kind is Screen.HANDOFF:
            return [
                corner_menu_button(),
                wide_button("ready", f"I am {seat_name(self._pending)}", 420),
            ]
        if self._kind is Screen.PLAY:
            return [corner_menu_button(), info_button(), *self._play_buttons()]
        if self._kind is Screen.AI_THINKING:
            return [corner_menu_button(), info_button()]
        if self._kind is Screen.TRICK:
            return [
                corner_menu_button(),
                info_button(),
                Button("continue", "Continue", pygame.Rect(700, 500, 190, 46)),
            ]
        if self._kind is Screen.HAND_RESULT:
            label: str = "See match result" if self._require_match().is_over else "Next hand"
            return [corner_menu_button(), wide_button("next", label, 460)]
        return [
            wide_button("new_game", "Rematch", 360),
            wide_button("menu", "Main menu", 426),
        ]

    def _play_buttons(self) -> list[Button]:
        if self._confirm_claim:
            return [
                Button("claim_yes", "Yes, claim 31", pygame.Rect(CENTER_X - 210, 400, 200, 50)),
                Button("claim_no", "No, go back", pygame.Rect(CENTER_X + 10, 400, 200, 50)),
            ]
        playable: bool = self._current_action() is not None
        return [
            Button("play", "Play", pygame.Rect(700, 492, 190, 42), playable),
            Button("claim", "Claim 31", pygame.Rect(700, 542, 190, 42)),
            Button("hint", "Hint", pygame.Rect(700, 592, 190, 42)),
        ]

    def button_rect(self, key: str) -> pygame.Rect:
        """Return the rectangle of the button with the given key."""

        for button in self.buttons():
            if button.key == key:
                return button.rect
        raise KeyError(key)

    def click(self, position: tuple[int, int]) -> None:
        """Handle a left click at a screen position."""

        for button in self.buttons():
            if button.hit(position):
                self._press(button.key)
                return
        if self._kind is Screen.PLAY and not self._confirm_claim:
            card: Card | None = self._renderer.card_at(self._current_view(), position)
            if card is not None:
                self._toggle(card)

    def _toggle(self, card: Card) -> None:
        self._hint_message = ""
        if card in self._selected:
            self._selected.remove(card)
        elif len(self._selected) < MAX_SELECTED:
            self._selected.add(card)

    def _press(self, key: str) -> None:
        if key == "new_game":
            mode: OpponentMode = (
                self._mode if self._kind is Screen.MATCH_RESULT else OpponentMode.LOCAL
            )
            if mode is OpponentMode.EXTERNAL:
                self._start_external_match()
            else:
                self._start_match(mode)
        elif key == "bot_menu":
            self._menu_message = ""
            self._kind = Screen.BOT_SELECT
        elif key == "easy":
            self._start_match(OpponentMode.EASY)
        elif key == "medium":
            self._start_match(OpponentMode.MEDIUM)
        elif key == "hard":
            self._start_match(OpponentMode.HARD)
        elif key == "ai":
            self._start_match(OpponentMode.AI)
        elif key == "external":
            self._start_external_match()
        elif key == "stats":
            self._stats = self._stats_store.load()
            self._kind = Screen.STATS
        elif key == "replay":
            self._open_replay()
        elif key == "replay_prev":
            self._replay_index = max(0, self._replay_index - 1)
        elif key == "replay_next":
            if self._loaded_replay is not None:
                self._replay_index = min(
                    len(self._loaded_replay.frames) - 1, self._replay_index + 1
                )
        elif key == "quit":
            self._quit = True
        elif key == "info":
            self._show_rules = True
        elif key == "rules_close":
            self._show_rules = False
        elif key == "bot_back":
            self._menu_message = ""
            self._kind = Screen.MENU
        elif key == "menu":
            self._show_rules = False
            self._viewer = None
            self._selected.clear()
            self._confirm_claim = False
            self._bot_status = ""
            self._hint_message = ""
            self._kind = Screen.MENU
        elif key == "ready":
            self._viewer = self._pending
            self._selected.clear()
            self._hint_message = ""
            self._kind = Screen.PLAY
        elif key == "play":
            self._play_selected()
        elif key == "claim":
            self._confirm_claim = True
        elif key == "claim_no":
            self._confirm_claim = False
        elif key == "claim_yes":
            self._confirm_claim = False
            self._act(Claim())
        elif key == "hint":
            self._show_hint()
        elif key == "continue":
            self._after_trick()
        elif key == "next":
            self._next_hand()

    # --- game flow ------------------------------------------------------

    def _require_match(self) -> Match:
        if self._match is None:
            raise RuntimeError("There is no match in progress")
        return self._match

    def _bot_rng(self) -> Random:
        """Clone shuffle RNG state so bot randomness cannot change future deals."""

        bot_rng = Random()
        if self._rng is None:
            return bot_rng
        bot_rng.setstate(self._rng.getstate())
        return bot_rng

    def _start_external_match(self) -> None:
        spec = os.environ.get("BURA_EXTERNAL_BOT", "").strip()
        try:
            if not spec:
                raise ExternalBotError("Set BURA_EXTERNAL_BOT=package.module:ClassName first.")
            bot = load_external_bot(spec)
        except ExternalBotError as exc:
            self._opponent_error(str(exc))
            return
        self._start_match(OpponentMode.EXTERNAL, bot=bot)

    def _opponent_error(self, message: str) -> None:
        logger.warning("%s", message)
        self._match = None
        self._bot = None
        self._viewer = None
        self._show_rules = False
        self._kind = Screen.BOT_SELECT
        self._menu_message = message

    def _start_match(self, mode: OpponentMode = OpponentMode.LOCAL, *, bot: Bot | None = None) -> None:
        self._mode = mode
        self._show_rules = False
        self._match = Match(Seat.ONE, rng=self._rng)
        self._bot = bot if bot is not None else make_bot(mode, self._bot_rng())
        self._stats_recorded = False
        self._bot_status = ""
        self._menu_message = ""
        self._replay_record = ReplayRecord(mode.value)
        self._after_deal_start()

    def _after_deal_start(self) -> None:
        deal: Deal = self._require_match().deal
        self._viewer = None
        self._selected.clear()
        self._confirm_claim = False
        self._trick = None
        self._trick_leader = None
        self._trick_winner = None
        self._hint_message = ""
        self._trick_history = []

        if self._replay_record is not None:
            self._replay_record.capture(
                self._require_match(), None, f"Hand {self._require_match().deal_number} dealt"
            )

        if self._bot is not None:
            try:
                self._bot.on_deal_started(view_for(deal, BOT_SEAT))
            except Exception:
                if self._mode is not OpponentMode.EXTERNAL:
                    raise
                self._opponent_error("External bot could not start the hand.")
                return

        if deal.phase is Phase.FINISHED:
            self._kind = Screen.HAND_RESULT
            self._record_stats_if_match_over()
        else:
            self._go_to(deal.to_act)

    def _go_to(self, seat: Seat | None) -> None:
        """Move to the next actor, automatically taking computer turns."""

        if seat is None:
            self._viewer = None
            self._kind = Screen.HAND_RESULT
            self._record_stats_if_match_over()
            return

        if self._bot is not None:
            if seat is BOT_SEAT:
                self._viewer = None
                self._bot_take_turn()
            else:
                self._viewer = HUMAN_SEAT
                self._selected.clear()
                self._hint_message = ""
                self._kind = Screen.PLAY
            return

        if seat is self._viewer:
            self._selected.clear()
            self._hint_message = ""
            self._kind = Screen.PLAY
        else:
            self._viewer = None
            self._pending = seat
            self._kind = Screen.HANDOFF

    def _current_view(self) -> PlayerView:
        if self._viewer is None:
            raise RuntimeError("Nobody is looking at the table")
        return view_for(self._require_match().deal, self._viewer)

    def _current_action(self) -> Action | None:
        if self._viewer is None:
            return None
        return find_action(self._require_match().deal, self._viewer, self._selected)

    def _play_selected(self) -> None:
        action: Action | None = self._current_action()
        if action is not None:
            self._act(action)

    def _act(self, action: Action) -> None:
        seat: Seat | None = self._viewer
        if seat is not None:
            self._act_for(seat, action)

    def _act_for(self, seat: Seat, action: Action) -> None:
        match_: Match = self._require_match()
        logger.info("%s plays %s", self._display_name(seat), action_label(action))
        trick: TrickResult | None = match_.apply(seat, action)
        if self._replay_record is not None:
            self._replay_record.capture(match_, seat, action_label(action))
        self._selected.clear()
        self._hint_message = ""
        deal: Deal = match_.deal

        if isinstance(action, Respond):
            assert trick is not None
            winner: Seat = deal.leader
            self._trick_history.append((trick, winner))
            if self._bot is not None:
                try:
                    self._bot.on_trick_finished(trick, winner)
                except Exception:
                    if self._mode is not OpponentMode.EXTERNAL:
                        raise
                    self._opponent_error("External bot could not process the completed trick.")
                    return
            self._trick = trick
            self._trick_leader = seat.other
            self._trick_winner = winner
            if self._bot is not None:
                self._viewer = HUMAN_SEAT
            self._kind = Screen.TRICK
            self._record_stats_if_match_over()
        elif isinstance(action, Lead):
            self._go_to(deal.to_act)
        else:
            self._viewer = None
            self._kind = Screen.HAND_RESULT
            self._record_stats_if_match_over()

    def _bot_take_turn(self) -> None:
        bot: Bot | None = self._bot
        if bot is None:
            return
        match_: Match = self._require_match()
        deal: Deal = match_.deal
        if deal.to_act is not BOT_SEAT:
            self._go_to(deal.to_act)
            return

        view: PlayerView = view_for(deal, BOT_SEAT)
        actions = deal.legal_actions(BOT_SEAT)
        if isinstance(bot, LLMBot):
            self._viewer = HUMAN_SEAT
            self._kind = Screen.AI_THINKING
            self._bot_status = "AI thinking..."
            if self._ai_request is None:
                self._start_ai_request(bot, deal, view, tuple(actions))
            return
        try:
            action = bot.choose_action(view, actions)
        except Exception:
            if self._mode is not OpponentMode.EXTERNAL:
                raise
            self._opponent_error("External bot could not choose a move.")
            return
        self._apply_bot_action(action)

    def _start_ai_request(
        self, bot: LLMBot, deal: Deal, view: PlayerView, actions: tuple[Action, ...],
    ) -> None:
        result: Future[Action] = Future()

        def choose() -> None:
            try:
                result.set_result(bot.choose_action(view, actions))
            except Exception as exc:
                result.set_exception(exc)

        # A request can finish after the window closes. It owns no Pygame state.
        worker = Thread(target=choose, name="bura-ai", daemon=True)
        try:
            worker.start()
        except RuntimeError:
            self._opponent_error("Could not start the AI worker.")
        else:
            self._ai_request = deal, result

    def _apply_bot_action(self, action: Action) -> None:
        legal_action = next(
            (move for move in self._require_match().deal.legal_actions(BOT_SEAT)
             if type(move) is type(action) and move == action),
            None,
        )
        if legal_action is None:
            if self._mode is OpponentMode.EXTERNAL:
                self._opponent_error("External bot returned an illegal move.")
                return
            if self._mode is OpponentMode.AI:
                self._opponent_error("AI returned an illegal move.")
                return
            raise RuntimeError("Bot returned an action the engine did not offer")
        self._act_for(BOT_SEAT, legal_action)

    def _after_trick(self) -> None:
        deal: Deal = self._require_match().deal
        self._trick = None
        self._trick_leader = None
        self._trick_winner = None
        self._bot_status = ""
        if deal.phase is Phase.FINISHED:
            self._viewer = None
            self._kind = Screen.HAND_RESULT
            self._record_stats_if_match_over()
        else:
            self._go_to(deal.to_act)

    def _next_hand(self) -> None:
        match_: Match = self._require_match()
        if match_.is_over:
            self._record_stats_if_match_over()
            self._kind = Screen.MATCH_RESULT
        else:
            match_.next_deal()
            self._after_deal_start()

    def _show_hint(self) -> None:
        if self._viewer is None:
            return
        view: PlayerView = self._current_view()
        advisor = MonteCarloBot(Random(0), simulations=28)
        advisor.on_deal_started(view)
        for trick, winner in self._trick_history:
            advisor.on_trick_finished(trick, winner)
        legal: list[Action] = self._require_match().deal.legal_actions(self._viewer)
        scores = advisor.evaluate_actions(view, legal)
        best: Action = max(scores, key=scores.__getitem__)
        self._hint_message = f"Hint: {action_label(best)}"

    def _record_stats_if_match_over(self) -> None:
        if self._stats_recorded or self._match is None or not self._match.is_over:
            return
        winner: Seat | None = self._match.winner
        if winner is None:
            return
        self._stats = self._stats_store.load()
        self._stats.record(
            self._mode, winner, HUMAN_SEAT, scores=self._match.scores
        )
        try:
            self._stats_store.save(self._stats)
        except OSError:
            logger.exception("Could not save Bura statistics")
        if self._replay_record is not None:
            self._replay_record.finish(self._match)
            try:
                self._replay_store.save(self._replay_record)
            except OSError:
                logger.exception("Could not save Bura replay")
        self._stats_recorded = True

    def _open_replay(self) -> None:
        self._loaded_replay = self._replay_store.load()
        if self._loaded_replay is None or not self._loaded_replay.frames:
            self._menu_message = "No saved replay yet. Finish a match first."
            self._kind = Screen.MENU
            return
        self._replay_index = 0
        self._menu_message = ""
        self._kind = Screen.REPLAY

    # --- drawing --------------------------------------------------------

    def draw(self) -> None:
        """Draw the current screen."""

        if self._kind in (Screen.PLAY, Screen.TRICK, Screen.AI_THINKING):
            self._draw_table()
        else:
            self._draw_plain()
        if self._show_rules:
            self._draw_rules_overlay()
        for button in self.buttons():
            button.draw(self._screen, self._fonts.label)

    def _text(
        self,
        message: str,
        center: tuple[int, int],
        font: pygame.font.Font,
        color: tuple[int, int, int] = CREAM,
    ) -> None:
        rendered: pygame.Surface = font.render(message, True, color)
        self._screen.blit(rendered, rendered.get_rect(center=center))

    def _display_name(self, seat: Seat) -> str:
        if self._bot is not None and seat is BOT_SEAT:
            return self._bot.name
        return seat_name(seat)

    def _draw_table(self) -> None:
        match_: Match = self._require_match()
        view: PlayerView = self._current_view()
        message: str = ""
        trick: TrickResult | None = None
        if self._kind is Screen.AI_THINKING:
            message = self._bot_status
        elif self._kind is Screen.PLAY:
            message = self._hint_message or selection_hint(view)
            if self._bot_status:
                message = f"{message}  ·  {self._bot_status}"
        elif self._trick is not None:
            trick = self._trick
            if self._bot_status:
                message = self._bot_status
        self._renderer.draw_table(
            view,
            scores=match_.scores,
            target=match_.target,
            deal_number=match_.deal_number,
            selected=self._selected,
            message=message,
            trick=trick,
            trick_leader=self._trick_leader,
            trick_winner=self._trick_winner,
            player_one_name=self._display_name(Seat.ONE),
            player_two_name=self._display_name(Seat.TWO),
        )
        if self._confirm_claim:
            self._draw_claim_question()

    def _draw_claim_question(self) -> None:
        box: pygame.Rect = pygame.Rect(CENTER_X - 260, 280, 520, 190)
        pygame.draw.rect(self._screen, FELT_DARK, box, border_radius=18)
        pygame.draw.rect(self._screen, GOLD, box, 3, border_radius=18)
        self._text("Claim 31 points?", (CENTER_X, 316), self._fonts.title)
        self._text(
            "If you have fewer than 31 points you lose the hand.",
            (CENTER_X, 364),
            self._fonts.small,
            MUTED,
        )

    def _draw_plain(self) -> None:
        screen: pygame.Surface = self._screen
        screen.fill(FELT)
        panel: pygame.Rect = pygame.Rect(24, 24, 912, 652)
        pygame.draw.rect(screen, FELT_LIGHT, panel, border_radius=28)
        pygame.draw.rect(screen, GOLD, panel, 3, border_radius=28)

        if self._kind is Screen.MENU:
            self._text("BURA", (CENTER_X, 92), self._fonts.title)
            self._text(
                "Choose how you want to play",
                (CENTER_X, 136),
                self._fonts.small,
                MUTED,
            )
            if self._menu_message:
                self._text(self._menu_message, (CENTER_X, 620), self._fonts.small, GOLD)
        elif self._kind is Screen.BOT_SELECT:
            self._text("CHOOSE OPPONENT", (CENTER_X, 88), self._fonts.title)
            self._text(
                "Pick a difficulty. AI uses the Groq LLM when available.",
                (CENTER_X, 132),
                self._fonts.small,
                MUTED,
            )
            if self._menu_message:
                self._text(self._menu_message, (CENTER_X, 610), self._fonts.small, GOLD)
        elif self._kind is Screen.STATS:
            self._draw_stats()
        elif self._kind is Screen.REPLAY:
            self._draw_replay()
        elif self._kind is Screen.HANDOFF:
            name: str = seat_name(self._pending)
            self._text(f"Pass the device to {name}", (CENTER_X, 250), self._fonts.title)
            self._text(
                f"Only {name} should look at the next screen.",
                (CENTER_X, 310),
                self._fonts.label,
                MUTED,
            )
        elif self._kind is Screen.HAND_RESULT:
            self._draw_hand_result()
        else:
            self._draw_match_result()


    def _draw_rules_overlay(self) -> None:
        """Draw full menu rules or a shorter in-game quick-reference card."""

        box: pygame.Rect = pygame.Rect(CENTER_X - 320, 104, 640, 474)
        pygame.draw.rect(self._screen, FELT_DARK, box, border_radius=22)
        pygame.draw.rect(self._screen, GOLD, box, 3, border_radius=22)

        in_game: bool = self._kind in (Screen.PLAY, Screen.TRICK, Screen.AI_THINKING)
        title: str = "QUICK RULES" if in_game else "HOW TO PLAY"
        self._text(title, (CENTER_X, 146), self._fonts.title, GOLD)

        if in_game:
            lines: tuple[str, ...] = (
                "Play 1–3 cards of one suit; reply with the same number of cards.",
                "Higher card of the same suit wins; trump beats a non-trump.",
                "Points: A = 11, 10 = 10, K = 4, Q = 3, J = 2.",
                "Claim at 31+ captured points. A false claim loses the hand.",
                "Three trumps in hand (Bura) wins the hand immediately.",
            )
        else:
            lines = (
                "Win tricks to collect card points.",
                "Play 1–3 cards of one suit. The opponent plays the same number.",
                "Higher cards of the same suit win; trump beats a non-trump.",
                "Points: A = 11, 10 = 10, K = 4, Q = 3, J = 2.",
                "Claim 31+ captured points to win the hand; a false claim loses it.",
                "Three trumps in hand (Bura) wins the hand immediately.",
                "First player to win 3 hands wins the match.",
            )

        for index, line in enumerate(lines):
            self._text(
                line,
                (CENTER_X, 205 + index * 45),
                self._fonts.small,
                CREAM if index == 0 or (not in_game and index == len(lines) - 1) else MUTED,
            )

    def _draw_stats(self) -> None:
        stats = self._stats
        self._text("STATISTICS", (CENTER_X, 76), self._fonts.title)
        self._text(
            f"Matches: {stats.total_matches}   ·   P1 wins: {stats.player_one_wins}   ·   P2 wins: {stats.player_two_wins}",
            (CENTER_X, 122),
            self._fonts.small,
            MUTED,
        )
        self._text("Win rate vs computer", (CENTER_X, 166), self._fonts.label, GOLD)

        modes = (
            OpponentMode.EASY,
            OpponentMode.MEDIUM,
            OpponentMode.HARD,
            OpponentMode.AI,
            OpponentMode.EXTERNAL,
        )
        y: int = 208
        for mode in modes:
            bucket = stats.mode_stats(mode)
            win_rate: float = (bucket.wins / bucket.games) if bucket.games else 0.0
            label = mode.label
            self._text(label, (205, y), self._fonts.small, GOLD)
            bar_bg = pygame.Rect(350, y - 11, 300, 22)
            pygame.draw.rect(self._screen, FELT_DARK, bar_bg, border_radius=7)
            if win_rate > 0:
                bar = pygame.Rect(350, y - 11, round(300 * win_rate), 22)
                pygame.draw.rect(self._screen, GOLD, bar, border_radius=7)
            self._text(
                f"{bucket.wins}W/{bucket.games} · {win_rate * 100:.0f}%",
                (760, y),
                self._fonts.small,
            )
            y += 42

        self._text("Recent match history", (CENTER_X, 442), self._fonts.label, GOLD)
        recent = stats.history[-3:][::-1]
        if not recent:
            self._text("No completed matches recorded yet.", (CENTER_X, 486), self._fonts.small, MUTED)
        else:
            for index, entry in enumerate(recent):
                try:
                    mode_label = OpponentMode(entry.mode).label
                except ValueError:
                    mode_label = entry.mode
                result = f"P{entry.winner + 1} won {entry.score_one}-{entry.score_two}"
                self._text(
                    f"{mode_label}: {result}",
                    (CENTER_X, 482 + index * 34),
                    self._fonts.small,
                    MUTED,
                )

    def _draw_replay(self) -> None:
        replay = self._loaded_replay
        self._text("LAST MATCH REPLAY", (CENTER_X, 82), self._fonts.title)
        if replay is None or not replay.frames:
            self._text("No replay loaded.", (CENTER_X, 180), self._fonts.label, MUTED)
            return

        frame = replay.frames[self._replay_index]
        actor = f"Player {frame.actor + 1}" if frame.actor is not None else "System"
        self._text(
            f"Frame {self._replay_index + 1}/{len(replay.frames)} · Hand {frame.deal_number}",
            (CENTER_X, 132),
            self._fonts.small,
            MUTED,
        )
        self._text(f"{actor}: {frame.action}", (CENTER_X, 178), self._fonts.label, GOLD)
        self._text(
            f"Score P1 {frame.scores[0]} - {frame.scores[1]} P2   ·   Trump {frame.trump}   ·   Stock {frame.stock_size}",
            (CENTER_X, 224),
            self._fonts.small,
        )
        self._text(
            "Player 1 hand: " + (", ".join(frame.player_one_hand) or "empty"),
            (CENTER_X, 292),
            self._fonts.label,
        )
        self._text(
            "Player 2 hand: " + (", ".join(frame.player_two_hand) or "empty"),
            (CENTER_X, 350),
            self._fonts.label,
        )
        self._text(
            "Table lead: " + (", ".join(frame.table_lead) or "empty"),
            (CENTER_X, 408),
            self._fonts.label,
            MUTED,
        )
        self._text(
            f"Engine phase: {frame.phase}   ·   Mode: {replay.mode}",
            (CENTER_X, 466),
            self._fonts.small,
            MUTED,
        )
        self._text(
            "Replay reveals both hands because the match is already over.",
            (CENTER_X, 520),
            self._fonts.small,
            MUTED,
        )

    def _draw_hand_result(self) -> None:
        match_: Match = self._require_match()
        result = match_.deal.result
        self._text(f"Hand {match_.deal_number} finished", (CENTER_X, 150), self._fonts.title)
        if result is not None:
            lines = result_lines(result)
            # Replace generic Player 2 labels with the selected bot label.
            if self._bot is not None:
                lines = [line.replace(seat_name(BOT_SEAT), self._display_name(BOT_SEAT)) for line in lines]
            for index, line in enumerate(lines):
                self._text(line, (CENTER_X, 230 + index * 36), self._fonts.label)
        one, two = match_.scores
        self._text(
            f"Score:  {self._display_name(Seat.ONE)} {one}  -  {two} {self._display_name(Seat.TWO)}",
            (CENTER_X, 360),
            self._fonts.label,
            GOLD,
        )
        self._text(f"First to {match_.target} wins the match", (CENTER_X, 400), self._fonts.small, MUTED)

    def _draw_match_result(self) -> None:
        match_: Match = self._require_match()
        winner: Seat | None = match_.winner
        headline: str = f"{self._display_name(winner)} wins the match!" if winner is not None else "Match over"
        self._text(headline, (CENTER_X, 190), self._fonts.title)
        one, two = match_.scores
        self._text(
            f"Final score:  {self._display_name(Seat.ONE)} {one}  -  {two} {self._display_name(Seat.TWO)}",
            (CENTER_X, 260),
            self._fonts.label,
            GOLD,
        )


def main() -> None:
    """Start the Bura application."""

    configure_logging()
    BuraApp().run()
