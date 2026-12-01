"""Playing the whole application by clicking, without a visible window."""

import os
import sys
import tempfile
import unittest
from collections.abc import Sequence
from pathlib import Path
from random import Random
from threading import Event, get_ident
from time import monotonic, sleep
from types import ModuleType, SimpleNamespace
from unittest import mock

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("SDL_AUDIODRIVER", "dummy")

import pygame  # noqa: E402
import pytest  # noqa: E402

from bura.actions import Action, Lead, Respond  # noqa: E402
from bura.bots import LLMBot  # noqa: E402
from bura.cards import Card  # noqa: E402
from bura.dealing import Seat  # noqa: E402
from bura.game import Deal, Phase  # noqa: E402
from bura.gui.app import BuraApp, Screen  # noqa: E402
from bura.match import Match  # noqa: E402
from bura.opponents import OpponentMode  # noqa: E402
from bura.presentation import sort_hand  # noqa: E402
from bura.replay import ReplayRecord, ReplayStore  # noqa: E402
from bura.stats import GameStats, StatsStore  # noqa: E402
from bura.view import PlayerView  # noqa: E402


def press(app: BuraApp, key: str) -> None:
    """Click the middle of a button."""

    app.click(app.button_rect(key).center)


def click_card(app: BuraApp, card: Card) -> None:
    """Click a card in the viewer's hand."""

    seat: Seat | None = app.viewer
    assert seat is not None and app.match is not None
    cards: list[Card] = sort_hand(app.match.deal.hand(seat))
    rect: pygame.Rect = app.renderer.hand_rects(len(cards))[cards.index(card)]
    app.click(rect.center)


def poll_ai(app: BuraApp) -> None:
    """Pump GUI updates until the pending AI turn is applied."""
    deadline = monotonic() + 5
    while app.kind is Screen.AI_THINKING and monotonic() < deadline:
        app.update()
        sleep(0.001)
    assert app.kind is not Screen.AI_THINKING, "AI turn did not finish"


def start_match(seed: int) -> BuraApp:
    """Open the app and start a match that is not decided by a dealt Bura."""

    for attempt in range(seed, seed + 200):
        app: BuraApp = BuraApp(Random(attempt))
        press(app, "new_game")
        if app.kind is Screen.HANDOFF:
            return app
    raise AssertionError("no playable first hand found")


def play_one_action(app: BuraApp, rng: Random) -> None:
    """Make a random legal lead or response using only clicks."""

    assert app.match is not None and app.viewer is not None
    deal: Deal = app.match.deal
    moves: list[Action] = [
        move for move in deal.legal_actions(app.viewer) if isinstance(move, Lead | Respond)
    ]
    move: Action = rng.choice(moves)
    assert isinstance(move, Lead | Respond)
    for card in move.cards:
        click_card(app, card)
    press(app, "play")


def play_match_by_clicking(app: BuraApp, rng: Random) -> None:
    """Click through a whole match, sometimes claiming 31."""

    for _ in range(20000):
        app.draw()
        kind: Screen = app.kind
        if kind is Screen.MATCH_RESULT:
            return
        if kind is Screen.MENU:
            press(app, "new_game")
        elif kind is Screen.HANDOFF:
            press(app, "ready")
        elif kind is Screen.PLAY:
            if rng.random() < 0.15:
                press(app, "claim")
                app.draw()
                press(app, "claim_yes")
            else:
                play_one_action(app, rng)
        elif kind is Screen.TRICK:
            press(app, "continue")
        else:
            press(app, "next")
    raise AssertionError("the match did not finish")


class AppFlowTests(unittest.TestCase):
    """Check the screens and what clicking does."""

    @classmethod
    def setUpClass(cls) -> None:
        pygame.init()

    def test_the_menu_is_simple_and_quit_quits(self) -> None:
        app: BuraApp = BuraApp(Random(1))
        self.assertIs(app.kind, Screen.MENU)
        self.assertEqual(
            {button.key for button in app.buttons()},
            {"new_game", "bot_menu", "stats", "replay", "quit", "info"},
        )
        press(app, "quit")
        self.assertTrue(app.wants_quit)

    def test_bot_menu_separates_difficulty_selection_from_main_menu(self) -> None:
        app = BuraApp(Random(1))
        press(app, "bot_menu")
        self.assertIs(app.kind, Screen.BOT_SELECT)
        self.assertTrue({"easy", "medium", "hard", "ai"}.issubset({b.key for b in app.buttons()}))
        press(app, "bot_back")
        self.assertIs(app.kind, Screen.MENU)

    def test_info_button_opens_and_closes_short_rules(self) -> None:
        app = BuraApp(Random(1))
        press(app, "info")
        self.assertEqual({button.key for button in app.buttons()}, {"rules_close"})
        app.draw()
        press(app, "rules_close")
        self.assertIs(app.kind, Screen.MENU)

    def test_a_new_match_starts_with_a_hand_over_screen(self) -> None:
        app: BuraApp = start_match(1)

        self.assertIsNone(app.viewer)
        assert app.match is not None
        self.assertEqual(app.match.scores, (0, 0))
        press(app, "ready")
        self.assertIs(app.kind, Screen.PLAY)
        self.assertIs(app.viewer, app.match.deal.to_act)

    def test_cards_cannot_be_clicked_on_the_hand_over_screen(self) -> None:
        app: BuraApp = start_match(1)
        for rect in app.renderer.hand_rects(3):
            app.click(rect.center)
        self.assertIs(app.kind, Screen.HANDOFF)
        self.assertEqual(app.selected, frozenset())

    def test_play_is_enabled_only_for_a_legal_selection(self) -> None:
        for seed in range(100):
            app: BuraApp = start_match(seed)
            press(app, "ready")
            assert app.match is not None and app.viewer is not None
            hand: list[Card] = sort_hand(app.match.deal.hand(app.viewer))
            other_suit: list[Card] = [c for c in hand if c.suit is not hand[0].suit]
            if not other_suit:
                continue

            play = next(b for b in app.buttons() if b.key == "play")
            self.assertFalse(play.enabled)
            click_card(app, hand[0])
            self.assertEqual(app.selected, frozenset({hand[0]}))
            self.assertTrue(next(b for b in app.buttons() if b.key == "play").enabled)

            click_card(app, other_suit[0])
            self.assertFalse(next(b for b in app.buttons() if b.key == "play").enabled)
            click_card(app, other_suit[0])
            self.assertEqual(app.selected, frozenset({hand[0]}))
            return
        self.fail("no hand with two suits found")

    def test_a_lead_hands_over_to_the_responder_who_then_sees_the_result(self) -> None:
        app: BuraApp = start_match(2)
        press(app, "ready")
        assert app.match is not None and app.viewer is not None
        leader: Seat = app.viewer
        play_one_action(app, Random(0))

        self.assertIs(app.kind, Screen.HANDOFF)
        self.assertIsNone(app.viewer)
        press(app, "ready")
        self.assertIs(app.viewer, leader.other)
        play_one_action(app, Random(0))

        self.assertIs(app.kind, Screen.TRICK)
        self.assertIn("info", {button.key for button in app.buttons()})
        app.draw()
        press(app, "continue")
        self.assertIn(app.kind, (Screen.PLAY, Screen.HANDOFF, Screen.HAND_RESULT))

    def test_gameplay_has_a_back_to_menu_button(self) -> None:
        app: BuraApp = start_match(4)
        press(app, "ready")
        self.assertIs(app.kind, Screen.PLAY)
        press(app, "menu")
        self.assertIs(app.kind, Screen.MENU)
        self.assertIsNone(app.viewer)

    def test_gameplay_info_button_opens_quick_rules_and_returns_to_play(self) -> None:
        app: BuraApp = start_match(4)
        press(app, "ready")
        self.assertIs(app.kind, Screen.PLAY)
        self.assertIn("info", {button.key for button in app.buttons()})

        press(app, "info")
        self.assertEqual({button.key for button in app.buttons()}, {"rules_close"})
        app.draw()
        press(app, "rules_close")

        self.assertIs(app.kind, Screen.PLAY)
        self.assertIn("info", {button.key for button in app.buttons()})

    def test_claiming_asks_first_and_can_be_cancelled(self) -> None:
        app: BuraApp = start_match(3)
        press(app, "ready")

        press(app, "claim")
        app.draw()
        self.assertEqual({b.key for b in app.buttons()}, {"menu", "info", "claim_yes", "claim_no"})
        press(app, "claim_no")
        self.assertIs(app.kind, Screen.PLAY)
        self.assertEqual({b.key for b in app.buttons()}, {"menu", "info", "play", "claim", "hint"})

    def test_a_false_claim_ends_the_hand_and_scores(self) -> None:
        app: BuraApp = start_match(3)
        press(app, "ready")
        assert app.match is not None
        claimant: Seat | None = app.viewer
        assert claimant is not None
        press(app, "claim")
        press(app, "claim_yes")

        self.assertIs(app.kind, Screen.HAND_RESULT)
        self.assertIs(app.match.deal.phase, Phase.FINISHED)
        expected: list[int] = [0, 0]
        expected[claimant.other] = 1
        self.assertEqual(app.match.scores, (expected[0], expected[1]))
        app.draw()
        press(app, "next")
        self.assertIn(app.kind, (Screen.HANDOFF, Screen.HAND_RESULT))
        self.assertIs(app.match.deal.dealer, claimant)

    def test_a_whole_match_can_be_played_by_clicking(self) -> None:
        for seed in (1, 2, 3):
            app: BuraApp = start_match(seed)
            play_match_by_clicking(app, Random(seed))

            match: Match | None = app.match
            assert match is not None
            self.assertTrue(match.is_over)
            self.assertEqual(max(match.scores), match.target)
            press(app, "menu")
            self.assertIs(app.kind, Screen.MENU)

    def test_easy_bot_mode_skips_player_two_handoff(self) -> None:
        app = BuraApp(Random(5))
        press(app, "bot_menu")
        press(app, "easy")

        self.assertEqual(app.opponent_mode.value, "easy")
        self.assertIn(app.kind, (Screen.PLAY, Screen.TRICK, Screen.HAND_RESULT))
        if app.kind in (Screen.PLAY, Screen.TRICK):
            self.assertIs(app.viewer, Seat.ONE)

    def test_hint_button_produces_a_monte_carlo_recommendation(self) -> None:
        app = BuraApp(Random(5))
        press(app, "bot_menu")
        press(app, "easy")
        if app.kind is not Screen.PLAY:
            self.skipTest("seed unexpectedly ended immediately")

        press(app, "hint")

        self.assertTrue(app.hint_message.startswith("Hint:"))
        app.draw()

    def test_ai_mode_works_without_a_key_by_falling_back_to_medium(self) -> None:
        with mock.patch.dict(os.environ, {"GROQ_API_KEY": ""}, clear=False):
            for seed in range(1, 30):
                app = BuraApp(Random(seed))
                press(app, "bot_menu")
                press(app, "ai")
                poll_ai(app)
                if app.kind is Screen.PLAY:
                    self.assertIs(app.opponent_mode, OpponentMode.AI)
                    self.assertIn("fallback", app.bot_status.lower())
                    return
        self.fail("no playable AI opening found")

    def test_statistics_screen_loads_saved_history_and_draws(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "stats.json"
            stats = GameStats()
            stats.record(OpponentMode.HARD, Seat.ONE, scores=(3, 1))
            StatsStore(path).save(stats)

            app = BuraApp(Random(1), stats_path=path)
            press(app, "stats")
            self.assertIs(app.kind, Screen.STATS)
            app.draw()
            press(app, "menu")
            self.assertIs(app.kind, Screen.MENU)

    def test_saved_replay_can_be_opened_and_drawn(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "replay.json"
            match = Match(Seat.ONE, rng=Random(1))
            replay = ReplayRecord("local")
            replay.capture(match, None, "Hand dealt")
            ReplayStore(path).save(replay)

            app = BuraApp(Random(1), replay_path=path)
            press(app, "replay")
            self.assertIs(app.kind, Screen.REPLAY)
            app.draw()
            press(app, "menu")
            self.assertIs(app.kind, Screen.MENU)

    def test_a_card_click_during_a_claim_question_does_nothing(self) -> None:
        app: BuraApp = start_match(3)
        press(app, "ready")
        press(app, "claim")
        for rect in app.renderer.hand_rects(3):
            app.click(rect.center)
        self.assertEqual(app.selected, frozenset())


def test_external_bot_can_be_selected_from_the_bot_menu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(".")
    monkeypatch.setenv("BURA_EXTERNAL_BOT", "examples.external_bot:ExampleExternalBot")
    app = BuraApp(Random(5))

    press(app, "bot_menu")
    press(app, "external")

    assert app.opponent_mode is OpponentMode.EXTERNAL
    assert app.kind is Screen.PLAY
    assert app.match is not None and app.match.deal.table_lead
    assert app.viewer is Seat.ONE
    app.draw()


@pytest.mark.parametrize(
    ("spec", "error"),
    [("", "Set BURA_EXTERNAL_BOT"), ("missing_external_module:Example", "Could not import")],
)
def test_external_configuration_error_is_shown(
    monkeypatch: pytest.MonkeyPatch, spec: str, error: str
) -> None:
    monkeypatch.setenv("BURA_EXTERNAL_BOT", spec)
    app = BuraApp(Random(5))
    press(app, "bot_menu")
    press(app, "external")

    assert app.kind is Screen.BOT_SELECT
    assert app.match is None
    with mock.patch.object(app, "_text") as text:
        app.draw()
    assert any(error in call.args[0] for call in text.call_args_list)


def test_illegal_external_action_is_rejected(monkeypatch: pytest.MonkeyPatch) -> None:
    class IllegalBot:
        name = "Illegal bot"

        def on_deal_started(self, view: PlayerView) -> None:
            pass

        def on_trick_finished(self, trick: object, winner: Seat) -> None:
            pass

        def choose_action(self, view: PlayerView, legal_actions: Sequence[Action]) -> Action:
            return Lead(())

    module = ModuleType("test_illegal_bot")
    module.__dict__["IllegalBot"] = IllegalBot
    monkeypatch.setitem(sys.modules, module.__name__, module)
    monkeypatch.setenv("BURA_EXTERNAL_BOT", "test_illegal_bot:IllegalBot")
    app = BuraApp(Random(5))
    press(app, "bot_menu")
    with mock.patch.object(Match, "apply", side_effect=AssertionError("illegal action applied")):
        press(app, "external")

    assert app.kind is Screen.BOT_SELECT
    with mock.patch.object(app, "_text") as text:
        app.draw()
    assert any("illegal move" in call.args[0] for call in text.call_args_list)


def test_delayed_ai_runs_off_thread_and_applies_on_gui_thread() -> None:
    started, release = Event(), Event()
    gui_thread = get_ident()
    decision_threads: list[int] = []

    def choose_move(prompt: str, move_count: int) -> int:
        decision_threads.append(get_ident())
        started.set()
        assert release.wait(5)
        return 0

    bot = LLMBot(client=SimpleNamespace(choose_move=choose_move))
    app = BuraApp(Random(5))
    press(app, "bot_menu")
    try:
        with mock.patch("bura.gui.app.make_bot", return_value=bot):
            press(app, "ai")
        assert started.wait(5)
        assert app.bot_status == "AI thinking..."
        assert app.match is not None and app.match.deal.table_lead == ()
        for _ in range(3):
            app.update()
            app.draw()
        press(app, "info")
        press(app, "rules_close")
        assert {button.key for button in app.buttons()} == {"menu", "info"}
        assert len(decision_threads) == 1 and decision_threads[0] != gui_thread

        apply = app.match.apply

        def apply_on_gui(seat: Seat, action: Action) -> object:
            assert get_ident() == gui_thread
            return apply(seat, action)

        with mock.patch.object(app.match, "apply", side_effect=apply_on_gui) as apply_mock:
            release.set()
            poll_ai(app)
        apply_mock.assert_called_once()
        assert app.bot_status == "Groq LLM chose the move"
    finally:
        release.set()


@pytest.mark.parametrize("exit_game", ["menu", "restart", "quit"])
def test_late_ai_action_is_discarded(exit_game: str) -> None:
    release = Event()
    client = mock.Mock()
    client.choose_move.side_effect = lambda *_: 0 if release.wait(5) else 1
    app = BuraApp(Random(5))
    press(app, "bot_menu")
    try:
        with mock.patch("bura.gui.app.make_bot", return_value=LLMBot(client=client)):
            press(app, "ai")
        assert app._ai_request is not None
        _, pending = app._ai_request
        assert app.match is not None
        old_match = app.match
        with mock.patch.object(old_match, "apply", wraps=old_match.apply) as apply:
            if exit_game == "quit":
                pygame.event.post(pygame.event.Event(pygame.QUIT))
                app.run()
            else:
                press(app, "menu")
                if exit_game == "restart":
                    next_client = mock.Mock()
                    next_client.choose_move.return_value = 0
                    press(app, "bot_menu")
                    with mock.patch("bura.gui.app.make_bot", return_value=LLMBot(client=next_client)):
                        press(app, "ai")
                    assert app.kind is Screen.AI_THINKING
                    app.update()
                    next_client.choose_move.assert_not_called()
            release.set()
            pending.result(timeout=5)
            app.update()
        apply.assert_not_called()
        assert old_match.deal.table_lead == ()
        if exit_game == "restart":
            assert app.match is not old_match
            assert app.match is not None and app.match.deal.table_lead == ()
            poll_ai(app)
            next_client.choose_move.assert_called_once()
            assert app.match.deal.table_lead
        elif exit_game == "menu":
            assert app.kind is Screen.MENU
        else:
            assert app.wants_quit
    finally:
        release.set()


def test_groq_timeout_falls_back_in_gui(monkeypatch: pytest.MonkeyPatch) -> None:
    class FakeGroqTimeout(ConnectionError):
        pass

    create = mock.Mock(side_effect=FakeGroqTimeout("synthetic timeout"))
    sdk = mock.MagicMock()
    sdk.__enter__.return_value = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    groq = mock.Mock(return_value=sdk)
    monkeypatch.setitem(sys.modules, "groq", SimpleNamespace(
        Groq=groq, APIConnectionError=ConnectionError,
        APIStatusError=type("FakeStatusError", (Exception,), {}), omit=object(),
    ))
    monkeypatch.setenv("GROQ_API_KEY", "mock-key")
    app = BuraApp(Random(5))
    press(app, "bot_menu")
    press(app, "ai")
    poll_ai(app)

    groq.assert_called_once_with(api_key="mock-key", max_retries=0, timeout=15.0)
    create.assert_called_once()
    assert app.kind is Screen.PLAY
    assert app.bot_status == "AI fallback: Strategic"


def test_unexpected_ai_worker_error_returns_to_opponent_menu() -> None:
    app = BuraApp(Random(5))
    press(app, "bot_menu")
    with mock.patch.object(LLMBot, "choose_action", side_effect=RuntimeError("worker failed")):
        press(app, "ai")
        poll_ai(app)

    assert app.kind is Screen.BOT_SELECT
    with mock.patch.object(app, "_text") as text:
        app.draw()
    assert any("AI could not finish" in call.args[0] for call in text.call_args_list)


if __name__ == "__main__":
    unittest.main()
