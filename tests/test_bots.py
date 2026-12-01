"""Algorithmic opponents use only public views and legal engine actions."""

import sys
import types
import unittest
from unittest import mock
from types import SimpleNamespace
from random import Random

from helpers import cs, scripted_deal

from bura.actions import Action, Claim, Lead, Respond
from bura.bots import (
    GroqDecisionClient,
    HeuristicBot,
    LLMBot,
    MonteCarloBot,
    RandomBot,
)
from bura.cards import Suit
from bura.dealing import Seat
from bura.rules import TrickResult, resolve_trick
from bura.view import view_for


class RecordingClient:
    """Fake LLM client that records its prompt and chooses a fixed move."""

    def __init__(self, move_id: int = 0) -> None:
        self.move_id = move_id
        self.prompt = ""
        self.move_count = 0

    def choose_move(self, prompt: str, move_count: int) -> int:
        self.prompt = prompt
        self.move_count = move_count
        return min(self.move_id, move_count - 1)


class FailingClient:
    def choose_move(self, prompt: str, move_count: int) -> int:
        raise TimeoutError("offline")


class BotTests(unittest.TestCase):
    def test_easy_always_returns_an_engine_legal_action(self) -> None:
        deal = scripted_deal(("6C", "7D", "8H"), ("KH", "QH", "6D"), ())
        bot = RandomBot(Random(2))
        view = view_for(deal, Seat.TWO)
        bot.on_deal_started(view)
        legal = deal.legal_actions(Seat.TWO)

        for _ in range(20):
            action = bot.choose_action(view, legal)
            self.assertIn(action, legal)
            self.assertNotIsInstance(action, Claim)

    def test_bots_claim_when_public_memory_knows_31_or_more(self) -> None:
        deal = scripted_deal(("6C", "7D", "8H"), ("KH", "QH", "6D"), ())
        view = view_for(deal, Seat.TWO)
        trick = TrickResult(
            lead=cs("AH", "10H", "KH"),
            response=cs("AS", "10S", "KS"),
            responder_wins=False,
            pairs=(),
        )
        self.assertGreaterEqual(trick.points, 31)

        for bot in (RandomBot(Random(1)), HeuristicBot(Random(1)), MonteCarloBot(Random(1), 2)):
            bot.on_deal_started(view)
            bot.on_trick_finished(trick, Seat.TWO)
            action = bot.choose_action(view, deal.legal_actions(Seat.TWO))
            self.assertIsInstance(action, Claim)

    def test_easy_claim_probability_matches_the_difficulty_curve(self) -> None:
        self.assertEqual(RandomBot.claim_probability(28), 0.0)
        self.assertEqual(RandomBot.claim_probability(29), 0.03)
        self.assertEqual(RandomBot.claim_probability(30), 0.08)
        self.assertEqual(RandomBot.claim_probability(31), 0.45)
        self.assertEqual(RandomBot.claim_probability(33), 0.45)
        self.assertEqual(RandomBot.claim_probability(34), 0.75)
        self.assertEqual(RandomBot.claim_probability(35), 0.75)
        self.assertEqual(RandomBot.claim_probability(36), 1.0)

    def test_easy_can_miscount_at_29_but_usually_does_not_claim(self) -> None:
        deal = scripted_deal(("6C", "7D", "8H"), ("KH", "QH", "6D"), ())
        view = view_for(deal, Seat.TWO)
        trick = TrickResult(
            lead=cs("AH", "AS"),
            response=cs("KH", "QH"),
            responder_wins=False,
            pairs=(),
        )
        self.assertEqual(trick.points, 29)
        legal = deal.legal_actions(Seat.TWO)

        bot = RandomBot(Random(1))
        bot.on_deal_started(view)
        bot.on_trick_finished(trick, Seat.TWO)
        with mock.patch.object(bot._rng, "random", return_value=0.02):
            self.assertIsInstance(bot.choose_action(view, legal), Claim)
        with mock.patch.object(bot._rng, "random", return_value=0.04):
            self.assertNotIsInstance(bot.choose_action(view, legal), Claim)

    def test_easy_can_miscount_at_30_with_an_eight_percent_chance(self) -> None:
        deal = scripted_deal(("6C", "7D", "8H"), ("KH", "QH", "6D"), ())
        view = view_for(deal, Seat.TWO)
        trick = TrickResult(
            lead=cs("AH", "AS"),
            response=cs("KH", "KS"),
            responder_wins=False,
            pairs=(),
        )
        self.assertEqual(trick.points, 30)
        legal = deal.legal_actions(Seat.TWO)

        bot = RandomBot(Random(1))
        bot.on_deal_started(view)
        bot.on_trick_finished(trick, Seat.TWO)
        with mock.patch.object(bot._rng, "random", return_value=0.07):
            self.assertIsInstance(bot.choose_action(view, legal), Claim)
        with mock.patch.object(bot._rng, "random", return_value=0.09):
            self.assertNotIsInstance(bot.choose_action(view, legal), Claim)

    def test_easy_may_hesitate_at_31_while_medium_claims_immediately(self) -> None:
        deal = scripted_deal(("6C", "7D", "8H"), ("KH", "QH", "6D"), ())
        view = view_for(deal, Seat.TWO)
        trick = TrickResult(
            lead=cs("AH", "AS", "KH"),
            response=cs("QH", "JH", "6C"),
            responder_wins=False,
            pairs=(),
        )
        self.assertEqual(trick.points, 31)
        legal = deal.legal_actions(Seat.TWO)

        easy = RandomBot(Random(1))
        easy.on_deal_started(view)
        easy.on_trick_finished(trick, Seat.TWO)
        with mock.patch.object(easy._rng, "random", return_value=0.50):
            self.assertNotIsInstance(easy.choose_action(view, legal), Claim)

        medium = HeuristicBot(Random(1))
        medium.on_deal_started(view)
        medium.on_trick_finished(trick, Seat.TWO)
        self.assertIsInstance(medium.choose_action(view, legal), Claim)

    def test_medium_uses_a_winning_response_when_one_is_available(self) -> None:
        deal = scripted_deal(("AH", "6C", "7D"), ("KH", "QD", "6D"), ())
        deal.apply(Seat.TWO, Lead(cs("KH")))
        view = view_for(deal, Seat.ONE)
        bot = HeuristicBot(Random(0))
        bot.on_deal_started(view)

        action = bot.choose_action(view, deal.legal_actions(Seat.ONE))

        self.assertIsInstance(action, Respond)
        assert isinstance(action, Respond)
        self.assertTrue(resolve_trick(view.table_lead, action.cards, view.trump_card.suit).responder_wins)

    def test_hard_prefers_the_obvious_winning_response(self) -> None:
        deal = scripted_deal(
            ("AH", "6C", "7D"),
            ("KH", "QD", "6D"),
            ("9C", "8C", "7C", "6H"),
            trump_card="9S",
        )
        deal.apply(Seat.TWO, Lead(cs("KH")))
        view = view_for(deal, Seat.ONE)
        bot = MonteCarloBot(Random(4), simulations=16)
        bot.on_deal_started(view)

        action = bot.choose_action(view, deal.legal_actions(Seat.ONE))

        self.assertIsInstance(action, Respond)
        assert isinstance(action, Respond)
        self.assertEqual(action.cards, cs("AH"))

    def test_llm_receives_only_public_information_and_numbered_legal_moves(self) -> None:
        deal = scripted_deal(("AC", "10D", "8H"), ("KH", "QH", "6D"), ())
        client = RecordingClient(move_id=1)
        bot = LLMBot(client=client)
        view = view_for(deal, Seat.TWO)
        bot.on_deal_started(view)
        legal = deal.legal_actions(Seat.TWO)

        action = bot.choose_action(view, legal)

        self.assertIn(action, legal)
        self.assertNotIn("A♣", client.prompt)
        self.assertNotIn("10♦", client.prompt)
        self.assertIn("K♥", client.prompt)
        self.assertIn("LEGAL MOVES", client.prompt)
        self.assertNotIn("Claim 31", client.prompt)  # false claim was filtered out

    def test_llm_failure_falls_back_to_medium_and_never_freezes(self) -> None:
        deal = scripted_deal(("6C", "7D", "8H"), ("KH", "QH", "6D"), ())
        bot = LLMBot(client=FailingClient(), fallback=HeuristicBot(Random(0)))
        view = view_for(deal, Seat.TWO)
        bot.on_deal_started(view)

        action = bot.choose_action(view, deal.legal_actions(Seat.TWO))

        self.assertIn(action, deal.legal_actions(Seat.TWO))
        self.assertIn("fallback", bot.last_status.lower())

    def test_memory_tracks_points_for_both_players_without_hidden_hands(self) -> None:
        deal = scripted_deal(("AH", "6C", "7D"), ("KH", "QD", "6D"), ())
        view = view_for(deal, Seat.ONE)
        bot = HeuristicBot(Random(0))
        bot.on_deal_started(view)
        trick = resolve_trick(cs("KH"), cs("AH"), Suit.SPADES)

        bot.on_trick_finished(trick, Seat.ONE)

        self.assertEqual(bot.known_points(Seat.ONE), trick.points)
        self.assertEqual(bot.known_points(Seat.TWO), 0)
        self.assertEqual(bot.seen_cards, frozenset(trick.cards))


class GroqClientTests(unittest.TestCase):
    def tearDown(self) -> None:
        sys.modules.pop("groq", None)

    def test_structured_groq_client_returns_valid_move_id(self) -> None:
        captured: dict[str, object] = {}

        class FakeCompletions:
            def create(self, **kwargs: object) -> object:
                captured.update(kwargs)
                message = SimpleNamespace(content='{"move_id": 1}')
                return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])

        class FakeGroq:
            def __init__(self, api_key: str, **kwargs: object) -> None:
                captured["api_key"] = api_key
                self.chat = SimpleNamespace(completions=FakeCompletions())

            def __enter__(self) -> "FakeGroq":
                return self

            def __exit__(self, *args: object) -> None:
                pass

        module = types.ModuleType("groq")
        module.__dict__.update(
            Groq=FakeGroq,
            APIConnectionError=ConnectionError,
            APIStatusError=type("FakeStatusError", (Exception,), {}),
            omit=object(),
        )
        sys.modules["groq"] = module

        client = GroqDecisionClient(api_key="test-key")
        move_id = client.choose_move("pick one", 3)

        self.assertEqual(move_id, 1)
        self.assertEqual(captured["model"], "openai/gpt-oss-20b")
        self.assertEqual(captured["api_key"], "test-key")
        response_format = captured["response_format"]
        self.assertIsInstance(response_format, dict)

    def test_structured_groq_client_requires_an_api_key(self) -> None:
        client = GroqDecisionClient(api_key="")
        with mock.patch.dict("os.environ", {}, clear=True):
            with self.assertRaises(RuntimeError):
                client.choose_move("pick", 2)



if __name__ == "__main__":
    unittest.main()
