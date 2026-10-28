"""Third-party Bura bots can be imported through the public structural API."""

import sys
import types
import unittest

from bura.actions import Action
from bura.bots import ExternalBotError, load_external_bot
from bura.dealing import Seat
from bura.rules import TrickResult
from bura.view import PlayerView


class ExampleExternalBot:
    name = "Classmate Bot"

    def on_deal_started(self, view: PlayerView) -> None:
        self.seat = view.seat

    def on_trick_finished(self, trick: TrickResult, winner: Seat) -> None:
        pass

    def choose_action(self, view: PlayerView, legal_actions: list[Action]) -> Action:
        return legal_actions[0]


class ExternalBotTests(unittest.TestCase):
    def setUp(self) -> None:
        module = types.ModuleType("fake_classmate_bot")
        module.ExampleExternalBot = ExampleExternalBot
        module.BadBot = object
        sys.modules[module.__name__] = module

    def tearDown(self) -> None:
        sys.modules.pop("fake_classmate_bot", None)

    def test_loads_a_structurally_compatible_bot(self) -> None:
        bot = load_external_bot("fake_classmate_bot:ExampleExternalBot")
        self.assertEqual(bot.name, "Classmate Bot")
        self.assertTrue(callable(bot.choose_action))

    def test_rejects_bad_spec_and_bad_interface(self) -> None:
        with self.assertRaises(ExternalBotError):
            load_external_bot("not-a-spec")
        with self.assertRaises(ExternalBotError):
            load_external_bot("fake_classmate_bot:BadBot")


if __name__ == "__main__":
    unittest.main()
