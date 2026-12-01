"""Verify the restored loader against the public Bura bot protocol."""

import sys
from random import Random
from types import ModuleType

import pytest

from bura.bots import ExternalBotError, load_external_bot
from bura.dealing import Seat
from bura.game import Deal
from bura.view import view_for


def test_loads_example_bot(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.syspath_prepend(".")
    bot = load_external_bot("examples.external_bot:ExampleExternalBot")
    deal = Deal.start(Seat.ONE, Random(5))
    seat = deal.leader
    view = view_for(deal, seat)
    actions = deal.legal_actions(seat)

    bot.on_deal_started(view)

    assert bot.name == "Example external bot"
    assert bot.choose_action(view, actions) in actions


@pytest.mark.parametrize(
    ("spec", "error"),
    [
        ("bad-spec", "Use the format"),
        ("not-a-module:Example", "Use the format"),
        ("bura_missing_test_bot:Example", "Could not import"),
        ("bura.bots.base:MissingClass", "class was not found"),
    ],
)
def test_rejects_bad_import_specs(spec: str, error: str) -> None:
    with pytest.raises(ExternalBotError, match=error):
        load_external_bot(spec)


def test_rejects_noncallable_bot_methods(monkeypatch: pytest.MonkeyPatch) -> None:
    class BadBot:
        name = "Invalid bot"
        on_deal_started = None

    module = ModuleType("test_bad_bot")
    module.__dict__["BadBot"] = BadBot
    monkeypatch.setitem(sys.modules, module.__name__, module)

    with pytest.raises(ExternalBotError, match="on_deal_started"):
        load_external_bot("test_bad_bot:BadBot")


def test_wraps_constructor_error(monkeypatch: pytest.MonkeyPatch) -> None:
    class BrokenBot:
        def __init__(self) -> None:
            raise RuntimeError("implementation error")

    module = ModuleType("test_broken_bot")
    module.__dict__["BrokenBot"] = BrokenBot
    monkeypatch.setitem(sys.modules, module.__name__, module)

    with pytest.raises(ExternalBotError, match="Could not initialize"):
        load_external_bot("test_broken_bot:BrokenBot")
