"""Loading third-party Bura bots that implement the public ``Bot`` protocol."""

from __future__ import annotations

import importlib
from typing import Any

from .base import Bot


class ExternalBotError(ValueError):
    """Raised when an external bot specification cannot be loaded safely."""


def load_external_bot(spec: str) -> Bot:
    """Load ``module:ClassName`` and validate the shared Bura bot API.

    External bots are normal Python classes with a no-argument constructor.
    They do not need to inherit from a project base class, but must expose:
    ``name``, ``choose_action``, ``on_deal_started`` and ``on_trick_finished``.
    This structural interface lets classmates exchange implementations without
    giving them access to the internal ``Deal`` object.
    """

    module_name, separator, object_name = spec.partition(":")
    if not separator or not module_name or not object_name:
        raise ExternalBotError("Use external bot format 'package.module:ClassName'")

    try:
        module = importlib.import_module(module_name)
    except ImportError as exc:
        raise ExternalBotError(f"Could not import module {module_name!r}") from exc

    try:
        factory: Any = getattr(module, object_name)
    except AttributeError as exc:
        raise ExternalBotError(
            f"Module {module_name!r} has no object {object_name!r}"
        ) from exc

    try:
        bot: Any = factory()
    except Exception as exc:
        raise ExternalBotError(f"Could not construct external bot: {exc}") from exc

    missing: list[str] = [
        attribute
        for attribute in ("name", "choose_action", "on_deal_started", "on_trick_finished")
        if not hasattr(bot, attribute)
    ]
    if missing:
        raise ExternalBotError(f"External bot is missing: {', '.join(missing)}")
    if not isinstance(bot.name, str) or not bot.name.strip():
        raise ExternalBotError("External bot 'name' must be a non-empty string")
    return bot
