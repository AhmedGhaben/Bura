"""Load trusted local implementations of the Bura bot protocol."""

from importlib import import_module
from typing import cast

from .base import Bot


class ExternalBotError(ValueError):
    """Report an invalid external bot configuration."""


def load_external_bot(spec: str) -> Bot:
    """Import and instantiate a trusted no-argument bot class."""
    module_name, _, class_name = spec.partition(":")
    if not class_name.isidentifier() or not all(
        part.isidentifier() for part in module_name.split(".")
    ):
        raise ExternalBotError("Use the format package.module:ClassName.")

    try:
        module = import_module(module_name)
    except Exception as exc:
        raise ExternalBotError("Could not import the configured bot module.") from exc

    try:
        bot_class = getattr(module, class_name, None)
        if not isinstance(bot_class, type):
            raise ExternalBotError("The configured class was not found in the bot module.")
        bot: object = bot_class()
        name = getattr(bot, "name", None)
        if not isinstance(name, str) or not name.strip():
            raise ExternalBotError("The bot must have a non-empty name.")
        for method in ("on_deal_started", "on_trick_finished", "choose_action"):
            if not callable(getattr(bot, method, None)):
                raise ExternalBotError(f"The bot must implement {method}().")
    except ExternalBotError:
        raise
    except Exception as exc:
        raise ExternalBotError("Could not initialize the configured bot.") from exc
    return cast(Bot, bot)
