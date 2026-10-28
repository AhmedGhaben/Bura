"""Opponent modes and construction kept independent from Pygame."""

from enum import Enum
from random import Random

from bura.bots import Bot, HeuristicBot, LLMBot, MonteCarloBot, RandomBot


class OpponentMode(str, Enum):
    """Ways Player 2 can be controlled."""

    LOCAL = "local"
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"
    AI = "ai"
    EXTERNAL = "external"

    @property
    def label(self) -> str:
        """Return the user-facing menu label for this mode."""

        return {
            OpponentMode.LOCAL: "Local 2-player",
            OpponentMode.EASY: "Easy · Random",
            OpponentMode.MEDIUM: "Medium · Strategic",
            OpponentMode.HARD: "Hard · Card Counter",
            OpponentMode.AI: "AI · LLM",
            OpponentMode.EXTERNAL: "External bot",
        }[self]


def make_bot(mode: OpponentMode, rng: Random | None = None) -> Bot | None:
    """Create the requested Player 2 bot; local mode returns ``None``."""

    if mode is OpponentMode.LOCAL:
        return None
    if mode is OpponentMode.EASY:
        return RandomBot(rng)
    if mode is OpponentMode.MEDIUM:
        return HeuristicBot(rng)
    if mode is OpponentMode.HARD:
        return MonteCarloBot(rng, simulations=80)
    if mode is OpponentMode.AI:
        return LLMBot(fallback=HeuristicBot(rng))
    raise ValueError("External bots are loaded from an import specification")
