"""LLM-powered Bura opponent with strict legal-move selection and fallback."""

from __future__ import annotations

import json
import logging
import os
from collections.abc import Sequence
from typing import Protocol

from bura.actions import Action
from bura.dealing import Seat
from bura.rules import TrickResult
from bura.view import PlayerView

from .base import MemoryBot, action_label
from .heuristic_bot import HeuristicBot

DEFAULT_MODEL = "openai/gpt-oss-20b"

logger: logging.Logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are a Bura card-game decision engine.
Choose only from the numbered legal moves supplied by the program.
Bura uses a 36-card deck. Rank strength is 6<7<8<9<J<Q<K<10<A.
Card points are J=2, Q=3, K=4, 10=10, A=11. A player may claim at least
31 captured points to win the hand; a false claim loses. Trump beats a
non-trump. On a multi-card trick the responder wins only if every led card
can be beaten by a different response card. Preserve strong cards when useful,
seek point-rich tricks, and account for cards already seen. Return only the
structured move id requested by the API schema."""


class DecisionClient(Protocol):
    """Small interface that makes the network decision layer easy to mock."""

    def choose_move(self, prompt: str, move_count: int) -> int:
        """Return an integer in ``range(move_count)``."""


class GroqDecisionClient:
    """Use Groq structured output to select one legal move id."""

    def __init__(self, model: str | None = None, api_key: str | None = None) -> None:
        self.model = model or os.getenv("GROQ_MODEL", DEFAULT_MODEL)
        self.api_key = api_key

    def choose_move(self, prompt: str, move_count: int) -> int:
        """Ask Groq for a strict JSON object containing ``move_id``."""

        if move_count < 1:
            raise ValueError("move_count must be positive")
        key: str | None = self.api_key or os.getenv("GROQ_API_KEY")
        if not key:
            raise RuntimeError("GROQ_API_KEY is not set")

        # Import lazily so the rest of the game does not require the optional
        # AI dependency and still works completely offline.
        from groq import Groq  # type: ignore[import-not-found]

        client = Groq(api_key=key)
        response = client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            max_completion_tokens=64,
            include_reasoning=False,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ],
            response_format={
                "type": "json_schema",
                "json_schema": {
                    "name": "bura_move",
                    "strict": True,
                    "schema": {
                        "type": "object",
                        "properties": {
                            "move_id": {
                                "type": "integer",
                                "minimum": 0,
                                "maximum": move_count - 1,
                            }
                        },
                        "required": ["move_id"],
                        "additionalProperties": False,
                    },
                },
            },
        )
        content = response.choices[0].message.content
        if not isinstance(content, str):
            raise RuntimeError("Groq returned no text response")
        payload = json.loads(content)
        move_id = payload.get("move_id")
        if not isinstance(move_id, int) or not 0 <= move_id < move_count:
            raise ValueError("LLM returned an invalid move id")
        return move_id


class LLMBot(MemoryBot):
    """Ask an external LLM to choose among legal moves, falling back safely."""

    name = "AI · LLM"

    def __init__(
        self,
        client: DecisionClient | None = None,
        fallback: HeuristicBot | None = None,
    ) -> None:
        super().__init__()
        self._client: DecisionClient = client if client is not None else GroqDecisionClient()
        self._fallback: HeuristicBot = fallback if fallback is not None else HeuristicBot()
        self.last_status: str = "LLM ready"

    def on_deal_started(self, view: PlayerView) -> None:
        """Reset both LLM and fallback public memory for a new hand."""

        super().on_deal_started(view)
        self._fallback.on_deal_started(view)
        self.last_status = "LLM ready"

    def on_trick_finished(self, trick: TrickResult, winner: Seat) -> None:
        """Forward each public trick to both LLM and fallback memories."""

        super().on_trick_finished(trick, winner)
        self._fallback.on_trick_finished(trick, winner)

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        """Return an LLM-selected legal action or a Medium-bot fallback."""

        actions: list[Action] = self._safe_actions(view, legal_actions)
        if len(actions) == 1:
            self.last_status = "Only one safe move"
            return actions[0]

        prompt: str = self._build_prompt(view, actions)
        try:
            move_id: int = self._client.choose_move(prompt, len(actions))
            if not 0 <= move_id < len(actions):
                raise ValueError("decision client returned an out-of-range move")
            self.last_status = "Groq LLM chose the move"
            return actions[move_id]
        except Exception as exc:
            # The match must never freeze because a network/model/key failed.
            self.last_status = "AI fallback: Strategic"
            logger.warning("LLM move failed; using Strategic fallback: %s", exc)
            return self._fallback.choose_action(view, actions)

    def _build_prompt(self, view: PlayerView, actions: Sequence[Action]) -> str:
        seen: str = ", ".join(str(card) for card in sorted(
            self.seen_cards, key=lambda card: (card.suit.value, int(card.rank))
        )) or "none"
        hand: str = ", ".join(str(card) for card in view.hand)
        lead: str = ", ".join(str(card) for card in view.table_lead) or "none"
        moves: str = "\n".join(
            f"{index}: {action_label(action)}" for index, action in enumerate(actions)
        )
        return (
            f"You are Player {int(view.seat) + 1}.\n"
            f"Trump: {view.trump_card.suit.value} ({view.trump_card}).\n"
            f"Your hand: {hand}.\n"
            f"Opponent hand size: {view.opponent_hand_size}.\n"
            f"Stock size: {view.stock_size}.\n"
            f"Current lead: {lead}.\n"
            f"Cards seen in completed tricks: {seen}.\n"
            f"Known captured points: you={self.known_points(view.seat)}, "
            f"opponent={self.known_points(view.seat.other)}.\n\n"
            f"LEGAL MOVES:\n{moves}\n\n"
            "Choose the strongest legal move. Return its move_id."
        )
