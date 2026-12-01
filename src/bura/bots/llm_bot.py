"""LLM-powered Bura opponent with strict legal-move selection and fallback."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from email.utils import parsedate_to_datetime
from enum import StrEnum
from math import isfinite
from pathlib import Path
from time import monotonic, sleep
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from groq.types.chat import ChatCompletion

from bura.actions import Action
from bura.dealing import Seat
from bura.rules import TrickResult
from bura.view import PlayerView

from .base import MemoryBot, action_label
from .heuristic_bot import HeuristicBot

DEFAULT_MODEL = "openai/gpt-oss-20b"
GPT_OSS_MODELS = {DEFAULT_MODEL, "openai/gpt-oss-120b"}
MAX_RATE_LIMIT_RETRIES = 2
MAX_RETRY_DELAY = 30.0
PROJECT_ROOT = Path(__file__).resolve().parents[3]

logger: logging.Logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """Choose the strongest move from the numbered legal Bura moves.
Rank strength: 6<7<8<9<J<Q<K<10<A. Trump beats non-trump.
Card points: J=2, Q=3, K=4, 10=10, A=11. Claim at 31 captured points.
To win a multi-card response, beat each lead card with a different card.
Use captured points and seen cards to decide."""


class MoveFormat(StrEnum):
    TEXT = "text"
    JSON = "json_object"


class DecisionErrorCategory(StrEnum):
    CONFIGURATION = "configuration"
    BAD_REQUEST = "http_400"
    GENERATION_FAILED = "generation_failed"
    RATE_LIMITED = "http_429"
    AUTHENTICATION = "authentication"
    PROVIDER_ERROR = "provider_error"
    NETWORK_ERROR = "network_error"
    COMPLETION_TRUNCATED = "completion_truncated"
    INVALID_RESPONSE = "invalid_response"
    UNEXPECTED_ERROR = "unexpected_error"


class DecisionError(RuntimeError):
    def __init__(
        self,
        category: DecisionErrorCategory,
        *,
        stage: str,
        reason: str,
        status: int | None = None,
        groq_type: str = "unavailable",
        groq_code: str = "unavailable",
    ) -> None:
        super().__init__(category.value)
        self.category = category
        self.stage = stage
        self.reason = reason
        self.status = status
        self.groq_type = groq_type
        self.groq_code = groq_code


_GROQ_ERROR_TYPES = {"invalid_request_error", "rate_limit_error", "server_error"}
_GROQ_ERROR_CODES = {
    "json_validate_failed", "tool_use_failed", "invalid_request", "model_not_found",
    "model_decommissioned", "context_length_exceeded", "invalid_api_key", "rate_limit_exceeded",
}


def _safe_error_field(value: object, allowed: set[str]) -> str:
    if value is None:
        return "unavailable"
    return value if isinstance(value, str) and value in allowed else "unrecognized"


def _api_status_failure(status: int, body: object) -> DecisionError:
    if isinstance(body, dict):
        body = body.get("error", body)
    detail = body if isinstance(body, dict) else {}
    groq_type = _safe_error_field(detail.get("type"), _GROQ_ERROR_TYPES)
    groq_code = _safe_error_field(detail.get("code"), _GROQ_ERROR_CODES)
    stage = "api_request"
    if status == 400 and (groq_code == "json_validate_failed" or "failed_generation" in detail):
        stage = "api_generation"
        category = DecisionErrorCategory.GENERATION_FAILED
        if groq_code == "json_validate_failed":
            reason = "Groq could not validate the generated JSON"
        elif groq_code == "tool_use_failed":
            reason = "Groq reported a tool-use generation failure"
        else:
            reason = "Groq attached a failed generation without a recognized cause"
    elif status == 400:
        category = DecisionErrorCategory.BAD_REQUEST
        reason = "Groq rejected the request"
    elif status in (401, 403):
        category = DecisionErrorCategory.AUTHENTICATION
        reason = "Groq denied access to the request"
    elif status == 429:
        category = DecisionErrorCategory.RATE_LIMITED
        reason = "Groq rate limited the request and the retry budget ended"
    else:
        category = DecisionErrorCategory.PROVIDER_ERROR
        reason = "Groq returned an unsuccessful HTTP response"
    return DecisionError(
        category, stage=stage, reason=reason, status=status,
        groq_type=groq_type, groq_code=groq_code,
    )


def _retry_after(value: str | None) -> float:
    if value is None:
        return 0.0
    try:
        # Groq can return fractional seconds.
        seconds = float(value)
        return max(0.0, seconds) if isfinite(seconds) else 0.0
    except ValueError:
        try:
            date = parsedate_to_datetime(value)
            if date.tzinfo is None:
                date = date.replace(tzinfo=UTC)
            return max(0.0, (date - datetime.now(UTC)).total_seconds())
        except (ValueError, OverflowError):
            return 0.0


class DecisionClient(Protocol):
    """Small interface that makes the network decision layer easy to mock."""

    def choose_move(self, prompt: str, move_count: int) -> int:
        """Return an integer in ``range(move_count)``."""


class GroqDecisionClient:
    """Use Groq to select one legal move ID."""

    def __init__(
        self, model: str | None = None, api_key: str | None = None, *,
        move_format: MoveFormat = MoveFormat.JSON,
    ) -> None:
        root = PROJECT_ROOT if (PROJECT_ROOT / "pyproject.toml").is_file() else Path.cwd()
        env_file = root / ".env"
        settings: dict[str, str | None] = {}
        if env_file.is_file():
            from dotenv import dotenv_values

            settings = dotenv_values(env_file, interpolate=False, encoding="utf-8-sig")
        self.model = model or os.environ.get("GROQ_MODEL", settings.get("GROQ_MODEL")) or DEFAULT_MODEL
        self._retry_at = 0.0
        self.move_format = move_format
        self.http_errors: Counter[int] = Counter()
        self._api_key = (
            api_key if api_key is not None
            else os.environ.get("GROQ_API_KEY", settings.get("GROQ_API_KEY"))
        )

    @property
    def has_api_key(self) -> bool:
        return bool(self._api_key)

    def choose_move(self, prompt: str, move_count: int) -> int:
        """Ask Groq for a move ID and validate it locally."""

        if move_count < 1:
            raise ValueError("move_count must be positive")
        key = self._api_key
        if not key:
            raise DecisionError(
                DecisionErrorCategory.CONFIGURATION,
                stage="configuration", reason="Groq API key is missing",
            )
        if monotonic() < self._retry_at:
            raise DecisionError(
                DecisionErrorCategory.RATE_LIMITED,
                stage="api_request", reason="Previous HTTP 429 cooldown is still active",
            )

        # The SDK is optional for offline play.
        try:
            from groq import APIConnectionError, APIStatusError, Groq, omit
        except ImportError:
            raise DecisionError(
                DecisionErrorCategory.CONFIGURATION,
                stage="configuration", reason="Groq SDK is unavailable",
            ) from None

        # SDK debug output can include raw service responses and exceptions.
        for name in ("groq", "httpx", "httpcore"):
            logging.getLogger(name).setLevel(logging.WARNING)
        gpt_oss = self.model in GPT_OSS_MODELS
        json_mode = self.move_format is MoveFormat.JSON
        output_instruction = (
            'Return only a JSON object like {"move_id": 0} using the chosen ID.'
            if json_mode else
            "Return only the chosen move ID as decimal digits, with no prose or punctuation."
        )
        with Groq(api_key=key, max_retries=0, timeout=15.0) as client:
            for attempt in range(MAX_RATE_LIMIT_RETRIES + 1):
                try:
                    response = client.chat.completions.create(
                        model=self.model,
                        messages=[
                            {"role": "system", "content": f"{SYSTEM_PROMPT}\n{output_instruction}"},
                            {"role": "user", "content": prompt},
                        ],
                        temperature=0.2,
                        max_completion_tokens=1024,
                        response_format={"type": "json_object"} if json_mode else {"type": "text"},
                        reasoning_effort="low" if gpt_oss else omit,
                        include_reasoning=False if gpt_oss else omit,
                    )
                except APIStatusError as exc:
                    self.http_errors[exc.status_code] += 1
                    if exc.status_code != 429:
                        raise _api_status_failure(exc.status_code, exc.body) from None
                    delay = max(2.0 ** attempt, _retry_after(exc.response.headers.get("Retry-After")))
                    self._retry_at = monotonic() + delay
                    if attempt == MAX_RATE_LIMIT_RETRIES or delay > MAX_RETRY_DELAY:
                        raise _api_status_failure(exc.status_code, exc.body) from None
                    sleep(delay)
                except APIConnectionError:
                    raise DecisionError(
                        DecisionErrorCategory.NETWORK_ERROR,
                        stage="api_request", reason="Groq connection failed or timed out",
                    ) from None
                else:
                    self._retry_at = 0.0
                    return self._parse_move(response, move_count)
        raise AssertionError("Groq retry loop ended without a decision")

    def _parse_move(self, response: ChatCompletion, move_count: int) -> int:
        def invalid_response(reason: str) -> DecisionError:
            return DecisionError(
                DecisionErrorCategory.INVALID_RESPONSE,
                stage="local_validation", status=200, reason=reason,
            )

        if not response.choices:
            raise invalid_response("Response did not contain a completion choice")
        choice = response.choices[0]
        if choice.finish_reason == "length":
            raise DecisionError(
                DecisionErrorCategory.COMPLETION_TRUNCATED,
                stage="api_generation", status=200, reason="Groq reported a length limit",
            )
        content = choice.message.content
        if not isinstance(content, str):
            raise invalid_response("Completion did not contain text")
        if self.move_format is MoveFormat.TEXT:
            token = content.strip()
            if not re.fullmatch(r"0|[1-9][0-9]*", token):
                raise invalid_response("Completion text was not a decimal move ID")
            if len(token) > len(str(move_count - 1)) or int(token) >= move_count:
                raise invalid_response("move_id was outside the current legal range")
            return int(token)
        try:
            payload = json.loads(content)
        except ValueError:
            raise invalid_response("Completion text was not valid JSON") from None
        move_id = payload.get("move_id") if isinstance(payload, dict) else None
        if type(move_id) is not int:
            raise invalid_response("Completion JSON did not contain an integer move_id")
        if payload.keys() != {"move_id"}:
            raise invalid_response("Completion JSON contained extra fields")
        if not 0 <= move_id < move_count:
            raise invalid_response("move_id was outside the current legal range")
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
        self.llm_moves = 0
        self.fallback_moves = 0
        self.consecutive_failures = 0
        self.error_counts: Counter[DecisionErrorCategory] = Counter()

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
            if type(move_id) is not int or not 0 <= move_id < len(actions):
                raise DecisionError(
                    DecisionErrorCategory.INVALID_RESPONSE,
                    stage="local_validation", reason="Decision client returned an illegal move ID",
                )
            self.llm_moves += 1
            self.consecutive_failures = 0
            self.last_status = "Groq LLM chose the move"
            return actions[move_id]
        except Exception as exc:
            # The match must never freeze because a network/model/key failed.
            self.last_status = "AI fallback: Strategic"
            failure = exc if isinstance(exc, DecisionError) else DecisionError(
                DecisionErrorCategory.UNEXPECTED_ERROR,
                stage="decision_client", reason="Unexpected decision client failure",
            )
            self.fallback_moves += 1
            self.consecutive_failures += 1
            self.error_counts[failure.category] += 1
            logger.warning(
                "LLM move failed (%s) stage=%s http_status=%s groq_type=%s groq_code=%s "
                "reason=%s; using Strategic fallback",
                failure.category.value, failure.stage, failure.status or "unavailable",
                failure.groq_type, failure.groq_code, failure.reason,
            )
            return self._fallback.choose_action(view, actions)

    def _build_prompt(self, view: PlayerView, actions: Sequence[Action]) -> str:
        seen: str = ", ".join(str(card) for card in sorted(
            self.seen_cards, key=lambda card: (card.suit.value, int(card.rank))
        )) or "none"
        hand: str = ", ".join(str(card) for card in view.hand)
        lead: str = ", ".join(str(card) for card in view.table_lead) or "none"
        moves: str = "\n".join(
            f"{index} = {action_label(action)}" for index, action in enumerate(actions)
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
            f"LEGAL MOVES:\n{moves}"
        )
