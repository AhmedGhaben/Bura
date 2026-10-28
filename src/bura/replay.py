"""Saving and browsing completed match states without depending on Pygame."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bura.dealing import Seat
from bura.game import Deal
from bura.match import Match


@dataclass(frozen=True, slots=True)
class ReplayFrame:
    """One recorded state after an action or new deal."""

    deal_number: int
    actor: int | None
    action: str
    player_one_hand: tuple[str, ...]
    player_two_hand: tuple[str, ...]
    table_lead: tuple[str, ...]
    trump: str
    stock_size: int
    scores: tuple[int, int]
    phase: str


@dataclass
class ReplayRecord:
    """A saved match that can be stepped through frame by frame."""

    mode: str
    started_at: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat(timespec="seconds")
    )
    frames: list[ReplayFrame] = field(default_factory=list)
    winner: int | None = None
    final_scores: tuple[int, int] = (0, 0)

    def capture(self, match: Match, actor: Seat | None, action: str) -> None:
        """Append a snapshot of the current engine state."""

        deal: Deal = match.deal
        self.frames.append(
            ReplayFrame(
                deal_number=match.deal_number,
                actor=int(actor) if actor is not None else None,
                action=action,
                player_one_hand=tuple(str(card) for card in deal.hand(Seat.ONE)),
                player_two_hand=tuple(str(card) for card in deal.hand(Seat.TWO)),
                table_lead=tuple(str(card) for card in deal.table_lead),
                trump=str(deal.trump_card),
                stock_size=deal.stock_size,
                scores=match.scores,
                phase=deal.phase.value,
            )
        )

    def finish(self, match: Match) -> None:
        """Store final score and winner."""

        self.final_scores = match.scores
        self.winner = int(match.winner) if match.winner is not None else None


class ReplayStore:
    """Persist the last match replay as human-readable JSON."""

    def __init__(self, path: Path | None = None) -> None:
        """Use ``path`` or the default per-user replay location."""

        self.path: Path = (
            path if path is not None else Path.home() / ".bura" / "last_replay.json"
        )

    def save(self, replay: ReplayRecord) -> None:
        """Atomically save the supplied replay."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp: Path = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps(asdict(replay), indent=2), encoding="utf-8")
        temp.replace(self.path)

    def load(self) -> ReplayRecord | None:
        """Load the most recent replay, or ``None`` for missing/corrupt data."""

        if not self.path.exists():
            return None
        try:
            raw: dict[str, Any] = json.loads(self.path.read_text(encoding="utf-8"))
            frames: list[ReplayFrame] = [
                self._parse_frame(frame)
                for frame in raw.get("frames", [])
                if isinstance(frame, dict)
            ]
            final_scores_raw: list[Any] = list(raw.get("final_scores", [0, 0]))
            final_scores: tuple[int, int] = (
                int(final_scores_raw[0]),
                int(final_scores_raw[1]),
            )
            winner_raw: Any = raw.get("winner")
            return ReplayRecord(
                mode=str(raw.get("mode", "unknown")),
                started_at=str(raw.get("started_at", "")),
                frames=frames,
                winner=int(winner_raw) if winner_raw is not None else None,
                final_scores=final_scores,
            )
        except (OSError, KeyError, IndexError, TypeError, ValueError, json.JSONDecodeError):
            return None

    @staticmethod
    def _parse_frame(frame: dict[str, Any]) -> ReplayFrame:
        scores_raw: list[Any] = list(frame.get("scores", [0, 0]))
        return ReplayFrame(
            deal_number=int(frame["deal_number"]),
            actor=int(frame["actor"]) if frame.get("actor") is not None else None,
            action=str(frame["action"]),
            player_one_hand=tuple(str(card) for card in frame.get("player_one_hand", [])),
            player_two_hand=tuple(str(card) for card in frame.get("player_two_hand", [])),
            table_lead=tuple(str(card) for card in frame.get("table_lead", [])),
            trump=str(frame["trump"]),
            stock_size=int(frame["stock_size"]),
            scores=(int(scores_raw[0]), int(scores_raw[1])),
            phase=str(frame["phase"]),
        )
