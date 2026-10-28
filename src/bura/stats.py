"""JSON-backed match statistics, recent history, and win-rate data."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from bura.dealing import Seat
from bura.opponents import OpponentMode

MAX_HISTORY: int = 30


@dataclass
class ModeStats:
    """Human results against one computer mode."""

    games: int = 0
    wins: int = 0
    losses: int = 0


@dataclass(frozen=True, slots=True)
class MatchHistoryEntry:
    """One finished match shown in the statistics history."""

    played_at: str
    mode: str
    winner: int
    score_one: int
    score_two: int


@dataclass
class GameStats:
    """Persistent summary shown from the main menu."""

    total_matches: int = 0
    player_one_wins: int = 0
    player_two_wins: int = 0
    local_matches: int = 0
    by_mode: dict[str, ModeStats] = field(default_factory=dict)
    history: list[MatchHistoryEntry] = field(default_factory=list)

    def record(
        self,
        mode: OpponentMode,
        winner: Seat,
        human_seat: Seat = Seat.ONE,
        scores: tuple[int, int] = (0, 0),
    ) -> None:
        """Add one completed match to totals, mode statistics and history."""

        self.total_matches += 1
        if winner is Seat.ONE:
            self.player_one_wins += 1
        else:
            self.player_two_wins += 1

        if mode is OpponentMode.LOCAL:
            self.local_matches += 1
        else:
            bucket: ModeStats = self.by_mode.setdefault(mode.value, ModeStats())
            bucket.games += 1
            if winner is human_seat:
                bucket.wins += 1
            else:
                bucket.losses += 1

        self.history.append(
            MatchHistoryEntry(
                played_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
                mode=mode.value,
                winner=int(winner),
                score_one=scores[0],
                score_two=scores[1],
            )
        )
        self.history = self.history[-MAX_HISTORY:]

    def mode_stats(self, mode: OpponentMode) -> ModeStats:
        """Return a mode bucket, producing an empty one when never played."""

        return self.by_mode.get(mode.value, ModeStats())


class StatsStore:
    """Read and atomically write ``GameStats`` as JSON."""

    def __init__(self, path: Path | None = None) -> None:
        """Use ``path`` or the default per-user statistics location."""

        self.path: Path = path if path is not None else Path.home() / ".bura" / "stats.json"

    def load(self) -> GameStats:
        """Load saved statistics; corrupted/missing files become empty stats."""

        if not self.path.exists():
            return GameStats()
        try:
            raw = json.loads(self.path.read_text(encoding="utf-8"))
            by_mode = {
                key: ModeStats(**value)
                for key, value in raw.get("by_mode", {}).items()
                if isinstance(value, dict)
            }
            history = [
                MatchHistoryEntry(
                    played_at=str(item.get("played_at", "")),
                    mode=str(item.get("mode", "local")),
                    winner=int(item.get("winner", 0)),
                    score_one=int(item.get("score_one", 0)),
                    score_two=int(item.get("score_two", 0)),
                )
                for item in raw.get("history", [])
                if isinstance(item, dict)
            ]
            return GameStats(
                total_matches=int(raw.get("total_matches", 0)),
                player_one_wins=int(raw.get("player_one_wins", 0)),
                player_two_wins=int(raw.get("player_two_wins", 0)),
                local_matches=int(raw.get("local_matches", 0)),
                by_mode=by_mode,
                history=history[-MAX_HISTORY:],
            )
        except (OSError, ValueError, TypeError, json.JSONDecodeError):
            return GameStats()

    def save(self, stats: GameStats) -> None:
        """Atomically save statistics to disk."""

        self.path.parent.mkdir(parents=True, exist_ok=True)
        temp: Path = self.path.with_suffix(self.path.suffix + ".tmp")
        temp.write_text(json.dumps(asdict(stats), indent=2, sort_keys=True), encoding="utf-8")
        temp.replace(self.path)
