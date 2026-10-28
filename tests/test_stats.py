"""Statistics are persistent and separated by opponent mode."""

import tempfile
import unittest
from pathlib import Path

from bura.dealing import Seat
from bura.opponents import OpponentMode
from bura.stats import GameStats, StatsStore


class StatsTests(unittest.TestCase):
    def test_recording_bot_matches_tracks_human_wins_and_losses(self) -> None:
        stats = GameStats()
        stats.record(OpponentMode.EASY, Seat.ONE)
        stats.record(OpponentMode.EASY, Seat.TWO)
        stats.record(OpponentMode.LOCAL, Seat.TWO)

        easy = stats.mode_stats(OpponentMode.EASY)
        self.assertEqual((easy.games, easy.wins, easy.losses), (2, 1, 1))
        self.assertEqual(stats.total_matches, 3)
        self.assertEqual(stats.local_matches, 1)
        self.assertEqual((stats.player_one_wins, stats.player_two_wins), (1, 2))

    def test_stats_round_trip_json(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "stats.json"
            store = StatsStore(path)
            stats = GameStats()
            stats.record(OpponentMode.HARD, Seat.ONE)
            store.save(stats)

            loaded = store.load()

            self.assertEqual(loaded.total_matches, 1)
            hard = loaded.mode_stats(OpponentMode.HARD)
            self.assertEqual((hard.games, hard.wins, hard.losses), (1, 1, 0))

    def test_corrupt_stats_file_falls_back_to_empty_stats(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "stats.json"
            path.write_text("not json", encoding="utf-8")

            loaded = StatsStore(path).load()

            self.assertEqual(loaded.total_matches, 0)


if __name__ == "__main__":
    unittest.main()
