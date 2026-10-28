"""Match replays are saved as JSON and can be loaded for step-through viewing."""

import tempfile
import unittest
from pathlib import Path
from random import Random

from bura.actions import Claim
from bura.dealing import Seat
from bura.match import Match
from bura.replay import ReplayRecord, ReplayStore


class ReplayTests(unittest.TestCase):
    def test_replay_round_trip_keeps_frames_and_final_result(self) -> None:
        match = Match(Seat.ONE, target=1, rng=Random(2))
        replay = ReplayRecord("easy")
        replay.capture(match, None, "Hand dealt")

        if not match.is_over:
            seat = match.deal.to_act
            assert seat is not None
            action = next(a for a in match.deal.legal_actions(seat) if not isinstance(a, Claim))
            match.apply(seat, action)
            replay.capture(match, seat, type(action).__name__)

        # Finish quickly through a claim so final metadata can be stored.
        if not match.is_over and match.deal.to_act is not None:
            match.apply(match.deal.to_act, Claim())
            replay.capture(match, match.deal.result.claimant if match.deal.result else None, "Claim 31")
        replay.finish(match)

        with tempfile.TemporaryDirectory() as temp_dir:
            store = ReplayStore(Path(temp_dir) / "replay.json")
            store.save(replay)
            loaded = store.load()

        self.assertIsNotNone(loaded)
        assert loaded is not None
        self.assertGreaterEqual(len(loaded.frames), 2)
        self.assertEqual(loaded.mode, "easy")
        self.assertEqual(loaded.final_scores, match.scores)
        self.assertEqual(loaded.winner, int(match.winner) if match.winner is not None else None)

    def test_corrupt_replay_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "replay.json"
            path.write_text("not json", encoding="utf-8")
            self.assertIsNone(ReplayStore(path).load())


if __name__ == "__main__":
    unittest.main()
