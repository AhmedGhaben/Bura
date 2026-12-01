"""Run a headless LLM benchmark against Bura's Medium or Hard opponent."""

import argparse
import csv
import json
import logging
import os
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, fields, replace
from pathlib import Path
from random import Random
from tempfile import NamedTemporaryFile

from bura.bots import GroqDecisionClient, HeuristicBot, LLMBot
from bura.bots.llm_bot import DecisionClient, MoveFormat
from bura.dealing import Seat
from bura.match import DEFAULT_TARGET, Match
from bura.opponents import OpponentMode, make_bot
from bura.view import view_for

MAX_CONSECUTIVE_FAILURES = 3
OPPONENTS = (OpponentMode.HARD, OpponentMode.MEDIUM)


@dataclass(frozen=True)
class MatchResult:
    seed: int
    llm_seat: int
    winner: str | None
    llm_hands_won: int
    opponent_hands_won: int
    deals: int
    llm_moves: int
    fallback_moves: int
    error_categories: dict[str, int]
    http_errors: dict[str, int]
    aborted: bool


def run_tournament(
    opponent: OpponentMode,
    client: DecisionClient,
    *,
    matches: int = 2,
    target: int = DEFAULT_TARGET,
    seed: int = 0,
    completed: Sequence[MatchResult] = (),
    on_result: Callable[[Sequence[MatchResult]], None] | None = None,
) -> list[MatchResult]:
    """Run matches with swapped seats on each pair of seeded deals."""

    if opponent not in OPPONENTS:
        raise ValueError("Opponent must be Hard or Medium")
    if matches < 1:
        raise ValueError("At least one match is required")
    results = list(completed)
    consecutive_failures = 0
    for index in range(len(results), matches):
        match_seed = seed + index // 2
        llm = LLMBot(client=client, fallback=HeuristicBot(Random(match_seed)))
        llm.consecutive_failures = consecutive_failures
        before = client.http_errors.copy() if isinstance(client, GroqDecisionClient) else None
        result = _play_match(opponent, llm, target, match_seed, Seat(index % 2))
        if before is not None and isinstance(client, GroqDecisionClient):
            result = replace(result, http_errors={
                str(status): count for status, count in (client.http_errors - before).items()
            })
        results.append(result)
        if on_result is not None:
            on_result(results)
        if result.aborted:
            break
        consecutive_failures = llm.consecutive_failures
    return results


def _play_match(
    opponent: OpponentMode, llm: LLMBot, target: int, seed: int, llm_seat: Seat
) -> MatchResult:
    rival = make_bot(opponent, Random(seed))
    assert rival is not None
    bots = (llm, rival) if llm_seat is Seat.ONE else (rival, llm)
    match = Match(target=target, rng=Random(seed))

    aborted = False
    while True:
        deal = match.deal
        for player in Seat:
            bots[player].on_deal_started(view_for(deal, player))
        while (seat := deal.to_act) is not None:
            actions = deal.legal_actions(seat)
            action = bots[seat].choose_action(view_for(deal, seat), actions)
            trick = match.apply(seat, action)
            if trick is not None:
                for bot in bots:
                    bot.on_trick_finished(trick, deal.leader)
            if llm.consecutive_failures >= MAX_CONSECUTIVE_FAILURES:
                aborted = True
                break
        if aborted or match.is_over:
            break
        match.next_deal()

    return MatchResult(
        seed=seed,
        llm_seat=int(llm_seat) + 1,
        winner=None if aborted else "llm" if match.winner is llm_seat else opponent.value,
        llm_hands_won=match.scores[llm_seat],
        opponent_hands_won=match.scores[llm_seat.other],
        deals=match.deal_number,
        llm_moves=llm.llm_moves,
        fallback_moves=llm.fallback_moves,
        error_categories={category.value: count for category, count in llm.error_counts.items()},
        http_errors={},
        aborted=aborted,
    )


def _write_checkpoint(
    path: Path, settings: dict[str, str], results: Sequence[MatchResult]
) -> None:
    # Replace the previous complete snapshot only after the new one is flushed.
    temporary = NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    )
    pending = Path(temporary.name)
    try:
        with temporary as output:
            writer = csv.DictWriter(
                output, fieldnames=[*settings, *(field.name for field in fields(MatchResult))]
            )
            writer.writeheader()
            for result in results:
                writer.writerow({
                    **settings, **asdict(result),
                    "error_categories": json.dumps(result.error_categories, sort_keys=True),
                    "http_errors": json.dumps(result.http_errors, sort_keys=True),
                })
            output.flush()
            os.fsync(output.fileno())
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def _read_checkpoint(path: Path, settings: dict[str, str]) -> list[MatchResult]:
    results: list[MatchResult] = []
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != [*settings, *(field.name for field in fields(MatchResult))]:
            raise ValueError("CSV does not have the tournament checkpoint columns")
        for index, row in enumerate(reader):
            if any(row[key] != value for key, value in settings.items()):
                raise ValueError("CSV settings differ from this tournament")
            seed = int(row["seed"])
            seat = int(row["llm_seat"])
            if (seed, seat) != (int(settings["start_seed"]) + index // 2, index % 2 + 1):
                raise ValueError("CSV matches are out of sequence")
            if index >= int(settings["planned_matches"]) or (results and results[-1].aborted):
                raise ValueError("CSV contains unexpected extra matches")
            if row["aborted"] not in ("True", "False"):
                raise ValueError("CSV has an invalid aborted flag")
            aborted = row["aborted"] == "True"
            winner = row["winner"] or None
            if winner not in ((None,) if aborted else ("llm", settings["opponent"])):
                raise ValueError("CSV has an invalid match winner")
            results.append(MatchResult(
                seed=seed, llm_seat=seat, winner=winner,
                llm_hands_won=int(row["llm_hands_won"]),
                opponent_hands_won=int(row["opponent_hands_won"]), deals=int(row["deals"]),
                llm_moves=int(row["llm_moves"]), fallback_moves=int(row["fallback_moves"]),
                error_categories=_read_counts(row["error_categories"]),
                http_errors=_read_counts(row["http_errors"]), aborted=aborted,
            ))
    if results and results[-1].aborted:
        results.pop()
    return results


def _read_counts(raw: str) -> dict[str, int]:
    counts = json.loads(raw)
    if not isinstance(counts, dict) or any(
        type(count) is not int or count < 0 for count in counts.values()
    ):
        raise ValueError("CSV contains invalid error counts")
    return dict(counts)


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", required=True, help="Enable live Groq requests")
    parser.add_argument("--opponent", choices=[mode.value for mode in OPPONENTS], required=True)
    parser.add_argument("--matches", type=int, default=2)
    parser.add_argument("--target", type=int, default=DEFAULT_TARGET, help="Hands needed to win a match")
    parser.add_argument("--seed", type=int, default=0, help="Starting seed for paired matches")
    parser.add_argument("--csv", type=Path, help="Save a CSV checkpoint after each match")
    parser.add_argument("--resume", action="store_true", help="Continue from an existing --csv")
    parser.add_argument("--response-format", type=MoveFormat, choices=list(MoveFormat),
                        default=MoveFormat.TEXT, help="Groq move format (default: text)")
    args = parser.parse_args(argv)
    if args.matches < 1 or args.target < 1:
        parser.error("--matches and --target must be positive")

    if args.resume and args.csv is None:
        parser.error("--resume requires --csv")
    if args.csv is not None and args.csv.exists() and not args.resume:
        parser.error("CSV already exists. Use --resume or choose a new path.")

    client = GroqDecisionClient(move_format=args.response_format)
    settings = {
        "opponent": args.opponent, "target": str(args.target), "start_seed": str(args.seed),
        "planned_matches": str(args.matches), "model": client.model,
        "response_format": client.move_format.value,
    }
    completed: list[MatchResult] = []
    if args.resume:
        try:
            completed = _read_checkpoint(args.csv, settings)
        except (OSError, ValueError, TypeError, csv.Error):
            parser.error("Cannot resume from this CSV. Check the path, format, and tournament settings.")

    if len(completed) < args.matches:
        if not client.has_api_key:
            parser.error("Set GROQ_API_KEY in the terminal or project-root .env")
        try:
            import groq  # noqa: F401
        except ImportError:
            parser.error('Install Groq support with python -m pip install -e ".[ai]"')

    def report_progress(results: Sequence[MatchResult]) -> None:
        if args.csv is not None:
            _write_checkpoint(args.csv, settings, results)
        result = results[-1]
        count = len(results) - int(result.aborted)
        outcome = "aborted" if result.aborted else f"winner={result.winner}"
        print(
            f"{count}/{args.matches} matches completed | match {len(results)} {outcome} | "
            f"LLM moves={result.llm_moves} fallback moves={result.fallback_moves} "
            f"HTTP errors={result.http_errors}",
            file=sys.stderr, flush=True,
        )

    try:
        if args.csv is not None and not args.resume:
            _write_checkpoint(args.csv, settings, completed)
        results = run_tournament(
            OpponentMode(args.opponent), client, matches=args.matches, target=args.target,
            seed=args.seed, completed=completed, on_result=report_progress,
        )
    except KeyboardInterrupt:
        print("Tournament interrupted.", file=sys.stderr, flush=True)
        raise SystemExit(130) from None
    match_rows = [asdict(result) for result in results]
    aborted = results[-1].aborted
    http_errors: Counter[str] = Counter()
    for result in results:
        http_errors.update(result.http_errors)
    print(json.dumps({
        "opponent": args.opponent,
        "target": args.target,
        "model": client.model,
        "response_format": client.move_format.value,
        "llm_match_wins": sum(result.winner == "llm" for result in results),
        "opponent_match_wins": sum(result.winner == args.opponent for result in results),
        "aborted": aborted,
        "stop_reason": "three_consecutive_llm_failures" if aborted else None,
        "llm_moves": sum(result.llm_moves for result in results),
        "fallback_moves": sum(result.fallback_moves for result in results),
        "http_errors": dict(http_errors),
        "matches": match_rows,
    }, indent=2))
    if aborted:
        raise SystemExit(1)


if __name__ == "__main__":
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    main()
