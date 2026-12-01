"""Exercise the headless tournament using synthetic Groq completions."""

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock

import pytest

from bura.bots import GroqDecisionClient
from bura import tournament
from bura.bots import llm_bot
from bura.dealing import Seat
from bura.opponents import OpponentMode
from bura.tournament import main


def install_mock_groq(monkeypatch: pytest.MonkeyPatch, create: Mock) -> Mock:
    client = MagicMock()
    client.__enter__.return_value = SimpleNamespace(
        chat=SimpleNamespace(completions=SimpleNamespace(create=create))
    )
    groq = Mock(return_value=client)
    monkeypatch.setitem(sys.modules, "groq", SimpleNamespace(
        Groq=groq, APIConnectionError=ConnectionError,
        APIStatusError=type("FakeStatusError", (Exception,), {}), omit=object(),
    ))
    return groq


def completion(content: str = "0") -> SimpleNamespace:
    message = SimpleNamespace(content=content)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")])


def test_root_dotenv_yields_to_terminal(
    isolated_groq: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    (isolated_groq / ".env").write_text(
        "GROQ_API_KEY='mock-file-key'\nGROQ_MODEL=mock-file-model\n", encoding="utf-8"
    )
    unrelated = isolated_groq / "unrelated"
    unrelated.mkdir()
    monkeypatch.chdir(unrelated)
    create = Mock(return_value=completion('{"move_id": 0}'))
    groq = install_mock_groq(monkeypatch, create)

    assert GroqDecisionClient().choose_move("pick one", 2) == 0
    groq.assert_called_with(api_key="mock-file-key", max_retries=0, timeout=15.0)
    assert create.call_args.kwargs["model"] == "mock-file-model"

    monkeypatch.setenv("GROQ_API_KEY", "mock-terminal-key")
    monkeypatch.setenv("GROQ_MODEL", "mock-terminal-model")
    assert GroqDecisionClient().choose_move("pick one", 2) == 0
    groq.assert_called_with(api_key="mock-terminal-key", max_retries=0, timeout=15.0)
    assert create.call_args.kwargs["model"] == "mock-terminal-model"

    monkeypatch.setenv("GROQ_API_KEY", "")
    assert not GroqDecisionClient().has_api_key


@pytest.mark.parametrize("opponent", ["hard", "medium"])
def test_tournament_reports_scores_and_fallbacks_without_credentials(
    opponent: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    key = "mock-sensitive-key"
    monkeypatch.setenv("GROQ_API_KEY", key)

    def respond(**kwargs: object) -> SimpleNamespace:
        if create.call_count in (1, 2, 4, 5):
            raise RuntimeError(f"Synthetic provider error containing {key}")
        return completion()

    create = Mock(side_effect=respond)
    install_mock_groq(monkeypatch, create)
    output = tmp_path / "results.csv"
    main(["--live", "--opponent", opponent, "--matches", "2", "--target", "2",
          "--seed", "42", "--csv", str(output)])

    captured = capsys.readouterr()
    report = json.loads(captured.out)
    with output.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 2
    assert [row["opponent"] for row in rows] == [opponent, opponent]
    assert [row["seed"] for row in rows] == ["42", "42"]
    assert [row["llm_seat"] for row in rows] == ["1", "2"]
    for row in rows:
        assert max(int(row["llm_hands_won"]), int(row["opponent_hands_won"])) == 2
    assert report["llm_match_wins"] + report["opponent_match_wins"] == 2
    assert report["llm_moves"] == create.call_count - 4 > 0
    assert report["fallback_moves"] == 4
    assert report["http_errors"] == {}
    assert sum(json.loads(row["error_categories"]).get("unexpected_error", 0) for row in rows) == 4
    assert "using Strategic fallback" in caplog.text
    assert key not in captured.out + captured.err + caplog.text + output.read_text(encoding="utf-8")


@pytest.fixture
def groq_http(
    monkeypatch: pytest.MonkeyPatch,
) -> tuple[Mock, list[dict[str, object]]]:
    """Exercise the real SDK's serialization and error handling without a socket."""
    monkeypatch.delitem(sys.modules, "groq")
    groq = pytest.importorskip("groq")
    import httpx

    real_client = groq.Groq
    respond = Mock()
    requests: list[dict[str, object]] = []

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(json.loads(request.content))
        response: httpx.Response = respond()
        return response

    def client(**kwargs: object) -> object:
        return real_client(
            **kwargs, http_client=httpx.Client(transport=httpx.MockTransport(handle))
        )

    monkeypatch.setattr(groq, "Groq", client)
    return respond, requests


def test_http_400_stops_tournament_and_writes_partial_row(
    groq_http: tuple[Mock, list[dict[str, object]]],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    caplog: pytest.LogCaptureFixture,
) -> None:
    import httpx

    respond, requests = groq_http
    secret = "sensitive-provider-detail"
    monkeypatch.setenv("GROQ_API_KEY", secret)
    monkeypatch.setattr(llm_bot, "sleep", Mock(side_effect=AssertionError("400 was retried")))
    respond.side_effect = [
        httpx.Response(400, json={"error": {"message": secret, "type": secret, "code": secret}}),
        httpx.Response(400, json={"error": {
            "type": "invalid_request_error",
            "message": "Failed to validate JSON. Please adjust your prompt.",
            "code": "json_validate_failed",
            "failed_generation": "",
        }}),
        httpx.Response(400, json={"error": {"message": secret, "failed_generation": secret}}),
    ]
    output = tmp_path / "aborted.csv"

    with pytest.raises(SystemExit) as exc_info:
        main(["--live", "--opponent", "medium", "--matches", "5", "--target", "2",
              "--seed", "42", "--csv", str(output)])

    assert exc_info.value.code == 1
    assert len(requests) == 3
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert report["stop_reason"] == "three_consecutive_llm_failures"
    assert report["llm_match_wins"] == report["opponent_match_wins"] == 0
    assert report["http_errors"] == {"400": 3}
    csv_text = output.read_text(encoding="utf-8")
    row, = csv.DictReader(csv_text.splitlines())
    assert row["winner"] == ""
    assert row["aborted"] == "True"
    assert row["llm_moves"] == "0"
    assert row["fallback_moves"] == "3"
    assert json.loads(row["error_categories"]) == {"http_400": 1, "generation_failed": 2}
    assert json.loads(row["http_errors"]) == {"400": 3}
    assert "stage=api_request http_status=400 groq_type=unrecognized groq_code=unrecognized" in caplog.text
    assert (
        "stage=api_generation http_status=400 groq_type=invalid_request_error "
        "groq_code=json_validate_failed reason=Groq could not validate the generated JSON"
    ) in caplog.text
    assert "Groq attached a failed generation without a recognized cause" in caplog.text
    assert secret not in captured.out + captured.err + caplog.text + csv_text


def test_http_429_retries_then_accepts_structured_http_200(
    groq_http: tuple[Mock, list[dict[str, object]]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    import httpx

    respond, requests = groq_http
    respond.side_effect = [
        httpx.Response(429, headers={"Retry-After": "1.5"}, json={"error": {"message": "slow"}}),
        httpx.Response(429, json={"error": {"message": "slow"}}),
        httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"content": '{"move_id": 1}'},
        }]}),
    ]
    sleep = Mock()
    monkeypatch.setattr(llm_bot, "sleep", sleep)

    assert GroqDecisionClient(api_key="mock-key").choose_move("pick one", 3) == 1
    assert [entry.args for entry in sleep.call_args_list] == [(1.5,), (2.0,)]
    payload, second, third = requests
    assert payload == second == third
    assert payload["model"] == "openai/gpt-oss-20b"
    assert payload["max_completion_tokens"] == 1024
    assert payload["reasoning_effort"] == "low"
    assert payload["include_reasoning"] is False
    assert "reasoning_format" not in payload
    assert payload["response_format"] == {"type": "json_object"}


def test_http_json_mode_and_move_range_is_enforced_locally(
    groq_http: tuple[Mock, list[dict[str, object]]],
) -> None:
    import httpx

    respond, requests = groq_http
    respond.side_effect = lambda: httpx.Response(200, json={"choices": [{
        "finish_reason": "stop", "message": {"content": '{"move_id": 2}'},
    }]})
    client = GroqDecisionClient(api_key="mock-key")

    assert client.choose_move("Legal moves: 0, 1, 2", 3) == 2
    with pytest.raises(llm_bot.DecisionError, match="^invalid_response$"):
        client.choose_move("Legal moves: 0, 1", 2)

    first, second = requests
    assert first["response_format"] == second["response_format"]


def test_local_validation_diagnostics_omit_completion_text(
    groq_http: tuple[Mock, list[dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    import httpx

    respond, requests = groq_http
    monkeypatch.setenv("GROQ_API_KEY", "mock-key")
    secret = "sensitive-completion-text"
    respond.side_effect = [
        httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"content": content},
        }]})
        for content in (secret, '{"move_id": -1}', '{"move_id": true}')
    ]

    with pytest.raises(SystemExit, match="1"):
        main(["--live", "--opponent", "medium", "--matches", "1", "--target", "2",
              "--response-format", "json_object"])

    assert len(requests) == 3
    assert caplog.text.count(
        "stage=local_validation http_status=200 groq_type=unavailable groq_code=unavailable"
    ) == 3
    assert "Completion text was not valid JSON" in caplog.text
    assert "move_id was outside the current legal range" in caplog.text
    assert "Completion JSON did not contain an integer move_id" in caplog.text
    assert secret not in caplog.text


@pytest.mark.parametrize(("retry_after", "calls", "delays"), [
    (None, 3, [1.0, 2.0]),
    ("120", 1, []),
])
def test_http_429_retry_budget_and_cooldown(
    groq_http: tuple[Mock, list[dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch,
    retry_after: str | None,
    calls: int,
    delays: list[float],
) -> None:
    import httpx

    respond, requests = groq_http
    respond.side_effect = lambda: httpx.Response(
        429, headers={"Retry-After": retry_after} if retry_after else {},
        json={"error": {"message": "slow"}},
    )
    sleep = Mock()
    monkeypatch.setattr(llm_bot, "sleep", sleep)
    client = GroqDecisionClient(api_key="mock-key")

    for _ in range(2):
        with pytest.raises(llm_bot.DecisionError, match="^http_429$"):
            client.choose_move("pick one", 3)
    assert len(requests) == calls
    assert [entry.args[0] for entry in sleep.call_args_list] == delays


def test_truncated_http_200_is_a_failed_decision(
    groq_http: tuple[Mock, list[dict[str, object]]],
) -> None:
    import httpx

    respond, requests = groq_http
    respond.return_value = httpx.Response(200, json={"choices": [{
        "finish_reason": "length", "message": {"content": None},
    }]})
    with pytest.raises(llm_bot.DecisionError, match="^completion_truncated$"):
        GroqDecisionClient(api_key="mock-key").choose_move("pick one", 3)
    assert len(requests) == 1


@pytest.mark.parametrize("response_format", ["text", "json_object"])
def test_intermittent_http_400_preserves_separate_counters(
    groq_http: tuple[Mock, list[dict[str, object]]],
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    response_format: str,
) -> None:
    import httpx

    respond, requests = groq_http
    monkeypatch.setenv("GROQ_API_KEY", "mock-key")
    sleep = Mock()
    monkeypatch.setattr(llm_bot, "sleep", sleep)

    def reply() -> httpx.Response:
        if respond.call_count == 1:
            return httpx.Response(400, json={"error": {
                "type": "invalid_request_error", "code": "json_validate_failed",
            }})
        if respond.call_count == 3:
            return httpx.Response(429, json={"error": {"message": "slow"}})
        content = "0" if response_format == "text" else '{"move_id": 0}'
        return httpx.Response(200, json={"choices": [{
            "finish_reason": "stop", "message": {"content": content},
        }]})

    respond.side_effect = reply
    main(["--live", "--opponent", "hard", "--target", "1", "--seed", "42",
          "--response-format", response_format])
    captured = capsys.readouterr()
    report = json.loads(captured.out)
    assert "1/2 matches completed" in captured.err
    assert "2/2 matches completed" in captured.err
    assert report["aborted"] is False
    assert report["http_errors"] == {"400": 1, "429": 1}
    assert report["fallback_moves"] == 1
    assert report["llm_moves"] == len(requests) - 2 > 0
    assert report["matches"][0]["error_categories"] == {"generation_failed": 1}
    assert all(request["response_format"] == {"type": response_format} for request in requests)
    sleep.assert_called_once_with(1.0)


@pytest.mark.parametrize("content", ["-1", "+1", "01", "１", "1.0", "move 1", "1\n2", "2", "9" * 5000])
def test_plain_move_id_rejects_malformed_or_illegal_output(
    monkeypatch: pytest.MonkeyPatch, content: str
) -> None:
    create = Mock(return_value=completion(content))
    install_mock_groq(monkeypatch, create)
    client = GroqDecisionClient(api_key="mock-key", move_format=llm_bot.MoveFormat.TEXT)
    with pytest.raises(llm_bot.DecisionError, match="^invalid_response$"):
        client.choose_move("Legal moves: 0, 1", 2)


def test_interrupted_tournament_resumes_only_unfinished_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("GROQ_API_KEY", "mock-key")
    create = Mock(return_value=completion(" 0\n"))
    install_mock_groq(monkeypatch, create)
    output = tmp_path / "checkpoint.csv"
    args = ["--live", "--opponent", "hard", "--matches", "3", "--target", "1",
            "--seed", "42", "--csv", str(output)]
    play = tournament._play_match

    def interrupt_second(
        opponent: OpponentMode, llm: llm_bot.LLMBot, target: int, seed: int, seat: Seat,
    ) -> tournament.MatchResult:
        if interrupted.call_count == 2:
            assert "1/3 matches completed" in capsys.readouterr().err
            raise KeyboardInterrupt
        return play(opponent, llm, target, seed, seat)

    interrupted = Mock(side_effect=interrupt_second)
    monkeypatch.setattr(tournament, "_play_match", interrupted)
    with pytest.raises(SystemExit, match="130"):
        main(args)
    first, = list(csv.DictReader(output.read_text(encoding="utf-8").splitlines()))

    remaining = Mock(wraps=play)
    monkeypatch.setattr(tournament, "_play_match", remaining)
    with pytest.raises(SystemExit, match="2"):
        main([*args, "--resume", "--seed", "43"])
    remaining.assert_not_called()
    main([*args, "--resume"])
    rows = list(csv.DictReader(output.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == first
    assert [(row["seed"], row["llm_seat"]) for row in rows] == [
        ("42", "1"), ("42", "2"), ("43", "1"),
    ]
    assert remaining.call_count == 2
    remaining.reset_mock()
    main([*args, "--resume"])
    remaining.assert_not_called()


def test_interrupted_checkpoint_replace_keeps_previous_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    output = tmp_path / "checkpoint.csv"
    monkeypatch.setenv("GROQ_API_KEY", "mock-key")
    install_mock_groq(monkeypatch, Mock(return_value=completion()))
    args = ["--live", "--opponent", "medium", "--target", "1", "--seed", "42",
            "--csv", str(output)]
    replace_file = Path.replace
    before_interruption: list[bytes] = []
    replacements = 0

    def interrupt_replace(source: Path, destination: Path) -> Path:
        nonlocal replacements
        replacements += 1
        if replacements == 3:
            before_interruption.append(destination.read_bytes())
            raise KeyboardInterrupt
        return replace_file(source, destination)

    monkeypatch.setattr(Path, "replace", interrupt_replace)
    with pytest.raises(SystemExit, match="130"):
        main(args)
    assert output.read_bytes() == before_interruption[0]
    row, = csv.DictReader(output.read_text(encoding="utf-8").splitlines())
    assert row["llm_seat"] == "1"

    main([*args, "--resume"])
    rows = list(csv.DictReader(output.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == row
    assert [entry["llm_seat"] for entry in rows] == ["1", "2"]
