# Bura Card Game

A Python 3.14 project for MIPT’s **Python Development Practice** course. Play two-player Bura in a Pygame window with a friend, one of three algorithmic opponents, or a Groq-powered LLM. The game includes move hints, match history, win-rate charts, and replay playback.

[Install and play](#installation) · [Rules](#rules-used-in-this-project) · [Opponents](#opponent-modes) · [Tournament and results](#headless-bura-tournament) · [Development and CI](#development-and-ci) · [Course requirements](#course-requirements)

## Installation

Use Python 3.14 from the repository root.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e "."
python -m bura
```

### macOS / Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e "."
python -m bura
```

The package also installs a `bura` console command:

```bash
bura
```

### Install LLM support

```bash
python -m pip install -e ".[ai]"
```

The base dependencies are pygame-ce and python-dotenv. Local PvP and the three algorithmic modes run offline. The `ai` extra adds the Groq SDK.

## Groq AI setup

The default model is `openai/gpt-oss-20b`. Set `GROQ_MODEL` to override it.

Groq documentation covers [text generation](https://console.groq.com/docs/text-chat), [structured outputs](https://console.groq.com/docs/structured-outputs), and [rate limits](https://console.groq.com/docs/rate-limits).

Create a Groq API key in your own account, then add it to the project root's
`.env` file or set it in your terminal. Terminal variables take precedence
over the file. The model entry is optional.

```dotenv
GROQ_API_KEY=your-key-here
GROQ_MODEL=openai/gpt-oss-20b
```

### Windows PowerShell

```powershell
$env:GROQ_API_KEY="your-key-here"
python -m bura
```

### macOS / Linux

```bash
export GROQ_API_KEY="your-key-here"
python -m bura
```

`.env` is ignored by Git. Keep your API key in that file or in your terminal environment.

## How to play

Launch the game and choose an opponent from the main menu.

- Local 2-player
- Easy bot
- Medium bot
- Hard bot
- AI opponent
- External bot under **Play vs Bot** (configured with `BURA_EXTERNAL_BOT`)

During play, use the following controls.

- Click cards in your hand to raise/select them.
- Press **Play** when the selection forms a legal action.
- Press **Claim 31** if you believe your captured tricks contain at least 31 points.
- Press **Hint** for a Monte Carlo move recommendation.
- After a trick, press **Continue**.
- Open the information button for rules in the menu or a quick reference during play.
- Press Escape to close the window.

In local PvP, the game inserts a hand-over screen so one player cannot see the other's hand.

Against a bot, Player 1 remains the human player and Player 2 is automated.

## Rules used in this project

We implement two-player Bura with a 36-card pack, using a no-bidding variant based on [Pagat's Bura rules](https://www.pagat.com/aceten/bura.html). The course table mentions trump bidding. Instructor confirmation of this variant is pending. This implementation uses hand wins for scoring and recognizes three trumps as its special combination.

### Cards

Ranks are listed from low to high.

```text
6, 7, 8, 9, J, Q, K, 10, A
```

The point values depend on rank.

| Rank | Points |
|---|---:|
| J | 2 |
| Q | 3 |
| K | 4 |
| 10 | 10 |
| A | 11 |
| 6, 7, 8, 9 | 0 |

The pack contains 120 points total.

### Deal

The dealer gives three cards to each player, one card at a time, non-dealer first. The next card is turned face-up to show the trump suit and is placed at the bottom of the stock, so it is the last stock card drawn. The non-dealer leads the first trick.

### Tricks

The leader plays one, two, or three cards of one suit. The responder must play the same number of cards but may use any suits.

A response card beats a led card in either of these cases.

- it is a higher card of the same suit, or
- it is a trump and the led card is not a trump.

For a multi-card trick, the responder wins only if every led card can be beaten by a different response card in some pairing. Otherwise the leader wins.

The trick winner takes all trick cards and leads next.

### Drawing

After each trick, the winner draws first, then the players alternate until both are back to three cards. If too few stock cards remain to refill both players equally, the remaining stock is set aside and play continues without drawing.

### Winning a hand

Immediately before acting, a player may claim that they have at least **31 points** in captured cards.

- A correct claim wins the hand.
- A false claim loses the hand.

Captured card values are hidden during normal play. Players and bots may remember public cards that were previously played, but cannot inspect hidden captured piles.

If every playable card is exhausted without a claim, the hand is void.

### Bura

A player holding three trumps at the start of a trick wins the hand immediately. If both players have Bura, the player who would lead wins.

### Match

The first player to win **3 hands** wins the standard match. After a claim, the claimant deals next. Otherwise the same player deals again. Void hands award no match point.


## Opponent modes

### Easy: Random

Easy chooses randomly among legal card-play actions. Its claim timing is intentionally imperfect: 29 points = 3%, 30 = 8%, 31–33 = 45%, 34–35 = 75%, and 36+ = 100%. It never claims below 29 points.

### Medium: Strategic

Medium uses fast handcrafted heuristics. It evaluates legal plays using Bura-specific priorities.

- preserve useful trump cards,
- avoid wasting high-value cards unnecessarily,
- use cheap winning responses,
- discard low-value cards when a trick cannot be won,
- use multi-card leads when the pressure is worthwhile,
- remember publicly captured points,
- claim once it knows it has at least 31 points.

### Hard: Card Counter

Hard uses public card memory plus Monte Carlo determinization.

For each candidate legal move it repeats the following steps.

1. builds the set of unseen cards,
2. samples a plausible opponent hand and stock,
3. applies the candidate move,
4. rolls the sampled hand forward with a lightweight tactical policy,
5. evaluates the final result,
6. averages the sampled values.

The bot never receives the real opponent hand. It works only from `PlayerView` and public trick history.

### AI — Groq LLM

The bot numbers the engine-generated legal actions after filtering claims based on known points. Groq receives the bot’s own hand, observable table state and public-card memory. Its response is parsed and checked against the offered move IDs before the engine applies the selected action. The GUI uses JSON Object Mode, for example `{"move_id": 2}`. The tournament supports both JSON Object Mode and plain decimal IDs, and defaults to plain text. A forced move skips the API.

Missing credentials or SDK, network errors, unsuccessful rate-limit retries, truncated completions and invalid move IDs trigger the Medium policy. The GUI displays **AI thinking...** while the decision runs in a background worker, and reports actual fallback use as **AI fallback: Strategic**. The table keeps rendering and you can open the quick rules, return to the menu, or exit while waiting. The GUI applies the result on its main thread only if the corresponding hand is still waiting for that move.

The GUI has at most one AI decision in flight. Leaving a match discards its result. An already-running request can finish under the existing timeout and retry rules, and a new AI turn waits for that slot to become available. Tournament requests still run sequentially through the synchronous decision client.

### Bura bot interface and external loading

Set `BURA_EXTERNAL_BOT` to an importable `package.module:ClassName`, then launch Bura and choose **Play vs Bot → External bot**. The following commands run the bundled example from the repository root.

```powershell
$env:BURA_EXTERNAL_BOT = "examples.external_bot:ExampleExternalBot"
python -m bura
```

```bash
export BURA_EXTERNAL_BOT="examples.external_bot:ExampleExternalBot"
python -m bura
```

Importing a Python module executes code with the same permissions as the game. Load only trusted local implementations. The [`Bot` protocol](src/bura/bots/base.py) limits the game data passed to a bot. External Python code runs in the game process.

The GUI displays configuration and loading errors in the opponent menu. During play it checks the returned action against the engine's current legal actions. An external bot failure or illegal action ends that match without applying the invalid move. See the [external bot API](docs/BOT_API.md) for the interface and [example implementation](examples/external_bot.py).

## Headless Bura tournament

Install the `ai` extra and configure Groq as above. Use `python -m bura.tournament --help` to see the CLI. Matches run sequentially, with one active API request at a time.

| Flag | Behavior |
|---|---|
| `--live` | Required to enable live Groq requests |
| `--opponent {hard,medium}` | Required algorithmic opponent |
| `--matches N` | Number of matches to schedule, default 2 |
| `--target N` | Hands a bot must win to take a match, default 3 |
| `--seed N` | Starting seed, default 0. Each consecutive seed is used for two matches, with the LLM in seat 1 and then seat 2 |
| `--response-format {text,json_object}` | Plain decimal move ID (default) or JSON Object Mode |
| `--csv PATH` | Atomically checkpoint one row per match, with run settings, seed, seat, score, outcome and diagnostic counts |
| `--resume` | Continue from the existing checkpoint specified by `--csv` |

Seeds control the game and built-in bots. Live model decisions and service conditions can vary. The runner flushes progress to stderr after saving each result and prints its final JSON report to stdout. `llm_moves` counts accepted Groq decisions, `fallback_moves` counts Strategic moves after a failed decision, and `error_categories` groups failed decisions by reason. Forced moves are excluded from both move counters. `http_errors` counts actual error responses by status, including retries. The client can retry HTTP 429 responses within its retry budget and skip outgoing requests during an active cooldown.

After three consecutive decision failures, the runner checkpoints the partial match, reports it as aborted, and exits with status 1. Ctrl+C exits with status 130 and leaves the last saved checkpoint available. Resume requires the same model, response format, opponent, seed, target and planned match count. It retains completed matches and restarts the unfinished match from its original seed with a fresh failure streak. Use one process per CSV.

## Bot benchmark — Groq LLM vs Hard

On **December 1, 2026**, the project owner ran six scheduled matches using `openai/gpt-oss-20b` in plain-text mode. Each match required three hand wins. Seeds 42, 43 and 44 each scheduled both LLM seats so the bots could be compared under paired starting conditions. Hard used public-card memory and Monte Carlo rollouts over sampled hidden cards. The LLM chose from the numbered legal moves, with Medium available on decision failure. Both policies used the player-view boundary.

The recorded results were checked against the [archived run CSV](docs/benchmarks/llm-vs-hard-2026-12-01.csv).

| Match | Seed | LLM seat | LLM hands | Hard hands | Winner | Accepted LLM moves | Fallbacks | HTTP 429 responses |
|---:|---:|---:|---:|---:|---|---:|---:|---:|
| 1 | 42 | 1 | 2 | 3 | Hard | 22 | 0 | 0 |
| 2 | 42 | 2 | 3 | 1 | LLM | 19 | 0 | 14 |
| 3 | 43 | 1 | 0 | 3 | Hard | 17 | 1 | 19 |
| 4 | 43 | 2 | 0 | 3 | Hard | 14 | 0 | 10 |
| 5 | 44 | 1 | 0 | 3 | Hard | 14 | 1 | 17 |
| 6 | 44 | 2 | 0 | 2 | **Aborted** | 10 | 3 | 10 |
| **Total** | | | | | **Hard 4, LLM 1, aborted 1** | **96** | **5** | **70** |

Hard won **4 of 5 completed matches (80%)** and the LLM won **1 of 5 (20%)**. Match 6 stopped after three consecutive decision failures with Hard ahead 2–0. Its partial score is excluded from the match win rates.

Across all six attempts, the runner accepted **96 LLM decisions** and used **5 Strategic fallback decisions**. It recorded **70 HTTP 429 responses**, including retries that eventually succeeded. An active cooldown can also trigger a failed decision without sending another request. A truncated completion triggered one fallback in match 3 and one in match 5. All three fallbacks in match 6 were rate-limit related. Among the three completed matches without fallbacks (1, 2 and 4), Hard won two and the LLM won one.

Five completed matches over three distinct seeds give a preliminary playing-strength comparison. The seed 44 pair is incomplete, service availability affected the run, and matches with fallback moves measure a mixed LLM–Strategic policy. The fallback-free subset is also small. These results belong to the internal Bura benchmark. The course Durak competition has its own bot interface and results.

### Reproduce or resume the run

Run the following command from the repository root with the AI extra installed, Groq credentials configured, and the default `openai/gpt-oss-20b` model selected.

```bash
python -m bura.tournament --live --opponent hard --matches 6 --target 3 --seed 42 --csv hard-6-matches.csv
```

For a fresh experiment, use a CSV filename that does not exist. The following command continues the original checkpoint at the repository root.

```bash
python -m bura.tournament --live --opponent hard --matches 6 --target 3 --seed 42 --csv hard-6-matches.csv --resume
```

### Independent integration smoke test

In an earlier live two-match, one-hand-target run with seed 42 and plain-text IDs, Hard won both matches. The runner recorded seven accepted LLM moves, zero fallbacks and zero HTTP errors. This run verified live move selection under those conditions. Its results are reported separately because it used a different match target.

```bash
python -m bura.tournament --live --opponent hard --matches 2 --target 1 --seed 42 --csv hard-text-smoke.csv
```

## Statistics and replay

The game stores local JSON data in your home directory.

```text
~/.bura/stats.json
~/.bura/last_replay.json
```

The statistics screen summarizes completed play.

- total completed matches,
- Player 1 / Player 2 wins,
- per-bot win/loss totals,
- win-rate bars,
- recent match history.

The replay screen steps through saved match frames with **Previous** and **Next**. Replays reveal both hands because the match is already over.

## Architecture

| Layer | Responsibility |
|---|---|
| `cards.py`, `deck.py`, `actions.py`, `dealing.py`, `rules.py` | Card, action and trick models, opening deal and trick resolution |
| `game.py`, `match.py` | Hand state and legal actions, match scoring and dealer progression |
| `view.py`, `bots/base.py` | Player-specific view, bot protocol and public trick memory |
| `opponents.py`, `bots/` | Built-in opponent factory, external loader, local strategies and Groq integration |
| `gui/`, `presentation.py`, `__main__.py` | Pygame controller and rendering, AI decision worker, display helpers and GUI entry point |
| `stats.py`, `replay.py`, `log_config.py` | JSON persistence and runtime logging |
| `tournament.py` | Headless benchmark, diagnostics and resumable CSV checkpoints |

The engine owns hidden state. A bot sees its own hand and observable information through `PlayerView`, along with engine-generated legal actions and public trick events. It has no direct access to the opponent’s hand, stock order or captured piles through this interface. The Hard bot samples possible hidden cards. The Groq prompt uses the bot’s view, public memory and legal moves. Saved replay frames contain both hands, so share them accordingly.

The GUI writes runtime events to `bura.log`, including match starts, played actions, scores and persistence errors. Missing or unreadable statistics and replay files are handled by the storage layer. The tournament sends sanitized Groq failure diagnostics and progress to stderr. Its CSV tracks counts and match outcomes.

## Development and CI

Install the `dev` extra with `python -m pip install -e ".[dev]"` to get pytest, pytest-cov, Ruff and mypy. Tests cover cards, dealing, tricks, claims, Bura, randomized hands, match scoring, card conservation, hidden information, rendering and GUI click flow, bot strategies, Groq parsing and fallback, tournament resumption and retry handling, JSON persistence, and architecture boundaries. Groq tests isolate local settings and use test doubles.

Run the same checks as [GitHub Actions](.github/workflows/tests.yml):

```bash
python -m compileall -q src tests
python -m pytest --cov=bura --cov-report=term-missing --cov-report=xml
python -m ruff check src tests
python -m mypy src/bura --ignore-missing-imports
```

The workflow runs on pushes and pull requests using Ubuntu, Python 3.14, the `dev` extra, and dummy SDL video and audio drivers. Branch coverage is enabled with an **80%** minimum. For an additional strict type check, run `python -m mypy src/bura --strict --ignore-missing-imports`. CI uses the configured mypy checks shown above.

The local Windows run on Python 3.14 passed **177 tests** with **91.77% total coverage** with branch measurement enabled. Compilation, Ruff, configured mypy and the additional strict mypy check also passed.

## Course requirements

The table maps local evidence and open items to the [MIPT grading rubric](https://raw.githubusercontent.com/lajulienn/mipt-python-practice/main/README.md).

| Rubric area | Evidence or open item |
|---|---|
| Base requirements | Python 3.14, playable graphical Bura and local PvP, modular class-based design, type annotations, public API documentation, Git history and README. Final review of annotation and docstring completeness and instructor acceptance of the no-bidding variant are pending. |
| Algorithmic and AI play | Selectable Easy, Medium, Hard and Groq opponents. Historical live Groq evidence is included above. |
| External opponent loading | Bura imports trusted local implementations of its bot protocol through `BURA_EXTERNAL_BOT` and exposes them in the opponent menu. Offline tests verify loading, GUI selection, and illegal-move rejection. |
| Shared Durak bot and tournament | A separate `DurakBot` implementation, runner validation, and official participation and results remain unverified. First place is required for the top grade. |
| Engineering and extras | Runtime logging, pytest coverage, three difficulty levels, statistics and win-rate bars, saved replays, Monte Carlo hints, and GitHub Actions with Ruff and tests. |
| AI development record | [PROMPTS.md](PROMPTS.md) lists ChatGPT/Codex and one successful prompt. Complete the genuine 3–5 successful cases with explanations, 2–3 failed cases with fixes, the development reflection and an estimate of the code written with AI assistance. |

### Submission evidence

Capture the main menu and playable table, external-bot selection, statistics with win-rate bars, replay controls, and an AI turn with its status. Include the benchmark output and a passing GitHub Actions run for the submitted commit. Keep credentials outside screenshots and logs. A visual demo and official Durak evidence remain pending.
