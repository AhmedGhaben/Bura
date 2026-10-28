# Bura Card Game

A Python 3.14 card-game project for the **Python Development Practice** course. It implements two-player Bura with a Pygame interface, local PvP, three algorithmic bot difficulties, an optional external-LLM opponent, external bot loading, statistics, saved replays, move hints, automated tests, and GitHub Actions CI.

The separate shared **Durak competition bot** is intentionally outside the scope of this repository section.

## Features

- **Local Player vs Player** on one shared screen with hand-over privacy screens.
- **Easy bot**: random legal play, while avoiding knowingly false 31-point claims.
- **Medium bot**: Bura-specific heuristics for trump conservation, cheap winning responses, card value, and multi-card pressure.
- **Hard bot**: card counting plus imperfect-information Monte Carlo rollouts. It samples plausible hidden hands/stocks from cards the player has not seen and evaluates the legal moves without reading the real opponent hand.
- **AI opponent**: Groq LLM integration using `openai/gpt-oss-20b`. The game engine enumerates legal moves and the LLM may only return a structured `move_id`. API/network/model failures automatically fall back to the Medium bot.
- **External bot API**: load another implementation with `BURA_EXTERNAL_BOT=package.module:ClassName`.
- **Move hints**: the Hard bot can recommend a move for the current human position.
- **Statistics**: match totals, per-difficulty win rates, a small graph, and recent match history.
- **Replay system**: the latest completed match is saved to JSON and can be stepped through from the menu.
- **Automated testing and coverage** with pytest.
- **CI/CD** with GitHub Actions: compile check, pytest + coverage, and mypy.

## Rules used in this project

We implement two-player Bura with a 36-card pack, following [Pagat's Bura rules](https://www.pagat.com/aceten/bura.html). The course table describes Bura as having "trump bidding"; the Pagat two-player rules used here have no bidding.

### Cards

Ranks from low to high:

```text
6, 7, 8, 9, J, Q, K, 10, A
```

Point values:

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

A response card beats a led card when:

- it is a higher card of the same suit, or
- it is a trump and the led card is not a trump.

For a multi-card trick, the responder wins only if every led card can be beaten by a different response card in some pairing. Otherwise the leader wins.

The trick winner takes all trick cards and leads next.

### Drawing

After each trick, the winner draws first, then the players alternate until both are back to three cards. If too few stock cards remain to refill both players equally, the remaining stock is set aside and play continues without drawing.

### Winning a hand

Immediately before acting, a player may claim that they have at least **31 points** in captured cards.

- Correct claim: claimant wins the hand.
- False claim: claimant loses the hand.

Captured card values are hidden during normal play. Players and bots may remember public cards that were previously played, but cannot inspect hidden captured piles.

If every playable card is exhausted without a claim, the hand is void.

### Bura

A player holding three trumps at the start of a trick wins the hand immediately. If both players have Bura, the player who would lead wins.

### Match

The first player to win **3 hands** wins the match.

---

# Opponent modes

## Easy: Random

Easy chooses randomly among legal card-play actions. It still follows every rule and does not knowingly make a false 31-point claim.

Purpose: a simple baseline.

## Medium: Strategic

Medium uses fast handcrafted heuristics. It tries to:

- preserve useful trump cards,
- avoid wasting high-value cards unnecessarily,
- use cheap winning responses,
- discard low-value cards when a trick cannot be won,
- use multi-card leads when the pressure is worthwhile,
- remember publicly captured points,
- claim once it knows it has at least 31 points.

Purpose: recognizable Bura strategy without search.

## Hard: Card Counter

Hard uses public card memory plus Monte Carlo determinization.

For each candidate legal move it repeatedly:

1. builds the set of unseen cards,
2. samples a plausible opponent hand and stock,
3. applies the candidate move,
4. rolls the sampled hand forward with a lightweight tactical policy,
5. evaluates the final result,
6. averages the sampled values.

The bot never receives the real opponent hand. It works only from `PlayerView` and public trick history.

Purpose: probabilistic imperfect-information play.

## AI: LLM

The AI mode sends a compact public game description and a numbered list of legal moves to Groq.

The model is not allowed to create an arbitrary move. It returns structured JSON containing only a move ID, for example:

```json
{
  "move_id": 2
}
```

The application maps that ID back to the already-validated engine action.

If the API key is missing, the connection fails, the provider rate-limits the request, the response is invalid, or the selected ID is out of range, the game automatically uses the Medium bot for that turn instead of freezing.

---

# Installation

## Standard game

Use Python 3.14 from the repository root.

### Windows PowerShell

```powershell
py -3.14 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m bura
```

### macOS / Linux

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m bura
```

The package also installs a `bura` console command:

```bash
bura
```

## Install LLM support

```bash
python -m pip install -e ".[dev,ai]"
```

The rest of the game does **not** require Groq and remains fully playable offline.

---

# Groq AI setup

The default model is:

```text
openai/gpt-oss-20b
```

You can override it without changing code by setting `GROQ_MODEL`.

Groq documentation:

- https://console.groq.com/docs/text-chat
- https://console.groq.com/docs/structured-outputs
- https://console.groq.com/docs/rate-limits

Create a Groq API key in your own account, then expose it as an environment variable.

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

Never commit the API key. `.env` is ignored by Git, but this application intentionally reads `GROQ_API_KEY` directly from the environment and does not require `python-dotenv`.

If no key is configured, **AI mode still works as a game mode**, but AI decisions fall back to the Medium strategy and the interface reports that a fallback was used.

---

# External bot API

The application can import another Bura bot through the same public structural interface used by the built-in bots.

A third-party class must provide:

```python
name: str

on_deal_started(view: PlayerView) -> None
on_trick_finished(trick: TrickResult, winner: Seat) -> None
choose_action(view: PlayerView, legal_actions: Sequence[Action]) -> Action
```

`choose_action` must return one of the actions provided in `legal_actions`.

A working example is included at:

```text
examples/external_bot.py
```

Run it with:

### PowerShell

```powershell
$env:BURA_EXTERNAL_BOT="examples.external_bot:ExampleExternalBot"
python -m bura
```

### macOS / Linux

```bash
export BURA_EXTERNAL_BOT="examples.external_bot:ExampleExternalBot"
python -m bura
```

Then choose **External bot** from the menu.

More details: [`docs/BOT_API.md`](docs/BOT_API.md).

---

# How to play

Run:

```bash
python -m bura
```

Choose one of:

- Local 2-player
- Easy bot
- Medium bot
- Hard bot
- AI opponent
- External bot

During play:

- Click cards in your hand to raise/select them.
- Press **Play** when the selection forms a legal action.
- Press **Claim 31** if you believe your captured tricks contain at least 31 points.
- Press **Hint** for a Monte Carlo move recommendation.
- After a trick, press **Continue**.
- Press Escape to close the window.

In local PvP, the game inserts a hand-over screen so one player cannot see the other's hand.

Against a bot, Player 1 remains the human player and Player 2 is automated.

---

# Statistics and replay

Persistent user data is stored outside the repository:

```text
~/.bura/stats.json
~/.bura/last_replay.json
```

The statistics screen includes:

- total completed matches,
- Player 1 / Player 2 wins,
- per-bot win/loss totals,
- win-rate bars,
- recent match history.

The replay screen steps through saved match frames with **Previous** and **Next**. Replays reveal both hands because the match is already over.

---

# Architecture

```text
src/bura/
├── actions.py              immutable game actions
├── cards.py                suits, ranks, card values
├── dealing.py              seats and opening deal
├── deck.py                 deck model
├── game.py                 one Bura hand and all hand rules
├── match.py                multi-hand match scoring
├── rules.py                trick comparison/resolution
├── view.py                 privacy-safe PlayerView
├── presentation.py         UI-neutral labels and selection helpers
├── opponents.py            opponent-mode factory
├── stats.py                JSON statistics/history
├── replay.py               saved replay frames
│
├── bots/
│   ├── base.py             Bot protocol + public memory
│   ├── random_bot.py       Easy
│   ├── heuristic_bot.py    Medium
│   ├── monte_carlo_bot.py  Hard
│   ├── llm_bot.py          Groq AI + fallback
│   └── external.py         third-party bot loader
│
└── gui/
    ├── app.py              application/controller flow
    ├── table_view.py       table rendering
    └── widgets.py          Pygame drawing helpers

tests/                      automated tests
examples/                   external bot example
docs/BOT_API.md             external bot API documentation
.github/workflows/tests.yml  CI
```

## Privacy boundary

The central design rule is:

> The engine owns the rules and hidden state. Bots receive a `PlayerView` and a list of legal actions, never the internal `Deal` object.

This prevents Easy, Medium, Hard, AI, and external bots from reading the real opponent hand.

The Hard bot samples hidden information rather than cheating.

The LLM receives the same public information plus enumerated legal moves.

---

# Tests

Run all tests:

```bash
python -m pytest
```

Run with coverage:

```bash
python -m pytest --cov=bura --cov-report=term-missing
```

The project includes tests for:

- cards and decks,
- dealing,
- trick resolution,
- claims and Bura,
- complete randomized hands,
- complete matches,
- card conservation,
- privacy-safe player views,
- Pygame rendering and click flow,
- Easy / Medium / Hard bots,
- LLM structured-move behavior and fallback,
- external bot loading,
- statistics persistence,
- replay persistence,
- architectural separation.

The coverage configuration enforces a minimum of **80%**, comfortably above the course extra-feature threshold of 50%. The test suite exercises both the rules/AI layers and the GUI flow.

---

# CI/CD

GitHub Actions runs on pushes and pull requests:

1. install Python 3.14,
2. install the project and dev dependencies,
3. compile all source/tests,
4. run pytest with coverage,
5. run mypy over `src/bura`.

Workflow:

```text
.github/workflows/tests.yml
```

---

# Logging

Runtime messages are written to:

```text
bura.log
```

This includes match starts, played actions, hand results, and errors such as failed statistics/replay writes.

---

# Course-rubric coverage

The Bura application now implements the Bura-side requirements/features for:

- graphical interface,
- local PvP,
- algorithmic opponent,
- selectable external-LLM opponent,
- common external-bot API,
- typed modular architecture,
- logging,
- pytest + coverage,
- three bot strategies,
- statistics/history/win-rate graph,
- replay saving and playback,
- move recommendations,
- GitHub Actions CI.

The shared **Durak competition bot**, tournament participation/result, and the required reflective content in `PROMPTS.md` are separate course requirements and are not claimed as completed here.

---

# Submission screenshots

Screenshots are intentionally not generated automatically in this implementation pass. Before submission, capture the final application running locally after visually checking the layout. Useful screenshots are:

1. Main menu showing all opponent modes.
2. Human vs Hard or AI gameplay.
3. Statistics screen with win-rate graph/history.
4. Replay screen.
5. GitHub Actions passing workflow page.

`PROMPTS.md` is intentionally left for the project author to complete with genuine development examples and reflection.
