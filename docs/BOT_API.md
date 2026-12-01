# Bura external bot API

The [README](../README.md#bura-bot-interface-and-external-loading) shows how to select the [bundled example](../examples/external_bot.py) from **Play vs Bot**. Set `BURA_EXTERNAL_BOT` to an importable Python module and a class, in the form `package.module:ClassName`. Importing the module executes its code in Bura's process. Load only trusted local bots.

The configured class needs a no-argument constructor, a nonempty string `name`, and the following methods from the [Bura protocol](../src/bura/bots/base.py).

| Method | Contract |
|---|---|
| `on_deal_started(view: PlayerView) -> None` | Reset any memory from the previous hand. |
| `on_trick_finished(trick: TrickResult, winner: Seat) -> None` | Observe a completed public trick. |
| `choose_action(view: PlayerView, legal_actions: Sequence[Action]) -> Action` | Return one of the supplied actions. |

`PlayerView` contains the bot's own cards, face-up trump information, public table cards and counts of hidden cards. The GUI rechecks each decision against the current engine state before applying it. External bot methods run synchronously, so keep them brief. Configuration and runtime errors appear in the opponent menu.
