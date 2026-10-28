# Bura external bot API

The application can load third-party Bura opponents without giving them access to the internal `Deal` object.

## Required interface

A bot is a no-argument Python class with these members:

```python
from collections.abc import Sequence

from bura.actions import Action
from bura.dealing import Seat
from bura.rules import TrickResult
from bura.view import PlayerView


class MyBot:
    name = "My bot"

    def on_deal_started(self, view: PlayerView) -> None:
        ...

    def on_trick_finished(self, trick: TrickResult, winner: Seat) -> None:
        ...

    def choose_action(
        self,
        view: PlayerView,
        legal_actions: Sequence[Action],
    ) -> Action:
        return legal_actions[0]
```

`choose_action` **must return one of the objects in `legal_actions`**. The application rejects a bot that returns anything else.

`PlayerView` intentionally contains only information available to that player: its own hand, public trump information, public table cards, hand/stock/captured-card counts and the last public trick. It does not expose the opponent's hand.

## Loading a bot

Set an import specification before starting Bura:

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

Then choose **External bot** on the main menu.

The format is:

```text
package.module:ClassName
```

The included `examples/external_bot.py` is a working reference implementation.
