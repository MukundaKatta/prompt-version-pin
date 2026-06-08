# prompt-version-pin

Hash-pin a system prompt and detect drift between agent runs.

Zero dependencies. Python 3.10+. MIT.

## The problem

You iterate on a system prompt. A week later your agent behaves differently. Did the
prompt change? Maybe someone edited it in the config file. Maybe a template rendered
differently. You don't know because you never recorded what the prompt *was*.

`prompt-version-pin` fixes that. Pin a prompt at dev time. Verify it at runtime. If
it drifted, you know immediately instead of debugging ghost behavior for hours.

## Install

```bash
pip install prompt-version-pin
```

## Usage

```python
from prompt_version_pin import pin_prompt, verify_prompt

# Pin once (save to disk)
pin = pin_prompt("You are a research agent. Be concise.", label="research-agent-v1")
pin.save("pins/research-agent.json")

# Verify at runtime
from prompt_version_pin import PromptPin
pin = PromptPin.load("pins/research-agent.json")
result = verify_prompt(loaded_prompt, pin)
if not result.ok:
    raise RuntimeError(str(result))
```

```
[OK]   research-agent-v1: prompt matches pin
[FAIL] research-agent-v1: prompt has drifted
  expected: sha256:a3f2...
  actual:   sha256:b7c9...
```

## Message lists (Anthropic / OpenAI)

Pin only the system message, not the user turns:

```python
from prompt_version_pin import pin_messages, verify_messages

messages = [
    {"role": "system", "content": "Be helpful."},
    {"role": "user", "content": "Hello"},
]
pin = pin_messages(messages, label="v1")
pin.save("pins/chat.json")

# Later — user message changes, system message is the same
result = verify_messages(new_messages, pin)
assert result.ok  # True: only system is pinned
```

Supports Anthropic content blocks (`content: [{"type": "text", "text": "..."}]`).

## Normalization

Before hashing, the library strips trailing whitespace from each line and normalizes
line endings to LF. This prevents false positives from editor-induced whitespace drift
(trailing spaces, CRLF on Windows) while still catching real content changes.

## CLI

```bash
# Create a pin
prompt-version-pin pin "You are a helpful assistant." --label my-agent -o pins/agent.json

# Read prompt from stdin
cat system_prompt.txt | prompt-version-pin pin - --label my-agent -o pins/agent.json

# Verify (exit 0 = ok, exit 1 = drifted)
prompt-version-pin verify "You are a helpful assistant." pins/agent.json
```

## API

### `pin_prompt(content, *, label) -> PromptPin`

Hash and pin a prompt string.

### `verify_prompt(content, pin) -> VerifyResult`

Compare content against a pin.

### `pin_messages(messages, *, label, roles=None) -> PromptPin`

Pin specific roles from a message list (default: `["system"]`).

### `verify_messages(messages, pin, *, roles=None) -> VerifyResult`

Verify specific roles from a message list against a pin.

### `PromptPin`

```python
@dataclass
class PromptPin:
    label: str
    hash: str        # "sha256:<64-hex-chars>"
    pinned_at: str   # ISO 8601 UTC
    length: int      # character count of original content

    def save(self, path) -> None: ...   # creates missing parent dirs
    @classmethod
    def load(cls, path) -> "PromptPin": ...
```

### `VerifyResult`

```python
@dataclass
class VerifyResult:
    ok: bool
    label: str
    expected_hash: str
    actual_hash: str
    length_mismatch: bool
```

### `PromptVersionError`

Raised by `PromptPin.load()` for missing files, invalid JSON, or missing fields.

## Development

The library and its test suite use only the Python standard library — there are
no runtime or test dependencies to install. Run the tests with:

```bash
python -m unittest discover -s tests
```

CI runs this same command against Python 3.10–3.13 (see
`.github/workflows/ci.yml`).

## License

MIT
