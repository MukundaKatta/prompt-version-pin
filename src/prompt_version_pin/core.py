"""Hash-pin a system prompt and verify it hasn't drifted."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class PromptVersionError(Exception):
    """Base exception for prompt-version-pin failures."""


@dataclass
class PromptPin:
    """A pinned prompt identity.

    Attributes:
        label: human-readable name (e.g. "research-agent-v1").
        hash: "sha256:<hex>" of the normalized prompt content.
        pinned_at: ISO 8601 UTC timestamp when the pin was created.
        length: character count of the original content (quick sanity check).
    """

    label: str
    hash: str  # "sha256:<64-hex-chars>"
    pinned_at: str
    length: int

    def save(self, path: str | Path) -> None:
        """Write the pin to a JSON file.

        Any missing parent directories are created automatically, so
        ``pin.save("pins/agent.json")`` works even when ``pins/`` does not
        yet exist.
        """
        p = Path(path)
        if p.parent != Path(""):
            p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "PromptPin":
        """Load a pin from a JSON file."""
        p = Path(path)
        if not p.exists():
            raise PromptVersionError(f"pin file not found: {p}")
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as e:
            raise PromptVersionError(f"invalid pin file {p}: {e}") from e
        try:
            return cls(
                label=data["label"],
                hash=data["hash"],
                pinned_at=data["pinned_at"],
                length=data["length"],
            )
        except KeyError as e:
            raise PromptVersionError(f"pin file {p} missing field {e}") from e


@dataclass
class VerifyResult:
    """Result of verify_prompt.

    Attributes:
        ok: True if the content matches the pin.
        label: the pin label.
        expected_hash: hash stored in the pin.
        actual_hash: hash computed from the provided content.
        length_mismatch: True if character counts differ (quick drift hint).
    """

    ok: bool
    label: str
    expected_hash: str
    actual_hash: str
    length_mismatch: bool = False

    def __str__(self) -> str:
        if self.ok:
            return f"[OK] {self.label}: prompt matches pin"
        return (
            f"[FAIL] {self.label}: prompt has drifted\n"
            f"  expected: {self.expected_hash}\n"
            f"  actual:   {self.actual_hash}"
        )


def _compute_hash(content: str) -> str:
    """Return 'sha256:<hex>' of the UTF-8 encoded content."""
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()
    return f"sha256:{digest}"


def _normalize(content: str) -> str:
    """Normalize content before hashing.

    We strip trailing whitespace from each line and normalize line endings
    to LF. This prevents trivial editor-induced drift (trailing spaces,
    CRLF on Windows) from causing false positives.
    """
    lines = content.splitlines()
    stripped = [line.rstrip() for line in lines]
    return "\n".join(stripped)


def pin_prompt(content: str, *, label: str) -> PromptPin:
    """Create a PromptPin for a prompt string.

    Args:
        content: the prompt text to pin.
        label: a human-readable name (used in error messages and filenames).

    Returns:
        PromptPin with sha256 hash and UTC timestamp.
    """
    normalized = _normalize(content)
    h = _compute_hash(normalized)
    now = datetime.now(tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return PromptPin(label=label, hash=h, pinned_at=now, length=len(content))


def verify_prompt(content: str, pin: PromptPin) -> VerifyResult:
    """Check whether content matches a previously created pin.

    Args:
        content: the prompt text to verify.
        pin: the PromptPin to compare against.

    Returns:
        VerifyResult with ok=True if content matches, ok=False otherwise.
    """
    normalized = _normalize(content)
    actual_hash = _compute_hash(normalized)
    ok = actual_hash == pin.hash
    return VerifyResult(
        ok=ok,
        label=pin.label,
        expected_hash=pin.hash,
        actual_hash=actual_hash,
        length_mismatch=len(content) != pin.length,
    )


def pin_messages(
    messages: list[dict[str, Any]],
    *,
    label: str,
    roles: list[str] | None = None,
) -> PromptPin:
    """Create a PromptPin for a message list (pins specific roles).

    Args:
        messages: list of role/content dicts.
        label: human-readable name.
        roles: only hash messages with these roles (default: ["system"]).

    Returns:
        PromptPin for the concatenated content of matching messages.
    """
    if roles is None:
        roles = ["system"]
    parts: list[str] = []
    for msg in messages:
        if msg.get("role") in roles:
            content = msg.get("content", "")
            if isinstance(content, list):
                # Anthropic content blocks
                content = "\n".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
            parts.append(str(content) if content is not None else "")
    combined = "\n---\n".join(parts)
    return pin_prompt(combined, label=label)


def verify_messages(
    messages: list[dict[str, Any]],
    pin: PromptPin,
    *,
    roles: list[str] | None = None,
) -> VerifyResult:
    """Verify that the system (or other role) messages in a list match a pin."""
    if roles is None:
        roles = ["system"]
    parts: list[str] = []
    for msg in messages:
        if msg.get("role") in roles:
            content = msg.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    block.get("text", "") if isinstance(block, dict) else str(block)
                    for block in content
                )
            parts.append(str(content) if content is not None else "")
    combined = "\n---\n".join(parts)
    return verify_prompt(combined, pin)
