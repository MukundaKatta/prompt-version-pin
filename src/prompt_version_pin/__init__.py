"""prompt-version-pin: hash-pin a system prompt and detect drift.

Public API:
    pin_prompt(content, *, label)                -> PromptPin
    verify_prompt(content, pin)                  -> VerifyResult
    pin_messages(messages, *, label, roles=None) -> PromptPin
    verify_messages(messages, pin, *, roles=None)-> VerifyResult
    PromptPin       — label, hash, pinned_at, length; .save()/.load()
    VerifyResult    — ok, label, expected_hash, actual_hash, length_mismatch
    PromptVersionError — base exception
"""

from .core import (
    PromptPin,
    PromptVersionError,
    VerifyResult,
    pin_messages,
    pin_prompt,
    verify_messages,
    verify_prompt,
)

__all__ = [
    "pin_prompt",
    "verify_prompt",
    "pin_messages",
    "verify_messages",
    "PromptPin",
    "VerifyResult",
    "PromptVersionError",
]
__version__ = "0.1.0"
