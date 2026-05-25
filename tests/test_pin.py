"""Tests for prompt_version_pin."""

import json
import sys
import os
import tempfile
from pathlib import Path

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "../src"))

import pytest
from prompt_version_pin import (
    PromptPin,
    PromptVersionError,
    VerifyResult,
    pin_messages,
    pin_prompt,
    verify_messages,
    verify_prompt,
)


# ---------------------------------------------------------------------------
# pin_prompt
# ---------------------------------------------------------------------------

def test_pin_creates_sha256_hash():
    pin = pin_prompt("Hello, world!", label="test")
    assert pin.hash.startswith("sha256:")
    assert len(pin.hash) == len("sha256:") + 64


def test_pin_label_stored():
    pin = pin_prompt("content", label="my-agent-v1")
    assert pin.label == "my-agent-v1"


def test_pin_length_stored():
    content = "Hello, world!"
    pin = pin_prompt(content, label="t")
    assert pin.length == len(content)


def test_pin_timestamp_format():
    pin = pin_prompt("x", label="t")
    assert pin.pinned_at.endswith("Z")
    assert "T" in pin.pinned_at


def test_same_content_same_hash():
    pin1 = pin_prompt("You are a helpful assistant.", label="a")
    pin2 = pin_prompt("You are a helpful assistant.", label="b")
    assert pin1.hash == pin2.hash


def test_different_content_different_hash():
    pin1 = pin_prompt("Be helpful.", label="a")
    pin2 = pin_prompt("Be concise.", label="b")
    assert pin1.hash != pin2.hash


def test_trailing_whitespace_normalized():
    # Trailing whitespace stripped before hashing — both should match
    pin1 = pin_prompt("line1  \nline2", label="a")
    pin2 = pin_prompt("line1\nline2", label="b")
    assert pin1.hash == pin2.hash


def test_crlf_normalized():
    pin1 = pin_prompt("line1\r\nline2", label="a")
    pin2 = pin_prompt("line1\nline2", label="b")
    assert pin1.hash == pin2.hash


# ---------------------------------------------------------------------------
# verify_prompt
# ---------------------------------------------------------------------------

def test_verify_match():
    content = "You are a research agent."
    pin = pin_prompt(content, label="v1")
    result = verify_prompt(content, pin)
    assert result.ok is True
    assert result.label == "v1"


def test_verify_mismatch():
    content = "You are a research agent."
    pin = pin_prompt(content, label="v1")
    result = verify_prompt("You are a DIFFERENT agent.", pin)
    assert result.ok is False


def test_verify_length_mismatch_flag():
    content = "Short prompt."
    pin = pin_prompt(content, label="v1")
    result = verify_prompt("Completely different and much longer prompt here.", pin)
    assert result.length_mismatch is True


def test_verify_same_length_no_mismatch_flag():
    content = "abc"
    pin = pin_prompt(content, label="v1")
    result = verify_prompt("abc", pin)
    assert result.length_mismatch is False


def test_verify_result_str_ok():
    content = "Prompt."
    pin = pin_prompt(content, label="v1")
    result = verify_prompt(content, pin)
    assert "[OK]" in str(result)


def test_verify_result_str_fail():
    pin = pin_prompt("Old prompt.", label="v1")
    result = verify_prompt("New prompt.", pin)
    assert "[FAIL]" in str(result)
    assert "drifted" in str(result)


# ---------------------------------------------------------------------------
# PromptPin save/load
# ---------------------------------------------------------------------------

def test_save_load_roundtrip():
    pin = pin_prompt("You are a helpful assistant.", label="test-v1")
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    p = Path(tmp.name)
    try:
        pin.save(p)
        loaded = PromptPin.load(p)
        assert loaded.label == pin.label
        assert loaded.hash == pin.hash
        assert loaded.length == pin.length
        assert loaded.pinned_at == pin.pinned_at
    finally:
        p.unlink()


def test_save_creates_valid_json():
    pin = pin_prompt("content", label="test")
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False)
    tmp.close()
    p = Path(tmp.name)
    try:
        pin.save(p)
        data = json.loads(p.read_text())
        assert data["label"] == "test"
        assert data["hash"].startswith("sha256:")
    finally:
        p.unlink()


def test_load_missing_file_raises():
    with pytest.raises(PromptVersionError, match="not found"):
        PromptPin.load("/tmp/__no_such_pin__.json")


def test_load_invalid_json_raises():
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
    tmp.write("not json")
    tmp.close()
    p = Path(tmp.name)
    try:
        with pytest.raises(PromptVersionError, match="invalid"):
            PromptPin.load(p)
    finally:
        p.unlink()


def test_load_missing_field_raises():
    tmp = tempfile.NamedTemporaryFile(suffix=".json", delete=False, mode="w")
    tmp.write('{"label": "x", "hash": "sha256:abc"}')  # missing pinned_at, length
    tmp.close()
    p = Path(tmp.name)
    try:
        with pytest.raises(PromptVersionError, match="missing field"):
            PromptPin.load(p)
    finally:
        p.unlink()


# ---------------------------------------------------------------------------
# pin_messages / verify_messages
# ---------------------------------------------------------------------------

def test_pin_messages_system_only():
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hello"},
    ]
    pin = pin_messages(messages, label="v1")
    # Verify with same system prompt
    result = verify_messages(messages, pin)
    assert result.ok is True


def test_pin_messages_user_change_doesnt_break():
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hello"},
    ]
    pin = pin_messages(messages, label="v1")
    modified = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Different question"},
    ]
    result = verify_messages(modified, pin)
    assert result.ok is True  # user message not pinned


def test_pin_messages_system_change_detected():
    messages = [
        {"role": "system", "content": "Be helpful."},
        {"role": "user", "content": "Hello"},
    ]
    pin = pin_messages(messages, label="v1")
    modified = [
        {"role": "system", "content": "Be VERY helpful and verbose."},
        {"role": "user", "content": "Hello"},
    ]
    result = verify_messages(modified, pin)
    assert result.ok is False


def test_pin_messages_anthropic_blocks():
    messages = [
        {"role": "system", "content": [{"type": "text", "text": "Be helpful."}]},
    ]
    pin = pin_messages(messages, label="v1")
    result = verify_messages(messages, pin)
    assert result.ok is True
