"""Tests for prompt_version_pin.

Uses only the Python standard library ``unittest`` — no third-party
dependencies. Run with::

    python -m unittest discover -s tests
"""

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

# Make ``src/`` importable when running from a source checkout (i.e. before
# the package is installed). When installed, the import resolves normally and
# this just prepends a harmless path.
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from prompt_version_pin import (  # noqa: E402
    PromptPin,
    PromptVersionError,
    VerifyResult,
    pin_messages,
    pin_prompt,
    verify_messages,
    verify_prompt,
)


class PinPromptTests(unittest.TestCase):
    def test_pin_creates_sha256_hash(self):
        pin = pin_prompt("Hello, world!", label="test")
        self.assertTrue(pin.hash.startswith("sha256:"))
        self.assertEqual(len(pin.hash), len("sha256:") + 64)

    def test_pin_label_stored(self):
        pin = pin_prompt("content", label="my-agent-v1")
        self.assertEqual(pin.label, "my-agent-v1")

    def test_pin_length_stored(self):
        content = "Hello, world!"
        pin = pin_prompt(content, label="t")
        self.assertEqual(pin.length, len(content))

    def test_pin_timestamp_format(self):
        pin = pin_prompt("x", label="t")
        self.assertTrue(pin.pinned_at.endswith("Z"))
        self.assertIn("T", pin.pinned_at)

    def test_same_content_same_hash(self):
        pin1 = pin_prompt("You are a helpful assistant.", label="a")
        pin2 = pin_prompt("You are a helpful assistant.", label="b")
        self.assertEqual(pin1.hash, pin2.hash)

    def test_different_content_different_hash(self):
        pin1 = pin_prompt("Be helpful.", label="a")
        pin2 = pin_prompt("Be concise.", label="b")
        self.assertNotEqual(pin1.hash, pin2.hash)

    def test_trailing_whitespace_normalized(self):
        # Trailing whitespace is stripped before hashing — both should match.
        pin1 = pin_prompt("line1  \nline2", label="a")
        pin2 = pin_prompt("line1\nline2", label="b")
        self.assertEqual(pin1.hash, pin2.hash)

    def test_crlf_normalized(self):
        pin1 = pin_prompt("line1\r\nline2", label="a")
        pin2 = pin_prompt("line1\nline2", label="b")
        self.assertEqual(pin1.hash, pin2.hash)

    def test_empty_prompt(self):
        pin = pin_prompt("", label="empty")
        self.assertEqual(pin.length, 0)
        self.assertTrue(pin.hash.startswith("sha256:"))

    def test_internal_whitespace_significant(self):
        # Whitespace *inside* a line is significant — it is real content drift.
        pin1 = pin_prompt("a  b", label="a")
        pin2 = pin_prompt("a b", label="b")
        self.assertNotEqual(pin1.hash, pin2.hash)


class VerifyPromptTests(unittest.TestCase):
    def test_verify_match(self):
        content = "You are a research agent."
        pin = pin_prompt(content, label="v1")
        result = verify_prompt(content, pin)
        self.assertTrue(result.ok)
        self.assertEqual(result.label, "v1")

    def test_verify_mismatch(self):
        content = "You are a research agent."
        pin = pin_prompt(content, label="v1")
        result = verify_prompt("You are a DIFFERENT agent.", pin)
        self.assertFalse(result.ok)

    def test_verify_length_mismatch_flag(self):
        content = "Short prompt."
        pin = pin_prompt(content, label="v1")
        result = verify_prompt(
            "Completely different and much longer prompt here.", pin
        )
        self.assertTrue(result.length_mismatch)

    def test_verify_same_length_no_mismatch_flag(self):
        content = "abc"
        pin = pin_prompt(content, label="v1")
        result = verify_prompt("abc", pin)
        self.assertFalse(result.length_mismatch)

    def test_verify_whitespace_drift_still_ok(self):
        # Trailing-whitespace-only changes must still verify as a match even
        # though the raw character length differs.
        pin = pin_prompt("line1\nline2", label="v1")
        result = verify_prompt("line1  \nline2", pin)
        self.assertTrue(result.ok)
        self.assertTrue(result.length_mismatch)

    def test_verify_result_str_ok(self):
        content = "Prompt."
        pin = pin_prompt(content, label="v1")
        result = verify_prompt(content, pin)
        self.assertIn("[OK]", str(result))

    def test_verify_result_str_fail(self):
        pin = pin_prompt("Old prompt.", label="v1")
        result = verify_prompt("New prompt.", pin)
        text = str(result)
        self.assertIn("[FAIL]", text)
        self.assertIn("drifted", text)
        self.assertIn(result.expected_hash, text)
        self.assertIn(result.actual_hash, text)

    def test_verify_result_is_dataclass(self):
        pin = pin_prompt("x", label="v1")
        result = verify_prompt("x", pin)
        self.assertIsInstance(result, VerifyResult)


class SaveLoadTests(unittest.TestCase):
    def test_save_load_roundtrip(self):
        pin = pin_prompt("You are a helpful assistant.", label="test-v1")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pin.json"
            pin.save(p)
            loaded = PromptPin.load(p)
            self.assertEqual(loaded.label, pin.label)
            self.assertEqual(loaded.hash, pin.hash)
            self.assertEqual(loaded.length, pin.length)
            self.assertEqual(loaded.pinned_at, pin.pinned_at)

    def test_save_creates_valid_json(self):
        pin = pin_prompt("content", label="test")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "pin.json"
            pin.save(p)
            data = json.loads(p.read_text())
            self.assertEqual(data["label"], "test")
            self.assertTrue(data["hash"].startswith("sha256:"))

    def test_save_creates_missing_parent_dirs(self):
        # Regression test: save() should create intermediate directories,
        # matching the documented usage `pin.save("pins/agent.json")`.
        pin = pin_prompt("content", label="test")
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "nested" / "deeper" / "pin.json"
            pin.save(p)
            self.assertTrue(p.exists())
            loaded = PromptPin.load(p)
            self.assertEqual(loaded.hash, pin.hash)

    def test_save_accepts_str_path(self):
        pin = pin_prompt("content", label="test")
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "pin.json")
            pin.save(p)  # str, not Path
            self.assertTrue(os.path.exists(p))

    def test_load_missing_file_raises(self):
        with self.assertRaises(PromptVersionError) as ctx:
            PromptPin.load("/tmp/__no_such_pin__.json")
        self.assertIn("not found", str(ctx.exception))

    def test_load_invalid_json_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "bad.json"
            p.write_text("not json")
            with self.assertRaises(PromptVersionError) as ctx:
                PromptPin.load(p)
            self.assertIn("invalid", str(ctx.exception))

    def test_load_missing_field_raises(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "partial.json"
            p.write_text('{"label": "x", "hash": "sha256:abc"}')
            with self.assertRaises(PromptVersionError) as ctx:
                PromptPin.load(p)
            self.assertIn("missing field", str(ctx.exception))


class MessageTests(unittest.TestCase):
    def test_pin_messages_system_only(self):
        messages = [
            {"role": "system", "content": "Be helpful."},
            {"role": "user", "content": "Hello"},
        ]
        pin = pin_messages(messages, label="v1")
        result = verify_messages(messages, pin)
        self.assertTrue(result.ok)

    def test_pin_messages_user_change_doesnt_break(self):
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
        self.assertTrue(result.ok)  # user message not pinned

    def test_pin_messages_system_change_detected(self):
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
        self.assertFalse(result.ok)

    def test_pin_messages_anthropic_blocks(self):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "Be helpful."}]},
        ]
        pin = pin_messages(messages, label="v1")
        result = verify_messages(messages, pin)
        self.assertTrue(result.ok)

    def test_pin_messages_custom_roles(self):
        messages = [
            {"role": "system", "content": "sys"},
            {"role": "developer", "content": "dev rules"},
            {"role": "user", "content": "hi"},
        ]
        pin = pin_messages(messages, label="v1", roles=["system", "developer"])
        # Changing the developer message should be detected.
        modified = [
            {"role": "system", "content": "sys"},
            {"role": "developer", "content": "DIFFERENT dev rules"},
            {"role": "user", "content": "hi"},
        ]
        result = verify_messages(modified, pin, roles=["system", "developer"])
        self.assertFalse(result.ok)

    def test_pin_messages_no_matching_role(self):
        # No messages match the requested role -> hashes the empty string,
        # and an identical (empty) selection verifies as a match.
        messages = [{"role": "user", "content": "hi"}]
        pin = pin_messages(messages, label="v1")
        result = verify_messages(messages, pin)
        self.assertTrue(result.ok)

    def test_pin_messages_anthropic_blocks_change_detected(self):
        messages = [
            {"role": "system", "content": [{"type": "text", "text": "Be helpful."}]},
        ]
        pin = pin_messages(messages, label="v1")
        changed = [
            {"role": "system", "content": [{"type": "text", "text": "Be terse."}]},
        ]
        result = verify_messages(changed, pin)
        self.assertFalse(result.ok)


class CliTests(unittest.TestCase):
    """Exercise the command-line entry point via main(argv)."""

    def _run(self, argv, stdin=None):
        """Run the CLI, capturing stdout/stderr and the exit code."""
        import contextlib
        import io

        from prompt_version_pin.__main__ import main

        out, err = io.StringIO(), io.StringIO()
        code = 0
        old_stdin = sys.stdin
        if stdin is not None:
            sys.stdin = io.StringIO(stdin)
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                try:
                    main(argv)
                except SystemExit as e:
                    code = e.code if isinstance(e.code, int) else 1
        finally:
            sys.stdin = old_stdin
        return code, out.getvalue(), err.getvalue()

    def test_cli_pin_to_stdout(self):
        code, out, _ = self._run(["pin", "Be helpful.", "--label", "agent"])
        self.assertEqual(code, 0)
        data = json.loads(out)
        self.assertEqual(data["label"], "agent")
        self.assertTrue(data["hash"].startswith("sha256:"))

    def test_cli_pin_to_file_creates_parents(self):
        with tempfile.TemporaryDirectory() as d:
            target = os.path.join(d, "pins", "agent.json")
            code, out, _ = self._run(
                ["pin", "Be helpful.", "--label", "agent", "-o", target]
            )
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(target))
            self.assertIn("Pin written", out)

    def test_cli_verify_match(self):
        with tempfile.TemporaryDirectory() as d:
            pin_file = os.path.join(d, "agent.json")
            self._run(["pin", "Be helpful.", "--label", "agent", "-o", pin_file])
            code, out, _ = self._run(["verify", "Be helpful.", pin_file])
            self.assertEqual(code, 0)
            self.assertIn("[OK]", out)

    def test_cli_verify_drift_exit_1(self):
        with tempfile.TemporaryDirectory() as d:
            pin_file = os.path.join(d, "agent.json")
            self._run(["pin", "Be helpful.", "--label", "agent", "-o", pin_file])
            code, out, _ = self._run(["verify", "Be terse.", pin_file])
            self.assertEqual(code, 1)
            self.assertIn("[FAIL]", out)

    def test_cli_verify_missing_pin_file_exit_1(self):
        code, _, err = self._run(
            ["verify", "Be helpful.", "/tmp/__no_such_pin_cli__.json"]
        )
        self.assertEqual(code, 1)
        self.assertIn("not found", err)

    def test_cli_pin_from_stdin(self):
        code, out, _ = self._run(
            ["pin", "-", "--label", "agent"], stdin="Be helpful."
        )
        self.assertEqual(code, 0)
        data = json.loads(out)
        # Hash must match a directly-pinned prompt of the same content.
        self.assertEqual(data["hash"], pin_prompt("Be helpful.", label="x").hash)

    def test_cli_no_command_prints_help(self):
        code, out, _ = self._run([])
        self.assertEqual(code, 0)
        self.assertIn("usage", out.lower())


if __name__ == "__main__":
    unittest.main()
