"""CLI for prompt-version-pin.

Commands:
    pin   CONTENT --label LABEL [-o FILE]   create a pin
    verify CONTENT PIN_FILE                  verify content against a pin
"""

from __future__ import annotations

import sys


def main(argv: list[str] | None = None) -> None:
    import argparse

    parser = argparse.ArgumentParser(
        prog="prompt-version-pin",
        description="Hash-pin a system prompt and detect drift.",
    )
    sub = parser.add_subparsers(dest="cmd")

    p_pin = sub.add_parser("pin", help="Create a pin for a prompt string.")
    p_pin.add_argument("content", help="Prompt text (or '-' to read from stdin)")
    p_pin.add_argument("--label", required=True, help="Human-readable pin label")
    p_pin.add_argument("-o", "--output", help="Write pin JSON to FILE (stdout if omitted)")

    p_verify = sub.add_parser("verify", help="Verify content against a pin file.")
    p_verify.add_argument("content", help="Prompt text (or '-' to read from stdin)")
    p_verify.add_argument("pin_file", help="Pin JSON file to verify against")

    args = parser.parse_args(argv)

    if args.cmd is None:
        parser.print_help()
        sys.exit(0)

    from . import PromptVersionError, pin_prompt, verify_prompt
    from .core import PromptPin

    content = args.content
    if content == "-":
        content = sys.stdin.read()

    if args.cmd == "pin":
        pin = pin_prompt(content, label=args.label)
        import json
        from dataclasses import asdict
        out = json.dumps(asdict(pin), indent=2)
        if args.output:
            from pathlib import Path
            out_path = Path(args.output)
            if out_path.parent != Path(""):
                out_path.parent.mkdir(parents=True, exist_ok=True)
            out_path.write_text(out, encoding="utf-8")
            print(f"Pin written to {args.output}")
            print(f"  label: {pin.label}")
            print(f"  hash:  {pin.hash}")
        else:
            print(out)

    elif args.cmd == "verify":
        try:
            pin = PromptPin.load(args.pin_file)
        except PromptVersionError as e:
            print(f"prompt-version-pin: {e}", file=sys.stderr)
            sys.exit(1)
        result = verify_prompt(content, pin)
        print(result)
        sys.exit(0 if result.ok else 1)


if __name__ == "__main__":
    main()
