"""Command-line validation for typed Wall-X configuration files."""
from __future__ import annotations

import argparse
import json
import sys

import yaml

from .loader import ConfigValidationError, dump_config, load_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="wallx")
    commands = parser.add_subparsers(dest="command", required=True)
    config = commands.add_parser("config", help="Configuration utilities")
    config_commands = config.add_subparsers(dest="config_command", required=True)
    validate = config_commands.add_parser(
        "validate", help="Validate a training YAML without initializing training"
    )
    validate.add_argument("config", help="Path to the training YAML")
    validate.add_argument(
        "--unknown-fields",
        choices=("error", "warn"),
        default="error",
        help="Use 'warn' only to inventory legacy fields during migration",
    )
    validate.add_argument(
        "--dump-effective",
        action="store_true",
        help="Print the resolved config after defaults and alias normalization",
    )
    validate.add_argument(
        "--format", choices=("text", "json"), default="text", help="Output format"
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cfg = load_config(args.config, unknown_fields=args.unknown_fields)
    except (ConfigValidationError, ValueError, FileNotFoundError, yaml.YAMLError) as exc:
        print(str(exc), file=sys.stderr)
        return 2

    effective = dump_config(cfg)
    if args.format == "json":
        result = {
            "valid": True,
            "config": args.config,
            "model_type": cfg.model_type,
            "dataset_type": cfg.data.dataset_type,
            "unknown_fields": args.unknown_fields,
        }
        if args.dump_effective:
            result["effective_config"] = effective
        print(json.dumps(result, indent=2, sort_keys=True))
    else:
        print(
            f"OK: {args.config}\n"
            f"model_type={cfg.model_type}\n"
            f"dataset_type={cfg.data.dataset_type}\n"
            f"unknown_fields={args.unknown_fields}"
        )
        if args.dump_effective:
            print("--- effective config ---")
            print(yaml.safe_dump(effective, sort_keys=False), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
