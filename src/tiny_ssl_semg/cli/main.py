"""CLI entry point for tiny-ssl-semg experiments."""

from __future__ import annotations

import argparse

from ..config.load import load_config
from ..data import download as download_mod
from ..utils.io import read_yaml
from ..utils.logging import configure_logging, get_logger

LOGGER = get_logger(__name__)


def download(cfg: dict) -> None:
    dataset_cfg = cfg.get("dataset") or {}
    source = str(dataset_cfg.get("source", dataset_cfg.get("name", ""))).lower()
    if source == "fixture":
        LOGGER.info("Skipping download for fixture dataset.")
        return
    download_mod.download_db2(cfg)


def prepare(cfg: dict) -> None:
    raise NotImplementedError


def split(cfg: dict) -> None:
    raise NotImplementedError


def train(cfg: dict) -> None:
    raise NotImplementedError


def eval(cfg: dict) -> None:
    raise NotImplementedError


def report(cfg: dict) -> None:
    raise NotImplementedError


def size(cfg: dict) -> None:
    raise NotImplementedError


def run_pipeline(cfg: dict) -> None:
    prepare(cfg)
    split(cfg)
    train(cfg)
    eval(cfg)
    report(cfg)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="sslemg",
        description="CLI for the sEMG SSL experiment pipeline",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_config_arg(subparser: argparse.ArgumentParser) -> None:
        subparser.add_argument(
            "-c",
            "--config",
            required=True,
            help="Path to YAML config",
        )
        subparser.add_argument(
            "--profile",
            default=None,
            help="Profile name or path (e.g. smoke)",
        )

    download_parser = subparsers.add_parser("download", help="Download raw dataset")
    add_config_arg(download_parser)

    prepare_parser = subparsers.add_parser("prepare", help="Prepare raw data")
    add_config_arg(prepare_parser)

    splits_parser = subparsers.add_parser("splits", help="Generate protocol splits")
    add_config_arg(splits_parser)

    train_parser = subparsers.add_parser("train", help="Train models")
    add_config_arg(train_parser)

    eval_parser = subparsers.add_parser("eval", help="Evaluate models")
    add_config_arg(eval_parser)

    report_parser = subparsers.add_parser("report", help="Generate reports")
    add_config_arg(report_parser)

    size_parser = subparsers.add_parser(
        "size", help="Benchmark + probe + size resources into sizing.json"
    )
    add_config_arg(size_parser)

    run_parser = subparsers.add_parser(
        "run",
        help="Run full pipeline (prepare -> split -> train -> eval -> report)",
    )
    add_config_arg(run_parser)

    return parser


def main(argv: list[str] | None = None) -> None:
    configure_logging()
    parser = build_parser()
    args = parser.parse_args(argv)
    overrides = [read_yaml(path) or {} for path in args.overrides]
    cfg = load_config(args.config, profile=args.profile, overrides=overrides)

    if args.command == "download":
        download(cfg)
    elif args.command == "prepare":
        prepare(cfg)
    elif args.command == "splits":
        split(cfg)
    elif args.command == "train":
        train(cfg)
    elif args.command == "eval":
        eval(cfg)
    elif args.command == "report":
        report(cfg)
    elif args.command == "size":
        size(cfg)
    elif args.command == "run":
        run_pipeline(cfg, max_jobs=args.max_jobs)
    else:
        raise SystemExit(f"Unknown command: {args.command}")


if __name__ == "__main__":
    main()
