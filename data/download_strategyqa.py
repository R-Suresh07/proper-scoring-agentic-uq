"""Download StrategyQA once into repo-local storage."""

import argparse

import yaml

from data.strategyqa import materialize_strategyqa_local


def main() -> None:
    parser = argparse.ArgumentParser(description="Materialize StrategyQA locally")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/react_strategyqa.yaml",
        help="Path to config YAML",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite local JSONL",
    )
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    local_path = materialize_strategyqa_local(config, force=args.force)
    print(f"StrategyQA local dataset ready at: {local_path}")


if __name__ == "__main__":
    main()
