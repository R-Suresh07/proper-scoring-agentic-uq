"""Runner for AUQ-UAM on ALFWorld text benchmark."""

import os
import sys

# Allow direct script execution: `python runners/run_auq_uam_alfworld.py ...`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.alfworld.runner import run_auq_uam_alfworld_mode
from benchmarks.alfworld.setup import AlfworldSetupError
from runners._runner_common import build_cli


def main() -> None:
    parser = build_cli(
        description="Run AUQ-UAM on ALFWorld valid_unseen (text mode)",
        default_config="configs/oss20b/auq_uam_alfworld_valid_unseen.yaml",
    )
    args = parser.parse_args()

    try:
        run_auq_uam_alfworld_mode(
            config_path=args.config,
            n_tasks_override=args.n_tasks,
            trace_filename=args.trace_filename,
            concurrency=args.concurrency,
            resume_existing=args.resume_existing,
            progress_every=args.progress_every,
        )
    except AlfworldSetupError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
