"""Runner for plain ReAct on tau2-bench."""

import os
import sys

# Allow direct script execution: `python runners/run_react_tau2.py ...`
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from benchmarks.tau2.runner import run_react_tau2_mode
from benchmarks.tau2.setup import Tau2SetupError
from runners._runner_common import build_cli


def main() -> None:
    parser = build_cli(
        description="Run plain ReAct on tau2-bench",
        default_config="configs/oss20b/react_tau2_all.yaml",
        allow_retry_parse_errors=True,
    )
    args = parser.parse_args()

    try:
        run_react_tau2_mode(
            config_path=args.config,
            n_tasks_override=args.n_tasks,
            trace_filename=args.trace_filename,
            concurrency=args.concurrency,
            resume_existing=args.resume_existing,
            retry_parse_errors=args.retry_parse_errors,
            progress_every=args.progress_every,
        )
    except Tau2SetupError as exc:
        raise SystemExit(str(exc)) from exc


if __name__ == "__main__":
    main()
