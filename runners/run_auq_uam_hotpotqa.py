"""Runner for AUQ-UAM HotpotQA."""

from runners._runner_common import build_cli, run_mode


def main() -> None:
    parser = build_cli(
        description="Run AUQ-UAM on HotpotQA",
        default_config="configs/gemma4-31b/auq_uam_hotpotqa_dev_fullwiki_2000.yaml",
        allow_retry_parse_errors=True,
    )
    args = parser.parse_args()
    run_mode(
        mode="auq_uam",
        config_path=args.config,
        n_tasks_override=args.n_tasks,
        trace_filename=args.trace_filename,
        concurrency=args.concurrency,
        resume_existing=args.resume_existing,
        retry_parse_errors=args.retry_parse_errors,
        progress_every=args.progress_every,
    )


if __name__ == "__main__":
    main()

