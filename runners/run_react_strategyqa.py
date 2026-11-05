"""Runner for react_logits StrategyQA."""

from runners._runner_common import build_cli, run_mode


def main() -> None:
    parser = build_cli(
        description="Run react_logits on StrategyQA",
        default_config="configs/oss20b/react_strategyqa.yaml",
        allow_retry_parse_errors=True,
    )
    args = parser.parse_args()
    run_mode(
        mode="react_logits",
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
