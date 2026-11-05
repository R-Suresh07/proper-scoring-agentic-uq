# Agentic-UQ

Agentic uncertainty quantification experiments for:
- StrategyQA (Wikipedia tool-use)
- HotpotQA dev/fullwiki (multi-hop Wikipedia tool-use)
- TAU2 benchmark domains (airline, retail, telecom)
- ALFWorld valid_unseen split (text-only ReAct + AUQ-UAM benchmark)
- WebShop fixed test-500 subset (AUQ-UAM benchmark)

This repo is set up to run with `uv` (no manual venv activation needed).

## Prerequisites

- `uv` installed
- Python 3.12 available locally (recommended and pinned via `.python-version`)
- OpenRouter API key

## Setup (uv)

1. Install project dependencies:

```bash
uv sync --python 3.12
```

2. Create `.env` in repo root:

```bash
OPENROUTER_API_KEY=your_key_here
TAU2_DATA_DIR=./tau2-bench/data
```

3. TAU2-only setup (required for `react-tau2` / `auq-tau2`):

Clone `tau2-bench` inside this repo (so it lives at `./tau2-bench`):

```bash
git clone https://github.com/sierra-research/tau2-bench.git tau2-bench
```

Then install it with gym support into this repo env:

```bash
uv pip install --python .venv/bin/python -e './tau2-bench[gym]'
```

Alternative (no local clone):

```bash
uv pip install --python .venv/bin/python 'tau2[gym] @ git+https://github.com/sierra-research/tau2-bench'
```

If your path is different from the example above, update `TAU2_DATA_DIR` accordingly.

4. ALFWorld-only setup (required for `react-alfworld` / `auq-alfworld`):

Install text-only ALFWorld (no THOR / visual stack):

```bash
uv pip install --python .venv/bin/python alfworld
```

Download ALFWorld data (includes `valid_unseen`):

```bash
uv run alfworld-download
```

Optional (custom data dir):

```bash
ALFWORLD_DATA=/path/to/alfworld-data uv run alfworld-download
```

GitHub source reference: <https://github.com/alfworld/alfworld>

5. WebShop-only setup (required for `auq-webshop`):

Clone WebShop into repo root:

```bash
git clone https://github.com/princeton-nlp/WebShop.git webshop
```

Use a Python 3.10 environment for WebShop (matches upstream expectations), then run upstream setup:

```bash
# example: conda create -n webshop python=3.10 && conda activate webshop
cd webshop
./setup.sh -d all
```

Run WebShop benchmark commands from the same activated `webshop` conda env.
If WebShop is cloned at repo root (`./webshop`), runner now auto-detects `WEBSHOP_ROOT`
and Java (`JAVA_HOME` / `JVM_PATH`) from `CONDA_PREFIX`, so manual exports are not needed.

## StrategyQA Local Elasticsearch Setup (Recommended)

If Wikipedia API calls are hitting 429s, use local Elasticsearch retrieval for `Search[...]`.

1. Start Elasticsearch 7.x locally (Docker):

```bash
docker run -d \
  --name strategyqa-es \
  -p 9200:9200 \
  -e "discovery.type=single-node" \
  -e "xpack.security.enabled=false" \
  docker.elastic.co/elasticsearch/elasticsearch:7.17.22
```

2. Confirm ES is up:

```bash
curl http://localhost:9200
```

3. Index the StrategyQA paragraph corpus (JSONL or JSONL.GZ):

```bash
uv run index-strategyqa-es \
  corpus-enwiki-20200511-cirrussearch-parasv2.jsonl \
  strategyqa-wiki \
  --es-url http://localhost:9200 \
  --recreate
```

4. Smoke-test retrieval:

```bash
uv run search-strategyqa-es "llama gestation period" --top-k 3
```

All `configs/*/*strategyqa.yaml` and `configs/*/*hotpotqa*.yaml` files are preconfigured with:
- `search.backend: strategyqa_local_es`
- `strategyqa_es.url: http://localhost:9200`
- `strategyqa_es.index: strategyqa-wiki`

## Run Commands

All commands below use `uv run` entrypoints defined in `pyproject.toml`.

### StrategyQA

React:

```bash
uv run react-strategyqa \
  --config configs/gemma4-31b/react_strategyqa.yaml \
  --concurrency 1
```

AUQ-UAM:

```bash
uv run auq-strategyqa \
  --config configs/gemma4-31b/auq_uam_strategyqa.yaml \
  --concurrency 1
```

Retry parse-error rows in-place (no append):

```bash
uv run auq-strategyqa \
  --config configs/gemma4-31b/auq_uam_strategyqa.yaml \
  --retry_parse_errors \
  --concurrency 3
```

### HotpotQA

React (dev/fullwiki validation, 2,000 sampled, seed=42):

```bash
uv run react-hotpotqa \
  --config configs/gemma4-31b/react_hotpotqa_dev_fullwiki_2000.yaml \
  --concurrency 1
```

AUQ-UAM (dev/fullwiki validation, 2,000 sampled, seed=42):

```bash
uv run auq-hotpotqa \
  --config configs/gemma4-31b/auq_uam_hotpotqa_dev_fullwiki_2000.yaml \
  --concurrency 1
```

Retry parse-error rows in-place (no append):

```bash
uv run auq-hotpotqa \
  --config configs/gemma4-31b/auq_uam_hotpotqa_dev_fullwiki_2000.yaml \
  --retry_parse_errors \
  --concurrency 3
```

### TAU2

React:

```bash
uv run react-tau2 \
  --config configs/gemma4-31b/react_tau2_all.yaml \
  --concurrency 1
```

AUQ-UAM:

```bash
uv run auq-tau2 \
  --config configs/gemma4-31b/auq_uam_tau2_all.yaml \
  --concurrency 1
```

Retry parse-error rows in-place (no append):

```bash
uv run auq-tau2 \
  --config configs/gemma4-31b/auq_uam_tau2_all.yaml \
  --retry_parse_errors \
  --concurrency 3
```

### ALFWorld

React (valid_unseen, text mode):

```bash
uv run react-alfworld \
  --config configs/gemma4-31b/react_alfworld_valid_unseen.yaml \
  --concurrency 1
```

AUQ-UAM (valid_unseen, text mode):

```bash
uv run auq-alfworld \
  --config configs/gemma4-31b/auq_uam_alfworld_valid_unseen.yaml \
  --concurrency 1
```

### WebShop

AUQ-UAM (fixed test-500 subset, max 15 steps):

```bash
python runners/run_auq_uam_webshop.py \
  --config configs/gemma4-31b/auq_uam_webshop_test_500.yaml \
  --concurrency 1
```

TAU2 split selection is controlled in config (`dataset.task_split_name`, default: `base`).

TAU2 task count control options:
- Global cap (existing behavior): `dataset.n_tasks: <int>` (equal-domain stratified split).
- Per-domain caps (new): `dataset.n_airline`, `dataset.n_retail`, `dataset.n_telecom`.
  - Example for 30 total with equal domains: set each to `10`.
  - Example for 60 total with equal domains: set each to `20`.
  - Example for 90 total with equal domains: set each to `30`.
  - If per-domain caps are set, they take precedence over `dataset.n_tasks` (unless CLI `--n_tasks` is provided).
  - `--n_tasks` still overrides config and uses equal-domain allocation.
  - Global caps (current local `base` split): `airline=50`, `retail=114`, `telecom=114`.
  - Per-domain requests above available tasks are clipped to each domain cap.
  - These caps depend on `dataset.task_split_name` and Tau2 data version.

## Common CLI Flags

- `--config <path>`: YAML config file
- `--n_tasks <int>`: cap how many tasks to run (`0` means use config behavior)
- `--concurrency <int>`: worker count
- `--trace_filename <name.jsonl>`: override output filename
- `--resume_existing`: skip task IDs already present in existing trace
- `--retry_parse_errors`: rerun only `stop_reason=parse_error` task IDs from existing trace and rewrite those rows in-place (StrategyQA/HotpotQA/TAU2 runners; cannot combine with `--resume_existing`)
- `--progress_every <int>`: progress print interval
- `react-tau2` / `auq-tau2`: always run mixed-domain Tau2 (`airline+retail+telecom`) with equal-weighted stratified sampling
- `react-alfworld` / `auq-alfworld`: run ALFWorld `valid_unseen` split only (text mode)
- `auq-webshop`: run WebShop fixed test-500 subset only (goal indices `0..499`)
- `react-hotpotqa` / `auq-hotpotqa`: run HotpotQA `fullwiki/validation` with sampled IDs from config

## Outputs

Traces and meta summaries are written under `output.trace_dir` configured in each YAML, typically:

- `outputs/traces/<model>/<trace_filename>.jsonl`
- `outputs/traces/<model>/<trace_filename>.meta.json`

Tau2 run meta includes `stop_reason_counts` and explicit counters (`parse_error_count`, `tool_error_count`, `action_error_count`, `episode_exception_count`, `max_steps_count`) so failed episodes are distinguishable from successful `benchmark_terminated` episodes.

ALFWorld run meta includes `stop_reason_counts` plus explicit `parse_error_count`, `action_error_count`, `episode_exception_count`, `env_terminated_count`, and `max_steps_count`.

## Troubleshooting

- `zsh: command not found: python`
  - Use `uv run ...` commands above instead of invoking `python` directly.

- TAU2 setup error from `benchmarks/tau2/setup.py`
  - Ensure Python 3.12 is being used (`uv run python -V`)
  - Ensure tau2 is installed in this repo env with gym extra:
    `uv pip install --python .venv/bin/python -e './tau2-bench[gym]'`

- ALFWorld setup error from `benchmarks/alfworld/setup.py`
  - Install text-only ALFWorld: `uv pip install --python .venv/bin/python alfworld`
  - Download data: `uv run alfworld-download`
  - If using a custom path, set `ALFWORLD_DATA` before running.

- WebShop setup error from `benchmarks/webshop/setup.py`
  - Use Python 3.10 for WebShop dependencies
  - Run WebShop setup (`./setup.sh -d all`) to populate data and search indexes
  - If not installed, set `WEBSHOP_ROOT=/path/to/webshop`

- OpenRouter 429 / rate-limit failures
  - Retry later, reduce concurrency, or change provider/model config.

- StrategyQA local ES search errors
  - Confirm Elasticsearch is running on the configured URL (default `http://localhost:9200`)
  - Confirm the index exists and is populated:
    `curl http://localhost:9200/strategyqa-wiki/_count`
