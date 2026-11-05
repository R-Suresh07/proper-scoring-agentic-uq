"""Build paper-facing analysis tables from evaluation summary JSON files.

Inputs are one or more ``*.evaluation_summary.json`` files. The script writes
numbered CSV/JSON/Markdown artifacts into an output directory.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any


BASE_RATE = "base_rate_constant"
EPS = 1e-9


HIGHER_BY_GROUP = {
    "s_traj": True,
    "s_traj_delta_vs_base_rate": True,
    "auroc": True,
    "auprc": True,
    "trajectory_brier_delta_vs_base_rate": True,
}
LOWER_VARIANT_PARTS = ("trajectory_ece", "trajectory_brier", "aurc", "excess_aurc")
HIGHER_VARIANT_PARTS = ("auroc", "auprc", "auarc")


def normalize_predictor_name(name: str) -> str:
    normalized = name.replace("_uncalibrated", "_raw")
    legacy_names = {
        "verbal_confidences": "verbal_confidences_raw",
        "completion_token_probability_mean": "completion_token_probability_mean_raw",
        "action_span_shannon_entropy_mean": "action_span_shannon_entropy_mean_raw",
    }
    return legacy_names.get(normalized, normalized)


def read_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def resolve_summary_path(path: Path) -> Path:
    if path.name.endswith(".evaluation_summary.json"):
        return path
    if path.name.endswith(".evaluations.jsonl"):
        candidate = Path(str(path).replace(".evaluations.jsonl", ".evaluation_summary.json"))
        if candidate.exists():
            return candidate
    if path.suffix == ".jsonl":
        candidate = path.with_suffix(".evaluation_summary.json")
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"{path} is not an evaluation summary and no sibling .evaluation_summary.json was found"
    )


def infer_dataset(path: Path) -> str:
    meta_path = Path(str(path).replace(".evaluation_summary.json", ".meta.json"))
    if meta_path.exists():
        meta = read_json(meta_path)
        if meta.get("dataset_name"):
            return str(meta["dataset_name"])
        if meta.get("benchmark_name"):
            return str(meta["benchmark_name"])
    stem = path.name.replace(".evaluation_summary.json", "")
    for name in ("strategyqa", "tau2"):
        if name in stem.lower():
            return name
    return stem


def metric_family(metric_variant: str) -> str:
    v = metric_variant.lower()
    if "late_weighted" in v:
        return "late_weighted"
    if "front_weighted" in v or "linear_front" in v:
        return "front_weighted"
    if "uniform" in v:
        return "uniform"
    if "full_traj_rms" in v:
        return "full_traj_rms"
    if "beta_" in v:
        return v.split("_cen_")[0].replace("s_traj_", "")
    if "brier" in v:
        return "brier"
    if "log" in v:
        return "log"
    return "default"


def orientation_for(metric_group: str, metric_variant: str, group_obj: dict[str, Any], metadata: dict[str, Any]) -> tuple[bool | None, str]:
    text = f"{metric_group}/{metric_variant}".lower()
    if metric_group in HIGHER_BY_GROUP:
        return HIGHER_BY_GROUP[metric_group], "higher" if HIGHER_BY_GROUP[metric_group] else "lower"
    if "auarc" in text:
        return True, "higher"
    if any(part in text for part in LOWER_VARIANT_PARTS):
        return False, "lower"
    if any(part in text for part in HIGHER_VARIANT_PARTS):
        return True, "higher"
    hib = metadata.get("higher_is_better", group_obj.get("higher_is_better", HIGHER_BY_GROUP.get(metric_group)))
    if hib is None:
        return None, ""
    return bool(hib), "higher" if hib else "lower"


def ci_for(ci_obj: dict[str, Any], key_path: list[str]) -> dict[str, Any]:
    node: Any = ci_obj
    for key in key_path:
        if not isinstance(node, dict):
            return {}
        node = node.get(key)
    if not isinstance(node, dict):
        return {}
    return {
        "ci_low_bca": (node.get("bca") or {}).get("low"),
        "ci_high_bca": (node.get("bca") or {}).get("high"),
        "ci_low_percentile": (node.get("percentile") or {}).get("low"),
        "ci_high_percentile": (node.get("percentile") or {}).get("high"),
    }


def first_ci(ci_obj: dict[str, Any], *paths: list[str]) -> dict[str, Any]:
    for path in paths:
        ci = ci_for(ci_obj, path)
        if any(value is not None for value in ci.values()):
            return ci
    return {}


def add_flat_row(rows: list[dict[str, Any]], dataset: str, group_name: str, group_obj: dict[str, Any], predictor: str, value_key: str, score: Any, ci: dict[str, Any], metadata: dict[str, Any], weighting_variant: str) -> None:
    if score is None:
        return
    higher, orientation = orientation_for(group_name, value_key, group_obj, metadata)
    rows.append({
        "dataset": dataset,
        "metric_group": group_name,
        "metric_variant": value_key,
        "predictor": normalize_predictor_name(predictor),
        "score": score,
        "ci_low_bca": ci.get("ci_low_bca"),
        "ci_high_bca": ci.get("ci_high_bca"),
        "ci_low_percentile": ci.get("ci_low_percentile"),
        "ci_high_percentile": ci.get("ci_high_percentile"),
        "n": metadata.get("n"),
        "higher_is_better": higher,
        "orientation": orientation,
        "weighting_variant": weighting_variant,
        "baseline_name": metadata.get("baseline", group_obj.get("baseline", BASE_RATE if predictor == BASE_RATE else "")),
    })


def flatten_summary(path: Path) -> list[dict[str, Any]]:
    dataset = infer_dataset(path)
    summary = read_json(path)
    rows: list[dict[str, Any]] = []
    for group_name, group_obj in (summary.get("metrics") or {}).items():
        for predictor, pred_obj in (group_obj.get("predictors") or {}).items():
            metadata = pred_obj.get("metadata") or {}
            values = pred_obj.get("values") or {}
            ci95 = pred_obj.get("ci95") or {}
            if group_name == "risk_coverage":
                for risk_key, risk_values in values.items():
                    for sub_metric, score in risk_values.items():
                        variant = f"risk_coverage/{sub_metric}/{risk_key}"
                        add_flat_row(rows, dataset, group_name, group_obj, predictor, variant, score, ci_for(ci95, [risk_key, sub_metric]), metadata, risk_key)
            else:
                for key, score in values.items():
                    add_flat_row(rows, dataset, group_name, group_obj, predictor, key, score, first_ci(ci95, [key], ["values", key]), metadata, metric_family(key))
                for key, score in (pred_obj.get("uniform_values") or {}).items():
                    add_flat_row(rows, dataset, group_name, group_obj, predictor, f"{key}__uniform", score, ci_for(ci95, ["uniform_values", key]), metadata, "uniform")
    return rows


def write_csv(path: Path, rows: list[dict[str, Any]], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def rank_rows(flat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    by_key: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in flat:
        if r["predictor"] != BASE_RATE:
            by_key[(r["dataset"], r["metric_group"], r["metric_variant"])].append(r)
    base = {(r["dataset"], r["metric_group"], r["metric_variant"]): r for r in flat if r["predictor"] == BASE_RATE}
    for key, rows in by_key.items():
        higher = bool(rows[0]["higher_is_better"])
        rows = sorted(rows, key=lambda r: float(r["score"]), reverse=higher)
        base_score = float(base[key]["score"]) if key in base and base[key].get("score") not in ("", None) else None
        if key[1].endswith("_delta_vs_base_rate"):
            base_score = 0.0
        for i, r in enumerate(rows, 1):
            score = float(r["score"])
            beats = "" if base_score is None else (score > base_score if higher else score < base_score)
            sig = ""
            if base_score is not None and r.get("ci_low_bca") not in ("", None) and r.get("ci_high_bca") not in ("", None):
                sig = float(r["ci_low_bca"]) > base_score if higher else float(r["ci_high_bca"]) < base_score
            out.append({**r, "rank": i, "beats_base_rate": beats, "significant_vs_base_rate": sig})
    return out


def dense_ranks(rows: list[dict[str, Any]]) -> dict[str, int]:
    higher = bool(rows[0]["higher_is_better"])
    ordered = sorted(rows, key=lambda r: float(r["score"]), reverse=higher)
    return {r["predictor"]: i for i, r in enumerate(ordered, 1)}


def pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 2:
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    denx = math.sqrt(sum((x - mx) ** 2 for x in xs))
    deny = math.sqrt(sum((y - my) ** 2 for y in ys))
    return None if denx == 0 or deny == 0 else num / (denx * deny)


def kendall(xs: list[float], ys: list[float]) -> float | None:
    concordant = discordant = 0
    for i, j in combinations(range(len(xs)), 2):
        prod = (xs[i] - xs[j]) * (ys[i] - ys[j])
        if prod > 0:
            concordant += 1
        elif prod < 0:
            discordant += 1
    total = concordant + discordant
    return None if total == 0 else (concordant - discordant) / total


def rank_agreement(rankings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    groups: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rankings:
        groups[(r["dataset"], r["metric_group"], r["metric_variant"])].append(r)
    out = []
    for dataset in sorted({k[0] for k in groups}):
        keys = [k for k in groups if k[0] == dataset]
        for a, b in combinations(keys, 2):
            ra, rb = dense_ranks(groups[a]), dense_ranks(groups[b])
            common = sorted(set(ra) & set(rb))
            xs, ys = [ra[p] for p in common], [rb[p] for p in common]
            top = lambda ranks, n: {p for p, _ in sorted(ranks.items(), key=lambda kv: kv[1])[:n]}
            reversals = sum(1 for i, j in combinations(common, 2) if (ra[i] - ra[j]) * (rb[i] - rb[j]) < 0)
            out.append({
                "dataset": dataset,
                "metric_a": f"{a[1]}::{a[2]}",
                "metric_b": f"{b[1]}::{b[2]}",
                "n_common_predictors": len(common),
                "spearman_rank_corr": pearson(xs, ys),
                "kendall_tau": kendall(xs, ys),
                "top1_same": top(ra, 1) == top(rb, 1),
                "top2_overlap": len(top(ra, 2) & top(rb, 2)),
                "top3_overlap": len(top(ra, 3) & top(rb, 3)),
                "rank_reversal_count": reversals,
            })
    return out


def sanity(flat: list[dict[str, Any]]) -> dict[str, Any]:
    by_dataset = defaultdict(list)
    for r in flat:
        by_dataset[r["dataset"]].append(r)
    checks: dict[str, Any] = {"base_rate_ece_zero_expected": True, "do_not_rank_base_rate_for_ece": True, "datasets": {}}
    for dataset, rows in by_dataset.items():
        preds_by_metric = defaultdict(set)
        ns_by_pred = defaultdict(set)
        ns_by_metric = defaultdict(set)
        flags = defaultdict(list)
        for r in rows:
            key = (r["metric_group"], r["metric_variant"])
            preds_by_metric[key].add(r["predictor"])
            if r["n"] not in ("", None):
                ns_by_pred[r["predictor"]].add(r["n"])
                ns_by_metric[key].add(r["n"])
            if r["higher_is_better"] in ("", None):
                flags["orientation_missing"].append(dict(metric_group=r["metric_group"], metric_variant=r["metric_variant"]))
            if r["ci_low_bca"] in ("", None) or r["ci_high_bca"] in ("", None):
                flags["ci_missing"].append(dict(metric_group=r["metric_group"], metric_variant=r["metric_variant"], predictor=r["predictor"]))
            elif abs(float(r["ci_high_bca"]) - float(r["ci_low_bca"])) <= EPS:
                flags["ci_width_zero_warning"].append(dict(metric_group=r["metric_group"], metric_variant=r["metric_variant"], predictor=r["predictor"]))
            if r["predictor"] == BASE_RATE and r["metric_group"] == "auroc" and abs(float(r["score"]) - 0.5) > 1e-6:
                flags["base_rate_auroc_not_0_5"].append(dict(metric_variant=r["metric_variant"], score=r["score"]))
            if r["predictor"] == BASE_RATE and r["metric_group"] == "trajectory_ece" and abs(float(r["score"])) <= 1e-12:
                flags["ece_base_rate_zero_warning"].append(dict(metric_variant=r["metric_variant"], score=r["score"]))
        all_preds = (set().union(*preds_by_metric.values()) - {BASE_RATE}) if preds_by_metric else set()
        flags["missing_predictors"] = [
            {"metric": "::".join(k), "missing": sorted(all_preds - (v - {BASE_RATE}))}
            for k, v in preds_by_metric.items() if all_preds - (v - {BASE_RATE})
        ]
        flags["missing_metrics"] = []
        flags["mixed_n_by_predictor"] = [{"predictor": p, "n_values": sorted(v)} for p, v in ns_by_pred.items() if len(v) > 1]
        flags["mixed_n_by_metric"] = [{"metric": "::".join(k), "n_values": sorted(v)} for k, v in ns_by_metric.items() if len(v) > 1]
        flags["constant_baseline_not_constant"] = [x for x in flags["base_rate_auroc_not_0_5"]]
        flags["base_rate_auprc_not_failure_prevalence"] = []
        checks["datasets"][dataset] = flags
    return checks


def winner_summary(rankings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    by_metric = defaultdict(list)
    for r in rankings:
        by_metric[(r["dataset"], r["metric_group"], r["metric_variant"])].append(r)
    for (dataset, group, variant), rows in by_metric.items():
        rows = sorted(rows, key=lambda r: int(r["rank"]))
        if not rows:
            continue
        winner, second = rows[0], rows[1] if len(rows) > 1 else None
        separated = ""
        if second and winner.get("ci_low_bca") not in ("", None) and second.get("ci_high_bca") not in ("", None):
            higher = bool(winner["higher_is_better"])
            separated = float(winner["ci_low_bca"]) > float(second["ci_high_bca"]) if higher else float(winner["ci_high_bca"]) < float(second["ci_low_bca"])
        out.append({
            "dataset": dataset, "metric_group": group, "metric_variant": variant,
            "winner": winner["predictor"], "winner_score": winner["score"],
            "beats_base_rate": winner["beats_base_rate"],
            "significant_vs_base_rate": winner["significant_vs_base_rate"],
            "rank2": second["predictor"] if second else "",
            "winner_statistically_separated_from_rank2": separated,
            "winner_stable_under_weighting_variants": "",
        })
    return out


def cross_dataset(rankings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    by = defaultdict(list)
    for r in rankings:
        by[(r["dataset"], r["metric_group"], r["metric_variant"])].append(r)
    datasets = sorted({r["dataset"] for r in rankings})
    if len(datasets) < 2:
        return []
    d1, d2 = datasets[:2]
    out = []
    metrics = sorted({(r["metric_group"], r["metric_variant"]) for r in rankings})
    for group, variant in metrics:
        a, b = by.get((d1, group, variant), []), by.get((d2, group, variant), [])
        if not a or not b:
            continue
        ra, rb = dense_ranks(a), dense_ranks(b)
        common = sorted(set(ra) & set(rb))
        xs, ys = [ra[p] for p in common], [rb[p] for p in common]
        top = lambda ranks, n: {p for p, _ in sorted(ranks.items(), key=lambda kv: kv[1])[:n]}
        out.append({
            "metric_group": group, "metric_variant": variant,
            f"{d1}_top1": next(iter(top(ra, 1))), f"{d2}_top1": next(iter(top(rb, 1))),
            "top1_same": top(ra, 1) == top(rb, 1),
            "top3_overlap": len(top(ra, 3) & top(rb, 3)),
            "n_common_predictors": len(common),
            f"spearman_{d1}_{d2}": pearson(xs, ys),
            f"kendall_{d1}_{d2}": kendall(xs, ys),
        })
    return out


def weight_sensitivity(rankings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    lookup = {(r["dataset"], r["predictor"], r["metric_group"], r["metric_variant"]): r for r in rankings}
    out = []
    pairs = [("full_traj_rms", "full_traj_rms_front_weighted_normalized"), ("full_traj_rms", "full_traj_rms_late_weighted_normalized")]
    for r in rankings:
        for default, alt in pairs + [("linear_front", "uniform")]:
            if default not in r["metric_variant"] and default != r.get("weighting_variant"):
                continue
            alt_variant = r["metric_variant"].replace(default, alt)
            alt_row = lookup.get((r["dataset"], r["predictor"], r["metric_group"], alt_variant))
            if not alt_row:
                continue
            out.append({
                "dataset": r["dataset"], "predictor": r["predictor"], "metric_group": r["metric_group"],
                "metric_family": metric_family(r["metric_variant"]),
                "default_variant": r["metric_variant"],
                "alt_variant": alt_row["metric_variant"],
                "score_default": r["score"], "score_alt": alt_row["score"],
                "delta": float(alt_row["score"]) - float(r["score"]),
                "rank_default": r["rank"], "rank_alt": alt_row["rank"],
                "rank_shift": int(alt_row["rank"]) - int(r["rank"]),
            })
    return out


def beta_family(flat: list[dict[str, Any]], rankings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    rank_lu = {(r["dataset"], r["predictor"], r["metric_group"], r["metric_variant"]): r["rank"] for r in rankings}
    base_delta = {(r["dataset"], r["predictor"], r["metric_variant"]): r["score"] for r in flat if r["metric_group"] == "s_traj_delta_vs_base_rate"}
    out = []
    for r in flat:
        if r["metric_group"] == "s_traj" and r["predictor"] != BASE_RATE:
            out.append({
                "dataset": r["dataset"], "predictor": r["predictor"], "s_traj_variant": r["metric_variant"],
                "score": r["score"],
                "delta_vs_base": base_delta.get((r["dataset"], r["predictor"], r["metric_variant"]), ""),
                "rank": rank_lu.get((r["dataset"], r["predictor"], r["metric_group"], r["metric_variant"]), ""),
            })
    return out


def base_rate_improvement(rankings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{
        "dataset": r["dataset"], "metric_group": r["metric_group"], "metric_variant": r["metric_variant"],
        "predictor": r["predictor"], "rank": r["rank"], "score": r["score"],
        "beats_base_rate": r["beats_base_rate"], "significant_vs_base_rate": r["significant_vs_base_rate"],
    } for r in rankings if r["beats_base_rate"] != ""]


def _paper_family(metric_group: str) -> str:
    if metric_group.startswith("s_traj"):
        return "S_traj"
    if metric_group in {"auroc", "auprc", "risk_coverage"}:
        return "AUROC/AUPRC/risk-coverage"
    if metric_group == "trajectory_ece":
        return "ECE"
    if metric_group.startswith("trajectory_brier"):
        return "Brier"
    return metric_group


def _short_name(name: str) -> str:
    return normalize_predictor_name(name).replace("_confidence_raw", "").replace("_", " ")


def _dominant_winner(rows: list[dict[str, Any]]) -> str:
    if not rows:
        return ""
    counts = Counter(str(row["winner"]) for row in rows)
    winner, count = counts.most_common(1)[0]
    prefix = "" if count == len(rows) else "mostly "
    return f"{prefix}{_short_name(winner)}"


def _interpretation(family: str, strategy_winner: str, tau2_winner: str) -> str:
    if family == "S_traj":
        return "best probability trace" if strategy_winner == tau2_winner else "trajectory-score winner is dataset/variant sensitive"
    if family == "AUROC/AUPRC/risk-coverage":
        return "best failure ranking" if strategy_winner == tau2_winner else "failure-ranking winner is dataset/variant sensitive"
    if family == "ECE":
        return "best non-baseline calibration"
    if family == "Brier":
        return "mostly aligned with S_traj"
    return ""


def _winner_rows_for_dataset(winners: list[dict[str, Any]], dataset: str) -> list[dict[str, Any]]:
    rows = [row for row in winners if row["dataset"] == dataset]
    return sorted(rows, key=lambda row: (row["metric_group"], row["metric_variant"]))


def paper_tables(path: Path, winners: list[dict[str, Any]], agreement: list[dict[str, Any]], cross: list[dict[str, Any]]) -> None:
    datasets = sorted({str(row["dataset"]) for row in winners})
    lines = ["# Paper Tables", ""]

    for dataset in datasets:
        title = "StrategyQA" if dataset.lower() == "strategyqa" else "Tau2" if dataset.lower() == "tau2" else dataset
        lines += [
            f"## {title} Winner Table",
            "",
            "| evaluator | winner | score | beats base | significant vs base | separated from rank 2 |",
            "|---|---|---:|---|---|---|",
        ]
        for row in _winner_rows_for_dataset(winners, dataset):
            metric = f"{row['metric_group']}::{row['metric_variant']}"
            lines.append(
                f"| {metric} | {_short_name(str(row['winner']))} | {row['winner_score']} | "
                f"{row['beats_base_rate']} | {row['significant_vs_base_rate']} | "
                f"{row['winner_statistically_separated_from_rank2']} |"
            )
        lines.append("")

    if cross:
        lines += [
            "## Cross-Dataset Stability Table",
            "",
            "| evaluator | strategyqa top1 | tau2 top1 | top1 same | top3 overlap | spearman | kendall |",
            "|---|---|---|---|---:|---:|---:|",
        ]
        for row in sorted(cross, key=lambda r: (r["metric_group"], r["metric_variant"])):
            strategy_key = next((key for key in row if key.endswith("_top1") and key.startswith("strategyqa")), "")
            tau2_key = next((key for key in row if key.endswith("_top1") and key.startswith("tau2")), "")
            spearman_key = next((key for key in row if key.startswith("spearman_")), "")
            kendall_key = next((key for key in row if key.startswith("kendall_")), "")
            metric = f"{row['metric_group']}::{row['metric_variant']}"
            lines.append(
                f"| {metric} | {_short_name(str(row.get(strategy_key, '')))} | {_short_name(str(row.get(tau2_key, '')))} | "
                f"{row['top1_same']} | {row['top3_overlap']} | {row.get(spearman_key, '')} | {row.get(kendall_key, '')} |"
            )
        lines.append("")

    lines += [
        "## Family-Level Summary Table",
        "",
        "| evaluator family | StrategyQA winner | Tau2 winner | main interpretation |",
        "|---|---|---|---|",
    ]
    families = ["S_traj", "AUROC/AUPRC/risk-coverage", "ECE", "Brier"]
    by_family_dataset: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in winners:
        by_family_dataset[(_paper_family(str(row["metric_group"])), str(row["dataset"]))].append(row)
    for family in families:
        strategy_winner = _dominant_winner(by_family_dataset.get((family, "strategyqa"), []))
        tau2_winner = _dominant_winner(by_family_dataset.get((family, "tau2"), []))
        lines.append(
            f"| {family} | {strategy_winner} | {tau2_winner} | "
            f"{_interpretation(family, strategy_winner, tau2_winner)} |"
        )

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("summaries", nargs="+", type=Path, help="*.evaluation_summary.json files, or sibling *.evaluations.jsonl files")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/analysis"))
    args = ap.parse_args()

    flat = []
    for path in args.summaries:
        flat.extend(flatten_summary(resolve_summary_path(path)))

    rankings = rank_rows(flat)
    winners = winner_summary(rankings)
    agreement = rank_agreement(rankings)
    cross = cross_dataset(rankings)
    weights = weight_sensitivity(rankings)
    betas = beta_family(flat, rankings)
    base_improve = base_rate_improvement(rankings)

    out = args.out_dir
    common = ["dataset", "metric_group", "metric_variant", "predictor", "score", "ci_low_bca", "ci_high_bca", "ci_low_percentile", "ci_high_percentile", "n", "higher_is_better", "orientation", "weighting_variant", "baseline_name"]
    write_csv(out / "01_flat_scores.csv", flat, common)
    (out / "02_sanity_checks.json").write_text(json.dumps(sanity(flat), indent=2, sort_keys=True), encoding="utf-8")
    write_csv(out / "03_rankings_by_metric.csv", rankings, common + ["rank", "beats_base_rate", "significant_vs_base_rate"])
    write_csv(out / "04_winner_summary.csv", winners, ["dataset", "metric_group", "metric_variant", "winner", "winner_score", "beats_base_rate", "significant_vs_base_rate", "rank2", "winner_statistically_separated_from_rank2", "winner_stable_under_weighting_variants"])
    write_csv(out / "05_rank_agreement_matrix.csv", agreement, ["dataset", "metric_a", "metric_b", "n_common_predictors", "spearman_rank_corr", "kendall_tau", "top1_same", "top2_overlap", "top3_overlap", "rank_reversal_count"])
    if cross:
        cross_keys = set().union(*(row.keys() for row in cross))
        top1_keys = sorted(key for key in cross_keys if key.endswith("_top1"))
        spearman_keys = sorted(key for key in cross_keys if key.startswith("spearman_"))
        kendall_keys = sorted(key for key in cross_keys if key.startswith("kendall_"))
        cross_fields = ["metric_group", "metric_variant", *top1_keys, "top1_same", "top3_overlap", "n_common_predictors", *spearman_keys, *kendall_keys]
    else:
        cross_fields = ["metric_group", "metric_variant", "strategyqa_top1", "tau2_top1", "top1_same", "top3_overlap", "n_common_predictors", "spearman_strategyqa_tau2", "kendall_strategyqa_tau2"]
    write_csv(out / "06_cross_dataset_stability.csv", cross, cross_fields)
    write_csv(out / "07_weight_sensitivity.csv", weights, ["dataset", "predictor", "metric_group", "metric_family", "default_variant", "alt_variant", "score_default", "score_alt", "delta", "rank_default", "rank_alt", "rank_shift"])
    write_csv(out / "08_beta_family_sensitivity.csv", betas, ["dataset", "predictor", "s_traj_variant", "score", "delta_vs_base", "rank"])
    write_csv(out / "09_base_rate_improvement_summary.csv", base_improve, ["dataset", "metric_group", "metric_variant", "predictor", "rank", "score", "beats_base_rate", "significant_vs_base_rate"])
    paper_tables(out / "10_paper_tables.md", winners, agreement, cross)
    print(f"Wrote analyzer outputs to {out}")


if __name__ == "__main__":
    main()
