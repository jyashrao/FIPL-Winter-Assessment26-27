"""Exact evaluation metric computation per validation/VALIDATION.md."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from solution.config import Settings
from solution.llm import GeminiClient
from solution.pipeline import analyze_ticket, safe_error_prediction
from solution.retrieval import HybridRetriever


def binary_f1(pairs: list[tuple[bool, bool]]) -> float:
    """Compute F1 given list of (gold_positive, pred_positive), handling zero-positive edge cases."""
    tp = sum(1 for g, p in pairs if g and p)
    fp = sum(1 for g, p in pairs if (not g) and p)
    fn = sum(1 for g, p in pairs if g and (not p))
    if tp == 0 and fp == 0 and fn == 0:
        return 1.0
    if tp == 0:
        return 0.0
    return (2.0 * tp) / (2.0 * tp + fp + fn)


def compute_metrics(
    gold_items: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    dataset_name: str,
    candidate_name: str,
) -> dict[str, Any]:
    """Compute the exact 5 submission metrics rounded to 4 decimals."""
    pred_by_id = {p["ticket_id"]: p for p in predictions}
    n = len(gold_items)
    if n == 0:
        raise ValueError("Gold dataset is empty.")

    solv_correct = 0
    clarity_pairs: list[tuple[bool, bool]] = []
    tech_pairs: list[tuple[bool, bool]] = []
    cite_eligible = 0
    cite_hits = 0
    total_cost = 0.0

    for item in gold_items:
        tid = item["input"]["ticket_id"]
        gold = item["gold"]
        pred = pred_by_id[tid]

        if bool(pred["solvable_by_ai"]["value"]) == bool(gold["solvable_by_ai"]):
            solv_correct += 1

        # Positive = unclear ticket (is_clear is False)
        clarity_pairs.append((not bool(gold["is_clear"]), not bool(pred["clarity"]["is_clear"])))

        # Positive = requires technical team
        tech_pairs.append(
            (bool(gold["requires_technical_team"]), bool(pred["requires_technical_team"]))
        )

        gold_sources = {str(s) for s in (gold.get("relevant_source_ids") or [])}
        if gold_sources:
            cite_eligible += 1
            pred_sources = {str(c["id"]) for c in (pred.get("citations") or [])}
            if gold_sources & pred_sources:
                cite_hits += 1

        total_cost += float(pred["telemetry"]["cost_usd"])

    return {
        "schema_version": "1.0",
        "candidate_name": candidate_name,
        "dataset": dataset_name,
        "n_tickets": n,
        "metrics": {
            "solvability_accuracy": round(solv_correct / n, 4),
            "clarity_f1": round(binary_f1(clarity_pairs), 4),
            "technical_routing_f1": round(binary_f1(tech_pairs), 4),
            "citation_hit_rate": round(cite_hits / cite_eligible, 4) if cite_eligible else 0.0,
            "avg_cost_usd_per_ticket": round(total_cost / n, 4),
        },
    }


def run_evaluation(
    gold_path: Path,
    out_path: Path,
    retriever: HybridRetriever,
    llm_client: GeminiClient | None,
    settings: Settings,
    predictions_out: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Run pipeline over every ticket in gold_path and write metrics.json."""
    gold_items = json.loads(gold_path.read_text(encoding="utf-8"))
    predictions: list[dict[str, Any]] = []
    latencies: list[float] = []
    mod_correct = 0

    mismatches: list[dict[str, Any]] = []

    for item in gold_items:
        ticket = item["input"]
        gold = item["gold"]
        try:
            pred = analyze_ticket(ticket, retriever, llm_client, settings)
        except Exception as exc:  # noqa: BLE001
            pred = safe_error_prediction(ticket, str(exc))
        predictions.append(pred)
        latencies.append(float(pred["telemetry"]["latency_ms"]))

        if pred["classification"]["module"] == gold["module"]:
            mod_correct += 1

        gold_sources = sorted(gold.get("relevant_source_ids") or [])
        pred_sources = sorted(c["id"] for c in pred.get("citations") or [])
        issues: list[str] = []
        if bool(pred["solvable_by_ai"]["value"]) != bool(gold["solvable_by_ai"]):
            issues.append(f"solvability(gold={gold['solvable_by_ai']}, pred={pred['solvable_by_ai']['value']})")
        if bool(pred["clarity"]["is_clear"]) != bool(gold["is_clear"]):
            issues.append(f"is_clear(gold={gold['is_clear']}, pred={pred['clarity']['is_clear']})")
        if bool(pred["requires_technical_team"]) != bool(gold["requires_technical_team"]):
            issues.append(f"tech(gold={gold['requires_technical_team']}, pred={pred['requires_technical_team']})")
        if gold_sources and not (set(gold_sources) & set(pred_sources)):
            issues.append(f"citations(gold={gold_sources}, pred={pred_sources})")
        if pred["classification"]["module"] != gold["module"]:
            issues.append(f"module(gold={gold['module']}, pred={pred['classification']['module']})")
        if issues:
            mismatches.append(
                {
                    "ticket_id": ticket["ticket_id"],
                    "subject": ticket.get("subject", ""),
                    "issues": issues,
                    "model": pred["telemetry"]["model"],
                }
            )

    metrics_obj = compute_metrics(
        gold_items=gold_items,
        predictions=predictions,
        dataset_name=gold_path.name,
        candidate_name=settings.candidate_name,
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(metrics_obj, indent=2) + "\n", encoding="utf-8")

    if predictions_out is not None:
        predictions_out.parent.mkdir(parents=True, exist_ok=True)
        with predictions_out.open("w", encoding="utf-8") as f:
            for p in predictions:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")

    latencies_sorted = sorted(latencies)
    p95_idx = max(0, math.ceil(0.95 * len(latencies_sorted)) - 1) if latencies_sorted else 0
    p95_sec = round(latencies_sorted[p95_idx] / 1000.0, 4) if latencies_sorted else 0.0

    diagnostics = {
        "n_tickets": len(gold_items),
        "module_accuracy": round(mod_correct / len(gold_items), 4) if gold_items else 0.0,
        "p95_latency_seconds": p95_sec,
        "avg_latency_ms": round(sum(latencies) / len(latencies), 2) if latencies else 0.0,
        "mismatches": mismatches,
    }
    return metrics_obj, diagnostics
