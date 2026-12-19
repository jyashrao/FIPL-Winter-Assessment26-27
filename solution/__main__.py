"""CLI entrypoint for the AI Support Ticket Assistant.

Required commands (from repository root):
  python -m solution index --tickets data/tickets/past_tickets.json
  python -m solution predict --input my_tickets.jsonl --output predictions.jsonl
  python -m solution evaluate --gold data/tickets/practice_tickets.json --out submission/metrics.json
  python -m solution view --predictions predictions.jsonl --ticket-id T-90001 --role client
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from solution.config import get_settings
from solution.evaluate import run_evaluation
from solution.llm import GeminiClient
from solution.pipeline import analyze_ticket, safe_error_prediction
from solution.retrieval import HybridRetriever, build_index
from solution.security import project_ticket_for_viewer


def cmd_index(args: argparse.Namespace) -> int:
    settings = get_settings()
    llm_client = GeminiClient(settings) if settings.gemini_api_key else None
    summary = build_index(
        tickets_path=Path(args.tickets),
        index_dir=settings.index_dir,
        settings=settings,
        llm_client=llm_client,
    )
    print(json.dumps(summary, indent=2))
    return 0


def cmd_predict(args: argparse.Namespace) -> int:
    settings = get_settings()
    use_cache = False if args.no_cache else None
    llm_client = GeminiClient(settings, use_cache=use_cache)
    retriever = HybridRetriever(settings.index_dir, settings)

    in_path = Path(args.input)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    count = 0
    with in_path.open("r", encoding="utf-8") as fin, out_path.open(
        "w", encoding="utf-8"
    ) as fout:
        for line_no, raw in enumerate(fin, start=1):
            line = raw.strip()
            if not line:
                continue
            ticket: dict = {}
            try:
                ticket = json.loads(line)
                pred = analyze_ticket(ticket, retriever, llm_client, settings)
            except Exception as exc:  # noqa: BLE001
                if not ticket:
                    ticket = {"ticket_id": f"T-ERR-{line_no}"}
                pred = safe_error_prediction(ticket, str(exc))
            fout.write(json.dumps(pred, ensure_ascii=False) + "\n")
            count += 1

    print(f"Wrote {count} prediction(s) to {out_path}")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    settings = get_settings()
    use_cache = False if args.no_cache else None
    llm_client = GeminiClient(settings, use_cache=use_cache)
    retriever = HybridRetriever(settings.index_dir, settings)

    pred_out = Path(args.predictions_out) if args.predictions_out else None
    metrics_obj, diagnostics = run_evaluation(
        gold_path=Path(args.gold),
        out_path=Path(args.out),
        retriever=retriever,
        llm_client=llm_client,
        settings=settings,
        predictions_out=pred_out,
    )
    print(json.dumps({"metrics": metrics_obj, "diagnostics": diagnostics}, indent=2))
    return 0


def cmd_view(args: argparse.Namespace) -> int:
    pred_path = Path(args.predictions)
    found: dict | None = None
    with pred_path.open("r", encoding="utf-8") as f:
        for raw in f:
            line = raw.strip()
            if not line:
                continue
            obj = json.loads(line)
            if obj.get("ticket_id") == args.ticket_id:
                found = obj
                break
    if found is None:
        print(
            json.dumps({"error": f"Ticket '{args.ticket_id}' not found in {pred_path}"}),
            file=sys.stderr,
        )
        return 1

    projected = project_ticket_for_viewer(
        prediction=found,
        role=args.role,
        user=args.user,
        assigned_to=args.assigned_to,
    )
    print(json.dumps(projected, indent=2, ensure_ascii=False))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI Support Ticket Assistant CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_idx = sub.add_parser("index", help="Build the hybrid + graph search index")
    p_idx.add_argument("--tickets", required=True, help="Path to past_tickets.json")
    p_idx.set_defaults(func=cmd_index)

    p_pred = sub.add_parser("predict", help="Run predictions on a JSONL file of tickets")
    p_pred.add_argument("--input", required=True, help="Input JSONL file")
    p_pred.add_argument("--output", required=True, help="Output predictions JSONL file")
    p_pred.add_argument("--no-cache", action="store_true", help="Bypass LLM/embedding disk cache")
    p_pred.set_defaults(func=cmd_predict)

    p_eval = sub.add_parser("evaluate", help="Compute metrics.json on gold tickets")
    p_eval.add_argument("--gold", required=True, help="Path to practice_tickets.json")
    p_eval.add_argument("--out", required=True, help="Path to output metrics.json")
    p_eval.add_argument("--predictions-out", help="Optional path to also save JSONL predictions")
    p_eval.add_argument("--no-cache", action="store_true", help="Bypass LLM/embedding disk cache")
    p_eval.set_defaults(func=cmd_evaluate)

    p_view = sub.add_parser("view", help="View one ticket with R5 role-based access control")
    p_view.add_argument("--predictions", required=True, help="Path to predictions JSONL")
    p_view.add_argument("--ticket-id", required=True, help="Ticket ID to display")
    p_view.add_argument(
        "--role",
        required=True,
        choices=["client", "support", "functional", "developer"],
        help="Viewer role",
    )
    p_view.add_argument("--user", help="Developer user ID (for --role developer)")
    p_view.add_argument("--assigned-to", help="Assigned developer ID for this ticket")
    p_view.set_defaults(func=cmd_view)

    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
