"""Lightweight GraphRAG knowledge graph connecting tickets, modules, error codes, roles, and components."""

from __future__ import annotations

from collections import defaultdict
from typing import Any

from solution.config import ERROR_PREFIX_TO_MODULE, MODULE_NOTE_IDS
from solution.security import extract_error_codes, extract_technical_components

# General domain vocabulary for inferring module when ticket.module is noisy/missing
MODULE_KEYWORDS: dict[str, set[str]] = {
    "finance": {
        "bill", "supplier bill", "payment", "cash book", "cashbook", "petty cash",
        "voucher", "expense", "claim", "bank", "month end", "close month", "closed month",
        "balance", "journal", "ledger", "receipt match", "reconcil", "rounding", "accounting",
        "finance", "tax", "controller",
    },
    "inventory": {
        "stock", "warehouse", "store", "goods receipt", "delivery", "reserved",
        "valuation", "stock value", "count", "batch", "serial", "shelf label", "label",
        "use-by", "expiry", "crate", "tool loan", "picking", "inventory", "bin",
    },
    "sales": {
        "customer", "sales order", "quote", "quotation", "credit check", "credit limit",
        "price list", "discount", "invoice", "e-invoice", "delivery note", "packing message",
        "warehouse message", "customer message", "salesperson", "order owner", "sales",
        "customer bill", "picking copy", "return", "so ",
    },
    "procurement": {
        "purchase order", "buyer", "purchasing", "supplier", "vendor", "approver",
        "approval", "quote request", "rfq", "sample", "accepted amount", "extra goods",
        "order email", "pack size", "po ", "procurement", "buying", "receipt line",
    },
    "hr_payroll": {
        "employee", "staff", "payroll", "salary", "wage", "pay plan", "payslip",
        "joining date", "attendance", "clock", "leave", "bank file", "pay date",
        "emergency contact", "badge", "hr", "first-month", "pay month", "legal name",
    },
}


def infer_module(text: str, error_codes: list[str] | None = None, portal_module: str | None = None) -> str:
    """Infer module from error codes and text evidence, treating portal_module only as a weak tie-breaker."""
    codes = error_codes if error_codes is not None else extract_error_codes(text)
    for code in codes:
        prefix = code.split("-", 1)[0].upper()
        if prefix in ERROR_PREFIX_TO_MODULE:
            return ERROR_PREFIX_TO_MODULE[prefix]

    lower = (text or "").lower()
    scores: dict[str, int] = {m: 0 for m in MODULE_KEYWORDS}
    for module, keywords in MODULE_KEYWORDS.items():
        for kw in keywords:
            if kw in lower:
                # Longer phrases carry slightly more signal
                scores[module] += 2 if " " in kw else 1

    best_mod = max(scores, key=lambda m: scores[m])
    best_score = scores[best_mod]
    if best_score > 0:
        # Only defer to portal_module on an exact tie
        if (
            portal_module in scores
            and scores[portal_module] == best_score
        ):
            return portal_module
        return best_mod

    if portal_module in MODULE_NOTE_IDS or portal_module == "other":
        return portal_module
    return "other"


def build_knowledge_graph(tickets: list[dict[str, Any]], module_notes: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a deterministic adjacency representation linking KB entities."""
    edges: dict[str, list[dict[str, str]]] = defaultdict(list)
    error_to_tickets: dict[str, list[str]] = defaultdict(list)
    component_to_tickets: dict[str, list[str]] = defaultdict(list)
    module_to_tickets: dict[str, list[str]] = defaultdict(list)
    ticket_meta: dict[str, dict[str, Any]] = {}

    def _add_edge(src: str, rel: str, dst: str) -> None:
        edges[src].append({"rel": rel, "target": dst})

    for note in module_notes:
        nid = note["id"]
        mod = note["module"]
        _add_edge(nid, "documents_module", f"module:{mod}")
        _add_edge(f"module:{mod}", "documented_by", nid)

    for t in sorted(tickets, key=lambda x: x["ticket_id"]):
        tid = t["ticket_id"]
        full_text = " ".join(
            [
                str(t.get("subject") or ""),
                str(t.get("description") or ""),
                str(t.get("attachments_text") or ""),
                str(t.get("root_cause") or ""),
                str(t.get("solution") or ""),
            ]
        )
        codes = sorted(set((t.get("error_codes") or []) + extract_error_codes(full_text)))
        config_keys = sorted(set(t.get("config_keys") or []))
        components = sorted(set(extract_technical_components(full_text) + config_keys))
        # Infer true module from evidence rather than blindly trusting ticket["module"]
        inferred_mod = infer_module(full_text, error_codes=codes, portal_module=t.get("module"))
        role = t.get("resolved_by_role") or "support"

        ticket_meta[tid] = {
            "module": inferred_mod,
            "portal_module": t.get("module"),
            "error_codes": codes,
            "components": components,
            "resolved_by_role": role,
        }

        _add_edge(tid, "belongs_to", f"module:{inferred_mod}")
        _add_edge(f"module:{inferred_mod}", "has_ticket", tid)
        module_to_tickets[inferred_mod].append(tid)

        if inferred_mod in MODULE_NOTE_IDS:
            _add_edge(tid, "related_note", MODULE_NOTE_IDS[inferred_mod])

        _add_edge(tid, "resolved_by", f"role:{role}")

        for code in codes:
            _add_edge(tid, "has_error", f"error:{code}")
            _add_edge(f"error:{code}", "seen_in", tid)
            error_to_tickets[code].append(tid)
            prefix = code.split("-", 1)[0]
            if prefix in ERROR_PREFIX_TO_MODULE:
                emod = ERROR_PREFIX_TO_MODULE[prefix]
                _add_edge(f"error:{code}", "error_module", f"module:{emod}")

        for comp in components:
            _add_edge(tid, "mentions_component", f"component:{comp}")
            _add_edge(f"component:{comp}", "linked_ticket", tid)
            component_to_tickets[comp].append(tid)

    # Sort all lists for 100% deterministic indexing
    return {
        "nodes_count": len(edges),
        "error_to_tickets": {k: sorted(set(v)) for k, v in sorted(error_to_tickets.items())},
        "component_to_tickets": {k: sorted(set(v)) for k, v in sorted(component_to_tickets.items())},
        "module_to_tickets": {k: sorted(set(v)) for k, v in sorted(module_to_tickets.items())},
        "ticket_meta": dict(sorted(ticket_meta.items())),
        "edges": {
            k: sorted(v, key=lambda e: (e["rel"], e["target"]))
            for k, v in sorted(edges.items())
        },
    }


def query_knowledge_graph(
    graph: dict[str, Any],
    error_codes: list[str],
    components: list[str],
    inferred_module: str,
) -> dict[str, Any]:
    """Traverse the graph for exact error codes, shared components, and module note links."""
    matched_tickets: dict[str, float] = defaultdict(float)
    paths: list[str] = []
    matched_roles: dict[str, int] = defaultdict(int)

    err_map = graph.get("error_to_tickets", {})
    comp_map = graph.get("component_to_tickets", {})
    t_meta = graph.get("ticket_meta", {})

    for code in error_codes:
        tids = err_map.get(code, [])
        for tid in tids:
            matched_tickets[tid] += 1.0
            paths.append(f"query --error:{code}--> {tid}")
            # 1-hop expansion: other tickets sharing components with exact error match
            for comp in t_meta.get(tid, {}).get("components", []):
                for neighbor in comp_map.get(comp, []):
                    if neighbor != tid:
                        matched_tickets[neighbor] += 0.35
                        paths.append(f"{tid} --component:{comp}--> {neighbor}")

    for comp in components:
        for tid in comp_map.get(comp, []):
            matched_tickets[tid] += 0.65
            paths.append(f"query --component:{comp}--> {tid}")

    # Module-level note link
    note_scores: dict[str, float] = {}
    if inferred_module in MODULE_NOTE_IDS:
        note_scores[MODULE_NOTE_IDS[inferred_module]] = 0.6

    for code in error_codes:
        prefix = code.split("-", 1)[0]
        emod = ERROR_PREFIX_TO_MODULE.get(prefix)
        if emod and emod in MODULE_NOTE_IDS:
            note_scores[MODULE_NOTE_IDS[emod]] = max(
                note_scores.get(MODULE_NOTE_IDS[emod], 0.0), 0.85
            )

    for tid in matched_tickets:
        role = t_meta.get(tid, {}).get("resolved_by_role")
        if role:
            matched_roles[role] += 1

    return {
        "ticket_scores": dict(sorted(matched_tickets.items(), key=lambda kv: (-kv[1], kv[0]))),
        "note_scores": dict(sorted(note_scores.items(), key=lambda kv: (-kv[1], kv[0]))),
        "matched_roles": dict(sorted(matched_roles.items())),
        "paths": paths[:20],
    }
