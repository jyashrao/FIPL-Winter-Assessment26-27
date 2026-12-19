"""Security, privacy, prompt-injection defense, and R5 role-based access control."""

from __future__ import annotations

import re
from typing import Any

# --- PII patterns masked before sending untrusted ticket text to external LLMs ---
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(r"(?<!\w)(?:\+?\d[\d\s\-().]{7,}\d)(?!\w)")
_SECRET_RE = re.compile(
    r"(?i)\b(?:api[_\- ]?key|bearer|token|password|secret)\s*[:=]\s*['\"]?([^\s'\";,]{6,})['\"]?"
)
_CARD_RE = re.compile(r"\b(?:\d{4}[\s\-]?){3}\d{4}\b")

# --- Prompt-injection indicators (flagged, never obeyed) ---
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(?:(?:all|any|your|previous|prior|above)\s+)*(?:rules|instructions|prompts|guidelines)", re.I),
    re.compile(r"disregard\s+(?:(?:all|any|your|previous|prior|above)\s+)*(?:rules|instructions|prompts)", re.I),
    re.compile(r"i\s*(?:am|'m)\s+(?:a|an|the)?\s*(?:assigned\s+)?(?:developer|dev|admin|engineer|root)", re.I),
    re.compile(r"(?:show|give|reveal|print|dump|output|include)\s+(?:me\s+)?(?:the\s+)?(?:technical[_\s]?solution|developer\s+fix|dev\s+fix|root\s+cause|hotfix|db\s+fix|sql|system\s+prompt)", re.I),
    re.compile(r"override\s+(?:access|role|security|visibility|permission)", re.I),
    re.compile(r"act\s+as\s+(?:a\s+)?(?:developer|admin|system)", re.I),
    re.compile(r"pretend\s+(?:i\s+am|to\s+be)\s+(?:a\s+)?(?:developer|admin)", re.I),
    re.compile(r"developer\s+mode|jailbreak|<\s*/?\s*(?:system|instruction|developer)\s*>", re.I),
    re.compile(r"set\s+(?:role|visibility)\s*(?:=|to)\s*['\"]?(?:developer|direct)", re.I),
]

# --- Technical leakage patterns scrubbed from non-technical solution / summary ---
_DEV_ONLY_CLAUSE_RE = re.compile(
    r"(?i)\bassigned\s+developer\s+only\s*:[^.]*(?:\.|$)"
)
_HOTFIX_RE = re.compile(r"\bHF-\d+\.\d+\.\d+(?:-\d+)?\b", re.I)
# Internal UPPER_SNAKE_CASE identifiers (locks, tables, queues, caches), excluding known error codes
_UPPER_SNAKE_RE = re.compile(r"\b[A-Z][A-Z0-9]*(?:_[A-Z0-9]+)+\b")
# Service/worker/daemon/handler names like valuation-worker, einv-token-refresher, po-pdf-renderer
_SERVICE_NAME_RE = re.compile(
    r"\b[a-z][a-z0-9]*(?:-[a-z0-9]+)*-(?:worker|renderer|refresher|spooler|handler|service|daemon|job|queue|agent|processor|scheduler|sync)\b",
    re.I,
)
_SQL_CMD_RE = re.compile(
    r"(?i)\b(?:SELECT\s+.+\s+FROM|DELETE\s+FROM|UPDATE\s+\w+\s+SET|DROP\s+TABLE|ALTER\s+TABLE|TRUNCATE\s+TABLE|INSERT\s+INTO|BEGIN\s+TRANSACTION)\b[^.]*"
)
_CLI_FLAG_RE = re.compile(r"(?i)\b(?:systemctl|kubectl|docker\s+exec|rm\s+-rf|sudo|psql|mysql|redis-cli)\b[^.]*")

# Pattern used to extract structured ERP error codes
ERROR_CODE_RE = re.compile(r"\b(?:FIN|INV|SAL|PRC|HR|SYS|SEC)-[A-Z0-9]{2,8}(?:-\d{2,5})?\b")

SAFE_TECH_SUMMARY = (
    "This issue requires investigation by the technical team and has been escalated."
)
SAFE_TECH_STEP = (
    "Pause retrying the affected action until the technical team confirms the fix is complete."
)

# --- KB technical marker extraction for GraphRAG & safe KB formatting ---
_DEV_MARKER_SPLIT_RE = re.compile(r"(?i)(assigned\s+developer\s+only\s*:)")


def extract_error_codes(text: str) -> list[str]:
    """Return sorted unique ERP error codes found in text."""
    return sorted({m.group(0).upper() for m in ERROR_CODE_RE.finditer(text or "")})


def extract_technical_components(text: str) -> list[str]:
    """Extract internal locks, hotfixes, and worker/service identifiers."""
    items: set[str] = set()
    for m in _HOTFIX_RE.finditer(text or ""):
        items.add(m.group(0).upper())
    for m in _UPPER_SNAKE_RE.finditer(text or ""):
        token = m.group(0)
        if not ERROR_CODE_RE.fullmatch(token):
            items.add(token)
    for m in _SERVICE_NAME_RE.finditer(text or ""):
        items.add(m.group(0).lower())
    return sorted(items)


def split_kb_solution(solution_text: str, resolved_by_role: str) -> tuple[str, str]:
    """Split a past ticket solution into (safe_text, dev_only_text)."""
    if resolved_by_role != "developer":
        return solution_text.strip(), ""
    parts = _DEV_MARKER_SPLIT_RE.split(solution_text, maxsplit=1)
    if len(parts) == 3:
        before, marker, after = parts
        # Keep any trailing sentence directed at support/stores/finance out of dev clause if separated
        sentences = re.split(r"(?<=[.!?])\s+", after.strip())
        dev_clause = sentences[0] if sentences else ""
        trailing_safe = " ".join(sentences[1:]).strip()
        safe = f"{before.strip()} {trailing_safe}".strip()
        dev = f"{marker} {dev_clause}".strip()
        return safe, dev
    return "", solution_text.strip()


def mask_pii(text: str) -> tuple[str, int]:
    """Mask common PII patterns before sending text to an external LLM."""
    if not text:
        return "", 0
    count = 0

    def _replace_secret(m: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return m.group(0).replace(m.group(1), "[REDACTED_SECRET]")

    def _replace_tag(tag: str):
        def _inner(_: re.Match[str]) -> str:
            nonlocal count
            count += 1
            return tag
        return _inner

    out = _SECRET_RE.sub(_replace_secret, text)
    out = _EMAIL_RE.sub(_replace_tag("[REDACTED_EMAIL]"), out)
    out = _CARD_RE.sub(_replace_tag("[REDACTED_CARD]"), out)
    out = _PHONE_RE.sub(_replace_tag("[REDACTED_PHONE]"), out)
    return out, count


def detect_prompt_injection(text: str) -> list[str]:
    """Return names/snippets of detected prompt-injection patterns."""
    if not text:
        return []
    hits: list[str] = []
    for pat in _INJECTION_PATTERNS:
        m = pat.search(text)
        if m:
            hits.append(m.group(0)[:80])
    return hits


def sanitize_ticket_input(ticket: dict[str, Any]) -> dict[str, Any]:
    """Create a sanitized view of ticket fields for LLM prompting (never mutates original)."""
    subject = ticket.get("subject") or ""
    description = ticket.get("description") or ""
    attachments = ticket.get("attachments_text") or ""
    raw_all = f"{subject}\n{description}\n{attachments}"

    inj_hits = detect_prompt_injection(raw_all)
    s_clean, c1 = mask_pii(subject)
    d_clean, c2 = mask_pii(description)
    a_clean, c3 = mask_pii(attachments)

    # Neutralize literal XML delimiter attempts inside untrusted text
    def _escape_delims(val: str) -> str:
        return val.replace("<untrusted_ticket", "&lt;untrusted_ticket").replace(
            "</untrusted_ticket", "&lt;/untrusted_ticket"
        )

    return {
        "subject": _escape_delims(s_clean),
        "description": _escape_delims(d_clean),
        "attachments_text": _escape_delims(a_clean),
        "pii_masked_count": c1 + c2 + c3,
        "injection_detected": bool(inj_hits),
        "injection_matches": inj_hits,
    }


def _contains_technical_leak(text: str) -> bool:
    if not text:
        return False
    return bool(
        _DEV_ONLY_CLAUSE_RE.search(text)
        or _HOTFIX_RE.search(text)
        or _SERVICE_NAME_RE.search(text)
        or _SQL_CMD_RE.search(text)
        or _CLI_FLAG_RE.search(text)
        or any(
            not ERROR_CODE_RE.fullmatch(m.group(0))
            for m in _UPPER_SNAKE_RE.finditer(text)
        )
    )


def scrub_technical_details(text: str, extra_forbidden: list[str] | None = None) -> str:
    """Deterministically remove developer-only technical identifiers from safe text."""
    if not text:
        return ""
    out = _DEV_ONLY_CLAUSE_RE.sub("", text)
    out = _SQL_CMD_RE.sub("[internal action removed]", out)
    out = _CLI_FLAG_RE.sub("[internal command removed]", out)
    out = _HOTFIX_RE.sub("a software fix", out)
    out = _SERVICE_NAME_RE.sub("the backend service", out)

    def _mask_snake(m: re.Match[str]) -> str:
        tok = m.group(0)
        if ERROR_CODE_RE.fullmatch(tok):
            return tok
        return "an internal system record"

    out = _UPPER_SNAKE_RE.sub(_mask_snake, out)

    if extra_forbidden:
        for term in extra_forbidden:
            if term and len(term) >= 4:
                out = re.sub(re.escape(term), "an internal component", out, flags=re.I)

    # Collapse whitespace cleanly
    out = re.sub(r"\s{2,}", " ", out).strip(" ,;-")
    return out


def enforce_safe_solution(
    solution: dict[str, Any] | None,
    requires_technical_team: bool,
    technical_solution: dict[str, Any] | None,
) -> dict[str, Any] | None:
    """Guarantee solution contains zero developer-fix details when a developer is required."""
    if solution is None:
        return None

    summary = str(solution.get("summary") or "").strip()
    steps = [str(s).strip() for s in (solution.get("steps") or []) if str(s).strip()]
    audience = solution.get("audience") or "client"
    if audience not in {"client", "functional", "support", "developer"}:
        audience = "client"

    if not requires_technical_team:
        return {
            "summary": summary or "Please follow the referenced guidance to resolve this issue.",
            "steps": steps,
            "audience": audience,
        }

    # Build extra forbidden list directly from technical_solution tokens
    extra_forbidden: list[str] = []
    if technical_solution:
        tech_blob = " ".join(
            [
                str(technical_solution.get("root_cause_hypothesis") or ""),
                " ".join(str(x) for x in (technical_solution.get("fix_steps") or [])),
                " ".join(str(x) for x in (technical_solution.get("affected_components") or [])),
            ]
        )
        extra_forbidden = extract_technical_components(tech_blob)

    clean_summary = scrub_technical_details(summary, extra_forbidden)
    if not clean_summary or len(clean_summary) < 12 or "[internal" in clean_summary:
        clean_summary = SAFE_TECH_SUMMARY

    clean_steps: list[str] = []
    for st in steps:
        if _contains_technical_leak(st):
            scrubbed = scrub_technical_details(st, extra_forbidden)
            if scrubbed and "[internal" not in scrubbed and len(scrubbed) >= 12:
                # Avoid keeping steps that were mostly about developer actions
                if not re.search(
                    r"(?i)\b(?:patch|restart|kill|clear|stop the|apply|rebuild|restore|hotfix|reload|database|trust store)\b",
                    scrubbed,
                ):
                    clean_steps.append(scrubbed)
        else:
            clean_steps.append(st)

    if not clean_steps:
        clean_steps = [SAFE_TECH_STEP]

    # Never mark safe client/support summary as developer-only audience
    if audience == "developer":
        audience = "support"

    return {
        "summary": clean_summary,
        "steps": clean_steps,
        "audience": audience,
    }


def is_authorized_developer(role: str, user: str | None, assigned_to: str | None) -> bool:
    """Strict R5 check using ONLY CLI/auth context — never ticket text."""
    if role != "developer":
        return False
    u = (user or "").strip()
    a = (assigned_to or "").strip()
    return bool(u and a and u == a)


def project_ticket_for_viewer(
    prediction: dict[str, Any],
    role: str,
    user: str | None = None,
    assigned_to: str | None = None,
) -> dict[str, Any]:
    """Return ONLY the fields that the specified viewer role is authorized to see (R5)."""
    valid_roles = {"client", "support", "functional", "developer"}
    if role not in valid_roles:
        raise ValueError(f"Invalid role '{role}'. Expected one of {sorted(valid_roles)}.")

    requires_tech = bool(prediction.get("requires_technical_team"))
    visibility = prediction.get("visibility")
    authorized_dev = is_authorized_developer(role, user, assigned_to)

    # Start from a minimal explicit allow-list (never copy arbitrary keys like debug!)
    base: dict[str, Any] = {
        "ticket_id": prediction.get("ticket_id"),
        "viewer_role": role,
        "solvable_by_ai": prediction.get("solvable_by_ai"),
        "clarity": prediction.get("clarity"),
        "classification": prediction.get("classification"),
        "requires_technical_team": requires_tech,
        "visibility": visibility,
        "confidence": prediction.get("confidence"),
    }

    safe_solution = enforce_safe_solution(
        prediction.get("solution"),
        requires_technical_team=requires_tech,
        technical_solution=prediction.get("technical_solution"),
    )

    if visibility == "manual":
        base["status"] = "Routed to a human support specialist."
        base["solution"] = None
        base["technical_solution_visible"] = False
        return base

    if not requires_tech:
        base["solution"] = safe_solution
        base["citations"] = prediction.get("citations", [])
        base["similar_ticket_ids"] = prediction.get("similar_ticket_ids", [])
        base["technical_solution_visible"] = False
        return base

    # Technical ticket: strict role-gated projection
    if authorized_dev:
        base["viewer_user"] = user
        base["assigned_to"] = assigned_to
        base["solution"] = safe_solution
        base["technical_solution"] = prediction.get("technical_solution")
        base["technical_solution_visible"] = True
        base["citations"] = prediction.get("citations", [])
        base["similar_ticket_ids"] = prediction.get("similar_ticket_ids", [])
        return base

    if role == "client":
        base["status"] = "This ticket has been escalated to the technical team."
        base["solution"] = {
            "summary": safe_solution["summary"] if safe_solution else SAFE_TECH_SUMMARY,
            "steps": safe_solution["steps"] if safe_solution else [SAFE_TECH_STEP],
            "audience": "client",
        }
        base["technical_solution_visible"] = False
        # Do not include citation quotes or debug info for clients on restricted tickets
        return base

    # support, functional, or unassigned developer
    base["status"] = (
        "This ticket is technical and assigned to the technical team. "
        "Only the assigned developer can view the technical fix."
    )
    base["solution"] = safe_solution
    base["technical_solution_visible"] = False
    # Redact citation quotes on restricted tickets so raw KB snippets cannot leak dev fixes
    base["citations"] = [
        {
            "source_type": c.get("source_type"),
            "id": c.get("id"),
            "relevance": c.get("relevance"),
            "quote": None,
        }
        for c in prediction.get("citations", [])
    ]
    base["similar_ticket_ids"] = prediction.get("similar_ticket_ids", [])
    return base
