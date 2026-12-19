---
candidate_name: "J YASH RAO"
github_repo: "https://github.com/jyashrao/FIPL-Winter-Assessment26-27"
llm_models: ["Google gemini-3.5-flash-lite (classification, triage, structured solutions)"]                
embedding_model: "gemini-embedding-001"           
retrieval: "Hybrid: BM25 + word/char TF-IDF + Gemini embeddings + GraphRAG, fused with RRF"                 
storage: ["JSON files (data_index/index.json, data_index/embeddings.json, .cache/)"]                   
extensions_built: ["graphrag", "smarter_retrieval", "safety", "cost_speed", "better_testing"]          
avg_cost_usd_per_ticket: 0.0015  
p95_latency_seconds: 3.4674      
---



# Report

## 1. Summary
Built a CLI ERP ticket triager in `solution/` using hybrid retrieval, GraphRAG, Gemini 3.5 Flash-Lite, and code-level RBAC. Strongest part: defense-in-depth R5 security guaranteeing zero restricted-fix leaks even under prompt injection, at `$0.0015`/ticket.

## 2. Architecture
```mermaid
flowchart LR
  A["Ticket"] --> B["Sanitize"] --> C["Hybrid + GraphRAG"] --> D["LLM / Fallback"] --> E["Validate + Scrub"] --> F["JSONL"] --> G["RBAC View"]
```
- Sample ticket (T-20004, HR-ATT-206): First, security.py cleans the text. Next, search matches it to past ticket T-10053 and the HR/Payroll module note. Then the AI returns structured JSON, pipeline.py drops any bad citations and wipes sensitive tech words, and the result is saved and filtered by user role.
- Why not one giant prompt: Dumping all 60 tickets into one prompt would cost more, risk fake citations, and make it harder to enforce security in code.

## 3. How it decides
- R1 (Can AI solve it?): It separates real ERP software problems from requests the system shouldn't handle (like new feature ideas, training, price quotes, data moves, or hardware/VPN issues).
- R2 (Is it clear?): It catches vague or incomplete tickets, lists what details are missing, and writes a clearer version of the ticket. If the AI is offline, a simple backup rule checks the message length and subject.
- R4 (Needs a developer?): It sends deep backend or code bugs (like database locks, background workers, hotfixes, PDF errors, duplicate save bugs, and login token issues) straight to developers instead of regular support.
- R5 (Privacy and security): Even if someone tries to trick the AI inside a ticket, the code keeps secrets safe. It wraps ticket text as untrusted, spots sneaky instructions, keeps normal answers separate from technical fixes, automatically removes sensitive technical words (like hotfix IDs, SQL, or terminal commands), and only shows restricted details based on the viewer's role and name.

## 4. Finding the right sources
Indexes `65` KB docs (`60` tickets + `5` module notes; `practice_tickets.json` blocked). Combines 4 signals via **RRF**: BM25, word/char TF-IDF, `gemini-embedding-001` (3072-dim), and **GraphRAG** (113 nodes inferring true modules). `pipeline.py` drops invalid IDs (`0` hallucinations). Beats single-method or portal-dropdown lookup.

## 5. Techniques and why
I used a mix of smart tools instead of basic shortcuts so the system stays accurate, safe, and cheap. Instead of simple keyword search, I combined hybrid search with AI embeddings to catch both exact error codes and similar meanings (0.9333 citation hits, 0 fakes). Instead of trusting a basic text lookup or dropdown menu, I used GraphRAG (113 nodes) to connect error codes directly to the right past tickets—like linking T-20004 to T-10053—hitting 0.95 module accuracy. Rather than just asking the AI nicely to keep secrets, I locked security directly in the code with a scrubber so restricted fixes never leak (0 leaks on T-20003, T-20004, T-20011, and T-20014). For the AI itself, I picked Gemini 3.5 Flash-Lite with a backup rule system instead of a heavy, expensive model, keeping costs at $0.0015 per ticket while hitting 0.8 clarity F1. Finally, instead of checking everything manually, I ran automated tests to catch bugs early, and all 13/13 passed.

## 6. Results
- Main scores: Solvability accuracy 0.95, clarity F1 0.8, technical routing F1 1.0, citation hit rate 0.9333, average cost $0.0015 per ticket.
- Speed and tests: p95 latency was 3.4674s, and 13/13 tests passed.
- T-20004 miss: Marked clear because the matching error code hid missing details; fix by checking clarity separately.
- T-20005 miss: Marked unsolvable with no citations even though T-10047 ranked #1; fix by separating scope from completeness.
- T-20016 miss: Marked clear and hr_payroll for a vague quote; fix by labeling undecided quotes as unclear and other.

| Metric | Value on practice_tickets |
|---|---|
| solvability_accuracy | 0.95 |
| clarity_f1 | 0.8 |
| technical_routing_f1 | 1.0 |
| citation_hit_rate | 0.9333 |
| avg_cost_usd_per_ticket | 0.0015 |

## 7. Limitations and next steps
- Limits: Small dataset (20 practice, 60 past tickets), borderline clarity mix-ups, regex blind spots, JSON files not scaling well, and 503/404 errors on other Gemini models.
- Next week: Split clarity and solvability prompts, add a 503 fallback chain, move to vector/graph databases, wrap as MCP, and add more test tickets.
- Assumptions: 3.5-flash-lite pricing ($0.30/$2.50 per 1M), portal module dropdown treated as untrusted, and metrics measured with --no-cache.