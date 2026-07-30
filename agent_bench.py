#!/usr/bin/env python3
"""Agentic backend benchmark — E4B vs qwen35b vs Groq gpt-oss, on REAL project use cases.

Holds the project/data constant (veralab cosmetics: the richest agentic pipeline —
routine multi-agent Orchestrator→IngredientAnalyst→ProductMatcher→RoutinePlanner with
retrieve_documents / search_products tools) and varies ONLY the answer brain, so the
comparison isolates the backend. The 20 queries are phrased to push the routing gate
toward the MULTI-AGENT path (routine-building, compare-and-choose, analyze-then-match).

Objective metrics per query (no soft judge):
  - completed:      got `event: end` success, no error/exception
  - agent_path:     the multi-agent fired (≥1 agent or ≥1 tool call)
  - tool_calls:     count of `event: step` with state=start (real tool invocations)
  - agents:         distinct agent names seen (multi-agent depth)
  - answer_len:     chars of streamed answer (content deltas)
  - degenerate:     agent_path fired BUT answer_len < 150 → agentic FAILURE (the
                    loop ran tools then produced (almost) no answer — the E4B flaky mode)
  - latency_s:      wall-clock

CRITICAL: the request NEVER sends a `model` field. The in-chat model switcher
(body `model`) routes through a different code path that BREAKS the multi-agent
(0 tool calls, ~52-char degenerate answer) — verified. The agent must run on the
DEFAULT brain, which is selected by the rag's ENV. So each backend = a rag env
config + restart, and `--backend` here is just the label for the results:
  e4b      → rag with EXODUS_MAIN_MODEL=gemma  (default; the running rag)
  qwen35b  → rag with EXODUS_MAIN_MODEL=35b    (restart rag with this env)
  groq     → rag with CHAT_CLOUD_PROVIDER=groq (restart rag with key+model)

Usage (set the rag env + restart BEFORE each backend, then):
  python3 agent_bench.py --backend e4b|qwen35b|groq --base http://127.0.0.1:8403 --user <uid>
Results append to agent_bench_results.json next to this file.
"""
import argparse, json, time, urllib.request, urllib.error, os

# Agentic-leaning queries: each pushes toward the routine multi-agent (build/compare/
# analyze-then-recommend over the product catalog). Real cosmetics use cases.
QUERIES = [
    ("routine",        "Costruiscimi una routine completa mattina e sera per pelle con acne."),
    ("routine",        "Routine anti-age completa per over 50 con prodotti specifici."),
    ("routine",        "Routine per pelle sensibile e arrossata, passo per passo."),
    ("routine",        "Routine idratante per pelle secca in inverno, mattina e sera."),
    ("compare-choose", "Confronta tre idratanti e scegli il migliore rapporto qualità/prezzo."),
    ("compare-choose", "Confronta due sieri alla vitamina C e dimmi quale per le macchie."),
    ("compare-choose", "Tra i vostri detergenti, quale per pelle grassa e quale per secca? Confrontali."),
    ("analyze-match",  "Analizza gli ingredienti e consigliami un trattamento per i pori dilatati."),
    ("analyze-match",  "Ho rosacea: analizza cosa evitare e trova prodotti adatti."),
    ("analyze-match",  "Pelle mista con zona T grassa: analizza e proponi prodotti mirati."),
    ("multi-step",     "Per pelle grassa con macchie: trova un detergente, poi un trattamento, poi una protezione."),
    ("multi-step",     "Pelle con acne: detergente delicato, esfoliante chimico e idratante non comedogeno."),
    ("multi-constraint","Cerco prodotti vegani, senza profumo e sotto i 30 euro per pelle sensibile."),
    ("multi-constraint","Crema viso cruelty-free, con SPF, adatta a pelle mista, budget 40 euro."),
    ("ingredient-deep","Quali vostri prodotti contengono retinolo e come li introduco gradualmente?"),
    ("ingredient-deep","Voglio acido ialuronico e niacinamide insieme: quali prodotti e in che ordine?"),
    ("claim-verify",   "Un prodotto promette 'elimina le rughe in 7 giorni': verifica sugli INCI ed è credibile?"),
    ("pregnancy",      "Sono incinta: analizza quali ingredienti evitare e trova prodotti sicuri tra i vostri."),
    ("budget-plan",    "Ho 25 anni, pelle normale, 50 euro: costruiscimi il kit ideale e spiega le scelte."),
    ("sun-care",       "Pelle sensibile ed esposizione al sole: trova i prodotti e dammi l'ordine d'uso."),
]

BACKENDS = ("e4b", "qwen35b", "groq")  # label only — the rag ENV selects the brain
DEGENERATE_MAX = 150  # agent fired but answer shorter than this = agentic failure


def run_query(base, user, agent, backend, query, timeout=240):
    # NEVER send `model` — the switcher path breaks the multi-agent. The brain is
    # whatever the rag's env makes the DEFAULT (set + restart before each backend).
    body = {"message": query, "user_id": user, "agent_id": agent,
            "session_id": f"bench-{backend}-{int(time.time()*1000)}"}
    req = urllib.request.Request(f"{base}/query", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    t0 = time.time()
    tool_calls = 0
    agents = set()
    answer = []
    completed = False
    error = None
    cur = None
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            for raw in r:
                line = raw.decode("utf-8", "replace").rstrip("\n")
                if line.startswith("event:"):
                    cur = line[6:].strip()
                elif line.startswith("data:"):
                    try:
                        d = json.loads(line[5:].strip())
                    except Exception:
                        continue
                    if cur == "step" and d.get("state") == "start" and d.get("tool"):
                        tool_calls += 1
                    elif cur == "agent" and d.get("agent"):
                        agents.add(d["agent"])
                    elif cur == "error" or (isinstance(d, dict) and d.get("error")):
                        error = str(d.get("error"))[:200]
                    elif cur == "end":
                        completed = bool(d.get("success", True))
                    elif isinstance(d, dict) and isinstance(d.get("content"), str):
                        answer.append(d["content"])
    except Exception as e:  # noqa
        error = f"{type(e).__name__}: {e}"
    alen = sum(len(a) for a in answer)
    agent_path = tool_calls > 0 or len(agents) > 0
    return {
        "latency_s": round(time.time() - t0, 1),
        "completed": completed and not error,
        "agent_path": agent_path,
        "tool_calls": tool_calls,
        "agents": len(agents),
        "answer_len": alen,
        "degenerate": agent_path and (completed and not error) and alen < DEGENERATE_MAX,
        "error": error,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8403")
    ap.add_argument("--user", required=True)
    ap.add_argument("--agent", default="bench-agent")
    ap.add_argument("--limit", type=int, default=len(QUERIES))
    ap.add_argument("--delay", type=float, default=2.0, help="pause between queries (anti cross-contamination)")
    args = ap.parse_args()

    out = []
    print(f"\n=== backend={args.backend}  base={args.base}  n={min(args.limit,len(QUERIES))} ===")
    print("   #  res  tag             lat   tools agents  len   notes")
    for i, (tag, q) in enumerate(QUERIES[:args.limit], 1):
        r = run_query(args.base, args.user, args.agent, args.backend, q)
        r.update({"i": i, "tag": tag, "query": q, "backend": args.backend})
        out.append(r)
        res = "ERR" if not r["completed"] else ("DGN" if r["degenerate"] else ("AGT" if r["agent_path"] else "fast"))
        note = r["error"] if r["error"] else ("degenerato!" if r["degenerate"] else ("no-agent" if not r["agent_path"] else ""))
        print(f"  {i:2d}  {res:4s} {tag:15s} {r['latency_s']:5.1f}s  {r['tool_calls']:3d}   {r['agents']:3d}   {r['answer_len']:5d}  {note}")
        time.sleep(args.delay)

    ok = [r for r in out if r["completed"]]
    ag = [r for r in ok if r["agent_path"]]
    n = len(ok)
    agg = {
        "backend": args.backend, "n": len(out),
        "completed": n,
        "agent_path": len(ag),
        "degenerate": sum(1 for r in ok if r["degenerate"]),
        "avg_tool_calls": round(sum(r["tool_calls"] for r in ag)/len(ag), 1) if ag else 0,
        "avg_agents": round(sum(r["agents"] for r in ag)/len(ag), 1) if ag else 0,
        "avg_answer_len": round(sum(r["answer_len"] for r in ag)/len(ag)) if ag else 0,
        "avg_latency_s": round(sum(r["latency_s"] for r in ok)/n, 1) if n else 0,
    }
    print(f"\n  RIASSUNTO {args.backend}: completati {n}/{len(out)} | agent-path {len(ag)} | degenerati {agg['degenerate']}")
    print(f"    su agent-path: avg tool-calls {agg['avg_tool_calls']} | avg agenti {agg['avg_agents']} | avg len {agg['avg_answer_len']} | avg latenza {agg['avg_latency_s']}s")

    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "agent_bench_results.json")
    prev = []
    if os.path.exists(path):
        try: prev = json.load(open(path))
        except Exception: prev = []
    json.dump(prev + [{"summary": agg, "runs": out}], open(path, "w"), ensure_ascii=False, indent=2)
    print(f"    saved → {path}")


if __name__ == "__main__":
    main()
