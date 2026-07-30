#!/usr/bin/env python3
"""Hammer agentic benchmark — does a tiny Hammer model drive a multi-step tool loop
on OUR real cosmetics domain? Tests Hammer's NATIVE code-fence tool format (parsed by
the adapter here) against the real search_products endpoint. Compare 3b / 1.5b / 0.5b.

Standalone (NOT wired into llama_index) → zero risk to the production answer path.
Serve a Hammer GGUF via llama-server (--jinja) on --port, then run this.

Usage:
  python3 hammer_bench.py --port 8014 --label hammer-3b --user <uid>
"""
import argparse, json, re, time, urllib.request

# Real cosmetics tools (OpenAI format — llama-server renders them via Hammer's template).
TOOLS = [
    {"type": "function", "function": {
        "name": "search_products",
        "description": "Search the cosmetics catalog by skin need, concern, or ingredient. Returns matching products.",
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "focused need, e.g. 'gentle cleanser for oily skin'"},
            "top_k": {"type": "integer", "description": "how many products", "default": 6}},
            "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "respond",
        "description": "Deliver the final answer to the user once you have enough product info.",
        "parameters": {"type": "object", "properties": {
            "message": {"type": "string", "description": "the final recommendation"}},
            "required": ["message"]}}},
]

QUERIES = [
    ("oily-skin",   "Ho la pelle grassa, trova e consigliami i prodotti giusti."),
    ("routine",     "Costruiscimi una routine per pelle con acne: cerca un detergente e un trattamento."),
    ("compare",     "Confronta prodotti per pelle secca e scegli il migliore."),
    ("ingredient",  "Cerca prodotti con niacinamide e dimmi a cosa servono."),
]


def parse_hammer(content: str):
    """Adapter: Hammer emits tool calls as a code-fenced JSON list/object. Parse → calls."""
    if not content:
        return []
    m = re.search(r"```(?:json|python)?\s*(.*?)\s*```", content, re.DOTALL)
    body = (m.group(1) if m else content).strip()
    for attempt in (body, body.replace("'", '"')):
        try:
            data = json.loads(attempt)
            return data if isinstance(data, list) else [data]
        except Exception:
            continue
    return []


def call_llm(base, messages):
    req = urllib.request.Request(f"{base}/v1/chat/completions",
        data=json.dumps({"messages": messages, "tools": TOOLS, "temperature": 0.0, "max_tokens": 512}).encode(),
        headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.load(r)
    msg = d["choices"][0]["message"]
    msg["content"] = msg.get("content") or ""   # llama-server null content breaks replay
    if msg.get("tool_calls"):   # llama-server parsed structured tool_calls
        calls = [{"id": tc.get("id"), "name": tc["function"]["name"],
                  "arguments": json.loads(tc["function"].get("arguments") or "{}")}
                 for tc in msg["tool_calls"]]
        return calls, msg
    return [{"id": None, **c} for c in parse_hammer(msg["content"])], msg


def exec_search(base_rag, user, args):
    """Execute search_products against the REAL endpoint → real product names."""
    try:
        req = urllib.request.Request(f"{base_rag}/search-products",
            data=json.dumps({"query": args.get("query", ""), "user_id": user, "top_k": int(args.get("top_k", 6) or 6)}).encode(),
            headers={"Content-Type": "application/json"}, method="POST")
        with urllib.request.urlopen(req, timeout=40) as r:
            d = json.loads(r.read().decode("utf-8", "replace"), strict=False)
        names = [p.get("product_name", "?") for p in (d.get("products") or [])][:6]
        return json.dumps({"products": names})
    except Exception as e:
        return json.dumps({"error": str(e)})


def run_query(base, base_rag, user, query, max_steps=6):
    messages = [{"role": "user", "content": query}]
    tool_calls, steps, used_search, responded = 0, 0, False, False
    while steps < max_steps:
        steps += 1
        calls, raw_msg = call_llm(base, messages)
        if not calls:
            break
        messages.append(raw_msg)  # preserve content + any structured tool_calls for replay
        done = False
        for c in calls:
            name = c.get("name"); args = c.get("arguments", {})
            tool_calls += 1
            tmsg = {"role": "tool", "content": "{}"}
            if c.get("id"):   # structured path → key by tool_call_id
                tmsg["tool_call_id"] = c["id"]
            else:             # code-fence path → key by name
                tmsg["name"] = name
            if name == "search_products":
                used_search = True
                tmsg["content"] = exec_search(base_rag, user, args)
                messages.append(tmsg)
            elif name == "respond":
                responded = True; done = True
                break
            else:
                messages.append(tmsg)
        if done:
            break
    return {"steps": steps, "tool_calls": tool_calls, "used_search": used_search, "responded": responded}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--user", required=True)
    ap.add_argument("--rag", default="http://127.0.0.1:8403")
    args = ap.parse_args()
    base = f"http://127.0.0.1:{args.port}"
    print(f"\n=== {args.label} (port {args.port}) ===")
    ok = 0
    for tag, q in QUERIES:
        t0 = time.time()
        r = run_query(base, args.rag, args.user, q)
        good = r["used_search"] and r["responded"]
        ok += 1 if good else 0
        print(f"  [{'OK ' if good else 'weak'}] {tag:12s} steps={r['steps']} tool_calls={r['tool_calls']} "
              f"search={'Y' if r['used_search'] else 'N'} responded={'Y' if r['responded'] else 'N'} {round(time.time()-t0,1)}s")
    print(f"  --> {args.label}: {ok}/{len(QUERIES)} query con search+respond (agentic completo)")


if __name__ == "__main__":
    main()
