"""Checks ai-station's Qwen4 through llama-swap, with the Python standard library only.

1. llama-swap lists the model.
2. A streamed text request is answered, and its last chunks carry usage and per-request timings although the
   request did not ask for usage (--enable-force-include-usage, --enable-per-request-metrics).
3. The same ~3k-token prompt twice: the second reports cached tokens (prefix caching with HOST_CHATS).
4. check-screenshot.png (a terminal with an error, code E4898 at line 626) is read: the vision tower works.
5. llama-swap's Activity data has the cached tokens and speeds, and vLLM's Prometheus metrics are reachable
   through /upstream.
6. The retrieval models on the 3060 (retrieval/): one embedding of 2560 numbers, and rerank scores between 0 and
   1 that put the relevant document first.

The first request loads the model (about 3 minutes). Prints one line per check, exits 1 if one fails.

    python3 check.py [--base http://127.0.0.1:8082]
"""

import argparse
import base64
import json
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

MODEL = "Qwen4 35B-A3B 576K (RTX 3090, MTP)"
SCREENSHOT = Path(__file__).with_name("check-screenshot.png")
FAILED: list[str] = []


def report(name: str, ok: bool, detail: str) -> None:
    print(f"{'ok  ' if ok else 'FAIL'} {name}: {detail}", flush=True)
    if not ok:
        FAILED.append(name)


def get(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def post(url: str, body: dict) -> dict:
    req = urllib.request.Request(url, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.load(r)


def chat(base: str, messages: list, max_tokens: int = 40) -> tuple[str, dict, dict]:
    """A streamed chat request without stream_options; returns the text, usage and metrics it carried."""
    body = {
        "model": MODEL,
        "stream": True,
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": messages,
    }
    req = urllib.request.Request(
        f"{base}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    text: list[str] = []
    usage: dict = {}
    metrics: dict = {}
    with urllib.request.urlopen(req, timeout=900) as r:
        for raw in r:
            line = raw.decode(errors="replace").strip()
            if not line.startswith("data:") or line == "data: [DONE]":
                continue
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            metrics = event.get("metrics") or metrics
            for choice in event.get("choices") or ():
                text.append((choice.get("delta") or {}).get("content") or "")
    return "".join(text), usage, metrics


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", default="http://127.0.0.1:8082")
    base = p.parse_args().base

    models = [m["id"] for m in json.loads(get(f"{base}/v1/models"))["data"]]
    report("model listed", MODEL in models, ", ".join(models))

    t0 = time.monotonic()
    text, usage, metrics = chat(base, [{"role": "user", "content": "Reply with exactly: ready"}])
    report("text", "ready" in text.lower(), f"{text.strip()!r} after {time.monotonic() - t0:.0f} s")
    report("usage in stream", "prompt_tokens_details" in usage, json.dumps(usage)[:120])
    report("timings in stream", "mean_itl_ms" in metrics, json.dumps(metrics)[:120])

    context = "The quick brown fox jumps over the lazy dog near the riverbank. " * 250
    for question in ("Which animal jumps?", "Which animal is lazy?"):
        _, usage, _ = chat(base, [{"role": "system", "content": context}, {"role": "user", "content": question}])
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0
    report("prefix cache", cached > 0, f"{cached} of {usage.get('prompt_tokens')} prompt tokens cached")

    image = "data:image/png;base64," + base64.b64encode(SCREENSHOT.read_bytes()).decode()
    question = "Which error code and line number does the error line report? Answer as: code E1234, line 56."
    t0 = time.monotonic()
    text, _, _ = chat(
        base,
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": image}},
                    {"type": "text", "text": question},
                ],
            }
        ],
        max_tokens=60,
    )
    seconds = time.monotonic() - t0
    report("screenshot", "E4898" in text and "626" in text, f"{text.strip()[:80]!r} in {seconds:.1f} s")

    rows = json.loads(get(f"{base}/api/metrics/activity"))["data"]
    last = rows[0]["tokens"] if rows else {}
    report("llama-swap activity", bool(rows) and last.get("tokens_per_second", -1) > 0, json.dumps(last)[:160])
    rows_cached = [r for r in rows if r["tokens"].get("cache_tokens", 0) > 0]
    report("activity cached tokens", bool(rows_cached), f"{len(rows_cached)} of {len(rows)} rows with cache hits")

    prom = get(f"{base}/upstream/{urllib.parse.quote(MODEL)}/metrics").decode()
    hits = [ln for ln in prom.splitlines() if ln.startswith("vllm:prefix_cache_hits_total")]
    report("vLLM /metrics via llama-swap", bool(hits), hits[0] if hits else "not found")

    vectors = post(f"{base}/v1/embeddings", {"model": "qwen3-embedding-4b", "input": "test"})["data"]
    report("embedding", len(vectors) == 1 and len(vectors[0]["embedding"]) == 2560, f"{len(vectors)} vector(s)")
    documents = ["Claire s'occupe des contrats", "pilot three months"]
    ranked = post(
        f"{base}/v1/rerank",
        {"model": "qwen3-reranker-4b", "query": "qui gère les contrats", "documents": documents},
    )["results"]
    scores = {r["index"]: r["relevance_score"] for r in ranked}
    ordered = len(scores) == 2 and all(0 <= s <= 1 for s in scores.values()) and scores[0] > scores[1]
    report("rerank", ordered, ", ".join(f"{documents[i]!r}: {s:.4f}" for i, s in sorted(scores.items())))

    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
