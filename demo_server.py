"""Local HTTP demo server for the Anticipatory Commerce Agent.

Serves an interactive UI (demo_ui.html) with:
- Word-by-word streaming simulation comparing our Agent vs BaselineAgent
- Live filter prediction, confidence gauge, and early commit visualization
- Tunable max_wasted_searches slider (Stretch Goal)
- Live microphone voice-to-text streaming via browser Web Speech API (Stretch Goal)

Run:
    python demo_server.py
Then open http://127.0.0.1:8765 in Chrome or Edge.
"""
from __future__ import annotations

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from agent import Agent
from evaluate import BaselineAgent, Tools, run as eval_run, summarise as eval_summarise
from search import load_catalogue

HERE = Path(__file__).resolve().parent
CATALOGUE_BY_ID = {row["product_id"]: row for row in load_catalogue()}

PRESETS = [
    {
        "label": "Plain (Early Commit)",
        "tag": "plain",
        "text": "hi, I want Loomsy navy blue casual sneakers within forty five hundred, size 7 if you have it",
    },
    {
        "label": "Mid-Request Correction",
        "tag": "correction",
        "text": "show me maroon size M, oops, XS Tanaro kurta max 1500 for a wedding",
    },
    {
        "label": "Late Constraint",
        "tag": "late_constraint",
        "text": "show me Sonquil headphones under 7,500, also, in blue for my brother",
    },
    {
        "label": "Hindi-English Code-Mixed",
        "tag": "code_mixed",
        "text": "mujhe like kaala Urbanyx jacket budget saadhe teen hazaar, M size milega?",
    },
    {
        "label": "Correction Prefix Guard",
        "tag": "correction",
        "text": "Strydo jogging shoes not more than twenty five hundred size 10 UK in white make that in red need it this week",
    },
    {
        "label": "Typos & Currency",
        "tag": "typo",
        "text": "hi, I want Lomsy navy sneekers size-7 under ₹ 4500/- if you have it",
    },
    {
        "label": "Negation Handling",
        "tag": "negation",
        "text": "need Zentrail trackpants in black, not grey, size M within 2 k for the gym",
    },
]


def simulate_stream(text: str, max_waste: int = 0) -> dict:
    import time
    words = text.strip().split()
    tools = Tools()
    agent = Agent(tools, max_wasted_searches=max_waste)
    agent.start("demo-live")

    base_tools = Tools()
    baseline = BaselineAgent(base_tools)
    baseline.start("demo-live")

    steps = []
    committed_step = None
    committed_id = None
    latencies_ms = []
    for idx, word in enumerate(words, 1):
        t0 = time.perf_counter()
        out = agent.observe(word) or {}
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        baseline.observe(word)
        commit_id = out.get("commit")
        if commit_id and committed_id is None:
            committed_id = commit_id
            committed_step = idx
        steps.append(
            {
                "step": idx,
                "word": word,
                "filters": out.get("filters", {}),
                "confidence": out.get("confidence", 0.0),
                "reason": out.get("reason", ""),
                "fuzzy": out.get("fuzzy", []),
                "commit": commit_id,
                "commit_product": CATALOGUE_BY_ID.get(commit_id) if commit_id else None,
                "searches_so_far": tools.searches,
                "in_correction": agent.state.in_correction,
                "in_closing": agent.state.in_closing,
                "pending_prefix": agent.state.pending_correction_prefix,
                "latency_ms": round(latencies_ms[-1], 3),
            }
        )

    final_id = agent.finish() or committed_id
    base_final = baseline.finish()
    avg_lat = round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0
    return {
        "words": words,
        "steps": steps,
        "agent": {
            "final_id": final_id,
            "final_product": CATALOGUE_BY_ID.get(final_id),
            "committed_step": committed_step,
            "early_words": (len(words) - committed_step) if committed_step else 0,
            "searches": tools.searches,
            "wasted": max(0, tools.searches - 1),
            "avg_latency_ms": avg_lat,
        },
        "baseline": {
            "final_id": base_final,
            "final_product": CATALOGUE_BY_ID.get(base_final),
            "searches": base_tools.searches,
        },
    }


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        return

    def _send_json(self, obj: dict, status: int = 200) -> None:
        data = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        if self.path == "/api/presets":
            self._send_json({"presets": PRESETS})
            return
        if self.path in ("/", "/index.html"):
            html = (HERE / "demo_ui.html").read_bytes()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(html)))
            self.end_headers()
            self.wfile.write(html)
            return
        self.send_error(404)

    def do_POST(self):
        if self.path == "/api/simulate":
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            text = str(body.get("text", ""))
            max_waste = int(body.get("max_waste", 0))
            self._send_json(simulate_stream(text, max_waste=max_waste))
            return
        if self.path == "/api/eval_batch":
            import os
            import time
            length = int(self.headers.get("Content-Length", "0"))
            body = json.loads(self.rfile.read(length) or b"{}")
            raw_jsonl = str(body.get("jsonl", ""))
            max_waste = int(body.get("max_waste", 0))
            requests = [json.loads(line) for line in raw_jsonl.splitlines() if line.strip()]
            if not requests:
                self._send_json({"error": "No valid JSONL request rows provided."}, status=400)
                return
            os.environ["ANTICIPATORY_MAX_WASTE"] = str(max_waste)
            t0 = time.perf_counter()
            res, per_word = eval_run(Agent, requests)
            wall_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            base_res, _ = eval_run(BaselineAgent, requests)
            self._send_json({
                "summary": eval_summarise(res),
                "baseline": eval_summarise(base_res),
                "wall_ms": wall_ms,
                "mean_word_ms": round((sum(per_word) / len(per_word)) * 1000.0, 3) if per_word else 0.0,
                "rows": [
                    {
                        "id": r["id"],
                        "target": r["target"],
                        "final": r["final"],
                        "correct": r["correct"],
                        "wrong_commits": r["wrong_commits"],
                        "early_words": r["early_words"],
                        "searches": r["searches"],
                        "score": round(r["score"] * 100.0, 1),
                    }
                    for r in res[:50]
                ],
            })
            return
        self.send_error(404)


def main(host: str = "127.0.0.1", port: int = 8765) -> None:
    server = ThreadingHTTPServer((host, port), DemoHandler)
    print(f"Anticipatory Commerce Demo running at http://{host}:{port}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
