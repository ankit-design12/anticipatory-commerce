# Anticipatory Commerce Agent (Techfest IIT Bombay — AgentX PS1)

An incremental shopping agent that parses word-by-word requests (including mid-request corrections, late constraints, negations, typos, and Hindi–English code-mixing), triggers counted catalogue searches carefully, and commits early only when a single SKU is pinned and safe against edits.

Built with Python 3.9+ standard library only—no external runtime dependencies.

## Quick Start

```bash
# Score the starter baseline on dev.jsonl
python evaluate.py

# Score our agent and save per-request logs
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl

# Score on any new dataset file
python evaluate.py --agent agent.py --data path/to/eval.jsonl

# Run unit tests
python -m unittest test_agent.py -v

# Start the interactive streaming & microphone voice demo
python demo_server.py
```

## Architecture

- **`nlu.py` (`StreamingNLU`, `ParseState`):** Incremental word-by-word parser grounded dynamically in the loaded `catalogue.csv` schema (`brand`, `category`, `colour`, and `size` values, with automatic singularization and colour/category canonicalization). Supports longest-phrase synonym matching, bounded edit-distance-1 typo recovery, English and Hinglish numbers/fractions (`"forty five hundred"`, `"0.8k"`, `"saadhe teen hazaar"`, `"paune do hazaar"`), negation and reset guards (`"not grey"`, `"instead of"`, `"any brand"`), size-vs-budget disambiguation, correction-prefix guards, and closing-phrase cues.
- **`agent.py` (`Agent`):** Reads only attribute vocabularies (`brand`, `category`, `colour`, `size`, and which categories take sizes) from `catalogue.csv` during `__init__`. At runtime, all product lookups go exclusively through counted `tools.search` calls, with monotonic local hit filtering, stale-hit invalidation on edits, risk-gated early commits, and relaxation fallback in `finish()`.
- **`demo_server.py` & `demo_ui.html`:** Local HTTP server comparing `Agent` against `BaselineAgent` word-by-word, with a `max_wasted_searches` slider, batch `.jsonl` evaluation, and live microphone streaming via the browser Web Speech API (`en-IN`).

## Tunable Search Budget

Set `ANTICIPATORY_MAX_WASTE` (or pass `max_wasted_searches` to `Agent`) to trade off wasted searches against proactive mid-stream prefetching:

| `max_wasted_searches` | Accuracy | Wrong Commits | Searches/Req | Earliness | Score |
|---|---|---|---|---|---|
| `0` (default) | `1.000` | `0` | `1.00` (`0.00` wasted) | `0.92` words (`6.4%`) | **`43.8`** |
| `1` | `1.000` | `0` | `1.38` (`0.38` wasted) | `0.92` words (`6.4%`) | **`43.1`** |
| `2` | `1.000` | `0` | `1.56` (`0.56` wasted) | `0.93` words (`6.5%`) | **`42.8`** |
| `4` | `1.000` | `0` | `1.67` (`0.67` wasted) | `0.93` words (`6.5%`) | **`42.6`** |

## Benchmark Results on `dev.jsonl` (300 requests)

| Metric | Baseline | Our Agent |
|---|---|---|
| **Score** | `20.0` | **`43.8`** |
| **Accuracy** | `0.527` | **`1.000`** |
| **Wrong Commits** | `0` | **`0`** |
| **Wasted Searches** | `0.53` | **`0.00`** |
| **Latency** | `0.00 ms/word` | **`~0.10 ms/word`** |

By tag: `plain` **44.2** (`7.0%` early) · `correction` **43.7** (`6.2%` early) · `code_mixed` **43.3** (`5.4%` early) · `late_constraint` **42.9** (`4.9%` early) — all `1.000` accuracy, `0` wrong commits.
