# Anticipatory Commerce Agent (Techfest IIT Bombay — AgentX PS1)

An incremental shopping agent that parses word-by-word requests (including mid-request corrections, late constraints, and Hindi–English code-mixing), triggers counted catalogue searches carefully, and commits early only when a single SKU is pinned and safe against edits.

Built with Python 3.9+ standard library only—no external runtime dependencies.

## Quick Start

```bash
# Score the starter baseline on dev.jsonl
python evaluate.py

# Score our agent and save per-request logs
python evaluate.py --agent agent.py --log outputs/dev_results.jsonl

# Run unit tests
python -m unittest test_agent.py -v

# Start the interactive streaming & microphone voice demo
python demo_server.py
```

## Architecture

- **`nlu.py` (`StreamingNLU`, `ParseState`):** Incremental word-by-word parser supporting longest-phrase synonym matching (e.g., `"casual sneakers"`, `"floaters"`, `"hooded sweatshirt"`), English and Hinglish numbers (`"forty five hundred"`, `"0.8k"`, `"saadhe teen hazaar"`, `"dhai hazaar"`), size-vs-budget disambiguation, correction triggers (`"oops"`, `"sorry"`, `"no, change that"`, `"nahi"`, `"matlab"`), and closing-phrase cues.
- **`agent.py` (`Agent`):** Reads only schema vocabularies (`brand`, `category`, `colour`, and which categories take sizes) from `catalogue.csv` during `__init__`. At runtime, all product lookups go exclusively through counted `tools.search` calls, with stale-hit invalidation on edits, rule-gated early commits, and relaxation fallback in `finish()`.
- **`demo_server.py` & `demo_ui.html`:** Local HTTP server comparing `Agent` against `BaselineAgent` word-by-word, with a `max_wasted_searches` slider and live microphone streaming via the browser Web Speech API (`en-IN`).

## Tunable Search Budget

Set `ANTICIPATORY_MAX_WASTE` (or pass `max_wasted_searches` to `Agent`) to trade off wasted searches against proactive mid-stream prefetching:

| `max_wasted_searches` | Accuracy | Wrong Commits | Searches/Req | Earliness | Score |
|---|---|---|---|---|---|
| `0` (default) | `1.000` | `0` | `1.00` (`0.00` wasted) | `0.84` words (`5.9%`) | **`43.5`** |
| `1` | `1.000` | `0` | `1.74` (`0.74` wasted) | `0.94` words (`6.6%`) | **`42.5`** |
| `2` | `1.000` | `0` | `1.96` (`0.96` wasted) | `0.94` words (`6.6%`) | **`42.1`** |
| `4` | `1.000` | `0` | `2.11` (`1.11` wasted) | `0.95` words (`6.7%`) | **`41.8`** |

## Benchmark Results on `dev.jsonl` (300 requests)

| Metric | Baseline | Our Agent |
|---|---|---|
| **Score** | `20.0` | **`43.5`** |
| **Accuracy** | `0.527` | **`1.000`** |
| **Wrong Commits** | `0` | **`0`** |
| **Wasted Searches** | `0.53` | **`0.00`** |
| **Latency** | `0.00 ms/word` | **`0.06 ms/word`** |

By tag: `plain` **44.1** · `correction` **43.4** · `late_constraint` **42.7** · `code_mixed` **41.2** (all `1.000` accuracy, `0` wrong commits).
