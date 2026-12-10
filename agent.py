"""Anticipatory shopping agent for streaming word-by-word requests.

Extracts filters incrementally, gates speculative searches via tools.search,
and commits early only when a single SKU is pinned and safe against corrections.
"""
from __future__ import annotations

import csv
import os
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import search as search_mod
from nlu import ParseState, StreamingNLU, clean_token

SIZELESS_CATEGORIES_DEFAULT: Set[str] = {"backpacks", "caps", "headphones", "watches", "wallets"}

STOPWORDS = {
    "hi", "hey", "hello", "i", "im", "id", "am", "want", "need", "looking", "for",
    "show", "me", "get", "can", "you", "find", "do", "have", "any", "a", "an",
    "the", "in", "by", "from", "only", "brand", "of", "with", "to", "is", "its",
    "make", "sure", "that", "it", "if", "please", "thanks", "thank", "uh", "um",
    "hmm", "like", "and", "also", "oh", "one", "more", "thing", "ek", "mujhe",
    "mere", "liye", "bhaiya", "dikhao", "na", "kya", "aapke", "paas", "hai",
    "milega", "chahiye", "ka", "ke", "ki", "wala", "aur", "haan", "baat",
}


class Agent:
    """Anticipatory shopping agent compatible with evaluate.py."""

    def __init__(
        self,
        tools,
        max_wasted_searches: Optional[int] = None,
        commit_mode: str = "safe",
        commit_threshold: float = 0.90,
        catalogue_path: Optional[Path] = None,
    ):
        self.tools = tools
        if catalogue_path is None:
            catalogue_path = search_mod.CATALOGUE_PATH

        env_waste = os.environ.get("ANTICIPATORY_MAX_WASTE")
        if max_wasted_searches is not None:
            self.max_wasted_searches = max(0, int(max_wasted_searches))
        elif env_waste is not None:
            self.max_wasted_searches = max(0, int(env_waste))
        else:
            self.max_wasted_searches = 0

        self.commit_mode = os.environ.get("ANTICIPATORY_COMMIT_MODE", commit_mode)
        self.commit_threshold = float(
            os.environ.get("ANTICIPATORY_COMMIT_THRESH", commit_threshold)
        )

        # Read schema vocabularies offline; runtime SKU lookups always use tools.search
        brands: Set[str] = set()
        categories: Set[str] = set()
        colours: Set[str] = set()
        sizes: Set[str] = set()
        sized_categories: Set[str] = set()

        with open(catalogue_path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                brands.add(row["brand"])
                categories.add(row["category"])
                colours.add(row["colour"])
                sz = row["size"].strip()
                if sz:
                    sizes.add(sz)
                    sized_categories.add(row["category"])

        self.sizeless_categories = categories - sized_categories
        if not self.sizeless_categories:
            self.sizeless_categories = set(SIZELESS_CATEGORIES_DEFAULT)

        self.nlu = StreamingNLU(
            brands=brands, categories=categories, colours=colours, sizes=sizes
        )
        self.state: Optional[ParseState] = None

    def start(self, request_id: str) -> None:
        self.request_id = request_id
        self.state = ParseState()
        self.word_idx = 0
        self.searches_used = 0
        self.last_searched_key: Optional[Tuple] = None
        self.last_hits: List[dict] = []
        self.committed_id: Optional[str] = None
        self.unique_since_step: Optional[int] = None
        self.unique_candidate_id: Optional[str] = None

    def _filter_key(self, filters: Dict[str, object]) -> Tuple:
        return tuple(sorted((k, str(v)) for k, v in filters.items() if v is not None))

    def _query_text(self) -> str:
        """Content words so far for keyword tie-breaking inside tools.search."""
        toks = [
            clean_token(w)
            for w in self.state.raw_words
            if clean_token(w) and clean_token(w) not in STOPWORDS
        ]
        return " ".join(toks)

    def _all_expected_slots_filled(self, active: Dict[str, object]) -> bool:
        cat = active.get("category")
        if cat is None:
            return False
        is_sizeless = cat in self.sizeless_categories
        return (
            active.get("colour") is not None
            and active.get("brand") is not None
            and active.get("max_price") is not None
            and (is_sizeless or active.get("size") is not None)
        )

    def _can_search_speculatively(self, active: Dict[str, object]) -> bool:
        max_total = 1 + self.max_wasted_searches
        if self.searches_used >= max_total:
            return False
        # With zero waste budget, allow searching once closing begins OR once all
        # expected slots for the category are filled and settled for >= 1 word.
        if self.max_wasted_searches == 0 and not self.state.in_closing:
            steps_since_update = self.word_idx - self.state.last_update_step
            if not (self._all_expected_slots_filled(active) and steps_since_update >= 1):
                return False
        # Reserve 1 final verification search if we haven't entered closing yet
        if self.max_wasted_searches >= 1 and not self.state.in_closing:
            if self.searches_used >= max_total - 1:
                return False
        return True

    def _invalidate_stale_hits(self, active: Dict[str, object]) -> None:
        """Drop cached search results if current filters contradict them."""
        if not self.last_hits or self.last_searched_key is None:
            return
        key = self._filter_key(active)
        if key == self.last_searched_key:
            return
        prev_dict = dict(self.last_searched_key)
        # If any previously searched filter changed or was removed, hits are stale
        for k, v in prev_dict.items():
            if str(active.get(k)) != v:
                self.last_hits = []
                self.last_searched_key = None
                return
        # If filters only grew and previous result wasn't truncated (k=5), filter locally
        if len(self.last_hits) >= 5:
            self.last_hits = []
            self.last_searched_key = None
            return
        filtered = []
        for cand in self.last_hits:
            mp = active.get("max_price")
            sz = active.get("size")
            br = active.get("brand")
            cl = active.get("colour")
            ct = active.get("category")
            if (
                (mp is None or cand["price"] <= int(mp))
                and (sz is None or cand["size"].lower() == str(sz).lower())
                and (br is None or cand["brand"].lower() == str(br).lower())
                and (cl is None or cand["colour"].lower() == str(cl).lower())
                and (ct is None or cand["category"].lower() == str(ct).lower())
            ):
                filtered.append(cand)
        self.last_hits = filtered
        if len(filtered) == 1:
            self.last_searched_key = key
        elif not filtered:
            self.last_searched_key = None

    def _should_trigger_search(self, active: Dict[str, object]) -> bool:
        if not active:
            return False
        if self.state.in_correction or self.state.pending_number or self.state.pending_correction_prefix:
            return False

        key = self._filter_key(active)
        if key == self.last_searched_key:
            return False

        # If we already narrowed to 1 item earlier and only added max_price
        # (not changed any slot), check cached hit locally first!
        if (
            len(self.last_hits) == 1
            and self.last_searched_key is not None
        ):
            prev_dict = dict(self.last_searched_key)
            # Check if all previous filters still match with identical values
            unchanged = all(str(active.get(k)) == v for k, v in prev_dict.items())
            if unchanged:
                cand = self.last_hits[0]
                mp = active.get("max_price")
                sz = active.get("size")
                br = active.get("brand")
                cl = active.get("colour")
                ct = active.get("category")
                still_ok = (
                    (mp is None or cand["price"] <= int(mp))
                    and (sz is None or cand["size"].lower() == str(sz).lower())
                    and (br is None or cand["brand"].lower() == str(br).lower())
                    and (cl is None or cand["colour"].lower() == str(cl).lower())
                    and (ct is None or cand["category"].lower() == str(ct).lower())
                )
                if still_ok:
                    return False

        # Information sufficiency threshold before spending a search
        cat = active.get("category")
        is_sizeless = cat in self.sizeless_categories
        n_cat_slots = sum(
            1 for k in ("category", "colour", "size", "brand") if active.get(k) is not None
        )
        has_budget = active.get("max_price") is not None

        if self.state.in_closing and len(active) >= 2:
            return True
        if is_sizeless and n_cat_slots >= 3:
            return True
        if is_sizeless and n_cat_slots >= 2 and has_budget:
            return True
        if n_cat_slots >= 4:
            return True
        if n_cat_slots >= 3 and has_budget:
            return True
        return False

    def _run_search(self, filters: Dict[str, object], k: int = 5) -> List[dict]:
        self.searches_used += 1
        self.last_searched_key = self._filter_key(filters)
        self.last_hits = self.tools.search(self._query_text(), filters, k=k)
        return self.last_hits

    def _compute_confidence(self, active: Dict[str, object], hits: List[dict]) -> Tuple[float, str]:
        """Rule-gated confidence score and human-readable reason for committing hits[0]."""
        if self.state.pending_correction_prefix:
            return 0.12, "blocked:correction_prefix"
        if self.state.in_correction or self.state.pending_number or self.state.in_late_constraint:
            return 0.15, "blocked:correction_or_pending"
        if not hits:
            return 0.0, "waiting:no_hits_yet"

        n_hits = len(hits)
        if n_hits > 1:
            # Ambiguous product set — unsafe to commit
            return max(0.05, 0.55 / n_hits), f"waiting:ambiguous({n_hits})"

        # n_hits == 1: unique candidate in the remote catalogue!
        # Risk comes solely from a potential upcoming mid/late correction.
        raw_last = self.state.raw_words[-1].rstrip() if self.state.raw_words else ""
        ends_clause = raw_last.endswith((".", "!", "?", ","))
        last_tok = self.state.tokens[-1] if self.state.tokens else ""
        in_budget_cue = last_tok in {
            "under", "below", "within", "max", "maximum", "budget", "upto", "up", "to",
            "less", "more", "than", "not", "rs", "rupees", "inr", "₹", "around", "approx",
        } or (last_tok == "for" and active.get("max_price") is None)
        in_slot_cue = last_tok in {
            "by", "from", "in", "size", "uk", "waist", "brand", "only", "with", "ka", "ke", "ki",
        }
        steps_since_update = self.word_idx - self.state.last_update_step

        if self.state.in_closing and not ends_clause:
            # Shopper has moved into occasion/recipient/politeness tail
            return 0.99, "commit:closing_discourse"

        if self.commit_mode == "closing_only":
            return 0.78, "waiting:closing_only_mode"

        if self.commit_mode == "aggressive":
            if ends_clause or in_budget_cue or in_slot_cue:
                return 0.70, "blocked:punctuation_or_cue"
            if steps_since_update >= 1:
                return 0.94, "commit:aggressive_settled"
            return 0.85, "waiting:settling"

        # Default "safe" mode:
        # Never commit on punctuation breaks or mid-constraint introducer words where
        # self-corrections or new constraints commonly branch.
        if ends_clause or in_budget_cue or in_slot_cue:
            return 0.82, "blocked:punctuation_or_cue"

        if self._all_expected_slots_filled(active) and steps_since_update >= 1:
            return 0.95, "commit:all_slots_settled"

        cat = active.get("category")
        is_sizeless = cat in self.sizeless_categories
        all_cat_filled = (
            active.get("category") is not None
            and active.get("colour") is not None
            and active.get("brand") is not None
            and (is_sizeless or active.get("size") is not None)
        )
        # If unique for >= 2 subsequent non-correction words (and not ending on punctuation)
        if self.unique_since_step is not None:
            stable_for = self.word_idx - self.unique_since_step
            if stable_for >= 2 and all_cat_filled and steps_since_update >= 1:
                return 0.93, "commit:unique_stable_cat"
            if stable_for >= 3 and steps_since_update >= 1:
                return 0.92, "commit:unique_stable"
        return 0.80, "waiting:settling"

    def observe(self, word: str) -> Optional[dict]:
        self.word_idx += 1
        self.nlu.feed_word(self.state, word)
        active = self.state.active_filters()
        self._invalidate_stale_hits(active)

        if self._should_trigger_search(active) and self._can_search_speculatively(active):
            self._run_search(active, k=5)

        # Track stability of unique hit
        if (
            len(self.last_hits) == 1
            and not self.state.in_correction
            and not self.state.pending_number
            and not self.state.pending_correction_prefix
        ):
            cid = self.last_hits[0]["product_id"]
            if cid != self.unique_candidate_id:
                self.unique_candidate_id = cid
                self.unique_since_step = self.word_idx
        else:
            self.unique_candidate_id = None
            self.unique_since_step = None

        conf, reason = self._compute_confidence(active, self.last_hits)

        out: Dict[str, object] = {
            "filters": dict(self.state.filters),
            "confidence": round(conf, 3),
            "reason": reason,
        }
        if self.state.fuzzy_corrections:
            out["fuzzy"] = list(self.state.fuzzy_corrections)

        if (
            self.committed_id is None
            and len(self.last_hits) == 1
            and conf >= self.commit_threshold
        ):
            self.committed_id = self.last_hits[0]["product_id"]
            out["commit"] = self.committed_id

        return out

    def finish(self) -> Optional[str]:
        active = self.state.active_filters()
        key = self._filter_key(active)

        # If filters match our last search and it returned hits, reuse without extra search
        if key == self.last_searched_key and self.last_hits:
            return self.last_hits[0]["product_id"]

        # Otherwise run final verification search with full request
        q = self._query_text()
        if active or q:
            hits = self.tools.search(q, active, k=5)
            if hits:
                return hits[0]["product_id"]

        # Graceful fallback relaxation if an unseen edge case over-constrained search
        relax_order = ("max_price", "brand", "size", "colour", "category")
        relaxed = dict(active)
        for drop in relax_order:
            if drop in relaxed:
                relaxed.pop(drop)
                hits = self.tools.search(q, relaxed, k=5)
                if hits:
                    return hits[0]["product_id"]

        if self.last_hits:
            return self.last_hits[0]["product_id"]
        return None
