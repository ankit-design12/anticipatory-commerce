"""Streaming NLU for anticipatory shopping requests.

Extracts category, colour, size, brand, and max_price word by word while
tracking mid-request corrections, Hinglish phrases, and closing cues.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

CATEGORY_SYNONYMS: Dict[str, str] = {
    # running shoes
    "running shoes": "running shoes",
    "running shoe": "running shoes",
    "running sneakers": "running shoes",
    "running sneaker": "running shoes",
    "runners": "running shoes",
    "runner": "running shoes",
    "jogging shoes": "running shoes",
    "jogging shoe": "running shoes",
    "jogging sneakers": "running shoes",
    "sports shoes": "running shoes",
    "sport shoes": "running shoes",
    "athletic shoes": "running shoes",
    "marathon shoes": "running shoes",
    "track shoes": "running shoes",
    "trainers": "running shoes",
    "daudne wale joote": "running shoes",
    "running joote": "running shoes",
    # sneakers
    "sneakers": "sneakers",
    "sneaker": "sneakers",
    "casual shoes": "sneakers",
    "casual shoe": "sneakers",
    "casual sneakers": "sneakers",
    "casual sneaker": "sneakers",
    "walking shoes": "sneakers",
    "canvas shoes": "sneakers",
    "skate shoes": "sneakers",
    "tennis shoes": "sneakers",
    "kicks": "sneakers",
    "casual joote": "sneakers",
    # sandals
    "sandals": "sandals",
    "sandal": "sandals",
    "slides": "sandals",
    "slide": "sandals",
    "floaters": "sandals",
    "floater": "sandals",
    "slippers": "sandals",
    "slipper": "sandals",
    "flip flops": "sandals",
    "flip flop": "sandals",
    "flip-flops": "sandals",
    "chappal": "sandals",
    "chappals": "sandals",
    # t-shirts
    "t-shirts": "t-shirts",
    "t-shirt": "t-shirts",
    "tshirts": "t-shirts",
    "tshirt": "t-shirts",
    "t shirts": "t-shirts",
    "t shirt": "t-shirts",
    "tees": "t-shirts",
    "tee": "t-shirts",
    "polo shirt": "t-shirts",
    "polo": "t-shirts",
    # shirts
    "shirts": "shirts",
    "shirt": "shirts",
    "casual shirt": "shirts",
    "casual shirts": "shirts",
    "formal shirt": "shirts",
    "formal shirts": "shirts",
    "button down": "shirts",
    "button-down": "shirts",
    "kameez": "shirts",
    # jeans
    "jeans": "jeans",
    "jean": "jeans",
    "pair of jeans": "jeans",
    "denims": "jeans",
    "denim": "jeans",
    # dresses
    "dresses": "dresses",
    "dress": "dresses",
    "frock": "dresses",
    "gown": "dresses",
    "sundress": "dresses",
    "one piece": "dresses",
    "one-piece": "dresses",
    # kurtas
    "kurtas": "kurtas",
    "kurta": "kurtas",
    "kurti": "kurtas",
    "kurtis": "kurtas",
    # hoodies
    "hoodies": "hoodies",
    "hoodie": "hoodies",
    "hooded sweatshirt": "hoodies",
    "hooded sweatshirts": "hoodies",
    "sweatshirt": "hoodies",
    "sweatshirts": "hoodies",
    # jackets
    "jackets": "jackets",
    "jacket": "jackets",
    "windcheater": "jackets",
    "bomber": "jackets",
    "parka": "jackets",
    "coat": "jackets",
    # track pants
    "track pants": "track pants",
    "track pant": "track pants",
    "trackpants": "track pants",
    "trackpant": "track pants",
    "joggers": "track pants",
    "jogger": "track pants",
    "sweatpants": "track pants",
    "sweat pants": "track pants",
    "track trousers": "track pants",
    "lower": "track pants",
    "lowers": "track pants",
    # backpacks
    "backpacks": "backpacks",
    "backpack": "backpacks",
    "bag pack": "backpacks",
    "bag packs": "backpacks",
    "bagpack": "backpacks",
    "bag-pack": "backpacks",
    "rucksack": "backpacks",
    "rucksacks": "backpacks",
    "daypack": "backpacks",
    "school bag": "backpacks",
    "laptop bag": "backpacks",
    # caps
    "caps": "caps",
    "cap": "caps",
    "baseball cap": "caps",
    "hat": "caps",
    "hats": "caps",
    "topi": "caps",
    # headphones
    "headphones": "headphones",
    "headphone": "headphones",
    "headset": "headphones",
    "headsets": "headphones",
    "earphones": "headphones",
    "earbuds": "headphones",
    # watches
    "watches": "watches",
    "watch": "watches",
    "wrist watch": "watches",
    "wrist watches": "watches",
    "wristwatch": "watches",
    "wristwatches": "watches",
    "timepiece": "watches",
    "ghadi": "watches",
    # wallets
    "wallets": "wallets",
    "wallet": "wallets",
    "billfold": "wallets",
    "cardholder": "wallets",
    "purse": "wallets",
    "batua": "wallets",
}

COLOUR_SYNONYMS: Dict[str, str] = {
    "beige": "beige",
    "cream": "beige",
    "khaki": "beige",
    "off white": "beige",
    "off-white": "beige",
    "sand": "beige",
    "ivory": "beige",
    "black": "black",
    "kaala": "black",
    "kala": "black",
    "kaale": "black",
    "kali": "black",
    "charcoal": "black",
    "blue": "blue",
    "neela": "blue",
    "nila": "blue",
    "neele": "blue",
    "nili": "blue",
    "sky blue": "blue",
    "royal blue": "blue",
    "dark blue": "blue",
    "light blue": "blue",
    "brown": "brown",
    "bhura": "brown",
    "bhoora": "brown",
    "bhure": "brown",
    "bhoori": "brown",
    "chocolate": "brown",
    "coffee": "brown",
    "gold": "gold",
    "golden": "gold",
    "sunehra": "gold",
    "sunehri": "gold",
    "green": "green",
    "hara": "green",
    "hari": "green",
    "hare": "green",
    "emerald": "green",
    "mint": "green",
    "grey": "grey",
    "gray": "grey",
    "slate": "grey",
    "ash": "grey",
    "maroon": "maroon",
    "burgundy": "maroon",
    "wine": "maroon",
    "navy": "navy",
    "navy blue": "navy",
    "dark navy": "navy",
    "midnight blue": "navy",
    "olive": "olive",
    "olive green": "olive",
    "army green": "olive",
    "pink": "pink",
    "gulabi": "pink",
    "gulaabi": "pink",
    "rose": "pink",
    "magenta": "pink",
    "red": "red",
    "laal": "red",
    "lal": "red",
    "crimson": "red",
    "scarlet": "red",
    "silver": "silver",
    "chandi": "silver",
    "tan": "tan",
    "camel": "tan",
    "caramel": "tan",
    "white": "white",
    "safed": "white",
    "saphed": "white",
    "yellow": "yellow",
    "peela": "yellow",
    "pila": "yellow",
    "peeli": "yellow",
    "mustard": "yellow",
}

SIZE_SYNONYMS: Dict[str, str] = {
    "xs": "XS",
    "x-small": "XS",
    "x small": "XS",
    "extra small": "XS",
    "s": "S",
    "small": "S",
    "chhota": "S",
    "m": "M",
    "medium": "M",
    "l": "L",
    "large": "L",
    "bada": "L",
    "xl": "XL",
    "x-large": "XL",
    "x large": "XL",
    "extra large": "XL",
    "xxl": "XXL",
    "2xl": "XXL",
    "xx-large": "XXL",
    "xx large": "XXL",
    "double xl": "XXL",
    "double extra large": "XXL",
}

# Number words (English + Hinglish) used for both sizes and budgets
UNIT_WORDS: Dict[str, float] = {
    "zero": 0, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
    "ek": 1, "do": 2, "teen": 3, "char": 4, "chaar": 4, "paanch": 5, "panch": 5,
    "chhe": 6, "che": 6, "saat": 7, "sat": 7, "aath": 8, "ath": 8,
    "nau": 9, "das": 10, "gyarah": 11, "barah": 12, "terah": 13,
    "chaudah": 14, "pandrah": 15, "solah": 16, "satrah": 17, "atharah": 18,
    "unnees": 19, "bees": 20, "pachees": 25, "pachis": 25,
    "tees": 30, "battis": 32, "chautis": 34, "paintees": 35, "chhatis": 36,
    "chalis": 40, "pachas": 50, "saath": 60, "sattar": 70, "assi": 80, "nabbe": 90,
}

TENS_WORDS: Dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}

SCALE_WORDS: Dict[str, int] = {
    "hundred": 100, "sau": 100, "so": 100,
    "thousand": 1000, "hazaar": 1000, "hazar": 1000,
}

FRACTION_PREFIXES: Dict[str, float] = {
    "dedh": 1.5,   # 1.5x
    "dhai": 2.5,   # 2.5x
    "saadhe": 0.5, # +0.5 before unit
    "sadhe": 0.5,
    "sawa": 0.25,
}

SHOE_NUMERIC_SIZES: Set[str] = {"6", "7", "8", "9", "10", "11"}
JEANS_NUMERIC_SIZES: Set[str] = {"28", "30", "32", "34", "36"}
ALL_NUMERIC_SIZES: Set[str] = SHOE_NUMERIC_SIZES | JEANS_NUMERIC_SIZES

SIZE_PRE_CUES = {"size", "uk", "waist"}
SIZE_POST_CUES = {"uk", "waist", "size", "number"}

BUDGET_PRE_CUES = {
    "under", "below", "within", "max", "budget", "upto", "rs", "rupees", "inr",
}
BUDGET_PRE_PHRASES = {
    ("less", "than"),
    ("not", "more", "than"),
    ("no", "more", "than"),
    ("up", "to"),
    ("at", "most"),
    ("max", "of"),
}
BUDGET_POST_CUES = {"tak", "rupees", "rs"}
BUDGET_POST_PHRASES = {("ke", "andar"), ("se", "kam"), ("se", "neeche")}

CORRECTION_SINGLE = {
    "oops", "sorry", "actually", "wait", "nahi", "nah", "nope", "matlab", "rather",
}
CORRECTION_PHRASES = {
    ("no", "no"),
    ("i", "mean"),
    ("i", "meant"),
    ("make", "that"),
    ("make", "it"),
    ("change", "that"),
    ("change", "it"),
    ("or", "rather"),
    ("scratch", "that"),
    ("wait", "no"),
}

LATE_CONSTRAINT_PHRASES = {
    ("also",),
    ("oh", "and"),
    ("one", "more", "thing"),
    ("make", "sure"),
    ("has", "to", "be"),
    ("aur", "haan"),
    ("ek", "aur", "baat"),
}

# Closing / trailing discourse phrases that never precede a filter change or correction
CLOSING_PREFIXES: List[Tuple[str, ...]] = [
    ("if", "you"),
    ("for", "a"),
    ("for", "an"),
    ("for", "the"),
    ("for", "my"),
    ("for", "office"),
    ("for", "work"),
    ("for", "college"),
    ("for", "gym"),
    ("as",),
    ("need",),
    ("nothing",),
    ("please",),
    ("thanks",),
    ("thank",),
    ("chahiye",),
    ("milega",),
    ("dikhao", "na"),
    ("hai", "kya"),
]


def clean_token(raw: str) -> str:
    """Normalize a surface word for matching while preserving currency/k-suffix/decimals."""
    s = raw.strip().lower()
    s = s.strip(",.!?;:\"'()[]{}")
    return s


def parse_number_phrase(tokens: List[str], start: int) -> Optional[Tuple[int, int]]:
    """Try to parse a numeric or word-based number starting at `start`.

    Returns (value_int, end_idx_exclusive) or None.
    Handles:
      - ₹1500, ₹1,700, 2,500, 1500
      - 0.8k, 1.5k, 9k
      - forty five hundred (4500), two thousand five hundred (2500), fifteen hundred (1500)
      - dhai hazaar (2500), saadhe teen hazaar (3500), pandrah sau (1500), paanch hazaar (5000)
      - standalone number words (eight -> 8, thirty two -> 32)
    """
    n = len(tokens)
    if start >= n:
        return None
    tok = tokens[start]

    # Currency-prefixed or plain digits / 'k' shorthand
    stripped = re.sub(r"^(?:rs\.?|inr|₹|\$)", "", tok).replace(",", "")
    m_k = re.fullmatch(r"(\d+(?:\.\d+)?)k", stripped)
    if m_k:
        return int(round(float(m_k.group(1)) * 1000)), start + 1

    m_num = re.fullmatch(r"\d+(?:\.\d+)?", stripped)
    if m_num:
        val = float(stripped)
        idx = start + 1
        if idx < n and tokens[idx] in SCALE_WORDS:
            val *= SCALE_WORDS[tokens[idx]]
            idx += 1
            # e.g. "2 thousand 5 hundred"
            if idx < n:
                sub = parse_number_phrase(tokens, idx)
                if sub and sub[0] < 1000:
                    val += sub[0]
                    idx = sub[1]
        return int(round(val)), idx

    # Word-based numbers (English & Hindi)
    idx = start
    total = 0.0
    current = 0.0
    consumed = False

    # Check standalone Hindi fraction ("dedh", "dhai") + scale ("hazaar"/"sau")
    if tok in ("dedh", "dhai"):
        frac = FRACTION_PREFIXES[tok]
        if idx + 1 < n and tokens[idx + 1] in SCALE_WORDS:
            return int(round(frac * SCALE_WORDS[tokens[idx + 1]])), idx + 2
        return None

    # Check "saadhe <unit> <scale>" e.g. "saadhe teen hazaar" -> 3.5 * 1000
    if tok in ("saadhe", "sadhe", "sawa"):
        add = FRACTION_PREFIXES[tok]
        if idx + 1 < n and tokens[idx + 1] in UNIT_WORDS:
            base = UNIT_WORDS[tokens[idx + 1]] + add
            if idx + 2 < n and tokens[idx + 2] in SCALE_WORDS:
                return int(round(base * SCALE_WORDS[tokens[idx + 2]])), idx + 3
        return None

    while idx < n:
        w = tokens[idx]
        if w in UNIT_WORDS:
            current += UNIT_WORDS[w]
            consumed = True
            idx += 1
        elif w in TENS_WORDS:
            current += TENS_WORDS[w]
            consumed = True
            idx += 1
        elif w in SCALE_WORDS:
            scale = SCALE_WORDS[w]
            if current == 0:
                current = 1
            if scale == 1000:
                total += current * 1000
                current = 0
                consumed = True
                idx += 1
            else:  # 100 ("forty five hundred" -> 4500); nothing attaches after "hundred"
                total += current * 100
                current = 0
                consumed = True
                idx += 1
                break
        elif w == "and" and consumed and total > 0 and idx + 1 < n and (
            tokens[idx + 1] in UNIT_WORDS or tokens[idx + 1] in TENS_WORDS
        ):
            idx += 1
        else:
            break

    if not consumed:
        return None
    return int(round(total + current)), idx


@dataclass
class ParseState:
    """Current incremental interpretation of a partial shopping request."""

    raw_words: List[str] = field(default_factory=list)
    tokens: List[str] = field(default_factory=list)
    filters: Dict[str, Optional[object]] = field(
        default_factory=lambda: {
            "category": None,
            "colour": None,
            "size": None,
            "brand": None,
            "max_price": None,
        }
    )
    in_correction: bool = False
    in_late_constraint: bool = False
    in_closing: bool = False
    pending_number: bool = False
    last_update_step: int = 0

    def active_filters(self) -> Dict[str, object]:
        return {k: v for k, v in self.filters.items() if v is not None}


class StreamingNLU:
    """Incremental parser over word streams, grounded in catalogue brands & categories."""

    def __init__(self, brands: Set[str], categories: Set[str], colours: Set[str]):
        self.brand_map: Dict[str, str] = {b.lower(): b for b in brands if b}
        self.categories = {c.lower(): c for c in categories if c}
        self.colours = {c.lower(): c for c in colours if c}

        # Combined phrase tables mapped to (slot_name, canonical_value)
        self.phrase_table: Dict[Tuple[str, ...], Tuple[str, str]] = {}
        for k, v in CATEGORY_SYNONYMS.items():
            self.phrase_table[tuple(k.split())] = ("category", v)
        for c in self.categories:
            self.phrase_table.setdefault(tuple(c.split()), ("category", c))
        for k, v in COLOUR_SYNONYMS.items():
            self.phrase_table[tuple(k.split())] = ("colour", v)
        for c in self.colours:
            self.phrase_table.setdefault(tuple(c.split()), ("colour", c))
        for k, v in SIZE_SYNONYMS.items():
            self.phrase_table[tuple(k.split())] = ("size", v)
        for b_low, b_orig in self.brand_map.items():
            self.phrase_table[tuple(b_low.split())] = ("brand", b_orig)

        self.max_phrase_len = max(len(k) for k in self.phrase_table)

    def feed_word(self, state: ParseState, raw_word: str) -> ParseState:
        """Append one word and recompute the full incremental parse cleanly."""
        state.raw_words.append(raw_word)
        tok = clean_token(raw_word)
        state.tokens.append(tok)
        self._reparse(state)
        return state

    def _reparse(self, state: ParseState) -> None:
        toks = state.tokens
        raws = state.raw_words
        n = len(toks)

        filters: Dict[str, Optional[object]] = {
            "category": None,
            "colour": None,
            "size": None,
            "brand": None,
            "max_price": None,
        }
        in_correction = False
        in_late_constraint = False
        in_closing = False
        pending_number = False
        last_step = 0

        i = 0
        while i < n:
            t = toks[i]
            if not t:
                i += 1
                continue

            if not in_closing and not in_correction and any(filters.values()):
                for cp in CLOSING_PREFIXES:
                    L = len(cp)
                    if i + L <= n and tuple(toks[i : i + L]) == cp:
                        in_closing = True
                        break
                if not in_closing and t == "for" and filters["max_price"] is not None:
                    in_closing = True

            corr_hit = False
            for L in (3, 2):
                if i + L <= n and tuple(toks[i : i + L]) in CORRECTION_PHRASES:
                    in_correction = True
                    in_closing = False
                    i += L
                    corr_hit = True
                    break
            if corr_hit:
                continue

            if t in CORRECTION_SINGLE:
                in_correction = True
                in_closing = False
                i += 1
                continue

            if t == "no":
                is_no_more = i + 2 < n and toks[i + 1] == "more" and toks[i + 2] == "than"
                if not is_no_more:
                    in_correction = True
                    in_closing = False
                    i += 1
                    continue

            for lp in LATE_CONSTRAINT_PHRASES:
                L = len(lp)
                if i + L <= n and tuple(toks[i : i + L]) == lp:
                    in_late_constraint = True
                    break

            matched_phrase = False
            for L in range(min(self.max_phrase_len, n - i), 0, -1):
                seg = tuple(toks[i : i + L])
                if seg in self.phrase_table:
                    slot, val = self.phrase_table[seg]
                    filters[slot] = val
                    last_step = i + L
                    in_correction = False
                    in_late_constraint = False
                    i += L
                    matched_phrase = True
                    break
            if matched_phrase:
                continue

            num_res = parse_number_phrase(toks, i)
            if num_res is not None:
                val, end_i = num_res
                prev1 = toks[i - 1] if i >= 1 else ""
                prev2 = tuple(toks[i - 2 : i]) if i >= 2 else ()
                prev3 = tuple(toks[i - 3 : i]) if i >= 3 else ()
                nxt1 = toks[end_i] if end_i < n else ""
                nxt2 = tuple(toks[end_i : end_i + 2]) if end_i + 2 <= n else ()

                has_currency = bool(re.match(r"^(?:rs\.?|inr|₹|\$)", raws[i].lstrip().lower())) or prev1 in {"rs", "rupees", "inr"}
                has_k = bool(re.fullmatch(r"\d+(?:\.\d+)?k", toks[i].lstrip("₹$").replace(",", "")))
                has_budget_pre = (
                    prev1 in BUDGET_PRE_CUES
                    or prev2 in BUDGET_PRE_PHRASES
                    or prev3 in BUDGET_PRE_PHRASES
                    or has_currency
                    or has_k
                )
                has_budget_post = nxt1 in BUDGET_POST_CUES or nxt2 in BUDGET_POST_PHRASES
                has_size_pre = prev1 in SIZE_PRE_CUES
                has_size_post = nxt1 in SIZE_POST_CUES

                sval = str(val)
                if (has_size_pre or has_size_post) and sval in ALL_NUMERIC_SIZES and not has_budget_pre:
                    filters["size"] = sval
                    last_step = end_i
                    in_correction = False
                    in_late_constraint = False
                elif has_budget_pre or has_budget_post or val >= 100:
                    filters["max_price"] = val
                    last_step = end_i
                    in_correction = False
                    in_late_constraint = False
                elif sval in ALL_NUMERIC_SIZES:
                    if end_i == n and not toks[i].isdigit():
                        pending_number = True
                    else:
                        filters["size"] = sval
                        last_step = end_i
                        in_correction = False
                        in_late_constraint = False

                i = end_i
                continue

            i += 1

        state.filters = filters
        state.in_correction = in_correction
        state.in_late_constraint = in_late_constraint
        state.in_closing = in_closing
        state.pending_number = pending_number
        state.last_update_step = last_step
