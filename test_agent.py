"""Unit tests for StreamingNLU and Anticipatory Commerce Agent."""
import unittest

from agent import Agent
from evaluate import Tools
from nlu import ParseState, StreamingNLU
from search import load_catalogue


class TestStreamingNLUAndAgent(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cat = load_catalogue()
        cls.nlu = StreamingNLU(
            brands={r["brand"] for r in cat},
            categories={r["category"] for r in cat},
            colours={r["colour"] for r in cat},
        )

    def _parse(self, text: str) -> ParseState:
        st = ParseState()
        for w in text.split():
            self.nlu.feed_word(st, w)
        return st

    def test_compound_numbers_and_budget_vs_size(self):
        st = self._parse("hi, I want Loomsy navy blue casual sneakers within forty five hundred, size 7 if you have it")
        self.assertEqual(st.filters["brand"], "Loomsy")
        self.assertEqual(st.filters["colour"], "navy")
        self.assertEqual(st.filters["category"], "sneakers")
        self.assertEqual(st.filters["max_price"], 4500)
        self.assertEqual(st.filters["size"], "7")
        self.assertTrue(st.in_closing)

    def test_mid_and_late_corrections(self):
        st = self._parse("show me XS olive green shirt. no, change that to extra large")
        self.assertEqual(st.filters["category"], "shirts")
        self.assertEqual(st.filters["colour"], "olive")
        self.assertEqual(st.filters["size"], "XL")

        st2 = self._parse("hey, do you have any red, oops, navy bag pack Carrafel brand")
        self.assertEqual(st2.filters["colour"], "navy")
        self.assertEqual(st2.filters["category"], "backpacks")
        self.assertEqual(st2.filters["brand"], "Carrafel")

    def test_hinglish_code_mixed_and_fractions(self):
        st = self._parse("mujhe like kaala Urbanyx jacket budget saadhe teen hazaar, M size milega?")
        self.assertEqual(st.filters["colour"], "black")
        self.assertEqual(st.filters["brand"], "Urbanyx")
        self.assertEqual(st.filters["category"], "jackets")
        self.assertEqual(st.filters["max_price"], 3500)
        self.assertEqual(st.filters["size"], "M")

        st2 = self._parse("bhaiya, dikhao olive Urbanyx jacket size S dhai hazaar tak chahiye please")
        self.assertEqual(st2.filters["max_price"], 2500)
        self.assertEqual(st2.filters["size"], "S")

        st3 = self._parse("mujhe Urbanyx olive jacket size S paune do hazaar tak chahiye")
        self.assertEqual(st3.filters["max_price"], 1750)

    def test_typos_negation_and_indian_currency_formats(self):
        st = self._parse("show me Lomsy navy sneekers size-7 under ₹ 4500/-")
        self.assertEqual(st.filters["brand"], "Loomsy")
        self.assertEqual(st.filters["colour"], "navy")
        self.assertEqual(st.filters["category"], "sneakers")
        self.assertEqual(st.filters["size"], "7")
        self.assertEqual(st.filters["max_price"], 4500)
        self.assertTrue(len(st.fuzzy_corrections) >= 2)

        st_neg = self._parse("need Urbanyk jacket in olive not black size S within 2 k")
        self.assertEqual(st_neg.filters["brand"], "Urbanyx")
        self.assertEqual(st_neg.filters["colour"], "olive")
        self.assertEqual(st_neg.filters["size"], "S")
        self.assertEqual(st_neg.filters["max_price"], 2000)

        st_pos = self._parse("show me Strydo's black medum joggers 1000-2000 instead of grey")
        self.assertEqual(st_pos.filters["brand"], "Strydo")
        self.assertEqual(st_pos.filters["colour"], "black")
        self.assertEqual(st_pos.filters["size"], "M")
        self.assertEqual(st_pos.filters["max_price"], 2000)

        st_reset = self._parse("Loomsy navy sneakers size 7 under 4500, any brand")
        self.assertIsNone(st_reset.filters["brand"])

    def test_universal_schema_adaptation(self):
        # Verify NLU adapts to completely unseen categories, colours, brands, and sizes
        custom_nlu = StreamingNLU(
            brands={"AeroPulse"},
            categories={"boots", "accessories"},
            colours={"teal", "gray"},
            sizes={"42", "3XL"},
        )
        st = ParseState()
        for w in "show me AeroPulse grey boot size 42 under 3000 please".split():
            custom_nlu.feed_word(st, w)
        self.assertEqual(st.filters["brand"], "AeroPulse")
        self.assertEqual(st.filters["colour"], "gray")
        self.assertEqual(st.filters["category"], "boots")
        self.assertEqual(st.filters["size"], "42")
        self.assertEqual(st.filters["max_price"], 3000)

        st2 = ParseState()
        for w in "AeroPulse teal accessory 3XL".split():
            custom_nlu.feed_word(st2, w)
        self.assertEqual(st2.filters["category"], "accessories")
        self.assertEqual(st2.filters["colour"], "teal")
        self.assertEqual(st2.filters["size"], "3XL")

    def test_correction_prefix_prevents_premature_commit(self):
        # Must not commit on 'make' (start of 'make that') or 'size' (post-cue of 'M size')
        for mode in ("safe", "aggressive"):
            for words, expected in (
                (
                    "Strydo jogging shoes not more than twenty five hundred size 10 UK in white make that in red need it this week".split(),
                    "P0073",
                ),
                (
                    "get me Zentrail gray joggers within 1700 rupees, M size wait, I meant black need it this week".split(),
                    "P0841",
                ),
            ):
                tools = Tools()
                agent = Agent(tools, max_wasted_searches=1, commit_mode=mode)
                agent.start("prefix-guard")
                commits = []
                for idx, w in enumerate(words, 1):
                    out = agent.observe(w) or {}
                    if out.get("commit"):
                        commits.append((idx, out["commit"]))
                final = agent.finish() or (commits[-1][1] if commits else None)
                self.assertEqual(final, expected)
                for _, cid in commits:
                    self.assertEqual(cid, expected)

    def test_unseen_paraphrases(self):
        st = self._parse("need dark blue trainers by Strydo size nine under rs.2500 for office")
        self.assertEqual(st.filters["category"], "running shoes")
        self.assertEqual(st.filters["size"], "9")
        self.assertEqual(st.filters["max_price"], 2500)

        st2 = self._parse("show me chappal in safed by Urbanyx uk 7")
        self.assertEqual(st2.filters["category"], "sandals")
        self.assertEqual(st2.filters["colour"], "white")
        self.assertEqual(st2.filters["size"], "7")

    def test_tunable_max_wasted_searches_budget(self):
        words = "Urbanyx olive green hooded sweatshirt small below one thousand five hundred for office".split()
        for limit in (0, 1, 2):
            tools = Tools()
            agent = Agent(tools, max_wasted_searches=limit)
            agent.start("test-req")
            for w in words:
                agent.observe(w)
            final = agent.finish()
            self.assertEqual(final, "P0678")
            self.assertLessEqual(tools.searches, 1 + limit)


if __name__ == "__main__":
    unittest.main()
