#!/usr/bin/env python3
"""
test_verify_bib.py — Unit tests for the offline (non-API) logic in verify_bib.py.
Run with: python test_verify_bib.py
"""

import unittest
from verify_bib import (
    normalize_text,
    title_similarity,
    extract_last_names,
    extract_authors_full,
    author_overlap,
    score_crossref_match,
    score_semantic_match,
    CONFIDENCE_VERIFIED,
)


class TestNormalization(unittest.TestCase):
    def test_latex_braces(self):
        self.assertEqual(normalize_text("{P}hysics-{I}nformed"), "physics-informed")

    def test_latex_commands(self):
        self.assertEqual(normalize_text("Peri{\\'c}"), "peric")

    def test_whitespace(self):
        self.assertEqual(normalize_text("  a   b  "), "a b")

    def test_empty(self):
        self.assertEqual(normalize_text(""), "")


class TestTitleSimilarity(unittest.TestCase):
    def test_identical(self):
        t = "Physics-informed neural networks"
        self.assertAlmostEqual(title_similarity(t, t), 1.0)

    def test_latex_vs_plain(self):
        a = "Analysis of {F}inite {E}lement methods"
        b = "Analysis of Finite Element methods"
        self.assertGreater(title_similarity(a, b), 0.95)

    def test_totally_different(self):
        a = "Physics-informed neural networks"
        b = "Genome sequencing of Antarctic krill"
        self.assertLess(title_similarity(a, b), 0.3)

    def test_partial_match(self):
        a = "Deep learning for partial differential equations"
        b = "Deep learning for solving differential equations"
        self.assertGreater(title_similarity(a, b), 0.7)


class TestAuthorParsing(unittest.TestCase):
    def test_last_comma_first(self):
        s = "Raissi, Maziar and Perdikaris, Paris and Karniadakis, George E"
        self.assertEqual(extract_last_names(s),
                         ["raissi", "perdikaris", "karniadakis"])

    def test_first_last(self):
        s = "Maziar Raissi and Paris Perdikaris"
        self.assertEqual(extract_last_names(s), ["raissi", "perdikaris"])

    def test_single_author(self):
        s = "Holzapfel, Gerhard A"
        self.assertEqual(extract_last_names(s), ["holzapfel"])

    def test_empty(self):
        self.assertEqual(extract_last_names(""), [])


class TestAuthorOverlap(unittest.TestCase):
    def test_perfect_match(self):
        bib = "Raissi, Maziar and Perdikaris, Paris"
        source = ["Maziar Raissi", "Paris Perdikaris"]
        self.assertAlmostEqual(author_overlap(bib, source), 1.0)

    def test_partial_match(self):
        bib = "Raissi, Maziar and Perdikaris, Paris and Karniadakis, George"
        source = ["Maziar Raissi", "Unknown Person"]
        self.assertAlmostEqual(author_overlap(bib, source), 1/3, places=2)

    def test_no_match(self):
        bib = "Smith, John"
        source = ["Alice Johnson"]
        self.assertAlmostEqual(author_overlap(bib, source), 0.0)

    def test_first_initial_must_match(self):
        """Same last name but different first initial should NOT match."""
        bib = "Sun, WaiChing"
        source = ["Jane Sun"]  # 'J' vs 'W'
        self.assertAlmostEqual(author_overlap(bib, source), 0.0)

    def test_first_initial_match_initials_only(self):
        """Initials with periods should still match full first names."""
        bib = "Raissi, M."
        source = ["Maziar Raissi"]
        self.assertAlmostEqual(author_overlap(bib, source), 1.0)

    def test_missing_first_name_falls_back(self):
        """When source has only family name, fall back to last-name match."""
        bib = "Sun, WaiChing"
        source = ["Sun"]  # no first initial available
        self.assertAlmostEqual(author_overlap(bib, source), 1.0)

    def test_hallucinated_first_name_detected(self):
        """LLM hallucination: real last names with wrong first names."""
        bib = "Bahmani, Behzad and Sun, WaiChing"
        source = ["Alice Bahmani", "John Sun"]  # wrong first names
        self.assertAlmostEqual(author_overlap(bib, source), 0.0)


class TestExtractAuthorsFull(unittest.TestCase):
    def test_last_comma_first(self):
        result = extract_authors_full("Raissi, Maziar and Perdikaris, P.")
        self.assertEqual(result, [("raissi", "m"), ("perdikaris", "p")])

    def test_first_last(self):
        result = extract_authors_full("Maziar Raissi and Paris Perdikaris")
        self.assertEqual(result, [("raissi", "m"), ("perdikaris", "p")])

    def test_compound_first_name(self):
        result = extract_authors_full("Sun, WaiChing")
        self.assertEqual(result, [("sun", "w")])

    def test_ignores_others(self):
        result = extract_authors_full("Paszke, Adam and others")
        self.assertEqual(result, [("paszke", "a")])


class TestCrossRefScoring(unittest.TestCase):
    """Test score_crossref_match with a synthetic CrossRef item."""

    def _make_entry(self, **kw):
        base = {"ID": "test", "ENTRYTYPE": "article",
                "title": "Test Paper", "author": "Doe, John",
                "year": "2020", "journal": "Test Journal"}
        base.update(kw)
        return base

    def _make_cr_item(self, title="Test Paper", year=2020,
                       authors=None, journal="Test Journal"):
        # authors may be ["Family"] or [("Family", "Given")]
        author_list = []
        for a in (authors or [("Doe", "John")]):
            if isinstance(a, tuple):
                author_list.append({"family": a[0], "given": a[1]})
            else:
                author_list.append({"family": a})
        return {
            "title": [title],
            "published-print": {"date-parts": [[year]]},
            "author": author_list,
            "container-title": [journal],
            "DOI": "10.1234/test",
        }

    def test_perfect_match(self):
        entry = self._make_entry()
        cr = self._make_cr_item()
        result = score_crossref_match(entry, cr)
        self.assertGreater(result["score"], 0.85)

    def test_wrong_year(self):
        entry = self._make_entry(year="2020")
        cr = self._make_cr_item(year=2023)
        result = score_crossref_match(entry, cr)
        perfect = score_crossref_match(entry, self._make_cr_item())
        self.assertLess(result["score"], perfect["score"])

    def test_wrong_title(self):
        entry = self._make_entry(title="Physics-informed neural networks")
        cr = self._make_cr_item(title="Genome analysis of Antarctic fish")
        result = score_crossref_match(entry, cr)
        # Even with year/venue matching, wrong title + wrong authors should
        # keep score well below the VERIFIED threshold.
        self.assertLess(result["score"], CONFIDENCE_VERIFIED)

    def test_wrong_authors(self):
        entry = self._make_entry(author="Smith, Alice and Brown, Bob")
        cr = self._make_cr_item(authors=[("Zhang", "Yi"), ("Wei", "Jun")])
        result = score_crossref_match(entry, cr)
        perfect = score_crossref_match(
            self._make_entry(author="Smith, Alice"),
            self._make_cr_item(authors=[("Smith", "Alice")]))
        self.assertLess(result["score"], perfect["score"])

    def test_wrong_first_name_lowers_score(self):
        """Right last name but wrong first name should lower the score."""
        entry = self._make_entry(author="Sun, WaiChing")
        right = self._make_cr_item(authors=[("Sun", "WaiChing")])
        wrong = self._make_cr_item(authors=[("Sun", "Jane")])
        self.assertGreater(score_crossref_match(entry, right)["score"],
                           score_crossref_match(entry, wrong)["score"])


class TestSemanticScholarScoring(unittest.TestCase):
    def test_good_match(self):
        entry = {"ID": "x", "ENTRYTYPE": "article",
                 "title": "Deep learning for PDEs",
                 "author": "Raissi, M", "year": "2019",
                 "journal": "J Comp Phys"}
        s2 = {"title": "Deep learning for PDEs",
               "authors": [{"name": "M Raissi"}],
               "year": 2019, "venue": "J Comp Phys"}
        result = score_semantic_match(entry, s2)
        self.assertGreater(result["score"], 0.8)


if __name__ == "__main__":
    unittest.main(verbosity=2)
