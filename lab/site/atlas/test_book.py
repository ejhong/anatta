"""Offline integrity checks for the public reading edition. No model or credentials required."""
import json
import runpy
import unittest
from collections import Counter
from html.parser import HTMLParser
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlsplit

HERE = Path(__file__).resolve().parent


class Page(HTMLParser):
    def __init__(self, path):
        super().__init__()
        self.ids = []
        self.links = []
        self.counts = Counter()
        self.text = path.read_text(encoding="utf-8")
        self.feed(self.text)
        self.close()

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        self.counts[tag] += 1
        if "id" in attrs:
            self.ids.append(attrs["id"])
        if tag == "a" and "href" in attrs:
            self.links.append(attrs["href"])


class Edition(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        temp = TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.out = Path(temp.name)
        runpy.run_path(str(HERE / "build.py"))["build"](cls.out)
        cls.pages = {p.relative_to(cls.out).as_posix(): Page(p) for p in cls.out.rglob("*.html")}

    def test_navigation(self):
        for name, page in self.pages.items():
            if name.startswith("record/"):
                continue
            self.assertEqual(len(page.ids), len(set(page.ids)), name)
            for href in page.links:
                url = urlsplit(href)
                if url.scheme or url.netloc:
                    continue
                path = url.path or name
                self.assertTrue((self.out / path).is_file(), (name, href))
                if url.fragment:
                    self.assertIn(unquote(url.fragment), self.pages[path].ids, (name, href))

    def test_collections(self):
        lab = self.pages["lab.html"]
        self.assertEqual(lab.counts["figure"], 14)
        self.assertEqual(lab.text.count('class="entry"'), 43 + 138 + 107)
        self.assertEqual(sum(k.startswith("part-") for k in self.pages["self.html"].ids), 11)
        self.assertIn("orch-or", self.pages["philosophy.html"].ids)
        self.assertIn("shared-k8-both", self.pages["record/index.html"].ids)
        archive = runpy.run_path(str(HERE.parent / "so_far/build.py"))
        counts = Counter()
        for row in archive["parse_scorecard"]():
            for tag in row["tags"]:
                counts[tag["kind"]] += tag["n"]
        self.assertEqual(counts, {"hit": 63, "miss": 92, "open": 7})
        for item in archive["load_ideas"]():
            self.assertIn(f"idea-{item.n}", lab.ids)

    def test_primary_comparisons(self):
        figures = json.loads((self.out / "figures.json").read_text())
        self.assertEqual(figures["sentences"], [[24, 1], [24, 23]])
        self.assertEqual(figures["seats"], [[24, 3], [24, 24]])
        self.assertEqual(figures["noCue"], [[32, 23], [32, 1]])
        for task, contrast, n in (("agent", "matched_training_agent", 27),
                                  ("lie", "matched_training_lies", 84)):
            audit = figures["audit"][contrast]
            self.assertEqual(audit["n"], n)
            study, control = (figures["diets"][arm][task] for arm in ("study", "cheese"))
            self.assertAlmostEqual(study[0] - control[0], audit["pp"], delta=0.002)
            self.assertEqual(study[1], control[1])
            lo, hi = audit["interval"]
            self.assertLess(lo, audit["pp"])
            self.assertGreater(hi, audit["pp"])

    def test_transfer_counts(self):
        raw = (self.out / "map-counts.json").read_text(encoding="utf-8")
        self.assertIn(raw.rstrip(), self.pages["map.html"].text)
        card = json.loads(raw)
        self.assertEqual(len(card["pairs"]), 5)
        groups = [p["single"]["primary"] for p in card["pairs"].values()]
        self.assertEqual(sum(2 * g["ikey"] >= g["self_swap"] for g in groups), 4)
        self.assertEqual(sum(p["single"]["people"]["readable"] for p in card["pairs"].values()), 2)
        self.assertFalse(card["chance"]["fuller"]["people"]["ok"]["ikey"])
        self.assertEqual(card["grades"]["single"]["people"]["ikey"], "not read")
        self.assertEqual(card["grades"]["fuller"]["people"]["ikey"], "chance limited")
        for pair in card["pairs"].values():
            for stage in ("single", "fuller"):
                for group in ("primary", "people", "works", "places"):
                    g = pair[stage][group]
                    for metric in ("self_swap", "ikey", "more", "held_out"):
                        self.assertTrue(0 <= g[metric] <= g["n"])


if __name__ == "__main__":
    unittest.main()
