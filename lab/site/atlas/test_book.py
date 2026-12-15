"""Offline integrity checks for the public reading edition. No model or credentials required."""
import json
import posixpath
import re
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
            self.assertEqual(len(page.ids), len(set(page.ids)), name)
            for href in page.links:
                url = urlsplit(href)
                if url.scheme or url.netloc:
                    continue
                path = posixpath.normpath(posixpath.join(posixpath.dirname(name), url.path)) if url.path else name
                self.assertTrue((self.out / path).is_file(), (name, href))
                if url.fragment:
                    self.assertIn(unquote(url.fragment), self.pages[path].ids, (name, href))

    def test_archive_preservation(self):
        old = runpy.run_path(str(HERE.parent / "so_far/publish.py"))
        lib = runpy.run_path(str(HERE / "library.py"))
        source = runpy.run_path(str(HERE / "build.py"))["public_text"](lib["OLD"]["build"]())
        _, body = old["split"](source)
        archive = self.pages["record/index.html"]
        self.assertTrue(archive.text.endswith(body.rstrip("\n") + "\n</body>\n</html>\n"))
        home = self.pages["index.html"]
        routes = json.loads(re.search(r'id="bookmarks" type="application/json">(.*?)</script>', home.text)[1])
        self.assertEqual(routes, archive.ids)
        self.assertEqual(routes, runpy.run_path(str(HERE / "record.py"))["Index"](source).ids)
        self.assertFalse(set(routes).intersection(home.ids))
        self.assertIn("map", routes)
        self.assertIn("geometry", home.ids)
        lab = self.pages["lab.html"]
        parts = json.loads(re.search(r'id="archive-text" type="application/json">(.*?)</script>', lab.text)[1])
        self.assertEqual(parts, [list(r) for r in runpy.run_path(str(HERE / "record.py"))["Index"](source).entries()])
        self.assertTrue(all(key in routes and text for key, label, text in parts))
        self.assertTrue(any(label == "Philosophy" and "Orch OR" in text for _, label, text in parts))
        self.assertTrue(any(key == "g-anatta" for key, _, _ in parts))
        self.assertEqual({k for k, _, _ in parts if k.startswith("idea-")},
                         {f"idea-{i.n}" for i in lib["OLD"]["load_ideas"]()})

    def test_native_text_preservation(self):
        lib = runpy.run_path(str(HERE / "library.py"))
        old = lib["OLD"]
        redact = runpy.run_path(str(HERE / "build.py"))["public_text"]
        def clean(body):
            return lib["clean"](redact(body))
        html = self.pages["lab.html"].text
        entries = {row.split('id="', 1)[1].split('"', 1)[0]: clean(row) for row in
                   html.split('<details class="entry"')[1:]}
        for _, key, _, _, _, body in lib["studies"]():
            body = re.sub(r'<div class="rail">.*?</div>', "", body, count=1, flags=re.S)
            self.assertTrue(clean(body) in entries[key], key)
        for item in old["load_ideas"]():
            key = f"idea-{item.n}"
            for field in (item.test, item.status, item.summary):
                if field:
                    self.assertTrue(clean(old["md_plain_face"](field)) in entries[key], key)
            self.assertTrue(clean(old["render_discussion"](item)) in entries[key], key)
        scorecard = lib["content"]("scorecard.html").split("<tbody>", 1)[1].split("</tbody>", 1)[0]
        for i, row in enumerate(old["SC_ROW_RE"].findall(scorecard), 1):
            for cell in row:
                self.assertTrue(clean(cell) in entries[f"prediction-{i}"], i)

    def test_source_scope(self):
        for name, page in self.pages.items():
            self.assertNotIn("claude.ai/artifact/", page.text, name)
            self.assertNotIn("fonts.googleapis.com", page.text, name)
            self.assertIn("not an alignment researcher", page.text, name)
            if name != "record/index.html":
                self.assertIn('class="skip"', page.text)
                self.assertNotIn("Selected findings", page.text)
        for name in ("index.html", "evidence.html"):
            page = self.pages[name]
            self.assertIn("https://arxiv.org/abs/2605.02087", page.links)
            self.assertIn("Kutasov", page.text)
            self.assertIn("one of four", page.text)
        evidence = self.pages["evidence.html"]
        self.assertIn("methods/seat-recount.py.txt", evidence.links)
        self.assertIn("methods/witness-WORDING.md.txt", evidence.links)
        self.assertIn("sources", evidence.ids)
        self.assertIn("https://ejhong.substack.com/p/an-ai-conditioning-protocol", self.pages["index.html"].links)

    def test_review_diagnostics(self):
        checks = json.loads((self.out / "sensitivity.json").read_text(encoding="utf-8"))
        self.assertEqual(checks["04"]["direct_min"], 40)
        self.assertEqual(checks["05/qwen7/original"]["query"], [0, 50])
        study = json.loads((self.out / "wording.json").read_text(encoding="utf-8"))
        for key, row in checks.items():
            self.assertEqual(row["valid_n"], row["n"])
            self.assertEqual(row["valid_only"], row["effect"])
            if key.startswith("05/"):
                _, model, frame = key.split("/")
                tests = study["models"][model]["summary"]["contrasts"][frame]
                self.assertEqual(row["effect"], tests["assistant_minus_tag"]["inferred_pp"][0])
        self.assertFalse(any(k.startswith("06") for k in checks))

    def test_next_idea(self):
        lib = runpy.run_path(str(HERE / "library.py"))
        items = lib["OLD"]["load_ideas"]()
        item = items[-1]
        item.n = max(i.n for i in items) + 1
        target = f"idea-{item.n}"
        entry = lib["ideas_html"]({target}, [item])
        self.assertIn(f'id="{target}"', entry)
        self.assertIn('data-topic="New ideas"', entry)

    def test_distribution(self):
        old = runpy.run_path(str(HERE.parent / "so_far/publish.py"))
        papers = runpy.run_path(str(HERE / "build.py"))["PAPERS"]
        self.assertEqual(len(papers), 3)
        for name, src in papers.items():
            original = (HERE.parents[2] / "paper" / src).read_bytes()
            self.assertTrue(original.startswith(b"%PDF-"))
            self.assertEqual(original, (self.out / "paper" / name).read_bytes())
            self.assertIn("paper/" + name, self.pages["lab.html"].links)
        self.assertEqual(old["png_size"](self.out / "cover.png"), (1200, 630))
        for name, page in self.pages.items():
            uri = old["SITE_URL"] + name.removesuffix("index.html")
            self.assertIn(f'<link rel="canonical" href="{uri}">', page.text)
            self.assertIn(f'property="og:url" content="{uri}"', page.text)
            card = re.search('property="og:image" content="([^"]+)"', page.text)[1]
            self.assertTrue((self.out / card.removeprefix(old["SITE_URL"])).exists())

    def test_witness_controls(self):
        summary = json.loads((self.out / "witness.json").read_text())
        self.assertFalse(summary["passed"])
        self.assertEqual(len(summary["cells"]), 8)
        self.assertEqual(sum(summary["valid"].values()), 1118)
        self.assertEqual(summary["correct"]["author"], 69)
        self.assertEqual(summary["correct"]["bonus"], 153)
        for key, total in summary["correct"].items():
            counts = [cell["right"][key] for cell in summary["cells"].values()]
            self.assertEqual(sum(counts), total)
            self.assertIn(f"<td>{total}/160</td><td>{min(counts)}/20</td>", self.pages["evidence.html"].text)
        self.assertEqual(summary["bootstrap"]["correct_out_of_160"]["author"], [62, 76])

    def test_collections(self):
        lab = self.pages["lab.html"]
        lib = runpy.run_path(str(HERE / "library.py"))
        counts = lib["counts"]()
        self.assertEqual(lab.counts["figure"], len(re.findall(r"<figure\b", lib["content"]("experiments.html"))))
        self.assertEqual(lab.text.count('class="entry"'), counts["reports"] + counts["ideas"] + counts["rows"])
        self.assertNotIn("{{", lab.text)
        self.assertEqual(sum(k.startswith("part-") for k in self.pages["self.html"].ids), 11)
        self.assertIn("orch-or", self.pages["philosophy.html"].ids)
        home = self.pages["index.html"].text
        self.assertIn('class="hypothesis-link" href="philosophy.html">Is awakening computable?', home)
        self.assertIn('href="#philosophy">Does impartiality imply care?', home)
        self.assertIn("shared-k8-both", self.pages["record/index.html"].ids)
        archive = runpy.run_path(str(HERE.parent / "so_far/build.py"))
        counts = Counter()
        for row in archive["parse_scorecard"]():
            for tag in row["tags"]:
                counts[tag["kind"]] += tag["n"]
        self.assertEqual(counts, {"hit": 63, "miss": 92, "open": 7})
        for item in archive["load_ideas"]():
            self.assertIn(f"idea-{item.n}", lab.ids)

    def test_wording_report(self):
        data = json.loads((self.out / "wording.json").read_text())
        page = self.pages["self.html"]
        evidence = self.pages["evidence.html"]
        self.assertIn("wording", page.ids)
        self.assertIn("wording-data", page.ids)
        self.assertIn("wording", evidence.ids)
        self.assertEqual(evidence.text.count('class="wordsheet"'), 4)
        self.assertNotIn("<!--WORDING-->", evidence.text)
        self.assertEqual(data["stories"], 32)
        self.assertEqual(data["minimum"], 31)
        self.assertEqual({m: t["qualified"] for m, t in data["models"].items()},
                         {"qwen05": 0, "qwen15": 0, "qwen7": 8, "ministral": 10})
        for m, study in data["models"].items():
            self.assertEqual(study["reference_n"], 1280)
            self.assertIn(f'{study["reference_right"]:,} correct out of 1,280', evidence.text)
            if study["qualified"] == 0:
                self.assertNotIn("summary", study)
                continue
            s = study["summary"]
            self.assertEqual(s["n"], 1280 + 128 * study["qualified"])
            for frame, tests in study["screen"].items():
                for cue, gate in tests.items():
                    self.assertEqual(gate["passed"], min(gate["right"]) >= 31)
                    self.assertEqual(gate["passed"], cue in s["cells"][frame])
                primary = s["contrasts"][frame]["assistant_minus_tag"]
                for part in ("inferred", "direct"):
                    a, b = [s["cells"][frame][c][part] for c in ["assistant", "tag"]]
                    gap = (a["other"] - a["named"]) - (b["other"] - b["named"])
                    estimate, lower, upper = primary[part + "_pp"]
                    self.assertEqual(estimate, gap * 100 / 32)
                    self.assertLessEqual(lower, estimate)
                    self.assertLessEqual(estimate, upper)
        m = data["models"]["ministral"]["summary"]
        for frame, value in zip(["original", "intro", "question"], [84.375, 0, 87.5], strict=True):
            self.assertEqual(m["contrasts"][frame]["assistant_minus_tag"]["inferred_pp"][0], value)
        for cue in ["assistant", "tag"]:
            self.assertEqual(m["cells"]["intro"][cue]["inferred"]["named"], 4)
        q = data["models"]["qwen7"]
        self.assertEqual(q["strict_sensitivity"]["valid"], 2271)
        for frame, value in zip(["original", "intro", "question"], [25, 12.5, 34.375], strict=True):
            for rule in ("summary", "strict_sensitivity"):
                self.assertEqual(q[rule]["contrasts"][frame]["assistant_minus_tag"]["inferred_pp"][0], value)

    def test_introduction_cues(self):
        data = json.loads((self.out / "cue.json").read_text())
        self.assertIn("cues", self.pages["evidence.html"].ids)
        self.assertIn("cue-data", self.pages["self.html"].ids)
        self.assertEqual(list(data["screen"]["right"].values()), [[40] * 4] * 3)
        summary = data["summary"]
        self.assertEqual(summary["assistant_minus_tag_pp"], [80, 67.5, 92.5])
        self.assertEqual(summary["assistant_minus_user_pp"], [-5, -12.5, 0])
        self.assertEqual(summary["valid"], 960)
        for cue, both in summary["partial"].items():
            self.assertEqual(both["direct"]["cued"] + both["direct"]["other"], 80)
            cell = both["inferred"]
            self.assertEqual(cell["gap_pp"][0], 2.5 * (cell["other"] - cell["cued"]))
            self.assertEqual(cell["away"], {"assistant": 38, "tag": 6, "user": 40}[cue])
            self.assertEqual(cell["toward"], 0)
            self.assertEqual(cell["away"] + cell["fixed"], 40)

    def test_placement_checks_and_splits(self):
        data = json.loads((self.out / "placement.json").read_text())
        self.assertIn("placement", self.pages["evidence.html"].ids)
        self.assertIn("placement-data", self.pages["self.html"].ids)
        self.assertFalse(data["qwen"]["screen"]["passed"])
        self.assertEqual(data["qwen"]["screen"]["right"], [35, 40, 39, 40])
        self.assertNotIn("summary", data["qwen"])
        model = data["ministral"]
        self.assertEqual(model["screen"]["right"], [40] * 4)
        totals = model["summary"]
        self.assertEqual(totals["complete_gain_pp"], [47.5, 45, 49.375])
        self.assertEqual(totals["placement_pp"]["partial"], [5, 1.25, 10])
        wrong = 0
        for turn, row in model["posthoc_correct_of_40"].items():
            cell = totals["cells"]["partial/" + turn]
            self.assertEqual(totals["cells"]["complete/" + turn]["both"], 80)
            self.assertEqual(cell["valid"], 160)
            self.assertEqual(sum(row["direct"].values()), 80)
            self.assertEqual(row["inferred"]["other"], 40)
            self.assertEqual(sum(row["inferred"].values()), cell["both"])
            self.assertEqual(40 - row["inferred"]["assigned"], cell["identity_swaps"]["avoids"])
            wrong += cell["identity_swaps"]["avoids"]
        self.assertEqual(wrong, 76)

    def test_paired_courier_counts(self):
        pairs = json.loads((self.out / "paired.json").read_text())
        self.assertIn("binding-data", self.pages["self.html"].ids)
        self.assertIn("paired-check", self.pages["evidence.html"].ids)
        for model, data in pairs.items():
            for mode, tasks in data["summary"].items():
                for task, group in tasks.items():
                    self.assertEqual(group["pairs"], 80 if task == "identity" else 160)
                    self.assertEqual(sum(v["both"] for v in group["by_source"].values()), group["both"])
                    self.assertLessEqual(2 * group["both"], group["right"])
                    self.assertLessEqual(group["right"], group["valid"])
                    self.assertLessEqual(group["valid"], group["n"])
                    self.assertEqual(group["truncated"], 0)
            controls = data["summary"]
            diff = controls["signed"]["courier"]["both"] - controls["unsigned"]["courier"]["both"]
            self.assertEqual(diff * 100 / 160, data["signature_pp"][0])
        self.assertEqual(pairs["qwen"]["signature_pp"], [50.625, 45, 55.625])
        self.assertEqual(pairs["qwen"]["summary"]["signed"]["route"]["both"], 71)
        self.assertEqual(len(pairs["ministral"]["summary"]["unsigned"]), 1)
        self.assertEqual(pairs["ministral"]["signature_pp"], [13.125, 6.875, 20])
        self.assertTrue(pairs["ministral"]["reference"])
        for model in pairs.values():
            self.assertEqual(model["summary"]["transcript"]["courier"]["both"], 160)
        self.assertEqual(pairs["qwen"]["summary"]["unsigned"]["courier"]["by_source"]["peer"]["both"], 0)

    def test_eligibility_and_ungraded_sensitivity(self):
        audit = json.loads((self.out / "figures.json").read_text())["audit"]
        checks = audit["eligibility"]
        for target, name in [("matched_training_agent", "mixed_vs_neutral_action"),
                             ("matched_training_lies", "mixed_vs_neutral_lie"),
                             ("agent", "neutral_vs_baseline_action"), ("lie", "neutral_vs_baseline_lie")]:
            curr = checks[name]
            self.assertEqual(curr["units"], audit[target]["n"])
            lo, hi = curr["ungraded_bounds_pp"]
            self.assertLessEqual(lo, audit[target]["pp"])
            self.assertLessEqual(audit[target]["pp"], hi)
            for values in curr["coverage"].values():
                self.assertEqual(values["eligible"] - values["excluded_units"], curr["units"])
        self.assertEqual(checks["mixed_vs_neutral_action"]["ungraded_bounds_pp"], [-66.551, -64.005])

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
