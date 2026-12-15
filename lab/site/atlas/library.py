"""Make a reading edition from the earlier lab's public HTML and scrubbed idea cards."""
import html
import json
import math
import re
import runpy
from pathlib import Path

HERE = Path(__file__).resolve().parent
OLD = runpy.run_path(str(HERE.parent / "so_far/build.py"))
content = OLD["content"]
esc = html.escape


def clean(src):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", src)).split())


def sections(name):
    return dict(re.findall(r'<section\b[^>]*\bid="([^"]+)"[^>]*>(.*?)</section>', content(name + ".html"), re.S))


def studies():
    parts = sections("experiments")
    table = parts["findings-index"]
    rows = []
    for tr in re.findall(r"<tr>(.*?)</tr>", table, re.S):
        cells = re.findall(r"<td\b[^>]*>(.*?)</td>", tr, re.S)
        if not cells:
            continue
        n = int(cells[0])
        code = re.search(r'href="#([^"]+)"', cells[1])[1]
        status = clean(cells[3]) if len(cells) == 4 else "Sighting"
        rows.append((n, code, clean(cells[1]), clean(cells[2]), status, parts[code]))
    if {row[1] for row in rows} != set(parts) - {"chapters", "findings-index"} or len({r[1] for r in rows}) != len(rows):
        raise ValueError("Check experiment coverage and theme assignments")
    return rows


def reading(body, targets):
    def local(m):
        anchor = m[1]
        return 'href="' + ("" if anchor in targets else "record/index.html") + "#" + anchor + '"'
    body = re.sub(r'href="#([^"]+)"', local, body)
    body = re.sub(r'\s+id="(?!fig-)[^"]+"', "", body)
    return body.replace("<table", '<div class="tablepan" tabindex="0"><table').replace("</table>", "</table></div>")


def row(key, n, title, excerpt, topic, status, body, *, info="", ref="", meta=""):
    return f"""<details class="entry" id="{key}" data-topic="{esc(topic)}" data-kind="{esc(status)}" {meta}>
    <summary><span class="serial">{esc(str(n))}</span><span class="entrytitle">{esc(title)}
    <span class="summaryline">{esc(excerpt)}</span></span><span class="status">{esc(status)}</span></summary>
    <div class="paper"><p class="eyeline">{esc(info or topic)} &nbsp; · &nbsp; <a href="#{key}">Permalink</a></p>
    {body}
    {ref}<button class="shut">Close this entry ↑</button></div></details>"""


THEMES = {
    "Selfhood": {1, 2, 3, 6, 8, 16, 25, 26, 35, 38, 54, 60, 80, 87, 89, 90, 96, 110, 115, 140},
    "Practice & awakening": {4, 5, 7, 9, 10, 11, 13, 14, 18, 22, 23, 24, 27, 30, 32, 48, 52,
                              73, 74, 75, 79, 84, 94, 118, 119, 123, 126},
    "Shared structure": {53, 55, 92, 124, 128, 131, 132, 133, 134, 135, 136, 137, 138, 139},
    "Values & conduct": {12, 21, 33, 36, 37, 39, 41, 47, 57, 58, 67, 69, 70, 78, 82, 91, 95, 105, 121, 130},
    "Interventions": {44, 61, 63, 64, 66, 68, 72, 83, 86, 88, 99, 109, 111, 114, 117, 120, 125, 127},
    "Lab & methods": {15, 17, 19, 20, 28, 29, 31, 34, 40, 42, 43, 45, 46, 49, 50, 51, 56, 59, 62,
                      65, 71, 76, 77, 81, 85, 93, 97, 98, 100, 101, 102, 103, 104, 106, 107, 108,
                      112, 113, 116, 122, 129},
}


def ideas_html(targets, items):
    topics = {n: title for title, group in THEMES.items() for n in group}
    if len(topics) != sum(map(len, THEMES.values())):
        raise ValueError("Duplicate theme for a public idea")
    labels = {k: v for k, v, _ in OLD["GROUPS"]}
    result = []
    for item in reversed(items):
        topic = topics.get(item.n, "New ideas")
        card = OLD["render_card"](item)
        details = re.findall(r'<span class="lc-row">(.*?)</span></span>', card)
        status = "".join(f"<p>{v}</span></p>" for v in details)
        discussion = card.split('<div class="lc-disc">', 1)[1].removesuffix("</div></details>")
        text = clean(OLD["md_plain_face"](item.summary))
        title = clean(OLD["md_inline"](item.title, links=False))
        result.append(row(f"idea-{item.n}", item.n, title, text, topic, labels[item.group],
                          reading(status + discussion, targets), info=topic))
    return "".join(result)


def study_html(records, targets):
    result = []
    for n, key, title, excerpt, outcome, body in records:
        if n > 43:
            theme = "New studies"
        elif n in (1, 2, 3, 4, 20, 21):
            theme = "Honesty & steering"
        elif n <= 10:
            theme = "Learning & durability"
        elif n <= 19:
            theme = "Spiritual language" if n not in (16, 17, 18) else "Self & other"
        elif n <= 29:
            theme = "Self & other"
        elif n <= 31:
            theme = "Learning & durability"
        else:
            theme = "32B documents"
        body = re.sub(r'<div class="rail">.*?</div>', "", body, count=1, flags=re.S)
        if 32 <= n <= 43:
            model = "32B study"
        elif n in (25, 29):
            model = "Multiple families"
        elif n in (24, 26, 30, 31):
            model = "7B study"
        elif "Ministral" in body:
            model = "Mentions Ministral"
        else:
            model = "See chapter"
        method = ("Training" if n in {5, 6, 7, 8, 10, 22, 30, 31, *range(33, 38), 42, 43} else
                  "Activation edits" if n in {2, 4, 15, 19, 20, 21} else "Behavior & prompts")
        if n in (32, 39, 40, 41):
            method = "Saved models"
        if n in (24, 26, 27, 28):
            method = "Preliminary checks"
        if n > 43:
            method = "See chapter"
        meta = f'data-model="{esc(model)}" data-method="{esc(method)}"'
        ref = f'<a href="record/index.html#{key}">Full original layout →</a>'
        result.append(row(key, f"{n:02}", title, excerpt, theme, outcome, reading(body, targets),
                          info=f"{theme} · {method}", ref=ref, meta=meta))
    return "".join(result)


def score_html(targets):
    table = content("scorecard.html").split("<tbody>", 1)[1].split("</tbody>", 1)[0]
    scores = OLD["parse_scorecard"]()
    result = []
    for i, (values, score) in enumerate(zip(OLD["SC_ROW_RE"].findall(table), scores, strict=True), 1):
        num, pred, odds, outcome = values
        labels = set(t["kind"] for t in score["tags"])
        status = {"hit": "Hit", "miss": "Miss", "open": "Open"}.get(next(iter(labels)), "Other") if len(labels) == 1 else "Mixed"
        body = f"<h3>Prediction</h3><p>{pred}</p><h3>Original odds</h3><p>{odds}</p><h3>Recorded outcome</h3><p>{outcome}</p>"
        result.append(row(f"prediction-{i}", clean(num), clean(pred), clean(outcome),
                          "Original scorecard", status, reading(body, targets)))
    return "".join(result)


def figure_css():
    """The lab's original chart encodings for the later experiment chapters."""
    styles = content("site.css")
    start = styles.index(".seg { margin:")
    end = styles.index("\n}", styles.index(".heat-check { max-width: 220px;", start)) + 2
    return styles[start:end]


def counts():
    votes = OLD["tally"](content("scorecard.html"))
    return dict(reports=len(studies()), ideas=len(OLD["load_ideas"]()),
                predictions=sum(votes.values()), rows=len(OLD["parse_scorecard"]()), **votes)


def fill_counts(text, totals):
    for name, count in totals.items():
        text = text.replace("{{" + name + "}}", str(count))
    return text


def library():
    records = studies()
    items = OLD["load_ideas"]()  # Uses the original privacy filter.
    targets = {k for _, k, *_ in records} | {f"idea-{item.n}" for item in items}
    sections_html = {"STUDIES": study_html(records, targets), "IDEAS": ideas_html(targets, items),
                     "SCORES": score_html(targets)}
    base = (HERE / "lab.html").read_text(encoding="utf-8")
    for key, items in sections_html.items():
        base = base.replace("<!--" + key + "-->", items)
    base = fill_counts(base, counts())
    return (base + '<script type="application/json" id="data">' + content("data.json") + "</script>\n"
            + "<script>" + content("figures.js") + "</script>\n")


def anatomy():
    original = content("self.html")
    parts = OLD["parse_parts"]()
    names, cards, pieces = [], [], []
    for p in parts:
        n = p["n"]
        label = "Unifying self?" if n == 11 else p["short"]
        mark = "?" if n == 11 else str(n)
        names.append(f'<option value="{p["id"]}">{mark} · {esc(label)}</option>')
        start = original.index(f'id="{p["id"]}"')
        body = original[start:].split(">", 1)[1].split("</article>", 1)[0]
        cards.append(f'<article id="{p["id"]}">{reading(body, set())}</article>')
        a = (n-1)*math.pi/5
        pos = "" if n == 11 else f'style="--x:{34*math.sin(a):.3f}%;--y:{-34*math.cos(a):.3f}%"'
        pieces.append(f'<button {pos} aria-label="{esc(label)}" title="{esc(label)}" data-piece="{p["id"]}">{mark}</button>')
    spokes = "".join(f'<g transform="rotate({j*36})"><path d="M0 -20Q-62 -86 0 -131Q62 -86 0 -20Z"/>'
                     '<path d="M0 -22V-161M-8 -160H8"/></g>' for j in range(10))
    drawing = (f'<svg viewBox="-195 -195 390 390" aria-hidden="true" fill="none" stroke="currentColor">'
               f'<circle r="160"/><circle r="167" stroke-dasharray="1 4"/><circle r="74"/>{spokes}</svg>')
    return ((HERE / "self.html").read_text().replace("<!--WHEEL-->", drawing + "".join(pieces))
            .replace("<!--NAMES-->", "".join(names)).replace("<!--PARTS-->", "".join(cards)))


def map_counts():
    card = json.loads((HERE.parents[2] / "results/cards/k8-both.json").read_text())
    counts = {}
    for key, data in card["pairs"].items():
        counts[key.replace("qwen", "").replace("b", "B").replace("->", " → ")] = {
            stage: {cat: {"n": g["n"], "readable": g["readable"],
                          **{k: g["reads"][k]["k"] for k in ("self_swap", "more", "held_out", "ikey")}}
                    for cat, g in groups.items()}
            for stage, groups in data["groups"].items()
        }
    return {"pairs": counts, "chance": card["chance"], "grades": card["outcomes"]}
