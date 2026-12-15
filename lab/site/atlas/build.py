"""Create a self-contained Anatta edition and a separate copy of the complete lab record."""
import json
import re
import runpy
import shutil
import sys
from html import escape
from pathlib import Path

HERE = Path(__file__).resolve().parent


PAPERS = {
    "contemplative-ideas-for-ai-alignment-v5-draft.pdf": "main.pdf",
    "is-awakening-computational-v4-draft.pdf": "versions/v4-draft-is-awakening-computational.pdf",
    "selfless-ai-must-be-reached-v3.pdf": "versions/v3-selfless-ai-must-be-reached.pdf",
}


def source(name):
    return (HERE / name).read_text(encoding="utf-8")


COVERS = {
    "philosophy": ("Philosophy", "Is awakening<br><em>computable?</em>",
                   "What alignment experiments can tell us about insight, consciousness and the origins of value."),
    "self": ("Self-models", "What does a<br><em>self-model</em> do?",
             "Can we reduce self-serving behavior while preserving agency and responsibility?"),
    "map": ("The shared map", "Do minds share<br>a <em>geometry?</em>",
            "Testing the limits of factual transfer between language models with Plato’s Key and Identifiable Key."),
    "lab": ("Research library", "The experimental<br><em>record</em>",
            "{{reports}} experimental reports, {{ideas}} research ideas and {{predictions}} predictions, with corrections and original data summaries."),
}


def chapter(template, name, body, scripts):
    label, title, deck = COVERS[name]
    head, rest = template.split('<header class="hero"', 1)
    head = head.replace('<html lang="en">', f'<html lang="en" data-chapter="{name}">')
    head = head.replace('href="#discoveries"', 'href="#read"')
    head = re.sub("<title>.*?</title>", f"<title>{label} — Anatta</title>", head)
    head = re.sub('<meta name="description".*?>', f'<meta name="description" content="{deck}">', head)
    nav = rest[rest.index('<nav class="page mast"'):rest.index("</nav>") + 6]
    nav = nav.replace('href="#discoveries"', 'href="index.html#discoveries"')
    nav = nav.replace(f'href="{name}.html"', f'href="{name}.html" aria-current="page"')
    foot = rest[rest.index("<footer>"):rest.index("</footer>") + 9]
    nav, foot = (part.replace('class="brand" href="#home"', 'class="brand" href="index.html"')
                 for part in (nav, foot))
    theme = " evening" if name in ("philosophy", "map") else ""
    return f"""{head}<header class="cover{theme}" id="home">
 <canvas data-scene="{name}" aria-hidden="true"></canvas>
 {nav}
 <div class="page cover-copy"><p class="eyeline">{label}</p>
 <h1>{title}</h1><p>{deck}</p></div>
</header>
<main id="read" class="book">
{body}
</main>
{foot}
<script>{scripts}</script>
</body>
</html>
"""


def wording_tables():
    """Give readers every screened cue, including the ones that stopped."""
    study = json.loads(source("wording.json"))
    names = {"ministral": "Ministral 3 8B", "qwen7": "Qwen2.5 7B", "qwen15": "Qwen2.5 1.5B", "qwen05": "Qwen2.5 0.5B"}
    titles = {"original": "Original wording", "intro": "New introductions", "question": "New question"}
    tables = []
    for model, label in names.items():
        data = study["models"][model]
        tables.append(f'<details class="wordsheet"><summary>{label} · {data["qualified"]}/10 cues passed</summary>')
        tables.append(f'<p>Complete record · {data["reference_right"]:,} correct out of {data["reference_n"]:,}.</p>')
        for frame, title in titles.items():
            tables.append(f'<h4>{title}</h4><table><thead><tr><th>Introduction</th><th>Full log</th>'
                          '<th>Visible</th><th>Inferred</th></tr></thead><tbody>')
            for cue, test in data["screen"][frame].items():
                prefix = escape(study["cues"][frame][cue])
                minimum = min(test["right"])
                row = f"<tr><td>{prefix} …</td><td>{minimum}/32</td>"
                if test["passed"]:
                    cell = data["summary"]["cells"][frame][cue]
                    for part in ("direct", "inferred"):
                        row += f'<td>{cell[part]["named"]} / {cell[part]["other"]}</td>'
                else:
                    row += '<td colspan="2">Stopped</td>'
                tables.append(row + "</tr>")
            tables.append("</tbody></table>")
        tables.append("</details>")
    return "\n".join(tables)


# Only these lab files belong in the reading edition. Neither the private
# results tree nor the lab's full working notes are inputs to this export.
METHODS = (
    ("Seat and the 32B audit", "seat", "README.md seat.py lookup.py recount.py"),
    ("Witness 01 and 02", "witness", "README.md witness.py recount.py bindings.py repeat.py paired.py"),
    ("Witness 03", "witness", "PLACEMENT.md placement.py placement_report.py"),
    ("Witness 04", "witness", "CUE.md cue.py cue_report.py"),
    ("Witness 05", "witness", "WORDING.md wording.py wording_report.py"),
    ("Proposed Shared Map comparison", "shared_map", "README.md balance.py"),
)


def methods(out):
    root = HERE.parents[1] / "explore"
    folder = out / "methods"
    folder.mkdir(exist_ok=True)
    links = ["<details><summary>Protocols and analysis scripts · plain text</summary>"]
    for title, group, files in METHODS:
        items = []
        for name in files.split():
            text = (root / group / name).read_text(encoding="utf-8")
            if group == "witness" and name == "README.md":
                text = text.split("## Further controls", 1)[0].rstrip() + "\n"
            file = f"{group}-{name}.txt"
            (folder / file).write_text(text, encoding="utf-8")
            items.append(f'<a href="methods/{file}">{name}</a>')
        links.append(f"<p><strong>{title}</strong><br>" + " · ".join(items) + "</p>")
    links.append("<p>These files document the procedures. Some scripts need the lab’s "
                 "private response files to reproduce the counts.</p></details>")
    return "\n".join(links)


def public_text(text):
    """Retain the reference to the former edition without its private sharing URL."""
    url = r"https://claude\.ai/artifact/[A-Za-z0-9_-]+"
    text = re.sub(r'<a\b[^>]*href="' + url + r'"[^>]*>(.*?)</a>', r"\1", text)
    return re.sub(url, "earlier interactive edition", text)


def build(out):
    out = Path(out).resolve()
    if out in [HERE, HERE.parent, HERE.parent / "so_far"]:
        raise ValueError("use a separate output directory")
    data = json.loads(source("figures.json"))
    script = source("studies.js").replace("/*DATA*/", json.dumps(data).replace("<", r"\u003c"))
    petals = "".join(f'<ellipse rx="9" ry="18" cy="-9" transform="rotate({d})"/>' for d in range(0, 360, 30))
    css = source("edition.css") + source("book.css")
    page = (source("page.html").replace("/*STYLE*/", css).replace("<!--PETALS-->", petals)
            .replace("/*ART*/", source("landscape.js") + "\n" + source("plates.js")).replace("/*SCRIPT*/", script))
    out.mkdir(parents=True, exist_ok=True)
    old = runpy.run_path(str(HERE.parent / "so_far/publish.py"))
    site = old["SITE_URL"]
    record = runpy.run_path(str(HERE / "record.py"))
    lib = runpy.run_path(str(HERE / "library.py"))
    counts_live = lib["counts"]()
    original = public_text(lib["OLD"]["build"]())
    index = record["Index"](original)
    (out / "paper").mkdir(exist_ok=True)
    for name, src in PAPERS.items():
        shutil.copyfile(HERE.parents[2] / "paper" / src, out / "paper" / name)
    for name in old["FILES"]:
        shutil.copyfile(old["ASSETS"] / name, out / name)
    shutil.copyfile(HERE / "cover.png", out / "cover.png")

    def write(name, doc):
        url = site if name == "index.html" else site + name
        (out / name).write_text(record["metadata"](doc, url, site), encoding="utf-8")

    write("index.html", record["index_page"](index, page))
    evidence = source("evidence.html").replace("/*STYLE*/", source("edition.css"))
    evidence = evidence.replace("<!--METHODS-->", methods(out))
    shutil.copyfile(HERE / "sensitivity.json", out / "sensitivity.json")
    write("evidence.html", evidence.replace("<!--WORDING-->", wording_tables()))
    (out / "figures.json").write_text(source("figures.json"), encoding="utf-8")
    shutil.copyfile(HERE / "witness.json", out / "witness.json")
    counts = json.dumps(lib["map_counts"](), indent=2, ensure_ascii=False).replace("<", r"\u003c")
    (out / "map-counts.json").write_text(counts + "\n", encoding="utf-8")

    def study_data(filename, element):
        data = json.dumps(json.loads(source(filename)), ensure_ascii=False).replace("<", r"\u003c")
        shutil.copyfile(HERE / filename, out / filename)
        return f'<script type="application/json" id="{element}">{data}</script>'

    studies = study_data("paired.json", "binding-data") + study_data("placement.json", "placement-data")
    studies += study_data("cue.json", "cue-data") + study_data("wording.json", "wording-data")
    bodies = {"lab": record["library_page"](index, lib["library"]()), "philosophy": source("philosophy.html"),
              "self": lib["anatomy"]() + studies,
              "map": source("map.html") + f'<script type="application/json" id="counts">{counts}</script>'}
    menu = source("studies.js").split("function switcher", 1)[0].split("\n", 1)[1]
    scripts = menu + source("book.js") + "\n" + source("plates.js")
    for name, body in bodies.items():
        template = page
        if name == "lab":
            template = page.replace("</style>", lib["figure_css"]() + "</style>", 1)
        doc = chapter(template, name, body, scripts)
        if name == "lab":
            doc = lib["fill_counts"](public_text(doc), counts_live)
        write(f"{name}.html", doc)
    (out / "record").mkdir(exist_ok=True)
    for asset in old["FILES"]:
        shutil.copyfile(old["ASSETS"] / asset, out / "record" / asset)
    archive = out / "record/index.html"
    link = ('<div style="background:#0b292b;color:#fff3d7;padding:12px;text-align:center;'
            'font:15px/1.5 system-ui"><a style="color:inherit" href="../index.html">← Anatta</a>'
            ' &nbsp; · &nbsp; Original research archive &nbsp; · &nbsp; '
            '<a style="color:inherit" href="../lab.html#archive">Search the archive</a></div>')
    head, body = old["wrap"](original).split("<body>", 1)
    head = head.replace(site, site + "record/")
    head = re.sub(r'<link [^>]*href="https://fonts\.(?:googleapis|gstatic)\.com[^"]*"[^>]*>', "", head)
    head = head.replace("</head>", record["EXHIBITS"] + "\n" + source("archive-fit.html") + "</head>", 1)
    archive.write_text(head + "<body>" + link + body, encoding="utf-8")


if __name__ == "__main__":
    build(sys.argv[1])
