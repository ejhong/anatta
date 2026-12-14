"""Create a self-contained Anatta edition and a separate copy of the complete lab record."""
import json
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def source(name):
    return (HERE / name).read_text(encoding="utf-8")


def build(out):
    out = Path(out).resolve()
    if out in [HERE, HERE.parent, HERE.parent / "so_far"]:
        raise ValueError("use a separate output directory")
    data = json.loads(source("figures.json"))
    data.pop("audit")
    script = source("studies.js").replace("/*DATA*/", json.dumps(data).replace("<", r"\u003c"))
    petals = "".join(f'<ellipse rx="9" ry="18" cy="-9" transform="rotate({d})"/>' for d in range(0, 360, 30))
    page = (source("page.html").replace("/*STYLE*/", source("edition.css")).replace("<!--PETALS-->", petals)
            .replace("/*ART*/", source("landscape.js")).replace("/*SCRIPT*/", script))
    out.mkdir(parents=True, exist_ok=True)
    (out / "index.html").write_text(page, encoding="utf-8")
    (out / "evidence.html").write_text(source("evidence.html").replace("/*STYLE*/", source("edition.css")),
                                       encoding="utf-8")
    (out / "figures.json").write_text(source("figures.json"), encoding="utf-8")
    old = runpy.run_path(str(HERE.parent / "so_far/publish.py"))
    old["publish"](out / "record")
    # Keep the historical site intact in source. Date the preview copy and give it a way home.
    archive = out / "record/index.html"
    link = ('<div style="background:#0b292b;color:#fff3d7;padding:12px;text-align:center;'
            'font:15px/1.5 system-ui"><a style="color:inherit" href="../index.html">← Anatta</a>'
            ' &nbsp; · &nbsp; Lab archive through 13 Dec 2026. The 32B study is paused.</div>')
    archive.write_text(archive.read_text(encoding="utf-8").replace("<body>", "<body>" + link, 1),
                       encoding="utf-8")


if __name__ == "__main__":
    build(sys.argv[1])
