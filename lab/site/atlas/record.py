"""Index only the public, rendered edition. Keep its original fragment identifiers."""
import html
import json
import re
from html.parser import HTMLParser

VOID = set("area base br col embed hr img input link meta param source track wbr".split())
IGNORE = {"script", "style", "svg", "canvas", "noscript", "template"}


# In the original page the tab widget always selects the first exhibit after
# hash routing, even on deep links. Reuse its own handler after initialisation.
EXHIBITS = """<script>
(()=>{
  function select(){
    let id;
    try { id=decodeURIComponent(location.hash.slice(1)); } catch { return; }
    const panel=document.getElementById(id)?.closest('.ex-panel');
    if(!panel)return;
    const tab=Array.from(document.querySelectorAll('button[data-ex]')).find(t=>t.dataset.ex===panel.id);
    if(tab && panel.hidden)tab.click();
  }
  addEventListener('DOMContentLoaded',select);
  addEventListener('hashchange',select);
})();
</script>"""


class Index(HTMLParser):
    def __init__(self, raw):
        super().__init__()
        self.stack = []
        self.ids = []
        self.labels = {}
        self.parts = {}
        self.feed(raw)
        self.close()
        if self.stack or len(set(self.ids)) != len(self.ids):
            raise ValueError("Check the public record for changed structure or duplicate anchors")

    def handle_starttag(self, tag, attrs):
        a = dict(attrs)
        key = a.get("id")
        if key:
            self.ids.append(key)
        if tag in VOID:
            return
        parent, destination, label, skip = self.stack[-1] if self.stack else ("", None, "", False)
        skip = skip or tag in IGNORE or a.get("aria-hidden") == "true"
        if not skip and key:
            if "data-view" in a:
                label = a["aria-label"]
            if key == "fold-terms":
                label = "Glossary"
            if key in ("fold-changes", "fold-built"):
                label = "Site history"
            if label:
                destination = key
                self.labels[key] = label
        self.stack.append((tag, destination, label, skip))

    def handle_endtag(self, tag):
        if tag in VOID:
            return
        if not self.stack or self.stack[-1][0] != tag:
            raise ValueError(f"Unexpected closing tag in archive: {tag} after {self.stack[-1:]}")
        self.stack.pop()

    def handle_data(self, data):
        if self.stack:
            _, destination, _, skip = self.stack[-1]
            if destination and not skip and data.strip():
                self.parts.setdefault(destination, []).append(data)

    def entries(self):
        return [(key, self.labels[key], " ".join(" ".join(words).split()))
                for key, words in self.parts.items()]


def encoded(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")


def index_page(index, home):
    # Single-page and room-era links both used the bare root. Keep these targets
    # distinct from the new homepage anchors. Route only fixed, known IDs.
    overlap = set(index.ids).intersection(re.findall(r'\bid="([^"]+)"', home))
    if overlap:
        raise ValueError(f"Reserved record anchors on homepage: {overlap}")
    script = """<script id="bookmarks" type="application/json">""" + encoded(index.ids) + """</script>
<script>
(()=>{
  const legacy = new Set(JSON.parse(document.getElementById('bookmarks').textContent));
  function redirect(){
    let key;
    try { key = decodeURIComponent(location.hash.slice(1)); } catch { return; }
    if(legacy.has(key)) location.replace('record/index.html'+location.search+'#'+encodeURIComponent(key));
  }
  addEventListener('hashchange',redirect);
  redirect();
})();
</script>"""
    return home.replace("</head>", script + "\n</head>", 1)


def library_page(index, body):
    archive = '<script id="archive-text" type="application/json">' + encoded(index.entries()) + '</script>'
    return body.replace("<!--ARCHIVE-->", archive)


def metadata(page, url, site):
    desc = re.search(r'<meta name="description" content="([^"]+)">', page)[1]
    title = re.search(r"<title>(.*?)</title>", page)[1]
    attrs = {"type": "website", "site_name": "Anatta", "url": url, "title": title,
             "description": desc, "image": site + "cover.png", "image:type": "image/png",
             "image:width": "1200", "image:height": "630",
             "image:alt": "Could a machine discover goodness? Anatta’s mountain landscape at sunrise."}
    tags = [f'<link rel="canonical" href="{url}">', '<link rel="apple-touch-icon" href="apple-touch-icon.png">']
    for name, value in attrs.items():
        tags.append(f'<meta property="og:{name}" content="{html.escape(html.unescape(value))}">')
    tags.append('<meta name="twitter:card" content="summary_large_image">')
    return page.replace("</head>", "\n".join(tags) + "\n</head>", 1)
