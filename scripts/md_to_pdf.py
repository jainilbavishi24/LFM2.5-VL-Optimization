"""Markdown -> styled HTML -> PDF (headless Chrome). Images are resolved relative to the Markdown file.

    python scripts/md_to_pdf.py docs/study_guide.md docs/pdf/Study_Guide.pdf [--title "..."]

Needs the `markdown` package and Google Chrome / Chromium.
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import markdown

CSS = """
@page { size: A4; margin: 18mm 16mm 18mm 16mm; }
body { font-family: 'Noto Sans', 'DejaVu Sans', Calibri, sans-serif; font-size: 10.5pt; line-height: 1.5;
       color: #1b2428; max-width: 100%; }
h1 { font-family: 'Noto Serif', Cambria, Georgia, serif; color: #0f4c5c; font-size: 22pt; margin: 0 0 6pt; }
h2 { font-family: 'Noto Serif', Cambria, Georgia, serif; color: #0f4c5c; font-size: 15pt; margin-top: 20pt;
     border-bottom: 1.5pt solid #eb6834; padding-bottom: 3pt; page-break-after: avoid; }
h3 { color: #0f4c5c; font-size: 12pt; margin-top: 14pt; page-break-after: avoid; }
h4 { color: #1b2428; font-size: 10.5pt; margin-top: 10pt; page-break-after: avoid; }
p, li { orphans: 3; widows: 3; }
a { color: #0f4c5c; }
code { font-family: 'DejaVu Sans Mono', Consolas, monospace; font-size: 9pt; background: #eef3f4; padding: 0 2pt;
       border-radius: 2pt; }
pre { background: #f4f6f7; border-left: 3pt solid #0f4c5c; padding: 6pt 9pt; font-size: 8.6pt; overflow-x: hidden;
      white-space: pre-wrap; page-break-inside: avoid; }
pre code { background: none; padding: 0; }
table { border-collapse: collapse; width: 100%; margin: 8pt 0 10pt; font-size: 9pt; page-break-inside: avoid; }
th { background: #0f4c5c; color: white; text-align: left; padding: 4pt 6pt; }
td { border-bottom: 0.6pt solid #d5dde0; padding: 3.5pt 6pt; vertical-align: top; }
tr:nth-child(even) td { background: #f7f9fa; }
img { max-width: 100%; display: block; margin: 8pt auto; page-break-inside: avoid; }
blockquote { border-left: 3pt solid #eb6834; margin: 8pt 0; padding: 4pt 10pt; background: #fdf3ee; }
hr { border: none; border-top: 0.8pt solid #d5dde0; margin: 14pt 0; }
.box { background: #edf3f4; border-radius: 4pt; padding: 8pt 11pt; margin: 8pt 0; }
"""


LIST = re.compile(r"^\s*([-*+]|\d+\.)\s")


def github_lists(md):
    """GitHub renders a list right after a paragraph line; Python-Markdown needs a blank line first. Insert it
    (outside code blocks), so the same file renders the same in both."""
    out, fence = [], False
    for line in md.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        prev = out[-1] if out else ""
        if (not fence and LIST.match(line) and prev.strip() and not LIST.match(prev) and not prev.startswith("    ")
                and not prev.lstrip().startswith("|")):
            out.append("")
        out.append(line)
    return "\n".join(out)


def chrome():
    for c in ("google-chrome", "chromium", "chromium-browser", "google-chrome-stable"):
        if shutil.which(c):
            return c
    raise SystemExit("Chrome / Chromium not found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("src")
    ap.add_argument("out")
    ap.add_argument("--title")
    a = ap.parse_args()
    src, out = Path(a.src).resolve(), Path(a.out).resolve()
    html_body = markdown.markdown(github_lists(src.read_text()), extensions=["tables", "fenced_code", "sane_lists", "toc", "md_in_html"])
    title = a.title or src.stem
    html = (f"<!doctype html><html><head><meta charset='utf-8'><title>{title}</title>"
            f"<base href='{src.parent.as_uri()}/'><style>{CSS}</style></head><body>{html_body}</body></html>")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False, dir=src.parent) as f:
        f.write(html)
        tmp = Path(f.name)
    try:
        subprocess.run([chrome(), "--headless=new", "--disable-gpu", "--no-sandbox", "--no-pdf-header-footer",
                        "--allow-file-access-from-files", f"--print-to-pdf={out}", tmp.as_uri()],
                       check=True, capture_output=True, timeout=180)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"pdf -> {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
