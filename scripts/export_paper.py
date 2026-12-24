"""Export `docs/paper_draft.md` to monochrome academic HTML and print-ready PDF.

Design contract:
  - Strictly black-and-white typography (`#000000`/`#111111` serif on `#FFFFFF`),
    booktabs horizontal rules, no colored headers, banners, cards, or link colors.
  - All 14 embedded figures (`fig1`-`fig14`) remain in full original 300-dpi color
    with non-splitting monochrome captions (`break-inside: avoid`).
  - Uses existing `.venv` packages (`mistune`, `beautifulsoup4`) and headless Google
    Chrome (`--print-to-pdf`, CSS Paged Media `@page`, 1-inch margins, `Page X of Y`).

Never modifies `docs/paper_draft.md`, `data/raw/`, or any Phase 2-16E JSON/PNG files.
"""

from __future__ import annotations

import base64
import html
import re
import subprocess
from pathlib import Path

import mistune
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1]
SRC_MD = ROOT / "docs/paper_draft.md"
OUT_HTML = ROOT / "docs/TactIQ_Paper.html"
OUT_PDF = ROOT / "docs/TactIQ_Paper.pdf"
CHROME = Path("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")

MATH_REPLACEMENTS: dict[str, str] = {
    "$e_t = \\rho e_{t-1} + \\sqrt{1 - \\rho^2}\\,\\varepsilon_t$": (
        '<span class="math"><i>e</i><sub><i>t</i></sub> = &rho;<i>e</i><sub><i>t</i>&minus;1</sub>'
        ' + <span class="sqrt">&radic;<span class="rad">1 &minus; &rho;<sup>2</sup></span></span>'
        "&thinsp;&epsilon;<sub><i>t</i></sub></span>"
    ),
    "$\\varepsilon_t \\sim \\mathcal{N}(0,\\sigma^2)$": (
        '<span class="math">&epsilon;<sub><i>t</i></sub> ~ &#119977;(0, &sigma;<sup>2</sup>)</span>'
    ),
    "$\\sqrt{1-\\rho^2}$": (
        '<span class="math"><span class="sqrt">&radic;'
        '<span class="rad">1 &minus; &rho;<sup>2</sup></span></span></span>'
    ),
}

# Strictly monochrome, booktabs-style academic CSS (color ONLY inside embedded figures)
CSS = r"""
@page {
  size: letter;
  margin: 0.84in 0.80in 0.84in 0.80in;
  @top-left {
    content: "Uncertainty-Aware Tactical Pattern Discovery Under Partial Observability";
    font-family: "Times New Roman", Georgia, serif;
    font-size: 7.8pt;
    font-style: italic;
    color: #222222;
    border-bottom: 0.5pt solid #222222;
    padding-bottom: 4pt;
    margin-bottom: 10pt;
    white-space: nowrap;
  }
  @top-right {
    content: "TactIQ";
    font-family: "Times New Roman", Georgia, serif;
    font-size: 7.8pt;
    color: #222222;
    border-bottom: 0.5pt solid #222222;
    padding-bottom: 4pt;
    margin-bottom: 10pt;
    white-space: nowrap;
  }
  @bottom-center {
    content: "Page " counter(page) " of " counter(pages);
    font-family: "Times New Roman", Georgia, serif;
    font-size: 8.5pt;
    color: #111111;
  }
}

@page :first {
  margin-top: 0.82in;
  @top-left { content: none; border: none; }
  @top-right { content: none; border: none; }
}

* { box-sizing: border-box; }

html, body {
  margin: 0;
  padding: 0;
  background: #ffffff;
  color: #111111;
  font-family: "Times New Roman", Georgia, "Palatino Linotype", serif;
  font-size: 10.2pt;
  line-height: 1.40;
  -webkit-print-color-adjust: exact;
  print-color-adjust: exact;
}

.paper {
  max-width: 8.5in;
  margin: 0 auto;
  background: #ffffff;
  padding: 0.90in 0.85in;
}

@media print {
  html, body { font-size: 9.6pt; line-height: 1.36; }
  .paper { max-width: none; margin: 0; padding: 0; }
}

/* Title page / header block */
.title-block {
  text-align: center;
  padding: 0 0 14pt 0;
  margin-bottom: 16pt;
  border-top: 1.6pt solid #000000;
  border-bottom: 1.0pt solid #000000;
  padding-top: 16pt;
}

.title-block h1 {
  font-size: 16.5pt;
  line-height: 1.24;
  font-weight: 700;
  color: #000000;
  margin: 0 0 11pt 0;
}

.title-meta {
  font-size: 9.2pt;
  line-height: 1.45;
  color: #111111;
  margin: 0;
  text-align: center;
}

/* Headings */
h2 {
  font-size: 12.2pt;
  font-weight: 700;
  color: #000000;
  margin: 18pt 0 6pt 0;
  padding-bottom: 2.5pt;
  border-bottom: 0.8pt solid #000000;
  break-after: avoid;
  page-break-after: avoid;
}

h3 {
  font-size: 10.6pt;
  font-weight: 700;
  color: #000000;
  margin: 13pt 0 5pt 0;
  break-after: avoid;
  page-break-after: avoid;
}

h4 {
  font-size: 9.8pt;
  font-weight: 700;
  font-style: italic;
  color: #000000;
  margin: 10pt 0 4pt 0;
  break-after: avoid;
  page-break-after: avoid;
}

p {
  margin: 0 0 7pt 0;
  text-align: justify;
  hyphens: auto;
  orphans: 3;
  widows: 3;
}

ul, ol {
  margin: 4pt 0 8pt 0;
  padding-left: 18pt;
}

li {
  margin-bottom: 2.6pt;
  text-align: left;
}

hr {
  border: none;
  border-top: 0.5pt solid #222222;
  margin: 12pt 0;
}

/* Strictly monochrome print-friendly links */
a {
  color: #111111;
  text-decoration: underline;
  text-decoration-thickness: 0.4pt;
  text-underline-offset: 1.5pt;
}

code {
  font-family: "Courier New", Courier, Menlo, monospace;
  font-size: 8.3pt;
  background: none;
  color: #000000;
  padding: 0;
}

/* Abstract block */
.abstract-box {
  margin: 10pt 0.25in 14pt 0.25in;
  padding: 10pt 0 8pt 0;
  border-top: 0.6pt solid #000000;
  border-bottom: 0.6pt solid #000000;
  break-inside: avoid;
}

.abstract-box h2 {
  font-size: 10.4pt;
  text-transform: uppercase;
  letter-spacing: 0.08em;
  border-bottom: none;
  margin: 0 0 6pt 0;
  padding: 0;
  text-align: center;
}

.abstract-box p {
  font-size: 9.3pt;
  line-height: 1.38;
  margin: 0;
}

/* Booktabs-style strictly monochrome tables */
.table-caption {
  font-size: 8.8pt;
  line-height: 1.30;
  color: #000000;
  margin: 11pt 0 4pt 0;
  text-align: left;
  break-after: avoid;
  page-break-after: avoid;
}

.table-wrap {
  margin: 0 0 12pt 0;
  break-inside: avoid;
  page-break-inside: avoid;
}

table {
  width: 100%;
  border-collapse: collapse;
  font-family: "Times New Roman", Georgia, serif;
  font-size: 7.7pt;
  line-height: 1.25;
  color: #000000;
  border-top: 1.2pt solid #000000;
  border-bottom: 1.2pt solid #000000;
}

thead { display: table-header-group; }

tr {
  break-inside: avoid;
  page-break-inside: avoid;
}

th {
  background: #ffffff;
  color: #000000;
  font-weight: 700;
  padding: 4pt 3.5pt;
  border-bottom: 0.75pt solid #000000;
  text-align: left;
  vertical-align: bottom;
}

td {
  background: #ffffff;
  color: #000000;
  padding: 2.8pt 3.5pt;
  border: none;
  vertical-align: top;
  word-break: normal;
  overflow-wrap: break-word;
}

td:first-child { white-space: nowrap; }

tbody tr:last-child td { border-bottom: none; }

td code, th code {
  font-size: 7.1pt;
  background: none;
  padding: 0;
  color: #000000;
}

table.wide-table { font-size: 6.35pt; line-height: 1.20; }
table.wide-table th, table.wide-table td { padding: 2.2pt 2.3pt; }
table.wide-table td code, table.wide-table th code { font-size: 5.95pt; }
table.wide-table td:first-child,
table.wide-table td:nth-child(2) { white-space: nowrap; }

table.repro-table { font-size: 6.1pt; line-height: 1.20; }
table.repro-table th, table.repro-table td { padding: 2.0pt 2.3pt; }
table.repro-table td:nth-child(4),
table.repro-table td:nth-child(6) { white-space: nowrap; }
table.repro-table td:nth-child(5) { overflow-wrap: break-word; min-width: 1.62in; font-size: 5.85pt; }
table.repro-table td:nth-child(5) code { font-size: 5.85pt; }
table.repro-table td:first-child { white-space: nowrap; }

/* Figures (ONLY color content in the paper) */
figure.paper-fig {
  margin: 11pt 0 13pt 0;
  padding: 0;
  border: none;
  background: #ffffff;
  break-inside: avoid;
  page-break-inside: avoid;
  text-align: center;
}

figure.paper-fig img {
  display: block;
  width: 100%;
  height: auto;
  max-height: 5.3in;
  object-fit: contain;
  margin: 0 auto;
}

figure.paper-fig figcaption {
  margin-top: 5pt;
  padding-top: 0;
  font-family: "Times New Roman", Georgia, serif;
  font-size: 8.6pt;
  line-height: 1.30;
  color: #111111;
  text-align: left;
}

figure.paper-fig figcaption strong {
  color: #000000;
}

/* TOC page-break hygiene */
.toc-block {
  font-size: 9.0pt;
  line-height: 1.30;
  margin-bottom: 10pt;
}
.toc-block ul { margin: 2pt 0 4pt 0; list-style-type: none; padding-left: 0; }
.toc-block ul ul { padding-left: 16pt; }
.toc-block li { margin-bottom: 1.8pt; }
.toc-block a { text-decoration: none; }

.page-break {
  break-before: page;
  page-break-before: always;
}

/* Inline math */
.math {
  font-family: "Times New Roman", Georgia, serif;
  font-size: 9.8pt;
  white-space: nowrap;
}
.math .sqrt { white-space: nowrap; }
.math .rad {
  border-top: 0.6pt solid #000000;
  padding: 0 1pt 0 0.5pt;
}

.keep-with-next {
  break-after: avoid;
  page-break-after: avoid;
}

.export-footer {
  margin-top: 14pt;
  padding-top: 6pt;
  border-top: 0.5pt solid #222222;
  font-size: 8.0pt;
  color: #333333;
  text-align: center;
  break-inside: avoid;
}
"""


def _github_slug(heading_text: str) -> str:
    s = heading_text.strip().lower()
    s = re.sub(r"[^\w\s-]", "", s)
    s = re.sub(r"\s+", "-", s)
    s = re.sub(r"-+", "-", s).strip("-")
    return s


def _verify_and_index_links(md_text: str) -> tuple[int, dict[str, Path]]:
    links = re.findall(r"\]\(([^)]+)\)", md_text)
    local = [lnk for lnk in links if not lnk.startswith(("http://", "https://", "#"))]
    missing: list[str] = []
    png_map: dict[str, Path] = {}
    for lnk in local:
        target = (SRC_MD.parent / lnk.split("#", 1)[0]).resolve()
        if not target.exists() or target.stat().st_size == 0:
            missing.append(lnk)
        elif target.suffix.lower() == ".png":
            png_map[target.name] = target
    if missing:
        raise FileNotFoundError(f"Unresolved local links in {SRC_MD}: {missing}")
    return len(local), png_map


def _render_html(md_text: str, png_map: dict[str, Path]) -> tuple[str, int]:
    processed = md_text
    placeholders: dict[str, str] = {}
    for idx, (raw_tex, html_math) in enumerate(MATH_REPLACEMENTS.items()):
        ph = f"MATHPH{idx}END"
        placeholders[ph] = html_math
        processed = processed.replace(raw_tex, ph)

    md = mistune.create_markdown(escape=False, plugins=["table", "strikethrough", "url"])
    body_html = md(processed)

    for ph, html_math in placeholders.items():
        body_html = body_html.replace(ph, html_math)
    body_html = body_html.replace(r"\|", "|")

    soup = BeautifulSoup(body_html, "html.parser")

    # Assign GitHub-compatible heading IDs so all TOC anchor links resolve
    for h_tag in soup.find_all(["h1", "h2", "h3", "h4"]):
        h_tag["id"] = _github_slug(h_tag.get_text(" ", strip=True))

    # Build monochrome title block from H1 + first metadata paragraph
    h1 = soup.find("h1")
    title_text = h1.get_text(" ", strip=True) if h1 else "TactIQ Research Paper"
    meta_html = ""
    if h1 is not None:
        meta_p = h1.find_next_sibling("p")
        if meta_p is not None:
            meta_html = meta_p.decode_contents()
            meta_p.decompose()
        nxt_hr = h1.find_next_sibling("hr")
        if nxt_hr is not None:
            nxt_hr.decompose()
        h1.decompose()

    # Wrap Abstract inside monochrome double-rule .abstract-box
    for h2 in soup.find_all("h2"):
        if h2.get_text(strip=True).lower() == "abstract":
            nxt = h2.find_next_sibling()
            if nxt is not None and nxt.name == "p":
                box = soup.new_tag("div", attrs={"class": "abstract-box"})
                h2.insert_before(box)
                box.append(h2.extract())
                box.append(nxt.extract())
                hr_after = box.find_next_sibling("hr")
                if hr_after is not None:
                    hr_after.decompose()
            break

    # Wrap TOC list inside .toc-block and insert clean page break before Section 1
    for h2 in soup.find_all("h2"):
        if h2.get_text(strip=True).lower() == "table of contents":
            ul = h2.find_next_sibling("ul")
            if ul is not None:
                div = soup.new_tag("div", attrs={"class": "toc-block"})
                ul.insert_before(div)
                div.append(ul.extract())
        elif h2.get_text(strip=True).startswith(("1. Introduction", "Appendix A", "Appendix C")):
            h2["class"] = [*h2.get("class", []), "page-break"]

    # Convert every inline markdown image ![Figure N. ...](path) into base64 <figure>
    embedded = 0
    for img in list(soup.find_all("img")):
        src = str(img.get("src", ""))
        alt = str(img.get("alt", "")).strip()
        target = (SRC_MD.parent / src).resolve()
        if not target.exists():
            raise FileNotFoundError(f"Image not found: {src} -> {target}")
        b64 = base64.b64encode(target.read_bytes()).decode("ascii")
        m_fig = re.match(r"^(Figure\s+\d+\.)\s*(.*)$", alt)
        fig_num_attr = re.search(r"(\d+)", m_fig.group(1)).group(1) if m_fig else str(embedded + 1)

        fig = soup.new_tag("figure", attrs={"class": "paper-fig", "id": f"fig-{fig_num_attr}"})
        new_img = soup.new_tag(
            "img",
            attrs={"src": f"data:image/png;base64,{b64}", "alt": alt},
        )
        fc = soup.new_tag("figcaption")
        if m_fig:
            st_lbl = soup.new_tag("strong")
            st_lbl.string = m_fig.group(1)
            fc.append(st_lbl)
            fc.append(f" {m_fig.group(2)}")
        else:
            fc.string = alt
        fig.append(new_img)
        fig.append(fc)

        parent = img.parent
        if parent is not None and parent.name == "p" and len(parent.contents) == 1:
            parent.replace_with(fig)
        else:
            img.replace_with(fig)
        embedded += 1

    # Wrap tables in booktabs .table-wrap and glue **Table X.** captions tightly above
    for tbl in soup.find_all("table"):
        first_row = tbl.find("tr")
        n_cols = len(first_row.find_all(["th", "td"])) if first_row else 0
        header_text = first_row.get_text(" ", strip=True) if first_row else ""
        if "Script Command" in header_text and "Output JSON" in header_text:
            tbl["class"] = "repro-table"
        elif n_cols >= 9:
            tbl["class"] = "wide-table"
        wrap = soup.new_tag("div", attrs={"class": "table-wrap"})
        tbl.insert_before(wrap)
        wrap.append(tbl.extract())
        prev = wrap.find_previous_sibling()
        if prev is not None and prev.name == "p":
            txt = prev.get_text(" ", strip=True)
            if txt.startswith("Table "):
                prev["class"] = [*prev.get("class", []), "table-caption"]
            elif len(txt) < 220:
                prev["class"] = [*prev.get("class", []), "keep-with-next"]

    # Map PNG hyperlinks in List of Figures to internal #fig-N jumps inside HTML/PDF
    for a_tag in soup.find_all("a", href=True):
        href = str(a_tag["href"])
        if href.endswith(".png"):
            fname = Path(href).name
            if fname in png_map:
                m_n = re.search(r"fig(\d+)_", fname)
                if m_n:
                    a_tag["href"] = f"#fig-{m_n.group(1)}"

    title_html = (
        f'<header class="title-block">'
        f"<h1>{html.escape(title_text)}</h1>"
        f'<p class="title-meta">{meta_html}</p>'
        f"</header>"
    )
    footer_html = (
        '<footer class="export-footer">'
        "Typeset from <code>docs/paper_draft.md</code> in monochrome academic styling "
        "(color retained exclusively in embedded Figures 1&ndash;14)."
        "</footer>"
    )
    return (
        f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>{html.escape(title_text)}</title>
  <style>{CSS}</style>
</head>
<body>
  <main class="paper">
    {title_html}
    {soup}
    {footer_html}
  </main>
</body>
</html>
""",
        embedded,
    )


def main() -> None:
    if not CHROME.exists():
        raise SystemExit(f"Google Chrome not found at {CHROME}")

    md_text = SRC_MD.read_text(encoding="utf-8")
    n_links, png_map = _verify_and_index_links(md_text)
    print(f"Verified {n_links} local links in {SRC_MD.relative_to(ROOT)} ({len(png_map)} PNGs)")

    full_html, n_embedded = _render_html(md_text, png_map)
    if n_embedded != 14:
        raise RuntimeError(f"Expected 14 embedded figures, found {n_embedded}")

    OUT_HTML.write_text(full_html, encoding="utf-8")
    print(f"Saved {OUT_HTML.relative_to(ROOT)} ({OUT_HTML.stat().st_size / (1024 * 1024):.2f} MiB)")

    cmd = [
        str(CHROME),
        "--headless=new",
        "--disable-gpu",
        "--no-pdf-header-footer",
        f"--print-to-pdf={OUT_PDF}",
        f"file://{OUT_HTML.resolve()}",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if res.returncode != 0 or not OUT_PDF.exists() or OUT_PDF.stat().st_size == 0:
        raise SystemExit(
            f"Chrome PDF export failed (rc={res.returncode})\n"
            f"stdout: {res.stdout}\nstderr: {res.stderr}"
        )
    print(f"Saved {OUT_PDF.relative_to(ROOT)} ({OUT_PDF.stat().st_size / (1024 * 1024):.2f} MiB)")

    raw = OUT_PDF.read_bytes()
    n_pages = len(re.findall(rb"/Type\s*/Page[^s]", raw))
    n_images = len(re.findall(rb"/Subtype\s*/Image", raw))
    print(f"PDF structural check: pages={n_pages}, embedded_image_xobjects={n_images}")


if __name__ == "__main__":
    main()
