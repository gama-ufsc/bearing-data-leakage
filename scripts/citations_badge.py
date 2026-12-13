#!/usr/bin/env python3
"""Build a citation badge (shields.io endpoint JSON) and an SVG chart from OpenAlex.

Usage:
    OPENALEX_API_KEY=... python scripts/citations_badge.py 10.1016/j.ymssp.2024.111111 [another DOI ...]

Accepts DOIs or OpenAlex IDs (W123...). With several works, citations are summed.
Output: citations/badge.json, citations/citations.svg, citations/history.csv
"""
import csv
import datetime as dt
import json
import os
import sys
import urllib.parse
import urllib.request
from pathlib import Path

OUT = Path("citations")
API = "https://api.openalex.org/works/"


def fetch(work_id: str, key: str) -> dict:
    wid = work_id.strip()
    if wid.lower().startswith("https://doi.org/"):
        wid = wid[len("https://doi.org/"):]
    if wid.startswith("10."):
        wid = "doi:" + wid
    params = urllib.parse.urlencode(
        {"api_key": key, "select": "id,display_name,cited_by_count,counts_by_year"}
    )
    url = API + urllib.parse.quote(wid, safe=":") + "?" + params
    with urllib.request.urlopen(url, timeout=30) as r:
        return json.load(r)


def aggregate(works: list[dict]) -> tuple[int, dict[int, int]]:
    # Different DOIs (e.g. preprint + journal) may resolve to the same OpenAlex work:
    # keep each work only once so citations aren't double counted.
    works = list({w.get("id", i): w for i, w in enumerate(works)}.values())
    total = sum(w.get("cited_by_count", 0) for w in works)
    per_year: dict[int, int] = {}
    for w in works:
        for c in w.get("counts_by_year", []):
            per_year[c["year"]] = per_year.get(c["year"], 0) + c["cited_by_count"]
    return total, dict(sorted(per_year.items()))


def badge_json(total: int) -> dict:
    return {"schemaVersion": 1, "label": "citations", "message": str(total),
            "color": "blue", "namedLogo": "openalex"}


def svg_chart(total: int, per_year: dict[int, int], title: str = "Citations per year") -> str:
    W, H = 640, 270
    L, R, T, B = 48, 20, 44, 50
    pw, ph = W - L - R, H - T - B
    if not per_year:
        per_year = {dt.date.today().year: 0}
    years = list(range(min(per_year), max(per_year) + 1))
    vals = [per_year.get(y, 0) for y in years]
    # citations older than OpenAlex's 10-year window become the cumulative baseline
    base = max(total - sum(vals), 0)
    cum, acc = [], base
    for v in vals:
        acc += v
        cum.append(acc)
    ymax_bar = max(max(vals), 1)
    ymax_cum = max(max(cum), 1) * 1.15  # headroom so the line doesn't hit bar labels
    n = len(years)
    slot = pw / n
    bw = min(slot * 0.6, 56)

    def x(i):
        return L + slot * i + slot / 2

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}" '
        'font-family="-apple-system,Segoe UI,Helvetica,Arial,sans-serif">',
        "<style>.t{fill:#57606a}.s{stroke:#8c959f}@media (prefers-color-scheme:dark)"
        "{.t{fill:#9198a1}.s{stroke:#3d444d}}</style>",
        f'<text x="{L}" y="22" class="t" font-size="14" font-weight="600">{title}</text>',
        f'<text x="{W - R}" y="22" font-size="14" font-weight="700" fill="#0969da" '
        f'text-anchor="end">{total}</text>',
        f'<text x="{W - R - 8 - 9 * len(str(total))}" y="22" class="t" font-size="13" '
        'text-anchor="end">total:</text>',
        f'<line x1="{L}" y1="{T + ph}" x2="{W - R}" y2="{T + ph}" class="s" stroke-width="1"/>',
    ]
    # bars: citations in each year
    for i, v in enumerate(vals):
        h = ph * v / ymax_bar
        parts.append(
            f'<rect x="{x(i) - bw / 2:.1f}" y="{T + ph - h:.1f}" width="{bw:.1f}" height="{h:.1f}" '
            f'rx="2" fill="#54aeff" fill-opacity="0.55"><title>{years[i]}: {v}</title></rect>'
        )
        if v:
            parts.append(f'<text x="{x(i):.1f}" y="{T + ph - h - 4:.1f}" class="t" font-size="10" '
                         f'text-anchor="middle">{v}</text>')
        parts.append(f'<text x="{x(i):.1f}" y="{T + ph + 16}" class="t" font-size="11" '
                     f'text-anchor="middle">{years[i]}</text>')
    # line: cumulative total (own scale)
    pts = " ".join(f"{x(i):.1f},{T + ph - ph * c / ymax_cum:.1f}" for i, c in enumerate(cum))
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#0969da" stroke-width="2.5" '
                 'stroke-linejoin="round" stroke-linecap="round"/>')
    for i, c in enumerate(cum):
        parts.append(f'<circle cx="{x(i):.1f}" cy="{T + ph - ph * c / ymax_cum:.1f}" r="3" '
                     f'fill="#0969da"><title>{years[i]} cumulative: {c}</title></circle>')
    # legend
    ly = H - 8
    parts += [
        f'<rect x="{L}" y="{ly - 9}" width="10" height="10" rx="2" fill="#54aeff" fill-opacity="0.55"/>',
        f'<text x="{L + 14}" y="{ly}" class="t" font-size="11">per year</text>',
        f'<line x1="{L + 70}" y1="{ly - 4}" x2="{L + 86}" y2="{ly - 4}" stroke="#0969da" stroke-width="2.5"/>',
        f'<text x="{L + 90}" y="{ly}" class="t" font-size="11">cumulative</text>',
        f'<text x="{W - R}" y="{ly}" class="t" font-size="10" text-anchor="end">'
        f'source: OpenAlex · {dt.date.today().isoformat()}</text>',
        "</svg>",
    ]
    return "\n".join(parts)


def append_history(total: int) -> None:
    """Log the total on every run, building our own time series."""
    f = OUT / "history.csv"
    today = dt.date.today().isoformat()
    rows = []
    if f.exists():
        with f.open() as fh:
            rows = [r for r in csv.reader(fh)][1:]
    rows = [r for r in rows if r and r[0] != today] + [[today, str(total)]]
    with f.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["date", "citations"])
        w.writerows(rows)


def main() -> None:
    ids = sys.argv[1:] or os.environ.get("WORK_IDS", "").split()
    if not ids:
        sys.exit("Provide at least one DOI or OpenAlex ID.")
    key = os.environ.get("OPENALEX_API_KEY", "")
    works = [fetch(i, key) for i in ids]
    total, per_year = aggregate(works)
    OUT.mkdir(exist_ok=True)
    (OUT / "badge.json").write_text(json.dumps(badge_json(total)))
    (OUT / "citations.svg").write_text(svg_chart(total, per_year))
    append_history(total)
    print(f"{len(works)} work(s), {total} citations; per year: {per_year}")


if __name__ == "__main__":
    main()
