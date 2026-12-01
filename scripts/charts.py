#!/usr/bin/env python3
"""
Charts for the report, from the CSV files that `make run` and `make ablation` write.

    python3 scripts/charts.py [BUILD_DIR] [OUT_DIR]        (or: make charts)

Reads BUILD_DIR/bench.csv, BUILD_DIR/ablation.csv and, for the tile sweep,
BUILD_DIR/tile-*/bench.csv. Writes an SVG per chart and summary.md (the same
numbers as tables) to OUT_DIR, and a PNG of each chart on macOS (using sips).
Uses only the Python standard library.
"""

import csv
import glob
import math
import os
import shutil
import subprocess
import sys
from xml.sax.saxutils import escape

# Light-mode chart palette. Categorical colors are used in this fixed order,
# and each implementation keeps its color in every chart.
SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_2 = "#52514e"
MUTED = "#898781"
GRID = "#e1e0d9"
AXIS = "#c3c2b7"
SLOTS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
IMPLEMENTATION_COLORS = {
    "Sequential": SLOTS[0],
    "SIMD + Tile": SLOTS[1],
    "SIMD 8x8": SLOTS[2],
    "Accelerate": SLOTS[3],
}
# Tile sizes are ordered, so they get one hue from light (small tile) to dark.
TILE_RAMP = ["#86b6ef", "#3987e5", "#1c5cab", "#0d366b"]
FONT = "-apple-system, 'Helvetica Neue', Helvetica, Arial, sans-serif"

WIDTH, HEIGHT = 800, 450
LEFT, RIGHT, TOP, BOTTOM = 64, 118, 112, 60


def read_results(path):
    """{(implementation, size): gflops} and the tile size from one CSV file, or None if it is missing."""
    if not os.path.exists(path):
        return None
    gflops, tile = {}, None
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            gflops[(row["implementation"], int(row["size"]))] = float(row["gflops"])
            tile = int(row["tile"])
    return (gflops, tile) if gflops else None


def sizes_of(gflops):
    return sorted({size for _, size in gflops})


def text_width(text, size):
    return len(text) * size * 0.58  # close enough for the system sans


def format_number(value):
    if value >= 1000:
        return f"{value:,.0f}"
    if value == int(value):
        return str(int(value))
    return f"{value:g}"


class Chart:
    """An SVG canvas with a title, subtitle, legend, a category x-axis and one y-axis."""

    def __init__(self, title, subtitle, sizes):
        self.parts = []
        self.title = title
        self.sizes = sizes
        self.top, self.bottom = TOP, HEIGHT - BOTTOM
        self.band = (WIDTH - LEFT - RIGHT) / len(sizes)
        self.xs = [LEFT + self.band * (i + 0.5) for i in range(len(sizes))]
        self.text(LEFT, 30, title, size=16, fill=INK, weight="bold")
        self.text(LEFT, 51, subtitle, size=12.5)

    def add(self, element):
        self.parts.append(element)

    def text(self, x, y, text, size=12, fill=INK_2, anchor="start", weight="normal"):
        self.add(f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" '
                 f'text-anchor="{anchor}" font-weight="{weight}">{escape(text)}</text>')

    def hline(self, y, color):
        self.add(f'<line x1="{LEFT}" y1="{y:.1f}" x2="{WIDTH - RIGHT}" y2="{y:.1f}" '
                 f'stroke="{color}" stroke-width="1"/>')

    def legend(self, entries, kind):
        """entries: (name, color). kind 'line' draws a line key, 'box' a swatch."""
        x, y = LEFT, 78
        for name, color in entries:
            if kind == "line":
                self.add(f'<line x1="{x}" y1="{y - 4}" x2="{x + 18}" y2="{y - 4}" stroke="{color}" '
                         f'stroke-width="2" stroke-linecap="round"/>')
                self.add(f'<circle cx="{x + 9}" cy="{y - 4}" r="3.5" fill="{color}"/>')
                x += 24
            else:
                self.add(f'<rect x="{x}" y="{y - 9}" width="10" height="10" rx="2" fill="{color}"/>')
                x += 16
            self.text(x, y, name, size=12)
            x += text_width(name, 12) + 20

    def y_axis(self, ticks, to_y, unit, label=format_number, baseline=None):
        for tick in ticks:
            y = to_y(tick)
            self.hline(y, AXIS if tick == baseline else GRID)
            self.text(LEFT - 8, y + 4, label(tick), size=11.5, fill=MUTED, anchor="end")
        self.text(LEFT - 8, self.top - 14, unit, size=11.5, fill=MUTED, anchor="end")

    def x_axis(self, title="Matrix size N (for N x N matrices), evenly spaced"):
        for x, size in zip(self.xs, self.sizes):
            self.text(x, self.bottom + 18, str(size), size=11.5, fill=MUTED, anchor="middle")
        if title:
            self.text(LEFT + (WIDTH - LEFT - RIGHT) / 2, HEIGHT - 16, title, size=12, anchor="middle")

    def save(self, path):
        body = "\n".join(self.parts)
        with open(path, "w") as f:
            f.write(f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" '
                    f'viewBox="0 0 {WIDTH} {HEIGHT}" font-family="{FONT}">\n'
                    f'<title>{escape(self.title)}</title>\n'
                    f'<rect x="0" y="0" width="{WIDTH}" height="{HEIGHT}" fill="{SURFACE}"/>\n{body}\n</svg>\n')


def linear_ticks(low, high, count=5):
    span = high - low
    magnitude = 10 ** math.floor(math.log10(span / count))
    step = next(m * magnitude for m in (1, 2, 2.5, 5, 10) if span / (m * magnitude) <= count)
    first = math.floor(low / step + 1e-9) * step
    ticks = [first]
    while ticks[-1] < high - 1e-9:
        ticks.append(round(ticks[-1] + step, 10))
    return ticks


def line_chart(path, title, subtitle, sizes, series, unit, log=False, from_zero=True, baseline=None):
    """series: (name, color, {size: value}). log uses powers of 10 on the y-axis."""
    chart = Chart(title, subtitle, sizes)
    chart.legend([(name, color) for name, color, _ in series], "line")
    values = [v for _, _, data in series for v in data.values()]

    if log:
        ticks = [10.0 ** e for e in range(math.floor(math.log10(min(values))),
                                          math.ceil(math.log10(max(values))) + 1)]
        low, high = math.log10(ticks[0]), math.log10(ticks[-1])
        to_y = lambda v: chart.bottom - (math.log10(v) - low) / (high - low) * (chart.bottom - chart.top)
    else:
        ticks = linear_ticks(0 if from_zero else min(values), max(values))
        low, high = ticks[0], ticks[-1]
        to_y = lambda v: chart.bottom - (v - low) / (high - low) * (chart.bottom - chart.top)

    chart.y_axis(ticks, to_y, unit, baseline=ticks[0] if from_zero and not log else baseline)
    chart.x_axis()

    ends = []
    for name, color, data in series:
        points = [(x, to_y(data[size])) for x, size in zip(chart.xs, sizes) if size in data]
        if not points:
            continue
        d = " ".join(f"{'M' if i == 0 else 'L'}{x:.1f},{y:.1f}" for i, (x, y) in enumerate(points))
        chart.add(f'<path d="{d}" fill="none" stroke="{color}" stroke-width="2" '
                  f'stroke-linejoin="round" stroke-linecap="round"/>')
        for x, y in points:
            chart.add(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}" '
                      f'stroke="{SURFACE}" stroke-width="2"/>')
        ends.append((points[-1][1], points[-1][0], name))

    # Name each line at its end, unless two ends are too close to label cleanly
    # (the legend still names them).
    ends.sort()
    if all(b[0] - a[0] >= 15 for a, b in zip(ends, ends[1:])):
        for y, x, name in ends:
            chart.text(x + 10, y + 4, name, size=12)
    chart.save(path)


def factor_chart(path, title, subtitle, sizes, groups):
    """Grouped bars on a log2 axis around 1x. groups: (name, color, {size: factor})."""
    chart = Chart(title, subtitle, sizes)
    chart.legend([(name, color) for name, color, _ in groups], "box")
    values = [v for _, _, data in groups for v in data.values()]
    low = min(-1, math.floor(math.log2(min(values))))
    high = max(1, math.ceil(math.log2(max(values))))
    ticks = [2.0 ** e for e in range(low, high + 1)]
    to_y = lambda v: chart.bottom - (math.log2(v) - low) / (high - low) * (chart.bottom - chart.top)
    chart.y_axis(ticks, to_y, "speedup", label=lambda t: f"{format_number(t)}x", baseline=1.0)
    chart.x_axis()

    gap = 2
    bar = min(12, (chart.band - 12) / len(groups) - gap)
    group_width = len(groups) * bar + (len(groups) - 1) * gap
    base = to_y(1.0)
    for x_center, size in zip(chart.xs, sizes):
        for j, (_, color, data) in enumerate(groups):
            if size not in data or data[size] == 1:
                continue
            x = x_center - group_width / 2 + j * (bar + gap)
            end = to_y(data[size])
            r = min(4, abs(base - end), bar / 2)  # rounded at the data end, square at the baseline
            e = end + r if end < base else end - r
            d = (f"M{x:.1f},{base:.1f} L{x:.1f},{e:.1f} Q{x:.1f},{end:.1f} {x + r:.1f},{end:.1f} "
                 f"L{x + bar - r:.1f},{end:.1f} Q{x + bar:.1f},{end:.1f} {x + bar:.1f},{e:.1f} "
                 f"L{x + bar:.1f},{base:.1f} Z")
            chart.add(f'<path d="{d}" fill="{color}"/>')
    chart.hline(base, AXIS)
    chart.save(path)


def to_png(svg_path):
    """A PNG at twice the SVG's size, drawn by macOS's sips. Returns its path, or None."""
    if not shutil.which("sips"):
        return None
    with open(svg_path) as f:
        svg = f.read()
    # sips draws an SVG at its width and height, so ask for 2x (the viewBox keeps the layout).
    double = svg.replace(f'width="{WIDTH}" height="{HEIGHT}"', f'width="{2 * WIDTH}" height="{2 * HEIGHT}"', 1)
    stem = svg_path[:-len(".svg")]
    with open(stem + ".2x.svg", "w") as f:
        f.write(double)
    done = subprocess.run(["sips", "-s", "format", "png", stem + ".2x.svg", "--out", stem + ".png"],
                          stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    os.remove(stem + ".2x.svg")
    return stem + ".png" if done.returncode == 0 and os.path.exists(stem + ".png") else None


def markdown_table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def main():
    build = sys.argv[1] if len(sys.argv) > 1 else "build"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(build, "charts")
    os.makedirs(out, exist_ok=True)
    charts, summary = [], []

    bench = read_results(os.path.join(build, "bench.csv"))
    if bench:
        gflops, tile = bench
        sizes = sizes_of(gflops)
        names = [n for n in IMPLEMENTATION_COLORS if any((n, s) in gflops for s in sizes)]
        series = [(n, IMPLEMENTATION_COLORS[n], {s: gflops[(n, s)] for s in sizes if (n, s) in gflops})
                  for n in names]

        path = os.path.join(out, "gflops.svg")
        line_chart(path, "Throughput by matrix size",
                   f"GFLOPS, higher is better. NEON tile size {tile}.",
                   sizes, [s for s in series if s[0] != "Accelerate"], "GFLOPS")
        charts.append(path)
        if "Accelerate" in names:
            path = os.path.join(out, "gflops_with_accelerate.svg")
            line_chart(path, "Throughput including Apple Accelerate",
                       f"GFLOPS on a log scale. NEON tile size {tile}.", sizes, series, "GFLOPS", log=True)
            charts.append(path)

        rows = []
        for s in sizes:
            row = [str(s)] + [f"{gflops[(n, s)]:.1f}" if (n, s) in gflops else "-" for n in names]
            if ("Sequential", s) in gflops and ("SIMD + Tile", s) in gflops:
                row.append(f"{gflops[('SIMD + Tile', s)] / gflops[('Sequential', s)]:.2f}x")
            rows.append(row)
        summary.append(f"## Throughput in GFLOPS (NEON tile size {tile})\n\n"
                       + markdown_table(["Size"] + names + ["Speedup"], rows)
                       + "\n\nSpeedup is SIMD + Tile over Sequential.")

    ablation = read_results(os.path.join(build, "ablation.csv"))
    if ablation:
        gflops, tile = ablation
        sizes = sizes_of(gflops)
        chain = ["Sequential", "SIMD only", "+ Register reuse", "+ Cache tiling"]
        steps = [("Vectorization", "SIMD only"), ("Register reuse", "+ Register reuse"),
                 ("Cache tiling", "+ Cache tiling")]
        complete = [s for s in sizes if all((n, s) in gflops for n in chain)]
        factors = {name: {s: gflops[(step, s)] / gflops[(chain[chain.index(step) - 1], s)] for s in complete}
                   for name, step in steps}
        path = os.path.join(out, "speedup_breakdown.svg")
        factor_chart(path, "Where the NEON speedup comes from",
                     f"Speedup from each step over the step before it, on a log scale. "
                     f"The three multiply to the total. Tile size {tile}.",
                     complete, [(name, SLOTS[i], factors[name]) for i, (name, _) in enumerate(steps)])
        charts.append(path)
        rows = [[str(s)] + [f"{factors[name][s]:.2f}x" for name, _ in steps]
                + [f"{gflops[('+ Cache tiling', s)] / gflops[('Sequential', s)]:.2f}x"] for s in complete]
        summary.append(f"## Speedup breakdown (tile size {tile})\n\n"
                       + markdown_table(["Size"] + [name for name, _ in steps] + ["Total"], rows)
                       + "\n\nEach factor is the speedup over the step before it.")

    sweep = {}
    for path in glob.glob(os.path.join(build, "tile-*", "bench.csv")):
        results = read_results(path)
        if results:
            sweep[results[1]] = {s: g for (n, s), g in results[0].items() if n == "SIMD + Tile"}
    if len(sweep) >= 2:
        tiles = sorted(sweep)
        reference = 64 if 64 in sweep else tiles[0]
        sizes = sorted(set.intersection(*(set(sweep[t]) for t in tiles)))
        ramp = [TILE_RAMP[round(i * (len(TILE_RAMP) - 1) / (len(tiles) - 1))] for i in range(len(tiles))] \
            if len(tiles) <= len(TILE_RAMP) else None
        if ramp and sizes:
            path = os.path.join(out, "tile_sweep.svg")
            line_chart(path, "Effect of the NEON tile size",
                       f"SIMD + Tile throughput relative to tile {reference}. Above 1 is faster.",
                       sizes, [(f"tile {t}", ramp[i], {s: sweep[t][s] / sweep[reference][s] for s in sizes})
                               for i, t in enumerate(tiles)],
                       f"vs tile {reference}", from_zero=False, baseline=1.0)
            charts.append(path)
        rows = []
        for s in sizes:
            best = max(tiles, key=lambda t: sweep[t][s])
            rows.append([str(s)] + [f"{sweep[t][s]:.1f}" for t in tiles] + [str(best)])
        summary.append("## Tile sweep: SIMD + Tile GFLOPS by tile size\n\n"
                       + markdown_table(["Size"] + [f"Tile {t}" for t in tiles] + ["Fastest"], rows))

    if not charts and not summary:
        print(f"No results in {build}/. Run make run (and make ablation) first.")
        return 1

    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n\n".join(summary) + "\n")
    for svg in charts:
        png = to_png(svg)
        print(f"wrote {svg}" + (f" and {os.path.basename(png)}" if png else ""))
    print(f"wrote {os.path.join(out, 'summary.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
