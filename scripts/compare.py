#!/usr/bin/env python3
"""
Cross-device comparison, from the results archived for each Mac.

    python3 scripts/compare.py [RESULTS_DIR] [OUT_DIR]        (or: make compare)

Reads RESULTS_DIR/<mac>/bench.csv (from make run) and, for the tile sweep,
RESULTS_DIR/<mac>/bench_tile_<tile>.csv for each Mac in MACS. Writes to OUT_DIR
(default RESULTS_DIR/comparison):
    relative_speed.svg  each version's throughput relative to the first Mac
    simd_tile.svg       SIMD + Tile throughput by matrix size on each Mac
    summary.md          the same numbers as tables
and a PNG of each chart on macOS (using sips). Uses only the Python standard library.
"""

import math
import os
import statistics
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from charts import (INK_2, LEFT, RIGHT, WIDTH, Chart, format_number, line_chart,
                    linear_ticks, markdown_table, read_results, sizes_of, to_png)

# Folder under RESULTS_DIR and the name used in charts, oldest chip first.
# The Macs are ordered by chip generation, so they get one hue from light (oldest) to dark (newest).
MACS = [("m1-air", "M1 Air"), ("m3-pro", "M3 Pro"), ("m4-air", "M4 Air")]
MAC_RAMP = ["#86b6ef", "#3987e5", "#0d366b"]
IMPLEMENTATIONS = ["Sequential", "SIMD + Tile", "SIMD 8x8", "Accelerate"]
TILES = [32, 64, 128, 256]


def geometric_mean(values):
    return math.exp(sum(math.log(v) for v in values) / len(values))


def bar_chart(path, title, subtitle, categories, groups, reference):
    """Bars from zero with a dashed line at 1x. groups: (name, color, {category: value})."""
    chart = Chart(title, subtitle, categories)
    chart.legend([(name, color) for name, color, _ in groups], "box")
    ticks = linear_ticks(0, max(v for _, _, data in groups for v in data.values()))
    to_y = lambda v: chart.bottom - v / ticks[-1] * (chart.bottom - chart.top)
    chart.y_axis(ticks, to_y, f"vs {reference}", label=lambda t: f"{format_number(t)}x", baseline=0)
    chart.x_axis(title="")

    gap, bar = 2, 28
    group_width = len(groups) * bar + (len(groups) - 1) * gap
    base = to_y(0)
    for x_center, category in zip(chart.xs, categories):
        for j, (_, color, data) in enumerate(groups):
            if category not in data:
                continue
            x = x_center - group_width / 2 + j * (bar + gap)
            end = to_y(data[category])
            r = min(4, base - end, bar / 2)  # rounded at the data end, square at the baseline
            d = (f"M{x:.1f},{base:.1f} L{x:.1f},{end + r:.1f} Q{x:.1f},{end:.1f} {x + r:.1f},{end:.1f} "
                 f"L{x + bar - r:.1f},{end:.1f} Q{x + bar:.1f},{end:.1f} {x + bar:.1f},{end + r:.1f} "
                 f"L{x + bar:.1f},{base:.1f} Z")
            chart.add(f'<path d="{d}" fill="{color}"/>')

    one = to_y(1)
    chart.add(f'<line x1="{LEFT}" y1="{one:.1f}" x2="{WIDTH - RIGHT}" y2="{one:.1f}" stroke="{INK_2}" '
              f'stroke-width="1.5" stroke-dasharray="5 4"/>')
    chart.text(WIDTH - RIGHT + 8, one + 4, f"{reference} = 1x", size=12)
    chart.save(path)


def main():
    results = sys.argv[1] if len(sys.argv) > 1 else "results"
    out = sys.argv[2] if len(sys.argv) > 2 else os.path.join(results, "comparison")

    bench, tiles = {}, {}
    for folder, name in MACS:
        found = read_results(os.path.join(results, folder, "bench.csv"))
        if found:
            bench[name] = found
        sweep = {}
        for tile in TILES:
            found = read_results(os.path.join(results, folder, f"bench_tile_{tile}.csv"))
            if found:
                sweep[tile] = {s: g for (n, s), g in found[0].items() if n == "SIMD + Tile"}
        if sweep:
            tiles[name] = sweep
    if len(bench) < 2:
        print(f"Need bench.csv for at least two Macs under {results}/ ({', '.join(f for f, _ in MACS)}).")
        return 1

    os.makedirs(out, exist_ok=True)
    names = [name for _, name in MACS if name in bench]
    colors = {name: MAC_RAMP[i] for i, (_, name) in enumerate(MACS)}
    gflops = {name: bench[name][0] for name in names}
    tile = bench[names[0]][1]
    sizes = sorted(set.intersection(*(set(sizes_of(gflops[n])) for n in names)))
    largest = sizes[-1]
    implementations = [i for i in IMPLEMENTATIONS if all((i, s) in gflops[n] for n in names for s in sizes)]
    reference, others = names[0], names[1:]
    charts, summary = [], []

    # Summary: one row per metric, one column per Mac.
    def best(name, impl):
        size = max(sizes, key=lambda s: gflops[name][(impl, s)])
        return f"{gflops[name][(impl, size)]:.1f} ({size})"

    def speedups(name, impl):
        r = [gflops[name][(impl, s)] / gflops[name][("Sequential", s)] for s in sizes]
        return f"{min(r):.2f}-{max(r):.2f}x ({statistics.median(r):.2f}x)"

    rows = [["Sequential, median GFLOPS"] + [f"{statistics.median(gflops[n][('Sequential', s)] for s in sizes):.1f}"
                                            for n in names]]
    for impl in implementations[1:]:
        rows.append([f"{impl}, best GFLOPS (size)"] + [best(n, impl) for n in names])
        if impl != "Accelerate":
            rows.append([f"{impl}, GFLOPS at {largest}"] + [f"{gflops[n][(impl, largest)]:.1f}" for n in names])
    for impl in implementations[1:]:
        if impl != "Accelerate":
            rows.append([f"{impl} speedup over Sequential, range (median)"] + [speedups(n, impl) for n in names])
    summary.append(f"## Summary (tile size {tile}, {len(sizes)} sizes from {sizes[0]} to {largest})\n\n"
                   + markdown_table(["Metric"] + names, rows))

    # Relative speed: geometric mean over the sizes of each Mac's GFLOPS over the reference Mac's.
    def relative(name, base, impl, at=None):
        return geometric_mean([gflops[name][(impl, s)] / gflops[base][(impl, s)] for s in (at or sizes)])

    pairs = [(n, reference) for n in others]
    if len(names) > 2:
        pairs.append((names[-1], names[-2]))  # the two newest Macs against each other
    rows = [[impl] + [f"{relative(n, b, impl):.2f}x" for n, b in pairs]
            + [f"{relative(n, reference, impl, [largest]):.2f}x" for n in others] for impl in implementations]
    summary.append("## Throughput relative to another Mac\n\n"
                   + markdown_table(["Version"] + [f"{n} vs {b}" for n, b in pairs]
                                    + [f"{n} vs {reference} at {largest}" for n in others], rows)
                   + f"\n\nGeometric mean over the {len(sizes)} sizes of the per-size GFLOPS ratios,"
                     f" then the ratio at {largest} x {largest} alone.")
    path = os.path.join(out, "relative_speed.svg")
    bar_chart(path, "How much faster the newer Macs ran the same code",
              f"Throughput relative to the {reference}, geometric mean over the {len(sizes)} matrix sizes. "
              f"Tile size {tile}.",
              implementations, [(n, colors[n], {i: relative(n, reference, i) for i in implementations})
                                for n in others], reference)
    charts.append(path)

    # SIMD + Tile by size on each Mac.
    path = os.path.join(out, "simd_tile.svg")
    line_chart(path, "SIMD + Tile throughput on each Mac",
               f"GFLOPS of the 4x4 NEON kernel, higher is better. Tile size {tile}.",
               sizes, [(n, colors[n], {s: gflops[n][("SIMD + Tile", s)] for s in sizes}) for n in names], "GFLOPS")
    charts.append(path)
    rows = [[str(s)] + [f"{gflops[n][(impl, s)]:.1f}" for impl in implementations[1:3] for n in names]
            for s in sizes]
    summary.append("## NEON GFLOPS by Mac\n\n"
                   + markdown_table(["Size"] + [f"{impl} {n}" for impl in implementations[1:3] for n in names], rows))

    # Fastest tile per size on each Mac, from the tile sweep.
    swept = [n for n in names if len(tiles.get(n, {})) >= 2]
    if swept:
        tile_sizes = sorted(set.intersection(*(set(tiles[n][t]) for n in swept for t in tiles[n])))
        rows = []
        for s in tile_sizes:
            row = [str(s)]
            for n in swept:
                fastest = max(tiles[n], key=lambda t: tiles[n][t][s])
                row.append(f"{fastest} ({tiles[n][fastest][s]:.1f})")
            rows.append(row)
        summary.append("## Fastest tile size (its SIMD + Tile GFLOPS)\n\n" + markdown_table(["Size"] + swept, rows))

    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write("\n\n".join(summary) + "\n")
    for svg in charts:
        png = to_png(svg)
        print(f"wrote {svg}" + (f" and {os.path.basename(png)}" if png else ""))
    print(f"wrote {os.path.join(out, 'summary.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
