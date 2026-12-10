"""Reproduce Holmes (2016), Fig. 6.10, Table 6.6 and a nonsmooth example.

Run: python thuc_nghiem_nhom15.py
Dependency: NumPy. CSV and SVG outputs are written next to this script.
"""
import csv
import math
import platform
from pathlib import Path
from functools import lru_cache

import numpy as np
from numpy.polynomial.legendre import leggauss


BASE = Path(__file__).resolve().parent


@lru_cache(maxsize=None)
def gauss_rule(l):
    x, w = leggauss(l)
    return tuple(map(float, x)), tuple(map(float, w))


def gauss(f, a, b, l):
    x, w = gauss_rule(l)
    c, d = (a + b) / 2, (b - a) / 2
    return d * math.fsum(wj * f(c + d * xj) for xj, wj in zip(x, w))


def simpson(f, a, b, n):
    if n < 2 or n % 2:
        raise ValueError("Simpson requires an even n >= 2")
    h = (b - a) / n
    total = math.fsum((1 if i in (0, n) else 4 if i % 2 else 2)
                      * f(a + i * h) for i in range(n + 1))
    return h / 3 * total


def hermite(f, df, a, b, n):
    h = (b - a) / n
    trap = h * math.fsum((0.5 if i in (0, n) else 1.0)
                         * f(a + i * h) for i in range(n + 1))
    return trap + h * h / 12 * (df(a) - df(b))


def composite_gauss2(f, a, b, n):
    h = (b - a) / n
    q = h / (2 * math.sqrt(3))
    return h / 2 * math.fsum(f(a + (i + 0.5) * h + sign * q)
                             for i in range(n) for sign in (-1, 1))


def save_csv(name, rows):
    with (BASE / name).open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def row(method, n, calls, q, exact):
    return dict(method=method, n=n, function_evaluations=calls,
                approximation=q, reference=exact, absolute_error=abs(q - exact))


def figure_610():
    f = lambda x: math.exp(3 * x)
    df = lambda x: 3 * math.exp(3 * x)
    exact = math.expm1(3) / 3
    rows = []
    for n in (2, 4, 8, 16, 32, 64, 128, 256, 512):
        rows.extend([
            row("Simpson", n, n + 1, simpson(f, 0, 1, n), exact),
            row("Hermite", n, n + 3, hermite(f, df, 0, 1, n), exact),
            row("Gauss2", n, 2 * n, composite_gauss2(f, 0, 1, n), exact),
        ])
    save_csv("figure_6_10_results.csv", rows)
    plot_figure_610(rows)
    return rows


def plot_figure_610(rows):
    # A standalone vector plot with logarithmic axes; no Matplotlib needed.
    W, H = 820, 520
    left, top, right, bottom = 90, 42, 760, 442
    xmin, xmax, ymin, ymax = 0.0, 3.1, -13.0, 0.0
    px = lambda value: left + (math.log10(value) - xmin) / (xmax - xmin) * (right - left)
    py = lambda value: bottom - (math.log10(value) - ymin) / (ymax - ymin) * (bottom - top)
    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
             '<rect width="100%" height="100%" fill="white"/>',
             '<g font-family="Arial,sans-serif" font-size="14" fill="#243447">',
             '<text x="425" y="23" text-anchor="middle" font-size="18" font-weight="bold">Reproduction of Holmes (2016), Figure 6.10</text>']
    for v in (1, 10, 100, 1000):
        x = px(v)
        parts.append(f'<line x1="{x}" x2="{x}" y1="{top}" y2="{bottom}" stroke="#dce3ea"/>')
        parts.append(f'<text x="{x}" y="{bottom+21}" text-anchor="middle">{v}</text>')
    for e in (0, -3, -6, -9, -12):
        y = py(10.0 ** e)
        parts.append(f'<line x1="{left}" x2="{right}" y1="{y}" y2="{y}" stroke="#dce3ea"/>')
        parts.append(f'<text x="{left-8}" y="{y+5}" text-anchor="end">10^{e}</text>')
    parts.append(f'<path d="M{left},{top} V{bottom} H{right}" stroke="#263746" fill="none" stroke-width="1.5"/>')
    colors = {"Simpson": "#276bb0", "Hermite": "#189269", "Gauss2": "#dc742f"}
    for method, color in colors.items():
        pts = [(px(r["function_evaluations"]), py(r["absolute_error"]))
               for r in rows if r["method"] == method and r["absolute_error"] > 0]
        poly = " ".join(f"{x:.2f},{y:.2f}" for x, y in pts)
        parts.append(f'<polyline points="{poly}" fill="none" stroke="{color}" stroke-width="2.8"/>')
        for x, y in pts:
            parts.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="3" fill="{color}"/>')
    for i, (method, color) in enumerate(colors.items()):
        y = 61 + 23 * i
        parts.append(f'<line x1="605" x2="631" y1="{y}" y2="{y}" stroke="{color}" stroke-width="3"/>')
        parts.append(f'<text x="640" y="{y+5}">{method}</text>')
    parts.extend([f'<text x="{(left+right)/2}" y="{H-22}" text-anchor="middle">Function evaluations (log scale)</text>',
                  '<text x="22" y="245" transform="rotate(-90 22 245)" text-anchor="middle">Absolute error (log scale)</text>',
                  '</g></svg>'])
    (BASE / "figure_6_10.svg").write_text("\n".join(parts), encoding="utf-8")


def table_66():
    f = lambda x: math.exp(3 * x)
    exact = math.expm1(3) / 3
    rows = []
    for l in range(1, 10):
        qg = gauss(f, 0, 1, l)
        qs = simpson(f, 0, 1, l - 1) if l >= 3 and l % 2 else None
        rows.append(dict(l=l, gauss_approximation=qg, gauss_error=abs(exact-qg),
                         simpson_approximation=qs if qs is not None else "",
                         simpson_error=abs(exact-qs) if qs is not None else "",
                         reference=exact))
    save_csv("table_6_6_results.csv", rows)
    return rows


def experiment_4():
    c = 0.37
    f = lambda x: abs(x - c)
    exact = (c*c + (1-c)*(1-c)) / 2
    rows = [row("Gauss direct", l, l, gauss(f, 0, 1, l), exact)
            for l in (1, 2, 3, 4, 6, 8, 12, 16)]
    rows.append(row("Split at 0.37, one node per interval", 2, 2,
                    gauss(f, 0, c, 1) + gauss(f, c, 1, 1), exact))
    save_csv("experiment_4_results.csv", rows)
    return rows


def main():
    print(f"{platform.platform()}; Python {platform.python_version()}; NumPy {np.__version__}")
    for name, values in [("Figure 6.10", figure_610()), ("Table 6.6", table_66()),
                         ("Experiment 4", experiment_4())]:
        print(f"\n{name}")
        for v in values:
            print(v)
    print("Finished: 3 CSV files and figure_6_10.svg")


if __name__ == "__main__":
    main()

