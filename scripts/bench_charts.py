#!/usr/bin/env python3
"""Charts for the r14 Spaced-vs-Qwen benchmark (task r14).

Reads docs/benchmark/summary.json and work/bench/*.jsonl, writes into
docs/benchmark/: for each setting (A, B) and each theme (light, dark):
  bars-<setting>-<theme>.{svg,png}      right-behaviour % per group, grouped
  ecdf-ttft-<setting>-<theme>.{svg,png} ECDF of first-token ms, one line/model
  madeup-refusal-<setting>-<theme>.{svg,png} made-up facts + refusals counts

Style rules (task r14): Spaced #2a78d6 (light) / #3987e5 (dark), Qwen
#eb6834 / #d95926, always Spaced first; surfaces #fcfcfb / #1a1a19; text
#0b0b0b / #f0efec (secondary #52514e / #c3c2b7); text never in series colours;
ONE value axis per chart, never two scales or a dual axis; thin bars with a 2px
gap between adjacent bars and rounded data ends; light gridlines on the value
axis only; legend on every 2-series chart plus direct labels on bar ends
(values, 1 decimal), not on line points; titles state the finding; axis
labels with units; no 3D, no pie, no rainbow. PNG at 2x (200 dpi).

Usage: work/venv/bin/python scripts/bench_charts.py
"""
from __future__ import annotations

import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch

REPO = pathlib.Path(__file__).resolve().parent.parent
DOCS = REPO / "docs" / "benchmark"
BENCH = REPO / "work" / "bench"

DPI = 200  # PNG at 2x; SVG is vector

THEMES = {
    "light": {"surface": "#fcfcfb", "text": "#0b0b0b", "secondary": "#52514e",
              "grid": "#e8e7e4", "spaced": "#2a78d6", "qwen": "#eb6834"},
    "dark": {"surface": "#1a1a19", "text": "#f0efec", "secondary": "#c3c2b7",
             "grid": "#35342f", "spaced": "#3987e5", "qwen": "#d95926"},
}
SLUG = {"spaced": "spaced-0.8b-rel", "qwen-A": "qwen3.5-0.8b-spacedprompt",
        "qwen-B": "qwen3.5-0.8b-q4km-latest"}

KAPPA = 0.5523


def hbar(ax, y, w, h, rx, ry, color):
    """Horizontal bar 0..w, centred on y, rounded right end (elliptical corner, px-aware)."""
    rx = min(rx, w)
    ry = min(ry, h / 2)
    kx, ky = KAPPA * rx, KAPPA * ry
    y0, y1 = y - h / 2, y + h / 2
    verts = [
        (0, y0), (w - rx, y0),
        (w - rx + kx, y0), (w, y0 + ry - ky), (w, y0 + ry),
        (w, y1 - ry), (w, y1 - ry + ky), (w - rx + kx, y1), (w - rx, y1),
        (0, y1), (0, y0),
    ]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.CURVE4, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def vbar(ax, x, w, top, rx, ry, color):
    """Vertical bar 0..top, centred on x, rounded top end."""
    rx = min(rx, w / 2)
    ry = min(ry, top)
    kx, ky = KAPPA * rx, KAPPA * ry
    x0, x1 = x - w / 2, x + w / 2
    verts = [
        (x0, 0), (x0, top - ry),
        (x0, top - ry + ky), (x0 + rx - kx, top), (x0 + rx, top),
        (x1 - rx, top), (x1 - rx + kx, top), (x1, top - ry + ky), (x1, top - ry),
        (x1, 0), (x0, 0),
    ]
    codes = [Path.MOVETO, Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CURVE4, Path.CURVE4, Path.CURVE4,
             Path.LINETO, Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), facecolor=color, edgecolor="none", zorder=3))


def new_axes(fig_w, fig_h, rect, t):
    fig = plt.figure(figsize=(fig_w, fig_h), dpi=DPI)
    fig.patch.set_facecolor(t["surface"])
    ax = fig.add_axes(rect)
    ax.set_facecolor("none")
    for s in ax.spines.values():
        s.set_visible(False)
    return fig, ax


def px_scales(ax, fig_w, fig_h, rect):
    width_px = rect[2] * fig_w * DPI
    height_px = rect[3] * fig_h * DPI
    x2px = (ax.get_xlim()[1] - ax.get_xlim()[0]) / width_px
    y2px = (ax.get_ylim()[1] - ax.get_ylim()[0]) / height_px
    return x2px, y2px


def style_ax(ax, t, groups=None, xticks=None, yticks=None):
    ax.tick_params(colors=t["secondary"], labelsize=9, length=0)
    if xticks is not None:
        ax.set_xticks(xticks)
        ax.grid(axis="x", color=t["grid"], linewidth=0.8, zorder=0)
    if yticks is not None:
        ax.set_yticks(yticks)
        ax.grid(axis="y", color=t["grid"], linewidth=0.8, zorder=0)
    if groups is not None:
        ax.set_yticklabels(groups, color=t["secondary"], fontsize=9)


def save(fig, stem, t):
    DOCS.mkdir(parents=True, exist_ok=True)
    fig.savefig(DOCS / f"{stem}.svg", format="svg", facecolor=t["surface"])
    fig.savefig(DOCS / f"{stem}.png", dpi=DPI, facecolor=t["surface"])
    plt.close(fig)


def load_ttft(setting, side):
    slug = SLUG["qwen-A"] if (setting == "A" and side == "qwen") else \
        SLUG["qwen-B"] if (setting == "B" and side == "qwen") else SLUG["spaced"]
    vals = []
    for p in (1, 2, 3):
        path = BENCH / f"{setting}-{slug}-p{p}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip() or line.startswith('{"_meta"'):
                continue
            vals.append(json.loads(line)["ttft_ms"])
    return vals


def chart_bars(summary, setting, theme):
    t = THEMES[theme]
    sp = summary["spaced"][setting]["groups"]
    qw = summary["qwen"][setting]["groups"]
    names = [g for g in sp if g != "overall"]  # testset order
    groups = names + ["overall"]
    fig_w, fig_h = 8.6, 6.8
    rect = [0.16, 0.10, 0.80, 0.80]
    fig, ax = new_axes(fig_w, fig_h, rect, t)
    ax.set_xlim(0, 112)
    ax.set_ylim(0, len(groups))
    # pin one y-tick per group at that group's bar-centre y (same formula as the
    # bar loop below) so labels align with the bars instead of auto-located ticks
    ax.set_yticks([len(groups) - 1 - i + 0.5 for i in range(len(groups))])
    x2px, y2px = px_scales(ax, fig_w, fig_h, rect)
    style_ax(ax, t, groups=groups, xticks=[0, 20, 40, 60, 80, 100])
    ax.set_xlabel("Right-behaviour % (mean of 3 runs; whiskers = 95% CI)",
                  color=t["secondary"], fontsize=10)
    diff = sp["overall"]["mean_pct"] - qw["overall"]["mean_pct"]
    lead = ("As a user gets them, Spaced answers correctly " if setting == "B"
            else "With the same prompt, Spaced still answers correctly ")
    ax.set_title(f"{lead}{diff:.0f} points more often overall",
                 color=t["text"], fontsize=13, loc="left", pad=34)
    slot = 1.0
    gap = 2 * y2px
    h = (slot - gap) / 2
    rx, ry = 3 * x2px, 3 * y2px
    for i, g in enumerate(groups):
        ycen = len(groups) - 1 - i + 0.5  # first group at top, overall at bottom
        for side, yoff, col in (("spaced", +1, t["spaced"]), ("qwen", -1, t["qwen"])):
            vals = (sp if side == "spaced" else qw)[g]
            y = ycen + yoff * (gap / 2 + h / 2)
            hbar(ax, y, vals["mean_pct"], h, rx, ry, col)
            lo, hi = vals["ci95"]
            ax.plot([lo, hi], [y, y], color=t["secondary"], linewidth=1.1, zorder=4,
                    solid_capstyle="butt")
            for cx in (lo, hi):
                ax.plot([cx, cx], [y - h * 0.3, y + h * 0.3], color=t["secondary"],
                        linewidth=1.1, zorder=4, solid_capstyle="butt")
            ax.text(vals["mean_pct"] + 4 * x2px, y, f"{vals['mean_pct']:.1f}",
                    va="center", ha="left", color=t["text"], fontsize=9, zorder=5)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=t["spaced"]),
                       plt.Rectangle((0, 0), 1, 1, fc=t["qwen"])],
              labels=["Spaced 0.8b", "Qwen 3.5-0.8B"], loc="lower left",
              bbox_to_anchor=(0, 1.005), ncol=2, frameon=False,
              labelcolor=t["text"], fontsize=10, handlelength=1.4, handleheight=1.0)
    save(fig, f"bars-{setting}-{theme}", t)


def chart_ecdf(summary, setting, theme):
    t = THEMES[theme]
    fig_w, fig_h = 8.6, 5.2
    rect = [0.10, 0.13, 0.86, 0.77]
    fig, ax = new_axes(fig_w, fig_h, rect, t)
    series = {}
    for side in ("spaced", "qwen"):
        vals = sorted(load_ttft(setting, side))
        series[side] = vals
        ys = [(i + 1) / len(vals) * 100 for i in range(len(vals))]
        ax.plot(vals, ys, color=t[side], linewidth=1.8, drawstyle="steps-post", zorder=3)
    allv = sorted(series["spaced"] + series["qwen"])
    ax.set_xlim(allv[0] * 0.7, allv[-1] * 1.4)
    ax.set_ylim(0, 100)
    ax.set_xscale("log")
    x2px, y2px = px_scales(ax, fig_w, fig_h, rect)
    style_ax(ax, t, xticks=[100, 300, 1000, 3000, 10000], yticks=[20, 40, 60, 80, 100])
    ax.set_xlabel("First-token latency (ms, log scale)", color=t["secondary"], fontsize=10)
    ax.set_ylabel("Share of items answered (%)", color=t["secondary"], fontsize=10)
    med_sp = summary["spaced"][setting]["latency_ms"]["ttft"]["median"]
    med_qw = summary["qwen"][setting]["latency_ms"]["ttft"]["median"]
    faster = "Spaced" if med_sp < med_qw else "Qwen"
    ax.set_title(f"First token: Spaced median {med_sp:.0f} ms vs stock Qwen {med_qw:.0f} ms",
                 color=t["text"], fontsize=13, loc="left", pad=34)
    ax.legend(handles=[plt.Line2D([0], [0], color=t["spaced"], lw=1.8),
                       plt.Line2D([0], [0], color=t["qwen"], lw=1.8)],
              labels=["Spaced 0.8b", "Qwen 3.5-0.8B"], loc="lower left",
              bbox_to_anchor=(0, 1.005), ncol=2, frameon=False,
              labelcolor=t["text"], fontsize=10)
    save(fig, f"ecdf-ttft-{setting}-{theme}", t)


def chart_madeup(summary, setting, theme):
    t = THEMES[theme]
    sp, qw = summary["spaced"][setting], summary["qwen"][setting]
    fig_w, fig_h = 6.4, 5.2
    rect = [0.14, 0.13, 0.80, 0.77]
    fig, ax = new_axes(fig_w, fig_h, rect, t)
    cats = [("Made-up facts", sp["made_up"]["per_run_mean"], qw["made_up"]["per_run_mean"]),
            ("Refusals", sp["refusals"]["per_run_mean"], qw["refusals"]["per_run_mean"])]
    ax.set_xlim(-0.5, len(cats) - 0.5)
    top = max(max(c[1], c[2]) for c in cats)
    ax.set_ylim(0, max(top * 1.3, 1))
    x2px, y2px = px_scales(ax, fig_w, fig_h, rect)
    style_ax(ax, t, yticks=[int(v) for v in range(0, int(ax.get_ylim()[1]) + 1,
                                                 max(1, int(ax.get_ylim()[1]) // 5 or 1))])
    ax.set_ylabel("Count per run (mean of 3 runs)", color=t["secondary"], fontsize=10)
    slot = 1.0
    gap = 2 * x2px
    w = (slot - 2 * gap) / 2
    rx, ry = 3 * x2px, 3 * y2px
    for i, (name, sv, qv) in enumerate(cats):
        for off, val, col in ((-1, sv, t["spaced"]), (+1, qv, t["qwen"])):
            x = i + off * (gap + w / 2)
            vbar(ax, x, w, val, rx, ry, col)
            ax.text(x, val + 3 * y2px, f"{val:.1f}", ha="center", va="bottom",
                    color=t["text"], fontsize=9, zorder=5)
    ax.set_xticks(range(len(cats)))
    ax.set_xticklabels([c[0] for c in cats], color=t["secondary"], fontsize=10)
    diff = qw["made_up"]["per_run_mean"] - sp["made_up"]["per_run_mean"]
    ax.set_title(f"Stock Qwen makes up {qw['made_up']['per_run_mean']:.1f} facts per run; "
                 f"Spaced makes up {sp['made_up']['per_run_mean']:.1f}",
                 color=t["text"], fontsize=12, loc="left", pad=34)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=t["spaced"]),
                       plt.Rectangle((0, 0), 1, 1, fc=t["qwen"])],
              labels=["Spaced 0.8b", "Qwen 3.5-0.8B"], loc="lower left",
              bbox_to_anchor=(0, 1.005), ncol=2, frameon=False,
              labelcolor=t["text"], fontsize=10, handlelength=1.4, handleheight=1.0)
    save(fig, f"madeup-refusal-{setting}-{theme}", t)


def main() -> None:
    summary = json.loads((DOCS / "summary.json").read_text(encoding="utf-8"))
    for setting in ("A", "B"):
        for theme in ("light", "dark"):
            chart_bars(summary, setting, theme)
            chart_ecdf(summary, setting, theme)
            chart_madeup(summary, setting, theme)
    n = len(list(DOCS.glob("*.svg")))
    print(f"wrote charts: {n} SVGs in {DOCS}")


if __name__ == "__main__":
    main()