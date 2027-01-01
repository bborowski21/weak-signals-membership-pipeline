#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Figures of the main text for label rule 2.8, in the style of rp_style.py: profiles of the configurations, openness, stability, and the
robust Weak Signal topics one by one.

  Fig_profiles   Mean score per configuration on the four dimensions of the label and on epistemic openness, which the label leaves out,
                 one panel per large phase.
  Fig_openness   Openness of Weak Signal topics minus that of Emergent topics and of all other topics, with 95 per cent intervals:
                 main analysis, at equal topic size, with two other definitions of the label, and for the parts of the measure.
  Fig_stability  (A) Topics that recur under another seed, other phase boundaries and other settings of the topic model.
                 (B) Topics that keep their label in seven checks, split by the margin of the label.
  Fig_robust     Weak Signal topics: scores, membership, margin and recurrence; where a topic misses a criterion of a robust topic, marks show
                 which criteria each of them meets.

The diversity of Keywords Plus (IP3) is part of the files but not of the figures: it belonged to the label of V2.7 and the paper reports it in the
Supplement only.

Input: four files with numbers only, written by auswertungen/main_findings.py (profiles.json, openness.json, stability.json, robust.json), and a
table with the names of the topics (columns feld, phase, topic, name). Without that table the figure shows their numbers.
  python3 -I -B paper_figures_core.py --werte <folder> --out <folder> [--namen <table>] [--only profiles,openness,stability,robust] [--layout aus|melden|streng]
Every function returns the numbers that it has drawn; the command writes them to werte_core.json, for the check against the result files.
"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from matplotlib.lines import Line2D                                                                                             # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter                                                                       # noqa: E402

import rp_style as rp                                                                                                           # noqa: E402

CONF = ["Weak Signal", "Emergent", "Trend", "Settled"]
KEY = dict(zip(CONF, rp.CLASS_ORDER))                                       # the fourth is called Complement in rp_style and in the files
PHASES = ["QC, 2008 to 2017", "QC, 2018 to 2026", "PIC, 2001 to 2026"]
MARK = dict(zip(PHASES, "osD"))
DE = {"PE": "Wahrnehmbarkeit", "DI": "Diffusion", "DS": "Entwicklungsphase", "IP": "Wirkungspotenzial", "EO": "Epistemische Offenheit"}
ROWS = [(k, rp.DIM_EN[d][0].replace("Early developmental", "Early developmental\n").replace("\n ", "\n")) for k, d in DE.items()]


def field(phase):
    return phase.split(",")[0]


def sign(x, pos=None):
    """Tick labels with a true minus sign and without a superfluous decimal."""
    return f"{x:g}".replace("-", "\u2212")


def head(ax, phase, note=""):
    """Name of the phase above a panel, in the same place as the panel letters, with a muted note behind it."""
    ax.annotate(phase, xy=(0.0, 1.0), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", fontsize=rp.FS["label"], fontweight="bold", ha="left", va="bottom", color=rp.TEXT, annotation_clip=False)
    if note:
        ax.annotate(note, xy=(1.0, 1.0), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", fontsize=rp.FS["annot"], ha="right", va="bottom", color=rp.TEXT_MUTED, annotation_clip=False)


# ------------------------------------------------------------------ profiles

def fig_profiles(w, out):
    phases = list(w)
    hoehe = 76.0
    fig, axes = rp.figure("double", height_mm=hoehe, ncols=len(phases), sharey=True)
    fig.subplots_adjust(left=0.158, right=0.988, top=1 - 13.5 / hoehe, bottom=11.5 / hoehe, wspace=0.07)
    y = {k: i + (0.75 if i > 3 else 0.0) for i, (k, _) in enumerate(ROWS)}
    off = dict(zip(CONF, (-0.27, -0.09, 0.09, 0.27)))
    ends = [v for p in phases for c in CONF for k in y for v in w[p]["intervals"][c][k]]
    lo, hi = 0.1 * (min(ends) // 0.1) - 0.05, -0.1 * (-max(ends) // 0.1) + 0.05
    drawn = {}
    for ax, p in zip(axes, phases):
        for v in y.values():
            ax.axhspan(v - 0.42, v + 0.42, color="#f5f5f5", lw=0, zorder=0)
        ax.axvline(0, color=rp.REF_LINE, lw=0.8, zorder=1)
        for c in CONF:
            s, iv, col = w[p]["scores"][c], w[p]["intervals"][c], rp.CLASS_COLOR[KEY[c]]
            for k in y:
                ax.plot(iv[k], [y[k] + off[c]] * 2, color=rp.aufhellen(col, 0.35), lw=1.3, solid_capstyle="butt", zorder=2)
                drawn[(p, c, k)] = (s[k], *iv[k])
            ax.scatter([s[k] for k in y], [y[k] + off[c] for k in y], s=17 if c != "Trend" else 21, marker=rp.CLASS_MARKER[KEY[c]], facecolor=col, edgecolor=rp.CLASS_EDGE[KEY[c]], linewidth=0.5, zorder=3)
        ax.set_xlim(lo, hi)
        ax.set_ylim(max(y.values()) + 0.5, -0.95)
        step = 0.5 if hi - lo <= 4.0 else 1.0
        ax.xaxis.set_major_locator(FixedLocator([x * step for x in range(-20, 21) if lo <= x * step <= hi]))
        ax.xaxis.set_major_formatter(FuncFormatter(sign))
        rp.grid(ax, "x")
        ax.tick_params(axis="y", length=0, pad=4)
        ax.spines["left"].set_visible(False)
        head(ax, p, f"{sum(w[p]['topics'].values())} topics")
        for v, t in ((-0.68, "In the label"), (4 + 0.75 - 0.68, "Not in the label")):
            ax.axhline(v + 0.19, color=rp.GRID, lw=0.5, zorder=1)
            if ax is axes[0]:
                ax.annotate(t, xy=(0, v), xycoords=("axes fraction", "data"), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=rp.FS["annot"], style="italic", color=rp.TEXT_MUTED, annotation_clip=False)
    axes[0].set_yticks(list(y.values()))
    axes[0].set_yticklabels([t for _, t in ROWS], linespacing=1.1)
    axes[len(axes) // 2].set_xlabel("Mean score (zero is the mean of all topics of the phase)")
    fig.legend(handles=rp.class_handles(kind="marker"), loc="upper center", ncol=4, bbox_to_anchor=(0.573, 1.0), columnspacing=2.0, handletextpad=0.4)
    rp.pruefe_layout(fig, "Fig_profiles")
    rp.save(fig, "Fig_profiles", "double", out, note="mean scores per configuration with 95 per cent intervals")
    return drawn


# ------------------------------------------------------------------ openness

NAMES = {"Main analysis": "Main analysis", "Adjusted for topic size": "At equal topic size", "Label without mean publication year (DS1)": "Label without publication year", "Label with the geometric mean": "Label without compensation",
         "Breadth (EO1, EO2)": "Breadth (EO1, EO2)", "Semantic divergence (EO3)": "Semantic divergence (EO3)", "Meaning (EO4, EO5)": "Meaning (EO4, EO5)"}


def _forest(ax, blocks, w):
    """One row per calculation, three marks per row; filled where the interval excludes zero. Returns the lower end of the rows."""
    phases, y, ticks, drawn = list(w), 0.0, [], {}
    for title, key, rows in blocks:
        if title:
            y += 0.12
            ax.annotate(title, xy=(0, y), xycoords=("axes fraction", "data"), xytext=(-4, 0), textcoords="offset points", ha="right", va="center", fontsize=rp.FS["annot"], style="italic", color=rp.TEXT_MUTED, annotation_clip=False)
            y += 0.72
        for r in rows:
            ax.axhspan(y - 0.42, y + 0.42, color="#f5f5f5", lw=0, zorder=0)
            for p, o in zip(phases, (-0.25, 0.0, 0.25)):
                d, lo, hi = w[p][key][r]
                col, sure = rp.feld_farbe(field(p)), hi < 0 or lo > 0
                ax.plot([lo, hi], [y + o] * 2, color=rp.feld_farbe(field(p), "spanne") if not sure else col, lw=1.3, solid_capstyle="butt", zorder=2)
                ax.scatter([d], [y + o], s=19, marker=MARK[p], facecolor=col if sure else "white", edgecolor=col, linewidth=0.9, zorder=3)
                drawn[(key, r, p)] = (d, lo, hi, sure)
            ticks.append((y, NAMES[r]))
            y += 1.0
    ax.set_yticks([t for t, _ in ticks])
    ax.set_yticklabels([t for _, t in ticks])
    ax.tick_params(axis="y", length=0, pad=4)
    ax.spines["left"].set_visible(False)
    ax.axvline(0, color=rp.REF_LINE, lw=0.8, zorder=1)
    ax.xaxis.set_major_formatter(FuncFormatter(sign))
    rp.grid(ax, "x")
    return y - 0.5, drawn


def fig_openness(w, out):
    first = next(iter(w.values()))
    hoehe, B = 87.0, rp.WIDTH_MM["double"]
    fig, (a, b) = rp.figure("double", height_mm=hoehe, ncols=2)
    A, drawn = [("", "against Emergent", list(first["against Emergent"])), ("Parts of the measure", "parts against Emergent", list(first["parts against Emergent"]))], {}
    ya, da = _forest(a, A, w)
    yb, db = _forest(b, [("", "against all others", list(first["against all others"]))], w)
    lim = lambda d: (0.1 * (min(v[1] for v in d.values()) // 0.1) - 0.02, max(-0.1 * (-max(v[2] for v in d.values()) // 0.1), 0.1) + 0.02)        # noqa: E731
    la, lb = lim(da), lim(db)
    rows = [r for _, _, x in A for r in x][:len(first["against all others"])]
    assert rows == list(first["against all others"]), "panel B shares the rows of panel A"
    oben, unten, zeile = 7.5, 11.5, (hoehe - 19.0) / (ya + 0.5)                                                              # both panels: the same height of a row and the same scale
    links, spalt = 41.5, 12.0
    mm = (B - links - spalt - 3.0) / ((la[1] - la[0]) + (lb[1] - lb[0]))
    x0 = links + mm * (la[1] - la[0]) + spalt
    h = zeile * (yb + 0.5)
    a.set_position([links / B, unten / hoehe, mm * (la[1] - la[0]) / B, 1 - (oben + unten) / hoehe])
    b.set_position([x0 / B, 1 - (oben + h) / hoehe, mm * (lb[1] - lb[0]) / B, h / hoehe])
    wide = B - x0 >= 50.0                                                                                                    # the full title needs 48 mm
    for ax, y, l, title, letter in ((a, ya, la, "Weak Signal minus Emergent", "A"), (b, yb, lb, "Weak Signal minus all other topics" if wide else "Weak Signal minus all others", "B")):
        ax.set_ylim(y, -0.5)
        ax.set_xlim(*l)
        step = next(s for s in (0.25, 0.5, 1.0, 2.0) if s * mm >= 9.5 or s == 2.0)                                            # room for one tick label
        ax.xaxis.set_major_locator(FixedLocator([x * step for x in range(-20, 21) if l[0] <= x * step <= l[1]]))
        ax.set_xlabel("Difference in mean openness")
        head(ax, title)
        rp.panel(ax, letter, x=-0.02)
    b.set_yticklabels([""] * len(rows))
    dunkel = rp.NEUTRAL_MARK
    entries = [(Line2D([0], [0], color=rp.feld_farbe(field(p)), lw=1.3, marker=MARK[p], markerfacecolor=rp.feld_farbe(field(p)), markeredgecolor=rp.feld_farbe(field(p)), markersize=4.6), p) for p in w]
    entries += [(Line2D([0], [0], color=dunkel, lw=1.3, marker="o", markerfacecolor=dunkel, markeredgecolor=dunkel, markersize=4.6), "95% interval excludes zero"),
                (Line2D([0], [0], color=rp.NEUTRAL_LIGHT, lw=1.3, marker="o", markerfacecolor="white", markeredgecolor=dunkel, markersize=4.6), "95% interval includes zero")]
    rp.legende(fig, entries, loc="lower left", ncol=1, bbox_to_anchor=((x0 - 2.0) / B, (unten - 2.0) / hoehe), labelspacing=0.55, handlelength=2.6)
    rp.pruefe_layout(fig, "Fig_openness")
    rp.save(fig, "Fig_openness", "double", out, note="differences in mean openness with 95 per cent intervals")
    drawn.update(da)
    drawn.update(db)
    return drawn


# ------------------------------------------------------------------ stability

ROWS_A = [("Other random seeds", None, None), ("Phase boundaries moved\nby one year", "Phase boundaries one year earlier", "Phase boundaries one year later"),
          ("10 or 30 neighbours\ninstead of 15", "10 neighbours instead of 15", "30 neighbours instead of 15"), ("Minimum cluster size\n20 or 30 instead of 25", "Minimum cluster size 20 instead of 25", "Minimum cluster size 30 instead of 25")]
ROWS_B = [("Other random seeds", "Other random seeds"), ("Phase boundaries one year earlier", "Boundaries one year earlier"), ("Phase boundaries one year later", "Boundaries one year later"), ("Other definitions of the label", "Other definitions of the label"),
          ("Random weights and parameters", "Random weights, $k$ and $\\lambda$"), ("Measurement error of 10 per cent", "Errors of 0.1 standard deviations"), ("Measurement error of 50 per cent", "Errors of 0.5 standard deviations")]


def fig_stability(w, out):
    phases = list(w)
    rb = [r for r in ROWS_B if r[0] in w[phases[0]]["keeps its label"]["all"]]
    na, nb, row, hoehe = len(ROWS_A), len(rb), 6.6, 0.0
    oben, mitte, unten = 12.5, 23.5, 11.5
    hoehe = oben + na * row * 1.25 + mitte + nb * row + unten
    fig, axes = rp.figure("double", height_mm=hoehe, nrows=2, ncols=len(phases))
    links, rechts, spalt = 0.232, 0.985, 0.022
    b = (rechts - links - spalt * (len(phases) - 1)) / len(phases)
    drawn = {}
    for j, p in enumerate(phases):
        col, light, e = rp.feld_farbe(field(p)), rp.feld_farbe(field(p), "spanne"), w[p]
        a, c = axes[0][j], axes[1][j]
        a.set_position([links + j * (b + spalt), 1 - (oben + na * row * 1.25) / hoehe, b, na * row * 1.25 / hoehe])
        c.set_position([links + j * (b + spalt), unten / hoehe, b, nb * row / hoehe])
        for i, (_, l, r) in enumerate(ROWS_A):
            a.axhspan(i - 0.42, i + 0.42, color="#f5f5f5", lw=0, zorder=0)
            if l is None:
                lo, me, hi = (100 * x for x in e["recurs"]["Other random seeds"])
                a.plot([lo, hi], [i, i], color=light, lw=4.2, solid_capstyle="butt", zorder=2)
                a.scatter([me], [i], s=22, marker="o", facecolor=col, edgecolor="white", linewidth=0.4, zorder=4)
                drawn[(p, "recurs", "seeds")] = (lo, me, hi)
            else:
                v, u = 100 * e["recurs"][l], 100 * e["recurs"][r]
                a.scatter([v], [i - 0.15], s=26, marker="<", facecolor=rp.TEXT, edgecolor="white", linewidth=0.5, zorder=4)
                a.scatter([u], [i + 0.15], s=26, marker=">", facecolor="white", edgecolor=rp.TEXT, linewidth=0.8, zorder=4)
                drawn[(p, "recurs", l)], drawn[(p, "recurs", r)] = v, u
        k, o = e["keeps its label"]["margin of at least 0.10"], e["keeps its label"]["margin below 0.10"]
        for i, (name, _) in enumerate(rb):
            c.axhspan(i - 0.42, i + 0.42, color="#f5f5f5", lw=0, zorder=0)
            c.plot([100 * o[name], 100 * k[name]], [i, i], color=light, lw=1.6, zorder=2)
            c.scatter([100 * o[name]], [i], s=23, marker="o", facecolor="white", edgecolor=col, linewidth=1.0, zorder=3)
            c.scatter([100 * k[name]], [i], s=23, marker="o", facecolor=col, edgecolor=col, linewidth=1.0, zorder=4)
            drawn[(p, "keeps", name)] = (100 * o[name], 100 * k[name])
        for ax, n in ((a, na), (c, nb)):
            ax.set_xlim(0, 103)
            ax.set_ylim(n - 0.5, -0.5)
            ax.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
            ax.tick_params(axis="y", length=0, pad=4)
            ax.spines["left"].set_visible(False)
            rp.grid(ax, "x")
        a.set_yticks(range(na))
        a.set_yticklabels([t for t, _, _ in ROWS_A] if not j else [""] * na, linespacing=1.1)
        c.set_yticks(range(nb))
        c.set_yticklabels([t for _, t in rb] if not j else [""] * nb)
        head(a, p)
        c.annotate(f"{k['topics']} and {o['topics']} topics", xy=(0, 1), xycoords="axes fraction", xytext=(0, 5), textcoords="offset points", ha="left", va="bottom", fontsize=rp.FS["annot"], color=rp.TEXT_MUTED, annotation_clip=False)
    m = len(phases) // 2
    axes[0][m].set_xlabel("Topics that recur (%)")
    axes[1][m].set_xlabel("Topics that keep their label (%)")
    for ax, letter in ((axes[0][0], "A"), (axes[1][0], "B")):
        rp.panel(ax, letter, x=-0.02)
    t = rp.TEXT
    kurz = list(dict.fromkeys(field(p) for p in phases))
    ea = [(rp.je_feld(kurz, lambda f: Line2D([0], [0], color=rp.feld_farbe(f, "spanne"), lw=4.2, solid_capstyle="butt", marker="o", markerfacecolor=rp.feld_farbe(f), markeredgecolor="white", markeredgewidth=0.4, markersize=4.9)), "Median and range of 20 clusterings"),
          (Line2D([0], [0], color="none", marker="<", markerfacecolor=t, markeredgecolor="white", markeredgewidth=0.5, markersize=5.2), "Earlier, or smaller value"), (Line2D([0], [0], color="none", marker=">", markerfacecolor="white", markeredgecolor=t, markeredgewidth=0.8, markersize=5.2), "Later, or larger value")]
    eb = [(rp.je_feld(kurz, lambda f: Line2D([0], [0], color="none", marker="o", markerfacecolor=rp.feld_farbe(f), markeredgecolor=rp.feld_farbe(f), markersize=4.8)), "Margin of at least 0.10"),
          (rp.je_feld(kurz, lambda f: Line2D([0], [0], color="none", marker="o", markerfacecolor="white", markeredgecolor=rp.feld_farbe(f), markeredgewidth=1.0, markersize=4.8)), "Margin below 0.10")]
    rp.legende(fig, ea, loc="lower left", ncol=3, bbox_to_anchor=(links - 0.01, 1 - (oben - 6.2) / hoehe), columnspacing=2.2, handletextpad=0.7, handlelength=3.4)
    rp.legende(fig, eb, loc="lower left", ncol=2, bbox_to_anchor=(links - 0.01, (unten + nb * row + 4.9) / hoehe), columnspacing=2.2, handletextpad=0.6)
    rp.pruefe_layout(fig, "Fig_stability")
    rp.save(fig, "Fig_stability", "double", out, note="recurrence of topics and stability of labels by margin")
    return drawn


# ------------------------------------------------------------------ the robust topics

def _width_mm(texts, size):
    fig = rp.plt.figure(figsize=(8, 1), dpi=300)
    r = fig.canvas.get_renderer()
    b = max(fig.text(0, 0.5, t, fontsize=size).get_window_extent(r).width for t in texts) / 300.0 * 25.4
    rp.plt.close(fig)
    return b


def fig_robust(w, out, names=None):
    """One row per topic. Cells: scores on the dimensions of the label and on openness. Right: the
    membership and the criteria of a robust topic, each with a filled mark where the topic meets it and an open mark where it does not.
    If every topic meets every criterion, the marks say nothing: the right part then gives membership, margin and recurrence only."""
    compact = all(z["robust"] and z["boundary one year earlier"] and z["boundary one year later"] for e in w.values() for z in e["topics"])
    rows, y = [], 0.0
    for p, e in w.items():
        rows.append(("phase", p, None, y)); y += 0.9
        rows.append(("median", p, e["median of the Weak Signal topics"], y)); y += 1.0
        for z in e["topics"]:
            rows.append(("topic", p, z, y)); y += 1.0
        y += 0.5
    y -= 0.5
    title = lambda z: names[(z["field"], z["phase"], z["topic"])] if names else f"T{z['topic']}"                              # noqa: E731
    B, zeile, kopf, fuss = rp.WIDTH_MM["double"], 5.5, 15.6, 24.6
    right = ("margin", "clusterings") if compact else ("margin", "variants", "clusterings")
    left = max(44.0, _width_mm([title(z) for a, _, z, _ in rows if a == "topic"] + [f"median of {max(e['Weak Signal topics'] for e in w.values())} Weak Signal topics"], rp.FS["small"]) + 4.5)
    cells = ["PE", "DI", "DS", "IP", "EO"]
    cw, gap, mw = 10.6, 2.4, 11.0
    x = {k: left + i * cw + (gap if i > 3 else 0.0) for i, k in enumerate(cells)}                                             # left edge of each cell in mm
    end = left + len(cells) * cw + gap
    last = B - 2.0
    b = (last - end - mw - 2.0 - gap) / 4.0
    centre = {"m": end + 1.5 + mw / 2, **{k: end + mw + 2.0 + (i + 0.5) * b + (gap if i == 3 else 0.0) for i, k in enumerate(("margin", "variants", "clusterings", "boundaries"))}}
    if compact:                                                                                                               # the whole figure moves to the centre, the freed width stays empty
        b, shift = 18.0, 0.0
        centre = {"m": end + 2.5 + mw / 2, "margin": end + 2.5 + mw + 0.5 * b, "clusterings": end + 2.5 + mw + 1.5 * b}
        shift = (B - (centre["clusterings"] + b / 2) - 2.0) / 2
        left, end = left + shift, end + shift
        x = {k: v + shift for k, v in x.items()}
        centre = {k: v + shift for k, v in centre.items()}
    H = kopf + zeile * (y - 0.1) + fuss
    fig, ax = rp.figure("double", height_mm=H)
    ax.set_position([0, 0, 1, 1])
    ax.set_xlim(0, B)
    ax.set_ylim(H, 0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.axis("off")
    norm, lim = rp._mcolors.Normalize(-2.0, 2.0), 2.0
    yy = lambda v: kopf + zeile * (v + 0.45)                                                                                  # noqa: E731
    txt = lambda a, v, s, **k: ax.text(a, v, s, **{"ha": "center", "va": "center", "fontsize": rp.FS["small"], "color": rp.TEXT, **k})    # noqa: E731
    drawn = []

    def mark(a, v, good):
        ax.scatter([a], [v - 0.2], s=15, marker="o", facecolor=rp.TEXT if good else "white", edgecolor=rp.TEXT, linewidth=0.8, zorder=4)

    for art, p, z, v in rows:
        if art == "phase":
            txt(left - 2.0 if compact else 2.0, yy(v), p, ha="right" if compact else "left", fontsize=rp.FS["label"], fontweight="bold")
            continue
        scores = z if art == "median" else z["scores"]
        for k in cells:
            col = rp.CMAP_DIV(norm(max(-lim, min(lim, scores[k]))))
            if art == "topic":
                ax.fill([x[k], x[k] + cw, x[k] + cw, x[k]], [yy(v) - zeile / 2, yy(v) - zeile / 2, yy(v) + zeile / 2, yy(v) + zeile / 2], facecolor=col, edgecolor="white", linewidth=0.8, zorder=1)
            s = f"{scores[k]:.2f}"
            txt(x[k] + cw / 2, yy(v), ("0.00" if s == "-0.00" else s).replace("-", "\u2212"), color=rp.ink(col) if art == "topic" else rp.TEXT_MUTED, style="normal" if art == "topic" else "italic", zorder=3)
        if art == "median":
            txt(left - 2.0, yy(v), f"median of {w[p]['Weak Signal topics']} Weak Signal topics", ha="right", color=rp.TEXT_MUTED, style="italic")
            ax.plot([x["PE"], x["IP"] + cw], [yy(v) + zeile / 2] * 2, color=rp.TEXT, lw=0.5, zorder=4)
            ax.plot([x["EO"], x["EO"] + cw], [yy(v) + zeile / 2] * 2, color=rp.TEXT, lw=0.5, zorder=4)
            continue
        txt(left - 2.0, yy(v), title(z), ha="right")
        txt(centre["m"], yy(v), f"{z['membership']:.2f}")
        value = {"margin": f"{z['margin'][0]:.2f}", "variants": str(z["variants"][0]), "clusterings": str(z["clusterings"][0])}
        for k in right:
            if not compact:
                mark(centre[k] - 4.2, yy(v), z[k][-1])
            txt(centre[k] + (0.0 if compact else 1.2), yy(v), value[k])
        for d, k in (() if compact else ((-3.6, "boundary one year earlier"), (3.6, "boundary one year later"))):
            mark(centre["boundaries"] + d, yy(v), z[k])
        drawn.append(z)
    first = next(iter(w.values()))["topics"][0]
    top = kopf - 2.4
    for k in cells:
        txt(x[k] + cw / 2, top, k, fontsize=rp.FS["label"], fontweight="bold", va="bottom")
    txt(centre["m"], top, "$m^{\\mathrm{ws}}$", fontsize=rp.FS["label"], va="bottom")
    title_of = {"margin": "margin", "variants": f"variants\n(of {first['variants'][1]})", "clusterings": f"clusterings\n(of {first['clusterings'][1]})"}
    for k in right:
        txt(centre[k], top, title_of[k], va="bottom", linespacing=1.15)
    for d, s in (() if compact else ((-3.6, "\u22121\nyear"), (3.6, "+1\nyear"))):
        txt(centre["boundaries"] + d, top, s, va="bottom", linespacing=1.15)
    groups = [("In the label", x["PE"], x["IP"] + cw), ("Not in it", x["EO"], x["EO"] + cw)]
    groups += [("Label and recurrence", centre["m"] - mw / 2, centre["clusterings"] + b / 2)] if compact else [("Criteria of a robust topic", centre["margin"] - b / 2, centre["clusterings"] + b / 2), ("Boundaries", centre["boundaries"] - b / 2, last)]
    for s, a, e in groups:
        txt((a + e) / 2, 2.6, s, color=rp.TEXT_MUTED, style="italic")
        ax.plot([a + 0.4, e - 0.4], [4.9] * 2, color=rp.GRID, lw=0.6)
    cax = fig.add_axes([x["PE"] / B, 14.4 / H, (4 * cw) / B, 2.4 / H])
    cb = fig.colorbar(rp.plt.cm.ScalarMappable(norm=norm, cmap=rp.CMAP_DIV), cax=cax, orientation="horizontal")
    cb.set_label("Score (zero is the mean of the phase)")
    cb.ax.tick_params(labelsize=rp.FS["tick"], width=0.5)
    cb.outline.set_linewidth(0.5)
    cb.set_ticks([-2, -1, 0, 1, 2])
    cb.set_ticklabels(["$\\leq$ \u22122", "\u22121", "0", "1", "$\\geq$ 2"])
    entries = [(Line2D([0], [0], color="none", marker="o", markerfacecolor=rp.TEXT, markeredgecolor=rp.TEXT, markeredgewidth=0.8, markersize=3.9), "met"),
               (Line2D([0], [0], color="none", marker="o", markerfacecolor="white", markeredgecolor=rp.TEXT, markeredgewidth=0.8, markersize=3.9), "not met")]
    if not compact:
        rp.legende(fig, entries, loc="upper right", ncol=2, bbox_to_anchor=(1.0, 17.6 / H), columnspacing=1.6, handletextpad=0.3)
    codes = [f"{rp.DIM_EN[d][1]}: {rp.DIM_EN[d][0][0].lower() + rp.DIM_EN[d][0][1:]}" for d in DE.values()]
    txt(B / 2, H - 1.4, "     ".join(codes), va="bottom", fontsize=rp.FS["annot"])
    rp.pruefe_layout(fig, "Fig_robust")
    rp.save(fig, "Fig_robust", "double", out, note=f"{len(drawn)} Weak Signal topics with the criteria of a robust topic" + (", with names" if names else ""))
    return drawn


def read_names(path):
    import csv
    with open(path, encoding="utf-8") as f:
        return {(z["feld"].strip(), int(z["phase"]), int(z["topic"])): z["name"].strip() for z in csv.DictReader(f)}


FIGURES = {"profiles": fig_profiles, "openness": fig_openness, "stability": fig_stability, "robust": fig_robust}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--werte", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--namen", default="", help="table with the columns feld, phase, topic, name for the topics of Fig_robust")
    ap.add_argument("--only", default="")
    ap.add_argument("--layout", choices=("aus", "melden", "streng"), default="melden")
    a = ap.parse_args()
    rp.LAYOUT = a.layout
    drawn = {}
    for name, f in FIGURES.items():
        if not a.only or name in a.only.split(","):
            w = json.loads(Path(a.werte, f"{name}.json").read_text(encoding="utf-8"))
            d = f(w, a.out, read_names(a.namen)) if name == "robust" and a.namen else f(w, a.out)
            drawn[name] = {"|".join(k): list(v) if isinstance(v, (tuple, list)) else v for k, v in d.items()} if isinstance(d, dict) else d
    Path(a.out, "werte_core.json").write_text(json.dumps(drawn, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    Path(a.out, "manifest_core.json").write_text(json.dumps(rp._MANIFEST, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
