#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Tests of paper_figures_core.py with invented numbers: every mark sits at its value, filled and open marks follow the intervals and the
criteria, names and rows are complete, and the layout has no findings.

  python3 -I -B test_paper_figures_core.py
"""
import copy
import json
import random
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib                                                                                                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.colors as mcolors                                                                                            # noqa: E402

import paper_figures_core as pc                                                                                                 # noqa: E402
import rp_style as rp                                                                                                           # noqa: E402

ERG = []
PHASES = ["QC, 2008 to 2017", "QC, 2018 to 2026", "PIC, 2001 to 2026"]
KEYS = ["PE", "DI", "DS", "IP", "EO"]


def ok(good, text):
    ERG.append(bool(good))
    print(("ok     " if good else "FEHLER ") + text)


def invented(seed=11):
    r = random.Random(seed)
    u = lambda a, b: round(r.uniform(a, b), 3)                                                                                # noqa: E731
    prof, open_, stab, rob = {}, {}, {}, {}
    for p in PHASES:
        s = {c: {k: u(-1.1, 1.1) for k in KEYS + ["IP3"]} for c in pc.CONF}                                                  # IP3 is in the files, not in the figures
        prof[p] = {"topics": {c: r.randint(20, 90) for c in pc.CONF}, "scores": s, "intervals": {c: {k: [v - u(.05, .3), v + u(.05, .3)] for k, v in x.items()} for c, x in s.items()}}

        def iv(a, b):
            d = u(a, b)
            return [d, d - u(.15, .35), d + u(.15, .35)]
        open_[p] = {"against Emergent": {k: iv(-.6, -.1) for k in list(pc.NAMES)[:4]}, "against all others": {k: iv(-.4, 0) for k in list(pc.NAMES)[:2]}, "parts against Emergent": {k: iv(-.6, .1) for k in list(pc.NAMES)[4:]}}
        lo = u(.4, .6)
        g = lambda a, b, n: {"topics": n, **{k: u(a, b) for k, _ in pc.ROWS_B}}                                              # noqa: E731
        stab[p] = {"recurs": {"Other random seeds": [lo, lo + .06, lo + .12], **{k: u(.3, .97) for _, *x in pc.ROWS_A for k in x if k}},
                   "keeps its label": {"all": g(.6, .9, 120), "margin of at least 0.10": g(.86, 1, 50), "margin below 0.10": g(.5, .8, 70)}}
    for p, f, n, ts in ((PHASES[0], "quantum", 3, [34]), (PHASES[1], "quantum", 4, [106, 245]), (PHASES[2], "pic", 1, [12, 6, 38, 65, 48])):
        tops = []
        for t in ts:
            v, c, m = r.choice([20, 20, 18]), r.choice([20, 17, 12]), u(.05, .3)
            tops.append({"field": f, "phase": n, "topic": t, "label": "Weak Signal", "scores": {**{k: u(-2.4, 2.4) for k in KEYS}, "IP3": 9.99}, "membership": u(.4, .6), "margin": [m, m >= .1], "variants": [v, 20, v == 20],
                         "clusterings": [c, 20, c >= 16], "boundary one year earlier": r.random() > .4, "boundary one year later": r.random() > .4, "robust": True})
        rob[p] = {"median of the Weak Signal topics": {**{k: u(-.3, .6) for k in KEYS}, "IP3": 9.99}, "Weak Signal topics": r.randint(30, 80), "topics": tops}
    return {"profiles": prof, "openness": open_, "stability": stab, "robust": rob}


def main():
    W, held, real = invented(), {}, rp.save
    close = rp.plt.close
    rp.LAYOUT = "streng"

    def catch(fig, name, *a, **k):
        pts = [(round(float(x), 9), round(float(y), 9), mcolors.to_hex(s.get_facecolor()[0]) if len(s.get_facecolor()) else "", i) for i, ax in enumerate(fig.axes) for s in ax.collections if hasattr(s, "get_offsets") for x, y in s.get_offsets()]
        held[name] = {"points": pts, "texts": [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()], "ylabels": [[t.get_text() for t in ax.get_yticklabels()] for ax in fig.axes],
                      "pos": [ax.get_position().bounds for ax in fig.axes], "xlim": [ax.get_xlim() for ax in fig.axes], "ylim": [ax.get_ylim() for ax in fig.axes], "size": [round(25.4 * x, 1) for x in fig.get_size_inches()]}
        return real(fig, name, *a, **k)

    rp.save = catch
    try:
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            d = pc.fig_profiles(W["profiles"], tmp)
            h = held["Fig_profiles"]
            soll = {(i, round(W["profiles"][p]["scores"][c][k], 9), rp.CLASS_COLOR[pc.KEY[c]]) for i, p in enumerate(PHASES) for c in pc.CONF for k in KEYS}
            ok({(i, x, f) for x, _, f, i in h["points"]} == soll and len(h["points"]) == 60 and len(d) == 60, "P1 profiles: 60 marks, each at the mean of its configuration and in its colour")
            ok(all(d[(p, c, k)] == (W["profiles"][p]["scores"][c][k], *W["profiles"][p]["intervals"][c][k]) for p in PHASES for c in pc.CONF for k in KEYS), "P2 profiles: every interval belongs to its mean")
            ok(h["ylabels"][0] == ["Low perceptibility", "Low diffusion", "Early developmental\nstage", "Impact potential", "Epistemic openness"]
               and h["texts"].count("In the label") == 1 and h["texts"].count("Not in the label") == 1 and all(p in h["texts"] for p in PHASES) and {"Weak Signal", "Emergent", "Trend", "Settled"} <= set(h["texts"]) and "Complement" not in h["texts"],
               "P3 profiles: the four dimensions of the label above, openness below, the fourth configuration is called Settled")
            row = {k: {y for x, y, f, i in h["points"] if (i, x, f) in {(0, round(W["profiles"][PHASES[0]]["scores"][c][k], 9), rp.CLASS_COLOR[pc.KEY[c]]) for c in pc.CONF}} for k in KEYS}
            order = [sum(row[k]) / len(row[k]) for k in KEYS]
            ok(order == sorted(order) and h["size"][0] == 190.0, "P4 profiles: the rows stand in the order of the tables, width 190 mm")

            d = pc.fig_openness(W["openness"], tmp)
            h = held["Fig_openness"]
            white = {(k, r_, p) for (k, r_, p), v in d.items() if not v[3]}
            soll = {(k, r_, p): W["openness"][p][k][r_] for p in PHASES for k in W["openness"][p] for r_ in W["openness"][p][k]}
            ok(set(d) == set(soll) and all(list(d[q][:3]) == soll[q] and d[q][3] == (soll[q][2] < 0 or soll[q][1] > 0) for q in soll) and len(h["points"]) == 27, "O1 openness: 27 differences with their intervals")
            ok(sum(f == "#ffffff" for *_, f, _ in h["points"]) == len(white) and 0 < len(white) < 27, f"O2 openness: {len(white)} open marks, exactly where the interval includes zero")
            one = [b[2] / (x[1] - x[0]) for b, x in zip(h["pos"], h["xlim"])]
            ok(abs(one[0] - one[1]) < 1e-9, "O3 openness: both panels have the same scale")
            per = [b[3] / (y[0] - y[1]) for b, y in zip(h["pos"], h["ylim"])]
            ok(abs(per[0] - per[1]) < 1e-9 and abs((h["pos"][0][1] + h["pos"][0][3]) - (h["pos"][1][1] + h["pos"][1][3])) < 1e-9 and h["ylabels"][1] == ["", ""], "O4 openness: the rows of (B) continue those of (A)")
            bad = copy.deepcopy(W["openness"])
            for p in PHASES:
                bad[p]["against all others"] = dict(reversed(bad[p]["against all others"].items()))
            try:
                pc.fig_openness(bad, tmp)
                caught = False
            except AssertionError:
                caught = True
            ok(caught, "O5 openness: other rows in (B) than in (A) stop the figure")

            d = pc.fig_stability(W["stability"], tmp)
            h = held["Fig_stability"]
            s = W["stability"]
            good = all(abs(d[(p, "keeps", k)][0] - 100 * s[p]["keeps its label"]["margin below 0.10"][k]) < 1e-9 and abs(d[(p, "keeps", k)][1] - 100 * s[p]["keeps its label"]["margin of at least 0.10"][k]) < 1e-9 for p in PHASES for k, _ in pc.ROWS_B)
            ok(good and all(abs(d[(p, "recurs", k)] - 100 * s[p]["recurs"][k]) < 1e-9 for p in PHASES for _, *x in pc.ROWS_A for k in x if k) and len(h["points"]) == 3 * (7 + 14), "S1 stability: 63 marks, each at its share")
            ok(all(f"{s[p]['keeps its label']['margin of at least 0.10']['topics']} and {s[p]['keeps its label']['margin below 0.10']['topics']} topics" in h["texts"] for p in PHASES), "S2 stability: the numbers of topics stand above the panels")
            less = copy.deepcopy(s)
            for p in PHASES:
                for g in less[p]["keeps its label"].values():
                    del g["Measurement error of 50 per cent"]
            ok(len(pc.fig_stability(less, tmp)) == 3 * (7 + 6), "S3 stability: a check without a result leaves its row out")

            names = {(z["field"], z["phase"], z["topic"]): f"Invented name {i}" for i, z in enumerate(z for e in W["robust"].values() for z in e["topics"])}
            d = pc.fig_robust(W["robust"], tmp, names)
            h = held["Fig_robust"]
            n_met = sum(bool(x) for z in d for x in (z["margin"][1], z["variants"][2], z["clusterings"][2], z["boundary one year earlier"], z["boundary one year later"]))
            dark, light = sum(f == rp.TEXT for *_, f, _ in h["points"]), sum(f == "#ffffff" for *_, f, _ in h["points"])
            ok(len(d) == 8 and dark == n_met and light == 40 - n_met and 0 < light < 40, f"R1 robust: eight topics with 40 marks, {n_met} filled, exactly the criteria that are met")
            txt = lambda v: f"{v:.2f}".replace("-0.00", "0.00").replace("-", "\u2212")                                     # noqa: E731
            need = [txt(z["scores"][k]) for z in d for k in KEYS] + [txt(e["median of the Weak Signal topics"][k]) for e in W["robust"].values() for k in KEYS] + [f"{z['membership']:.2f}" for z in d] + [f"{z['margin'][0]:.2f}" for z in d]
            have = list(h["texts"])
            missing = [x for x in need if x not in have or have.remove(x) is not None]
            ok(not missing and not any("9.99" in t or "IP3" in t or "Keywords Plus" in t for t in h["texts"] + held["Fig_profiles"]["texts"]) and all(n in h["texts"] for n in names.values()) and not any(t.startswith("T") and t[1:].isdigit() for t in h["texts"]), "R2 robust: every score, median, membership and margin is printed, names instead of numbers, and nothing of the diversity of Keywords Plus")
            pc.fig_robust(W["robust"], tmp)
            ok({"T34", "T106", "T245", "T12", "T6", "T38", "T65", "T48"} <= set(held["Fig_robust"]["texts"]), "R3 robust: without the table of names the numbers of the topics stand there")
            try:
                pc.fig_robust(W["robust"], tmp, dict(list(names.items())[:-1]))
                caught = False
            except KeyError:
                caught = True
            ok(caught, "R4 robust: a topic without a name stops the figure")
            full = {p: {**e, "topics": [{**z, "margin": [max(z["margin"][0], 0.1), True], "variants": [20, 20, True], "clusterings": [max(z["clusterings"][0], 16), 20, True], "boundary one year earlier": True,
                                         "boundary one year later": True, "robust": True} for z in e["topics"]]} for p, e in W["robust"].items()}
            d = pc.fig_robust(full, tmp)
            h = held["Fig_robust"]
            ok(len(d) == 8 and "met" not in h["texts"] and not any(t.startswith("variants") for t in h["texts"]) and all(f"{z['margin'][0]:.2f}" in h["texts"] and str(z["clusterings"][0]) in h["texts"] for z in d),
               "R5 robust: where every topic meets every criterion, the marks and the column of the variants are left out")
            ok(all((tmp / f"Fig_{n}.{e}").is_file() for n in ("profiles", "openness", "stability", "robust") for e in ("pdf", "tif", "png")), "G1 PDF, TIFF and PNG of all four figures")
            ok(all(b"/Subtype /Image" not in (tmp / f"Fig_{n}.pdf").read_bytes() for n in ("profiles", "openness", "stability", "robust")), "G2 no raster image in the PDF files")
            for n in W:
                (tmp / f"{n}.json").write_text(json.dumps(W[n]), encoding="utf-8")
            (tmp / "names.csv").write_text("feld,phase,topic,name\n" + "".join(f"{f},{p},{t},{n}\n" for (f, p, t), n in names.items()), encoding="utf-8")
            sys.argv = ["x", "--werte", str(tmp), "--out", str(tmp / "out"), "--namen", str(tmp / "names.csv"), "--layout", "streng"]
            good = pc.main() == 0 and len(list((tmp / "out").glob("*.pdf"))) == 4
            k = json.loads((tmp / "out" / "werte_core.json").read_text(encoding="utf-8"))
            ok(good and {n: len(v) for n, v in k.items()} == {"profiles": 60, "openness": 27, "stability": 42, "robust": 8} and k["profiles"][f"{PHASES[0]}|Trend|PE"][0] == W["profiles"][PHASES[0]]["scores"]["Trend"]["PE"],
               "G3 the command draws the four figures from files and writes down what it has drawn")
    finally:
        rp.save = real
        rp.plt.close = close
    print(f"\n{len(ERG)} Pruefungen, {ERG.count(False)} Fehler")
    return 1 if False in ERG else 0


if __name__ == "__main__":
    raise SystemExit(main())
