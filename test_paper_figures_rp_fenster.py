#!/usr/bin/env python3
"""Test zu den Fenstern in paper_figures_rp.py: Namen nach Feld und Jahren, Fig2, Fig3 und Fig6 fuer ein bis drei Fenster. Synthetisch,
liest keine Daten des Projekts.

  W1  Namen: ohne Kurznamen des Felds wie im berichteten Lauf (Phase 3 (2008 to 2017)), mit Kurznamen nach Feld und Jahren.
  W2  Zwei Fenster ohne Kurznamen: Fig2, Fig3 und Fig6 mit den bisherigen Beschriftungen und Raendern.
  W3  Drei Fenster aus zwei Feldern: Namen als Kopf je Panel, Anteile in Fig2, Kuerzel der Dimensionen und ihre Namen in Fig3,
      zweizeilige Achsennamen in Fig6; keine Beschriftung ragt ueber den Rand oder ueberdeckt eine andere.
  W4  Fig6 mit einem Indikator, der in einem Fenster fehlt: alle Fenster auf derselben Liste der Zeilen, die fehlende Zeile mit
      Vermerk, jede Ladung neben ihrem Namen (Pruefbericht Nr. 22).
  W5  Radarachse in Fig3: bisherige Grenzen, solange die Profile hineinpassen; sonst waechst die Achse (Pruefbericht Nr. 31).
  W6  Ein Fenster: Fig2, Fig3 und Fig6 als einzelne Felder.
  W7  Fenster ohne Faktoren (KMO unter der Schwelle): Fig6 zeigt die uebrigen; hat keines Faktoren, entsteht keine Abbildung.
  W8  load_phase(begriffe=False) liest keine Begriffe.

Aufruf (im Pipelineordner, braucht numpy, pandas, matplotlib, Pillow):  python3 -I -B test_paper_figures_rp_fenster.py
"""
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def erfundenes_fenster(ordner: Path, n: int, k: int, rng, fehlt=(), skala: float = 0.4, faktoren: bool = True, indikatoren=None) -> dict:
    """Ergebnisdateien einer Phase, soweit Fig2, Fig3 und Fig6 sie lesen."""
    import config
    ordner.mkdir(parents=True, exist_ok=True)
    m = rng.dirichlet([1.2, 1.0, 1.0, 1.1], size=n)
    oben = np.sort(m, axis=1)
    mem = pd.DataFrame(m, columns=["m_ws", "m_trend", "m_ec", "m_latent"])
    mem.insert(0, "topic", range(n))
    mem["margin"] = oben[:, -1] - oben[:, -2]
    mem.to_csv(ordner / "signal_memberships.csv", index=False)
    dim = pd.DataFrame(rng.normal(0, skala, size=(n, len(config.DIM_NAMES))), columns=config.DIM_NAMES)
    dim.insert(0, "topic", range(n))
    dim.to_csv(ordner / "dimension_scores.csv", index=False)
    (ordner / "efa_summary.json").write_text(json.dumps({"n_reference": k, "loadings_reported": faktoren, "kmo": 0.71 if faktoren else 0.41,
                                                         "reason": None if faktoren else "KMO unter der Schwelle"}), encoding="utf-8")
    alle = indikatoren or [i for inds in config.INDICATOR_DIMENSIONS.values() for i in inds] + config.INDICATORS_WITHOUT_DIMENSION
    zeilen = [i for i in alle if i not in fehlt]
    pat = pd.DataFrame(np.round(rng.uniform(-0.95, 0.95, size=(len(zeilen), k)), 4), index=zeilen, columns=[f"F{j + 1}" for j in range(k)])
    if faktoren:
        pat.to_csv(ordner / f"efa_pattern_{k}f.csv")
    return {"mem": mem, "dim": dim, "pat": pat, "zeilen": zeilen}


def main() -> int:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import config
    import paper_figures_rp as pr
    import rp_style as rp

    rng = np.random.default_rng(5)
    # the 18 indicators in the order of the tables: the dimensions of the label, openness, then the indicators without a dimension
    REIHE = ["PE", "DI", "DS", "IP", "EO"]
    KURZ = {d: rp.DIM_EN[d][1] for d in config.INDICATOR_DIMENSIONS}
    alle = [i for c_ in REIHE for d in config.INDICATOR_DIMENSIONS if KURZ[d] == c_ for i in config.INDICATOR_DIMENSIONS[d]] + config.INDICATORS_WITHOUT_DIMENSION
    gefangen, echt = {}, rp.save

    def fang(fig, name, *a, **k):
        gefangen[name] = {"texte": [t.get_text() for t in fig.findobj(matplotlib.text.Text) if t.get_text().strip()],
                          "breite": a[0] if a else k.get("width"), "achsen": len(fig.axes), "fig": fig,
                          "zellen": [[(round(t.get_position()[0]), round(t.get_position()[1]), t.get_text()) for t in ax.texts
                                      if not isinstance(t, matplotlib.text.Annotation)] for ax in fig.axes],      # ohne die Kennungen (A), (B), (C)
                          "ylabels": [[t.get_text() for t in ax.get_yticklabels()] for ax in fig.axes],
                          "links": fig.subplotpars.left, "rlim": [ax.get_ylim() for ax in fig.axes]}
        return echt(fig, name, *a, **k)

    def setze(fenster, aus):
        pr.PHASES = {i: dict(e) for i, e in enumerate(fenster, start=1)}
        pr.FENSTER = tuple(pr.PHASES)
        pr.OUT_DIR = aus
        gefangen.clear()
        return {i: pr.load_phase(i, begriffe=False) for i in pr.FENSTER}

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        a = erfundenes_fenster(tmp / "a", 60, 3, rng)
        b = erfundenes_fenster(tmp / "b", 90, 4, rng)
        c = erfundenes_fenster(tmp / "c", 40, 3, rng, fehlt=("EO5",))
        d = erfundenes_fenster(tmp / "d", 12, 3, rng, faktoren=False)
        rp.save = fang
        try:
            # ---- W1
            pr.PHASES = {1: {"dir": tmp / "a", "years": (2008, 2017), "nr": 3}, 2: {"dir": tmp / "b", "years": (2018, 2026), "nr": 4, "feld": "QC"}}
            ok(pr.phase_label(1) == "Phase 3 (2008 to 2017)" and pr.phase_label_n(1, 5) == "Phase 3\n(2008 to 2017)\n$n$ = 5" and pr.phase_kurz(1) == "Phase 3"
               and pr.phase_feld(1) is None, "W1 ohne Kurznamen des Felds: Namen wie im berichteten Lauf")
            ok(pr.phase_label(2) == "QC, 2018 to 2026" and pr.phase_label_n(2, 7) == "QC\n2018 to 2026\n$n$ = 7" and pr.phase_kurz(2) == "2018 to 2026",
               "W1 mit Kurznamen: Fenster nach Feld und Jahren")

            # ---- W2: zwei Fenster ohne Kurznamen
            data = setze([{"dir": tmp / "a", "years": (2008, 2017), "nr": 3}, {"dir": tmp / "b", "years": (2018, 2026), "nr": 4}], tmp / "w2")
            pr.fig2_margin_distribution(data); pr.fig3_class_profiles(data); pr.fig6_efa_loadings()
            g2, g3, g6 = gefangen["Fig2_margin_distribution"], gefangen["Fig3_class_profiles"], gefangen["Fig6_efa_pattern_loadings"]
            n05 = int((a["mem"]["margin"] < 0.05).sum())
            ok(any(t.startswith("Phase 3 (2008 to 2017)\n$n$ = 60 topics") and f"below 0.05: {n05} topics" in t for t in g2["texte"])
               and ("$\\leftarrow$ hybrid zone (below 0.10)" in g2["texte"] or not matplotlib.__version__.startswith("3.10.")
                    and "$\\leftarrow$ hybrid zone" in g2["texte"])    # Laufweiten anderer Fassungen: Fig2 waehlt den kurzen Hinweis
               and g2["breite"] == "double" and abs(g2["links"] - 0.06) < 1e-12,
               "W2 Fig2 mit zwei Fenstern: bisherige Beschriftung mit Zaehlwerten, bisheriger Rand")
            ok("Epistemic\nopenness" in g3["texte"] and any(t.startswith("Phase 4 (2018 to 2026), $n$ = 90 topics\nWeak Signal ") for t in g3["texte"])
               and abs(g3["links"] - 0.11) < 1e-12 and all(abs(r[0] + 1.2) < 1e-12 and abs(r[1] - 1.0) < 1e-12 for r in g3["rlim"]),
               "W2 Fig3 mit zwei Fenstern: ausgeschriebene Achsen, bisherige Grenzen der Radarachse")
            ok("Phase 3 (2008 to 2017): three factors" in g6["texte"] and "Phase 4 (2018 to 2026): four factors" in g6["texte"] and abs(g6["links"] - 0.26) < 1e-12
               and "n/a" not in g6["texte"], "W2 Fig6 mit zwei Fenstern: einzeilige Achsennamen, bisheriger Rand")

            # ---- W3: drei Fenster aus zwei Feldern
            drei = [{"dir": tmp / "a", "years": (2008, 2017), "nr": 3, "feld": "QC"}, {"dir": tmp / "b", "years": (2018, 2026), "nr": 4, "feld": "QC"},
                    {"dir": tmp / "c", "years": (2001, 2026), "nr": 1, "feld": "PIC"}]
            data = setze(drei, tmp / "w3")
            pr.fig2_margin_distribution(data); pr.fig3_class_profiles(data); pr.fig6_efa_loadings()
            g2, g3, g6 = gefangen["Fig2_margin_distribution"], gefangen["Fig3_class_profiles"], gefangen["Fig6_efa_pattern_loadings"]
            ok(all(x in g2["texte"] for x in ("QC, 2008 to 2017", "QC, 2018 to 2026", "PIC, 2001 to 2026", "Hybrid zone, margin below 0.05", "Hybrid zone, margin 0.05 to below 0.10", "Median", "Margin $\\Delta m = m^{(1)} - m^{(2)}$"))
               and any(t.startswith("$n$ = 40 topics\nmedian") and f"below 0.05: {100 * (c['mem']['margin'] < 0.05).mean():.0f}%" in t for t in g2["texte"])
               and not any("topics (" in t for t in g2["texte"]) and g2["texte"].count("Number of topics") == 1,
               "W3 Fig2 mit drei Fenstern: Namen als Kopf, Anteile ohne Zaehlwerte, Zonen in der Legende, eine Achsenbeschriftung")
            ok(all(g3["texte"].count(k) == 3 for k in ("EO", "PE", "DS", "DI", "IP")) and "Epistemic\nopenness" not in g3["texte"]
               and any(re.fullmatch(r"PE: low perceptibility +DI: low diffusion +DS: early developmental stage +IP: impact potential +EO: epistemic openness", t) for t in g3["texte"]) and "PIC, 2001 to 2026" in g3["texte"],
               "W3 Fig3 mit drei Fenstern: Kuerzel an den Achsen, Namen der Dimensionen in einer Zeile, Namen der Fenster als Kopf")
            ok("QC, 2008 to 2017\nthree factors" in g6["texte"] and "PIC, 2001 to 2026\nthree factors" in g6["texte"] and g6["links"] < 0.2,
               "W3 Fig6 mit drei Fenstern: zweizeilige Achsennamen, Rand nach der Laenge der Zeilennamen")
            ok(all((tmp / "w3" / f"{n}{e}").is_file() for n in gefangen for e in (".pdf", ".png", ".tif", "_greyscale.png")), "W3 Dateien geschrieben (Layout geprueft)")

            # ---- W4: fehlender Indikator in einem Fenster
            pos = alle.index("EO5")
            zellen_c = {(x, y): t for x, y, t in g6["zellen"][2] if t not in ("EO", "PE", "DS", "DI", "IP")}
            soll_c = pd.read_csv(tmp / "c" / "efa_pattern_3f.csv", index_col=0).reindex(alle)      # wie die Abbildung aus der Datei
            soll_a = pd.read_csv(tmp / "a" / "efa_pattern_3f.csv", index_col=0).reindex(alle)
            passt = all(zellen_c[(j, i)] == ("n/a" if np.isnan(soll_c.values[i, j]) else pr.fmt2(soll_c.values[i, j])) for i in range(len(alle)) for j in range(3))
            ok(g6["ylabels"][0] == alle and g6["texte"].count("n/a") == 3 and all(zellen_c[(j, pos)] == "n/a" for j in range(3)) and passt,
               "W4 Fig6: alle Fenster auf der festen Liste der Indikatoren, die fehlende Zeile mit Vermerk, jede Ladung in ihrer Zeile")
            zellen_a = {(x, y): t for x, y, t in g6["zellen"][0] if t not in ("EO", "PE", "DS", "DI", "IP")}
            ok(all(zellen_a[(j, i)] == pr.fmt2(soll_a.values[i, j]) for i in range(len(alle)) for j in range(3)), "W4 Fig6: das vollstaendige Fenster bleibt unveraendert")
            gruppen = [t for _, t in sorted((y, t) for _, y, t in g6["zellen"][0] if t in ("EO", "PE", "DS", "DI", "IP"))]
            linien = sorted(float(l_.get_ydata()[0]) for l_ in g6["fig"].axes[0].lines)
            ok(len(alle) == 18 and gruppen == REIHE and alle[-1:] == config.INDICATORS_WITHOUT_DIMENSION[-1:] and (config.LABEL_RULE == "2.7" or linien[-1] == 16.5) and "None" not in g6["texte"],
               "W4 Fig6: Dimensionen in der Reihenfolge der Tabellen des Papers, darunter der Indikator ohne Dimension als eigene Zeile")
            data = setze([dict(drei[2], feld=None), dict(drei[1], feld=None)], tmp / "w4")        # das Fenster mit der Luecke zuerst, ohne Kurznamen
            pr.fig6_efa_loadings()
            g = gefangen["Fig6_efa_pattern_loadings"]
            ok(g["ylabels"][0] == alle and g["texte"].count("n/a") == 3 and abs(g["links"] - 0.26) < 1e-12,
               "W4 Fig6 je Paar: fehlt der Indikator im ersten Fenster, tragen die Zeilen trotzdem alle Namen")

            # ---- W5: Radarachse
            klein = {i: {"classified": pd.DataFrame({"signal_type": [rp.CLASS_ORDER[0]] * 3, **{d_: [0.2, 0.3, 0.4] for d_ in config.DIM_NAMES}})} for i in (1, 2)}
            ok(pr._radar_grenzen(klein, [1, 2]) == (-1.2, 1.0, [-1.0, -0.5, 0.0, 0.5, 1.0]), "W5 Profile innerhalb der bisherigen Grenzen: Achse wie bisher")
            gross = {1: {"classified": pd.DataFrame({"signal_type": [rp.CLASS_ORDER[1]] * 2, **{d_: [1.3, 1.5] for d_ in config.DIM_NAMES}})}}
            tief = {1: {"classified": pd.DataFrame({"signal_type": [rp.CLASS_ORDER[2]] * 2, **{d_: [-1.6, -1.8] for d_ in config.DIM_NAMES}})}}
            g_, t_ = pr._radar_grenzen(gross, [1]), pr._radar_grenzen(tief, [1])
            ok(g_[0] == -1.2 and g_[1] == 1.5 and g_[2][-1] == 1.5 and t_[1] == 1.0 and abs(t_[0] + 2.2) < 1e-9 and t_[2][0] == -2.0,
               "W5 Profile ausserhalb: die Achse waechst in Schritten von 0,5 nach oben und nach unten")

            # ---- W6: ein Fenster
            data = setze([drei[1]], tmp / "w6")
            pr.fig2_margin_distribution(data); pr.fig3_class_profiles(data); pr.fig6_efa_loadings()
            ok(gefangen["Fig2_margin_distribution"]["breite"] == "single" and gefangen["Fig3_class_profiles"]["breite"] == "single"
               and gefangen["Fig6_efa_pattern_loadings"]["breite"] == "mid" and "QC, 2018 to 2026: four factors" in gefangen["Fig6_efa_pattern_loadings"]["texte"],
               "W6 ein Fenster: Fig2 und Fig3 einspaltig, Fig6 in mittlerer Breite")

            # ---- W7: Fenster ohne Faktoren
            ohne = {"dir": tmp / "d", "years": (1991, 2002), "nr": 1, "feld": "QC"}
            data = setze([ohne, drei[0], drei[1]], tmp / "w7")
            pr.fig6_efa_loadings()
            g = gefangen["Fig6_efa_pattern_loadings"]
            ok(g["achsen"] == 3 and "QC, 2008 to 2017: three factors" in g["texte"] and not any("1991 to 2002" in t for t in g["texte"]),
               "W7 Fig6: ein Fenster ohne Faktoren entfaellt, die zwei uebrigen stehen nebeneinander")
            data = setze([ohne], tmp / "w7b")
            pr.fig6_efa_loadings()
            ok("Fig6_efa_pattern_loadings" not in gefangen and not list((tmp / "w7b").glob("Fig6*")), "W7 Fig6: hat kein Fenster Faktoren, entsteht keine Abbildung")

            # ---- W8
            ok(not (tmp / "a" / "topic_keywords.csv").exists() and data[1]["kw"] == {}, "W8 load_phase(begriffe=False) liest keine Begriffe")
        finally:
            rp.save = echt
            plt.close("all")

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
