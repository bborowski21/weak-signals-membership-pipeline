#!/usr/bin/env python3
"""T1 zur Schwelle der Faktorenanalyse und zu den neuen Tabellen des Supplements (Bens Entscheidungen vom 22.12.2026):
synthetisch, liest keine Daten des Projekts und schreibt nur in einen temporaeren Ordner.

  E1  Ohne Schwelle (Regeln des berichteten Laufs): Ausgaben und Zusammenfassung wie bisher, keine neuen Schluessel
  E2  Schwelle, KMO darueber: dieselben Ausgaben byte fuer byte, in der Zusammenfassung nur drei Schluessel mehr
  E3  Schwelle, KMO darunter: keine Ladungen, Reste eines frueheren Laufs entfernt, KMO wie ohne Schwelle
  E4  Hoechstens so viele Topics wie Indikatoren: KMO nicht bestimmbar, klare Meldung statt Abbruch
  E5  Abbildungen 6, A3 und A4: beide Phasen, nur eine, keine; eine uebersprungene Abbildung hinterlaesst keine alte Fassung
  E6  Supplement: KMO je Phase, Zitationsindikatoren ohne das laufende Jahr; ohne die Dateien bleibt alles wie bisher

Aufruf (im Pipelineordner, braucht numpy, pandas, scipy, scikit-learn, factor_analyzer, matplotlib, seaborn, Pillow):
  python3 -I -B test_efa_schwelle.py
"""
import contextlib
import hashlib
import io
import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []
LADUNGEN = {"efa_pattern_4f.csv", "efa_pattern_5f.csv", "efa_phi_4f.csv", "efa_phi_5f.csv", "efa_communalities_4f.csv",
            "efa_communalities_5f.csv", "pca_loadings.csv", "scree_plot.png", "loading_matrix_4f.png", "loading_matrix_5f.png",
            "phi_matrix_4f.png", "phi_matrix_5f.png"}


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def still(f, *a, **k):
    aus = io.StringIO()
    with contextlib.redirect_stdout(aus):
        erg = f(*a, **k)
    return erg, aus.getvalue()


def matrix(n, seed, stark):
    """Topics mal 18 Plaetze: vier gemeinsame Faktoren (stark) oder unabhaengige Zufallszahlen."""
    import indikatoren
    rng = np.random.default_rng(seed)
    namen = indikatoren.namen()
    x = rng.normal(size=(n, len(namen)))
    if stark:
        f = rng.normal(size=(n, 4))
        lad = np.zeros((4, len(namen)))
        for j in range(len(namen)):
            lad[j % 4, j] = 1.6
        x = x + f @ lad
    return pd.DataFrame(x, index=pd.Index(range(n), name="topic"), columns=namen)


def summen(ordner):
    return {f.name: hashlib.sha256(f.read_bytes()).hexdigest() for f in ordner.iterdir() if f.is_file()}


def main():
    import config
    import step03_efa_pca as efa

    def rechne(ordner, x, schwelle):
        ordner.mkdir(parents=True, exist_ok=True)
        x.to_csv(ordner / config.INDICATOR_FILE)
        efa.OUTPUT_DIR, efa.EFA_KMO_MIN = ordner, schwelle
        _, text = still(efa.run)
        return json.loads((ordner / "efa_summary.json").read_text(encoding="utf-8")), text

    with tempfile.TemporaryDirectory(prefix="t1_efa_") as tmp:
        tmp = Path(tmp)
        gut, klein, winzig = matrix(120, 1, True), matrix(21, 2, False), matrix(18, 3, True)

        # E1, E2
        s1, _ = rechne(tmp / "ohne", gut, None)
        s2, _ = rechne(tmp / "mit", gut, 0.6)
        a, b = summen(tmp / "ohne"), summen(tmp / "mit")
        ok(LADUNGEN <= set(a) and not {"kmo_min", "loadings_reported", "n_topics", "reason"} & set(s1) and s1["kmo"] > 0.6,
           f"E1 ohne Schwelle: Ladungen und Abbildungen da, keine neuen Schluessel (KMO {s1['kmo']:.2f})")
        ok({n for n in a if a[n] != b.get(n)} == {"efa_summary.json"} and set(a) == set(b),
           "E2 KMO ueber der Schwelle: alle Dateien ausser der Zusammenfassung bytegleich")
        ok({k: v for k, v in s2.items() if k in s1} == s1 and {k: v for k, v in s2.items() if k not in s1}
           == {"kmo_min": 0.6, "loadings_reported": True, "n_topics": 120}, "E2 Zusammenfassung: nur Schwelle, Vermerk und Topics neu")

        # E3
        s3a, _ = rechne(tmp / "klein", klein, None)
        ok(s3a["kmo"] < 0.6 and len([n for n in summen(tmp / "klein") if n.startswith("efa_pattern_")]) == 2,
           f"E3 21 Topics ohne Schwelle: Ladungen trotz KMO {s3a['kmo']:.2f}, wie bisher")
        s3, text = rechne(tmp / "klein", klein, 0.6)
        ok(set(summen(tmp / "klein")) == {config.INDICATOR_FILE, "efa_summary.json", "correlation_matrix.png"},
           "E3 mit Schwelle: Ladungen des frueheren Laufs entfernt, es bleiben Zusammenfassung und Korrelationen")
        ok(s3["loadings_reported"] is False and s3["kmo"] == s3a["kmo"] and s3["bartlett_chi2"] == s3a["bartlett_chi2"]
           and s3["n_topics"] == 21 and "n_reference" not in s3 and "unter 0.6" in s3["reason"] and "Keine Faktorenanalyse" in text,
           f"E3 KMO und Bartlett-Test wie ohne Schwelle, Grund genannt ({s3['reason']})")

        # E4
        s4, text = rechne(tmp / "winzig", winzig, 0.6)
        ok(s4["kmo"] is None and s4["bartlett_p"] is None and s4["loadings_reported"] is False
           and s4["reason"] == "KMO nicht bestimmbar: 18 Topics bei 18 Indikatoren", f"E4 18 Topics: {s4['reason']}")
        s4, _ = rechne(tmp / "zwei", matrix(2, 4, True), 0.6)
        ok(s4["n_topics"] == 2 and s4["kmo"] is None and set(summen(tmp / "zwei")) == {config.INDICATOR_FILE, "efa_summary.json"},
           "E4 zwei Topics: kein Abbruch, nur die Zusammenfassung")

        # E5
        import paper_figures_rp as pf
        alle = {"Fig6_efa_pattern_loadings": pf.fig6_efa_loadings, "FigA3_scree_parallel_analysis": pf.figA3_scree,
                "FigA4_factor_correlations": pf.figA4_factor_correlations}
        breiten = lambda: {r["file"]: r["width_class"] for r in pf.rp._MANIFEST}

        def zeichne(o1, o2, ziel):
            pf.PHASES[1].update(dir=tmp / o1, years=(2003, 2007), nr=2)
            pf.PHASES[2].update(dir=tmp / o2, years=(2008, 2017), nr=3)
            pf.OUT_DIR = ziel
            pf.rp._MANIFEST.clear()
            return "".join(still(f)[1] for f in alle.values())
        dateien = lambda d: {f.name for f in d.iterdir()} if d.is_dir() else set()
        volle = {f"{n}{e}" for n in alle for e in (".pdf", ".tif", ".png", "_greyscale.png")}
        zeichne("ohne", "ohne", tmp / "bild_alt")
        zeichne("mit", "mit", tmp / "bild")
        gleich = [n for n in alle if (tmp / "bild" / f"{n}.png").read_bytes() == (tmp / "bild_alt" / f"{n}.png").read_bytes()]
        ok(dateien(tmp / "bild") == volle and set(breiten().values()) == {"double"} and len(gleich) == 3,
           "E5 beide Phasen mit Ladungen: drei Abbildungen in voller Breite, Bild fuer Bild wie ohne Schwelle")
        text = zeichne("klein", "mit", tmp / "bild")
        ok(dateien(tmp / "bild") == volle and breiten() == {"Fig6_efa_pattern_loadings": "mid", "FigA3_scree_parallel_analysis": "single",
                                                          "FigA4_factor_correlations": "single"}
           and text.count("Phase 2 (2003 to 2007) ohne Faktoren") == 3,
           "E5 nur eine Phase mit Ladungen: ein Feld je Abbildung, die andere Phase genannt")
        text = zeichne("klein", "winzig", tmp / "bild")
        ok(not dateien(tmp / "bild") and text.count("uebersprungen") == 3, "E5 keine Phase mit Ladungen: uebersprungen, alte Fassungen entfernt")

        # E6
        import build_supplement as bs
        import indikatoren
        rng = np.random.default_rng(9)
        for name, x in (("ohne", gut), ("mit", gut), ("klein", klein)):
            d = tmp / name
            m = pd.DataFrame(rng.dirichlet(np.ones(4), size=len(x)), index=x.index, columns=bs.MEMB)
            s = np.sort(m.to_numpy(), axis=1)
            m.assign(margin=s[:, -1] - s[:, -2]).to_csv(d / "signal_memberships.csv")
            pd.DataFrame(rng.normal(size=(len(x), 5)), index=x.index, columns=config.DIM_NAMES).to_csv(d / "dimension_scores.csv")
            pd.DataFrame([{"topic": t, "keyword": f"wort{t}{k}", "score": 1 - k / 10} for t in x.index for k in range(4)]).to_csv(
                d / "topic_keywords.csv", index=False)

        def supplement(ordner, ziel):
            bs.PHASES.clear(), bs.PHASE_YEARS.clear()
            bs.PHASES.update({i + 1: tmp / o for i, o in enumerate(ordner)})
            bs.PHASE_YEARS.update({i + 1: j for i, j in enumerate(["1991-2002", "2003-2026"][:len(ordner)])})
            alt = sys.argv
            sys.argv = ["build_supplement.py", "--out", str(ziel)]
            try:
                still(bs.main)
            finally:
                sys.argv = alt
            return (ziel / "README_supplement.md").read_text(encoding="utf-8")
        text = supplement(["ohne", "ohne"], tmp / "sup_alt")
        ok(dateien(tmp / "sup_alt") == {"indicator_correlations_phase1.csv", "indicator_correlations_phase2.csv", "topic_indicators.csv",
                                        "topic_dimension_scores.csv", "topic_memberships.csv", "README_supplement.md"}
           and "factor" not in text and "| 240 |\n\nColumns common" in text and text.endswith("topics.\n"),
           "E6 nach den Regeln des berichteten Laufs: Dateien und README wie bisher")
        je = pd.DataFrame({"DI4": gut["DI4"], "DI4_without": gut["DI4"] + 0.1, "IP2": gut["IP2"], "IP2_without": gut["IP2"] * 0.9,
                           "argmax_baseline": "m_ws", "argmax_without": ["m_latent"] * 7 + ["m_ws"] * 113,
                           "changed": [True] * 7 + [False] * 113, "margin": 0.2, "margin_without": 0.1})
        je.to_csv(tmp / "mit" / "sensitivity_latency_topics.csv")
        pd.DataFrame([{"indicators": i, "n_publications": 1000, "n_excluded": 180, "rho_indicator": r, "n_configuration_changed": k}
                      for i, r, k in (("DI4", 0.97, 2), ("IP2", 0.88, 5), ("DI4, IP2", np.nan, 7))]).to_csv(
            tmp / "mit" / "sensitivity_latency_indicators.csv", index=False)
        vorher = config.CURRENT_YEAR, config.EFA_KMO_MIN
        config.CURRENT_YEAR, config.EFA_KMO_MIN = 2026, 0.6
        try:
            text = supplement(["klein", "mit"], tmp / "sup")
        finally:
            config.CURRENT_YEAR, config.EFA_KMO_MIN = vorher
        t = pd.read_csv(tmp / "sup" / "factor_analysis_suitability.csv")
        ok(t["loadings_reported"].tolist() == ["no", "yes"] and t["topics"].tolist() == [21, 120] and t["kmo_threshold"].tolist() == [0.6, 0.6]
           and abs(t.loc[1, "kmo"] - s1["kmo"]) < 6e-4 and np.isnan(t.loc[0, "factors"]) and t.loc[1, "factors"] == s1["n_reference"]
           and t["period"].tolist() == ["1991-2002", "2003-2026"], "E6 KMO je Phase, mit Vermerk, ob Ladungen berichtet sind")
        z = pd.read_csv(tmp / "sup" / "topic_citation_indicators_without_2026.csv")
        ok(len(z) == 120 and z["phase"].unique().tolist() == [2] and (z["configuration_changed"] == "yes").sum() == 7
           and z["configuration_without"].value_counts().to_dict() == {"Weak Signal": 113, "Complement": 7}
           and list(z.columns[:3]) == ["topic", "phase", "period"], "E6 Zitationsindikatoren ohne 2026 je Topic, Namen wie im Manuskript")
        ok("| `factor_analysis_suitability.csv` |" in text and "from a KMO of 0.6 | 2 |" in text
           and "Phase 2: 180 of 1000 publications left out, rank correlation DI4 0.97, IP2 0.88, dominant configuration changed for 7 of 120 "
               "topics." in text and "| 120 |\n\nColumns common" in text and "\u2014" not in text,
           "E6 README nennt beide Tabellen und fasst die Wirkung zusammen")

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"T1 Schwelle der Faktorenanalyse: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
