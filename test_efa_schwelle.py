#!/usr/bin/env python3
"""T1 zur Schwelle der Faktorenanalyse und zu den neuen Tabellen des Supplements (Bens Entscheidungen vom 22.12.2026):
synthetisch, liest keine Daten des Projekts und schreibt nur in einen temporaeren Ordner.

  E1  Ohne Schwelle (Regeln des berichteten Laufs): Ausgaben und Zusammenfassung wie bisher, keine neuen Schluessel
  E2  Schwelle, KMO darueber: dieselben Ausgaben byte fuer byte, in der Zusammenfassung nur drei Schluessel mehr
  E3  Schwelle, KMO darunter: keine Ladungen, Reste eines frueheren Laufs entfernt, KMO wie ohne Schwelle
  E4  Hoechstens so viele Topics wie Indikatoren: KMO nicht bestimmbar, klare Meldung statt Abbruch
  E5  Abbildungen 6, A3 und A4: beide Phasen, nur eine, keine; eine uebersprungene Abbildung hinterlaesst keine alte Fassung
  E6  Supplement: KMO je Phase, Zitationsindikatoren ohne das laufende Jahr; ohne die Dateien bleibt alles wie bisher
  E7  Supplement fuer eine und vier Phasen: Tabellen ueber die Nummer des Topics verbunden, Halt bei fehlenden Topics, ersetzte
      Werte und ausgelassene Indikatoren im README
  E8  Supplement: Rangkorrelationen der Indikatoren mit den zwei Breitenmassen je Phase, Halt bei unvollstaendiger Tabelle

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
            jahre = ["1991-2002", "2003-2010", "2011-2018", "2019-2026"] if len(ordner) > 2 else ["1991-2002", "2003-2026"]
            bs.PHASE_YEARS.update({i + 1: j for i, j in enumerate(jahre[:len(ordner)])})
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
           and "factor" not in text and text.count("| 240 |\n") == 3 and "`publications`" not in text
           and text.split("## Notes\n\n")[1:] == [x.strip("\n") + "\n" for x in [bs.zum_etikett()] if x],       # only the label paragraph (rule 2.8), nothing under rule 2.7
           "E6 nach den Regeln des berichteten Laufs: Dateien wie bisher, README ohne die Zusaetze")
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
           and z["configuration_without"].value_counts().to_dict() == {"Weak Signal": 113, "Settled": 7}
           and list(z.columns[:3]) == ["topic", "phase", "period"], "E6 Zitationsindikatoren ohne 2026 je Topic, Namen wie im Manuskript")
        ok("| `factor_analysis_suitability.csv` |" in text and "from a KMO of 0.6 | 2 |" in text
           and "Phase 2 (2003-2026): 180 of 1,000 publications are left out. The rank correlation between the values with and without them is 0.97 for DI4 and "
               "0.88 for IP2. The dominant configuration changes for 7 of 120 topics.\n" in text and "2026.csv` |" in text and "| 120 |\n" in text and "\n## Notes\n" in text and "\u2014" not in text,
           "E6 README nennt beide Tabellen und fasst die Wirkung zusammen")

        # E7: eine und vier Phasen; Tabellen ueber die Nummer des Topics verbunden; ersetzte Werte und ausgelassene Indikatoren im README
        inhalt = lambda o: {f.name: f.read_bytes() for f in (tmp / o).iterdir() if f.suffix == ".csv"}
        shutil.copytree(tmp / "ohne", tmp / "gemischt")
        for f in ("dimension_scores.csv", config.INDICATOR_FILE):
            z_ = (tmp / "gemischt" / f).read_text(encoding="utf-8").splitlines(keepends=True)
            (tmp / "gemischt" / f).write_text(z_[0] + "".join(reversed(z_[1:])), encoding="utf-8")
        supplement(["ohne"], tmp / "sup_eins")
        text = supplement(["gemischt"], tmp / "sup_gemischt")
        ok(inhalt("sup_eins") == inhalt("sup_gemischt") and len(inhalt("sup_eins")) == 4 and "| 1 | 1991-2002 | 120 |" in text and "| `indicator_correlations_phase1.csv` |" in text,
           "E7 eine Phase; andere Reihenfolge der Zeilen in zwei Dateien aendert nichts")
        shutil.copytree(tmp / "ohne", tmp / "luecke")
        z_ = (tmp / "luecke" / "dimension_scores.csv").read_text(encoding="utf-8").splitlines(keepends=True)
        (tmp / "luecke" / "dimension_scores.csv").write_text("".join(z_[:-1]), encoding="utf-8")
        try:
            supplement(["ohne", "luecke"], tmp / "sup_luecke")
            ok(False, "E7 fehlendes Topic haelt an")
        except SystemExit as ex:
            ok("Phase 2: signal_memberships.csv und dimension_scores.csv nennen nicht dieselben Topics" in str(ex)
               and not (tmp / "sup_luecke").exists(), "E7 fehlt in einer Datei ein Topic, haelt das Skript an, bevor es etwas schreibt")
        for o, erg in (("mit", {"topics": 120, "ausgefallene_plaetze": {}, "ersetzt_durch_median": {"EO1": 3, "EO5": 1}}),
                       ("klein", {"topics": 21, "ausgefallene_plaetze": {"DS1": "streut zu wenig"}, "ersetzt_durch_median": {"DS1": 21, "IP2": 2}})):
            (tmp / o / "schritt2_18_ergebnis.json").write_text(json.dumps(erg), encoding="utf-8")
        (tmp / "ohne" / "schritt2_18_ergebnis.json").write_text(json.dumps({"topics": 120, "ausgefallene_plaetze": {}, "ersetzt_durch_median": {}}), encoding="utf-8")
        text = supplement(["ohne", "klein", "mit", "gemischt"], tmp / "sup_vier")
        t = pd.read_csv(tmp / "sup_vier" / "topic_indicators.csv")
        ok(t.groupby("phase").size().tolist() == [120, 21, 120, 120] and len(list((tmp / "sup_vier").glob("indicator_correlations_phase*.csv"))) == 4
           and "| 381 |" in text and "`indicator_correlations_phase1.csv` to `indicator_correlations_phase4.csv`" in text and "| 4 | 2019-2026 | 120 |" in text, "E7 vier Phasen: jede Phase mit allen Topics, eine Korrelationstabelle je Phase")
        ok("filled in with the median of the phase. Phase 2 (2003-2010): DS1 left out; IP2 filled in for 2 of 21 topics. "
           "Phase 3 (2011-2018): EO1 filled in for 3, EO5 filled in for 1 of 120 topics.\n" in text
           and "Phase 1 (1991-2002):" not in text and "Phase 4 (" not in text.split("left out or filled in", 1)[1],
           "E7 README nennt ausgelassene Indikatoren und ersetzte Werte je Phase, sonst nichts")

        # E8: Rangkorrelationen mit den zwei Breitenmassen je Phase
        def breite(o, wert):
            pd.DataFrame([{"external": e, "indicator": i, "expected": "neutral", "spearman_rho": wert + n / 1000 + (0.5 if e == "CTW" else 0), "ci_low": -0.123456,
                           "ci_high": 0.654321, "n_topics": 120, "n_draws": 2000, "share_finite_draws": 1.0, "note": ""}
                          for e in ("RTW", "CTW") for n, i in enumerate(bs.IND_ORDER)]).to_csv(tmp / o / "external_validation_corr_bootstrap.csv", index=False)
        ok(not (tmp / "sup_vier" / "indicator_breadth_correlations.csv").exists() and "breadth" not in text, "E8 ohne Intervalle keine Datei")
        breite("mit", 0.1), breite("gemischt", 0.2)
        text = supplement(["ohne", "klein", "mit", "gemischt"], tmp / "sup_breite")
        t = pd.read_csv(tmp / "sup_breite" / "indicator_breadth_correlations.csv")
        w = t.set_index(["phase", "breadth_of", "indicator"])["spearman_rho"]
        ok(len(t) == 72 and t["phase"].unique().tolist() == [3, 4] and t["period"].unique().tolist() == ["2011-2018", "2019-2026"]
           and abs(w[3, "references", bs.IND_ORDER[4]] - 0.104) < 1e-9 and abs(w[4, "citing literature", bs.IND_ORDER[17]] - 0.717) < 1e-9
           and t["ci_low"].eq(-0.1235).all() and "| `indicator_breadth_correlations.csv` |" in text and "| 72 |\n" in text,
           "E8 je Phase 18 Indikatoren mal zwei Breitenmasse, Werte an ihrem Platz")
        z_ = (tmp / "mit" / "external_validation_corr_bootstrap.csv").read_text(encoding="utf-8").splitlines(keepends=True)
        (tmp / "mit" / "external_validation_corr_bootstrap.csv").write_text("".join(z_[:-1]), encoding="utf-8")
        try:
            supplement(["mit"], tmp / "sup_halb")
            ok(False, "E8 fehlt ein Indikator, haelt das Skript an")
        except SystemExit as ex:
            ok("Phase 1: external_validation_corr_bootstrap.csv nennt nicht die 18 Indikatoren" in str(ex), "E8 fehlt ein Indikator, haelt das Skript an")
    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"T1 Schwelle der Faktorenanalyse: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
