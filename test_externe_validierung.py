#!/usr/bin/env python3
"""Test zur externen Validierung (Schritt 3b; Pruefbericht vom 21.12.2026, Nr. 25): synthetisch, liest keine Daten des
Projekts.

  V1  Regel des berichteten Laufs: Muster und Spalten wie bisher (woertliche Nachrechnung der bisherigen Funktion).
  V2  Neue Regel: "not computable", sobald ein erwarteter Platz keine Korrelation hat oder kein Platz erwartet wird;
      "not determinable" unter der Mindestzahl von Topics; sonst das Muster nach den Schwellen. Ein neutraler Platz ohne
      Korrelation aendert nichts.
  V3  Intervalle: wie eine zweite Rechnung mit scipy je Ziehung; Topics ohne externen Wert zaehlen nicht; unter fuenf
      Topics und bei einem Platz ohne Streuung bleibt das Intervall leer.
  V4  run() auf einer erfundenen Phase nach beiden Regeln: Dateien, Urteile je nach Zahl der Topics, gueltiges JSON.
  V5  Zwei Topics: "not computable" statt "rejected", die Zusammenfassung bleibt gueltiges JSON.

Aufruf (im Pipelineordner, braucht numpy, pandas, scipy):  python3 -I -B test_externe_validierung.py
"""
import contextlib
import io
import json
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


def still(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def bisher(corr_df):
    """compute_mtmm_diagnostics im Stand des berichteten Laufs, woertlich."""
    records = []
    for ext in ["RTW", "CTW"]:
        sub = corr_df[corr_df["external"] == ext]
        conv = sub[sub["expected"] == "convergent"]
        disc = sub[sub["expected"] == "discriminant"]

        mean_conv = float(conv["spearman_rho"].mean()) if len(conv) else float("nan")
        mean_disc = float(disc["spearman_rho"].abs().mean()) if len(disc) else float("nan")
        violations = int((sub["verdict"].astype(str).str.startswith("FAIL")).sum())

        any_conv_ok = (conv["verdict"] == "OK").any()
        all_conv_ok = (conv["verdict"] == "OK").all()
        any_disc_fail = (disc["verdict"] == "FAIL_DISCRIMINANT").any()

        if all_conv_ok and not any_disc_fail:
            verdict = "supported"
        elif any_conv_ok:
            verdict = "partial"
        else:
            verdict = "rejected"

        records.append({
            "external": ext,
            "mean_convergent_rho": mean_conv,
            "mean_abs_discriminant_rho": mean_disc,
            "n_violations": violations,
            "validity_pattern": verdict,
        })
    return pd.DataFrame(records)


def korr(s3, rtw, ctw):
    """Tabelle wie compute_correlations aus vorgegebenen Korrelationen je Platz: {Platz: (rho, erwartet)}."""
    z = []
    for ext, werte in (("RTW", rtw), ("CTW", ctw)):
        for platz, (rho, erw) in werte.items():
            z.append({"external": ext, "indicator": platz, "spearman_rho": rho, "p_value": 0.5, "n_topics": 100, "expected": erw,
                      "verdict": s3._classify_correlation(rho, erw)})
    return pd.DataFrame(z)


def erfinde_phase(o, daten, n_topics, rng, je_topic=12, ohne_extern=False, plaetze=None):
    """Phasendatei mit RTW und CTW je Dokument, Zuordnung und Indikatormatrix; RTW haengt am ersten konvergenten Platz."""
    import config
    o.mkdir(parents=True)
    P = plaetze or [p for ps in config.INDICATOR_DIMENSIONS.values() for p in ps]
    X = pd.DataFrame(rng.normal(size=(n_topics, len(P))), index=pd.Index(range(n_topics), name="topic"), columns=P)
    X.to_csv(o / config.INDICATOR_FILE)
    konv = {e: [p for p, a in config.EXTVAL_EXPECTED_PROFILE.get(e, {}).items() if a == "convergent"] for e in ("RTW", "CTW")}
    uid, topic, rtw, ctw = [], [], [], []
    for t in range(n_topics):
        for d in range(je_topic):
            uid.append(f"U{t:04d}_{d:03d}")
            topic.append(t)
            rtw.append(np.nan if ohne_extern else float(X.at[t, konv["RTW"][0]] * 2 + rng.normal(scale=0.5)) if konv["RTW"] else float(rng.normal()))
            ctw.append(np.nan if ohne_extern else float(X.at[t, konv["CTW"][0]] * 2 + rng.normal(scale=0.5)) if konv["CTW"] else float(rng.normal()))
    for d in range(30):                                   # Publikationen ohne Topic
        uid.append(f"R{d:03d}"); topic.append(-1); rtw.append(float(rng.normal())); ctw.append(float(rng.normal()))
    pd.DataFrame({"UID": uid, "Title": ["t"] * len(uid), "Year": 2020, "RTW": rtw, "CTW": ctw}).to_csv(daten, index=False)
    pd.DataFrame({"UID": uid, "topic": topic}).to_csv(o / "topic_assignments.csv", index=False)
    return X


def mit_regel(config, wert, fn, *a, **k):
    alt = config.EXTVAL_MIN_TOPICS
    try:
        config.EXTVAL_MIN_TOPICS = wert
        return still(fn, *a, **k)
    finally:
        config.EXTVAL_MIN_TOPICS = alt


def main():
    import config
    import step03b_external_validation as s3
    from scipy.stats import spearmanr
    ok(config.EXTVAL_MIN_TOPICS is None and config.EXTVAL_BOOTSTRAP == 2000 and config.EXTVAL_BOOTSTRAP_SEED == 7,
       "config: Voreinstellung ist die Regel des berichteten Laufs; 2.000 Ziehungen, Seed 7")
    nan = float("nan")

    # V1 und V2 an vorgegebenen Korrelationen
    faelle = {
        "alles erfuellt": ({"A": (0.7, "convergent"), "B": (0.1, "discriminant"), "C": (0.9, "neutral")}, "supported"),
        "ein konvergenter erfuellt": ({"A": (0.7, "convergent"), "A2": (0.2, "convergent"), "B": (0.1, "discriminant")}, "partial"),
        "kein konvergenter erfuellt": ({"A": (0.2, "convergent"), "B": (0.1, "discriminant")}, "rejected"),
        "diskriminant verletzt": ({"A": (0.7, "convergent"), "B": (0.6, "discriminant")}, "partial"),
        "konvergent ohne Wert": ({"A": (nan, "convergent"), "B": (0.1, "discriminant")}, "rejected"),
        "diskriminant ohne Wert": ({"A": (0.7, "convergent"), "B": (nan, "discriminant")}, "supported"),
        "neutral ohne Wert": ({"A": (0.7, "convergent"), "B": (0.1, "discriminant"), "C": (nan, "neutral")}, "supported"),
        "nichts erwartet": ({"C": (0.4, "neutral")}, "supported"),
    }
    alt_gut, neu_gut, klein_gut = True, True, True
    for name, (werte, soll_alt) in faelle.items():
        c = korr(s3, werte, werte)
        a = s3.compute_mtmm_diagnostics(c)
        alt_gut &= a.equals(bisher(c)) and (a["validity_pattern"] == soll_alt).all() and list(a.columns) == [
            "external", "mean_convergent_rho", "mean_abs_discriminant_rho", "n_violations", "validity_pattern"]
        gross = s3.compute_mtmm_diagnostics(c, n_topics=100, min_topics=80)
        klein = s3.compute_mtmm_diagnostics(c, n_topics=79, min_topics=80)
        ohne = name in ("konvergent ohne Wert", "diskriminant ohne Wert", "nichts erwartet")
        soll_neu = "not computable" if ohne else soll_alt
        neu_gut &= (gross["validity_pattern"] == soll_neu).all() and (gross["pattern_by_thresholds"] == ("" if ohne else soll_alt)).all() \
            and (gross["n_expected_without_rho"] == (1 if name.endswith("ohne Wert") and name != "neutral ohne Wert" else 0)).all() \
            and (gross["min_topics"] == 80).all() and (gross["n_topics"] == 100).all() \
            and gross[list(a.columns)[:-1]].equals(a[list(a.columns)[:-1]])
        klein_gut &= (klein["validity_pattern"] == ("not computable" if ohne else "not determinable")).all() \
            and (klein["pattern_by_thresholds"] == ("" if ohne else soll_alt)).all()
    ok(alt_gut, "V1 Regel des berichteten Laufs: acht Faelle wie die bisherige Funktion, dieselben fuenf Spalten")
    ok(neu_gut, "V2 neue Regel ab 80 Topics: ohne Korrelation an einem erwarteten Platz oder ohne erwarteten Platz 'not computable', sonst wie die Schwellen")
    ok(klein_gut, "V2 neue Regel mit 79 Topics: 'not determinable', die Schwellen stehen daneben; 'not computable' geht vor")
    c = korr(s3, faelle["alles erfuellt"][0], faelle["alles erfuellt"][0])
    ok((s3.compute_mtmm_diagnostics(c, n_topics=80, min_topics=80)["validity_pattern"] == "supported").all()
       and (s3.compute_mtmm_diagnostics(c, n_topics=None, min_topics=80)["validity_pattern"] == "not determinable").all(),
       "V2 genau 80 Topics reichen; ohne Zahl der Topics kein Urteil")

    # V3 Intervalle gegen eine zweite Rechnung
    rng = np.random.default_rng(3)
    n = 40
    ind = pd.DataFrame(rng.normal(size=(n, 4)), index=pd.Index(range(n), name="topic"), columns=["P1", "P2", "P3", "P4"])
    ind["P4"] = 1.0                                        # ohne Streuung
    ind["P3"] = np.round(ind["P3"])                        # viele Gleichstaende
    ext = pd.DataFrame({"RTW": ind["P1"] + rng.normal(scale=0.7, size=n), "CTW": rng.normal(size=n)}, index=ind.index)
    ext.loc[[2, 5, 9], "CTW"] = np.nan
    boot = s3.bootstrap_intervalle(ext, ind, 300, 7).set_index(["external", "indicator"])
    gut, drin = True, True
    for e_nr, e in enumerate(["RTW", "CTW"]):
        teil = ext[e].dropna()
        g = np.random.default_rng([7, e_nr])
        zug = [g.integers(0, len(teil), len(teil)) for _ in range(300)]
        for p in ["P1", "P2", "P3"]:
            y, x = teil.to_numpy(), ind.loc[teil.index, p].to_numpy()
            with np.errstate(all="ignore"):
                r = np.array([spearmanr(y[i], x[i])[0] for i in zug])
            lo, hi = np.percentile(r[np.isfinite(r)], [2.5, 97.5])
            z = boot.loc[(e, p)]
            gut &= abs(z["ci_low"] - lo) < 1e-10 and abs(z["ci_high"] - hi) < 1e-10 and z["n_topics"] == len(teil) and z["note"] == "" \
                and abs(z["spearman_rho"] - spearmanr(y, x)[0]) < 1e-12
            drin &= z["ci_low"] <= z["spearman_rho"] <= z["ci_high"]
    ok(gut and drin, "V3 Intervalle wie eine zweite Rechnung mit scipy je Ziehung; Topics ohne externen Wert zaehlen nicht mit")
    ok(boot.loc[("RTW", "P1"), "ci_low"] > 0.3 and boot.loc[("CTW", "P2"), "ci_low"] < 0 < boot.loc[("CTW", "P2"), "ci_high"],
       "V3 ein starker Zusammenhang liegt klar ueber null, ein fehlender schliesst null ein")
    ok(all(np.isnan(boot.loc[(e, "P4"), "ci_low"]) and boot.loc[(e, "P4"), "note"] == "interval not determinable" for e in ("RTW", "CTW"))
       and (boot["n_draws"] == 300).all(), "V3 Platz ohne Streuung: Intervall leer mit Vermerk")
    wenig = s3.bootstrap_intervalle(ext.iloc[:4], ind.iloc[:4], 50, 7)
    ok(wenig["ci_low"].isna().all() and (wenig["note"] == "interval not determinable").all() and len(wenig) == 8
       and (wenig["share_finite_draws"] == 0.0).all() and (wenig["n_draws"] == 50).all(), "V3 unter fuenf Topics: kein Intervall, keine Ziehung")
    fast = ind.copy()
    fast["P2"] = 0.0
    fast.loc[7, "P2"] = 1.0                                # ein einziges Topic weicht ab: viele Ziehungen ohne Streuung
    selten = s3.bootstrap_intervalle(ext, fast, 300, 7).set_index(["external", "indicator"])
    z = selten.loc[("RTW", "P2")]
    ok(0.5 < z["share_finite_draws"] < 0.8 and np.isnan(z["ci_low"]) and np.isnan(z["ci_high"]) and z["note"] == "interval not determinable"
       and np.isfinite(z["spearman_rho"]) and selten.loc[("RTW", "P1"), "note"] == "",
       f"V3 Platz, der in vielen Ziehungen nicht streut: Korrelation ja, Intervall leer mit Vermerk (bestimmbar in {z['share_finite_draws']:.2f} der Ziehungen)")
    ok(s3.bootstrap_intervalle(ext, ind, 300, 7).equals(boot.reset_index()[list(s3.bootstrap_intervalle(ext, ind, 3, 7).columns)])
       and not np.allclose(s3.bootstrap_intervalle(ext, ind, 300, 8)["ci_low"].dropna(), boot["ci_low"].dropna()), "V3 gleicher Seed, gleiche Intervalle; anderer Seed, andere")

    # V4 und V5: run() nach beiden Regeln
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        alt_dateien = {"external_validation_paper.csv", "external_validation_topic.csv", "external_validation_corr.csv", "external_validation_mtmm.csv",
                       "external_validation_report.md", "external_validation_summary.json"}
        je = {}
        for name, n_topics in (("gross", 90), ("klein", 40), ("zwei", 2)):
            for regel in (None, 80):
                o = tmp / f"{name}_{regel}" / "output_phase1"
                daten = tmp / f"{name}_{regel}" / "phase.csv"
                erfinde_phase(o, daten, n_topics, np.random.default_rng(11))
                vorher = {p.name for p in o.iterdir()}
                mit_regel(config, regel, s3.run, data_path=daten, output_dir=o, agg="median")
                je[(name, regel)] = (o, {p.name for p in o.iterdir()} - vorher)
        o, neu = je[("gross", None)]
        ok(neu == alt_dateien and all(je[(n_, None)][1] == alt_dateien for n_ in ("klein", "zwei")), "V4 Regel des berichteten Laufs: dieselben sechs Dateien wie bisher")
        a = pd.read_csv(o / "external_validation_mtmm.csv")
        ok(list(a.columns) == ["external", "mean_convergent_rho", "mean_abs_discriminant_rho", "n_violations", "validity_pattern"]
           and a.equals(pd.read_csv(je[("gross", 80)][0] / "external_validation_mtmm.csv")[list(a.columns)]),
           "V4 90 Topics: nach beiden Regeln dasselbe Muster und dieselben Kennzahlen")
        ok(all((je[(n_, None)][0] / f).read_bytes() == (je[(n_, 80)][0] / f).read_bytes() for n_ in ("gross", "klein", "zwei")
               for f in ("external_validation_corr.csv", "external_validation_topic.csv", "external_validation_paper.csv")),
           "V4 Korrelationen und Werte je Topic nach beiden Regeln Byte fuer Byte gleich")
        og, neu_g = je[("gross", 80)]
        ok(neu_g == alt_dateien | {"external_validation_corr_bootstrap.csv"}, "V4 neue Regel: dazu die Datei mit den Intervallen")
        b = pd.read_csv(og / "external_validation_corr_bootstrap.csv")
        c = pd.read_csv(og / "external_validation_corr.csv")
        ok(len(b) == len(c) == 36 and np.allclose(b["spearman_rho"], c["spearman_rho"]) and (b["n_draws"] == 2000).all() and b["expected"].tolist() == c["expected"].tolist()
           and (b["ci_low"] <= b["spearman_rho"]).all() and (b["spearman_rho"] <= b["ci_high"]).all(), "V4 36 Korrelationen je Phase, jede mit Intervall aus 2.000 Ziehungen")
        s = json.loads((og / "external_validation_summary.json").read_text(encoding="utf-8"))
        ok(s["min_topics"] == 80 and s["n_correlations"] == 36 and s["bootstrap"] == {"draws": 2000, "seed": 7} and s["n_topics"] == 90
           and "min_topics" not in json.loads((o / "external_validation_summary.json").read_text(encoding="utf-8")), "V4 Zusammenfassung nennt Mindestzahl, Zahl der Korrelationen und den Bootstrap")
        k = pd.read_csv(je[("klein", 80)][0] / "external_validation_mtmm.csv", keep_default_na=False)
        k0 = pd.read_csv(je[("klein", None)][0] / "external_validation_mtmm.csv")
        ok((k["validity_pattern"] == "not determinable").all() and k["pattern_by_thresholds"].tolist() == k0["validity_pattern"].tolist()
           and (k["n_topics"] == 40).all() and "not determinable" in (je[("klein", 80)][0] / "external_validation_report.md").read_text(encoding="utf-8"),
           "V4 40 Topics: 'not determinable', das Muster nach den Schwellen steht daneben, der Bericht erklaert es")
        # V5 zwei Topics
        z0 = pd.read_csv(je[("zwei", None)][0] / "external_validation_mtmm.csv")
        z1 = pd.read_csv(je[("zwei", 80)][0] / "external_validation_mtmm.csv")
        roh = (je[("zwei", 80)][0] / "external_validation_summary.json").read_text(encoding="utf-8")

        def streng(x):
            raise ValueError(x)
        try:
            json.loads(roh, parse_constant=streng)
            gueltig = True
        except ValueError:
            gueltig = False
        try:
            json.loads((je[("zwei", None)][0] / "external_validation_summary.json").read_text(encoding="utf-8"), parse_constant=streng)
            alt_gueltig = True
        except ValueError:
            alt_gueltig = False
        ok((z0["validity_pattern"] == "rejected").all() and (z1["validity_pattern"] == "not computable").all() and gueltig and not alt_gueltig,
           "V5 zwei Topics: bisher 'rejected' und NaN im JSON, nach der neuen Regel 'not computable' und gueltiges JSON")
        b2 = pd.read_csv(je[("zwei", 80)][0] / "external_validation_corr_bootstrap.csv")
        ok(b2["ci_low"].isna().all() and (b2["note"] == "interval not determinable").all(), "V5 zwei Topics: kein Intervall")

    fehler = [t_ for b_, t_ in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
