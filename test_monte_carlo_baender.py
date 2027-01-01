#!/usr/bin/env python3
"""Test zu monte_carlo_baender.py (Robustheit R.5 der Pipeline V2.7): synthetisch, liest keine Daten des Projekts.

  M1  runde und mc_baender stehen woertlich wie in v26_entwicklung/entblinden.py; Laeufe, Seed, Spanne und Gitter wie dort.
  M2  Die Zugehoerigkeit mit Gewichten gleicht einer unabhaengigen Nachrechnung der Formeln (Abweichung hoechstens 1e-12);
      Gewichte 1, k = 1, lambda = 0,5 und klassische Standardisierung geben die Grundfassung.
  M3  Der Mitschnitt je Lauf aendert mc_baender nicht (bitgleich), nennt dessen Parameter und laesst die Schicht danach, wie
      sie war; der erste Lauf laesst sich aus dem Seed von Hand nachziehen.
  M4  Anderer Seed, anderes Ergebnis; Perzentile geordnet; Werte im Einheitsintervall; groessere Margin, stabilere Zuordnung.
  M5  Ein Topic weit im Inneren einer Konfiguration behaelt sie in allen Laeufen, eines genau auf der Kippe nicht.
  M6  Aufruf auf einem erfundenen Ergebnisordner: Dateien, Spalten, Zusammenfassung; eine veraenderte
      signal_memberships.csv und vertauschte Spalten fallen auf.

Aufruf (im Pipelineordner, braucht numpy und pandas):  python3 -I -B test_monte_carlo_baender.py
"""
import re
import subprocess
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


def matrix(rng, n, spalten):
    """Erfundene Indikatormatrix: korrelierte Spalten mit verschiedenen Skalen, ohne fehlende Werte."""
    basis = rng.normal(size=(n, 3))
    v = np.column_stack([basis[:, j % 3] * (0.3 + 0.1 * j) + rng.normal(size=n) * (0.5 + 0.05 * j) + j for j in range(len(spalten))])
    return pd.DataFrame(v, index=pd.Index(range(n), name="topic"), columns=spalten)


class laeufe_kurz:
    """Fuer Pruefungen, die nicht an der Zahl der Laeufe haengen: weniger Laeufe, danach wieder die 1.000 von V2.6."""

    def __init__(self, mc, n):
        self.mc, self.n = mc, n

    def __enter__(self):
        self.alt, self.mc.MC_LAEUFE = self.mc.MC_LAEUFE, self.n

    def __exit__(self, *a):
        self.mc.MC_LAEUFE = self.alt


def nachrechnung(X, gueltig, u, k, lam, standard, dims, ec, kern, wp):
    """Unabhaengig von schicht18: die Formeln der Zugehoerigkeiten mit Gewichten je Platz, nur mit numpy."""
    def kz(v):
        s = v.std()
        return (v - v.mean()) / (s if s > 0 else 1.0)

    def rz(v):
        q1, med, q3 = np.percentile(v, [25, 50, 75])
        return (v - med) / max((q3 - q1) / 2.0, 1e-9)

    w = dict(zip(X.columns, u))
    Z = {p: (kz if standard == "klassisch" else rz)(X[p].to_numpy(float)) for p in X.columns}
    D = {}
    for d, ps in dims.items():
        ps = [p for p in ps if p in gueltig]
        D[d] = rz(sum(Z[p] * w[p] for p in ps) / sum(w[p] for p in ps)) if ps else np.zeros(len(X))
    sig = lambda x: 1.0 / (1.0 + np.exp(-k * x))  # noqa: E731
    k_ = np.mean([D[d] for d in kern], axis=0)
    e_ = sum(rz(X[p].to_numpy(float)) * w[p] for p in ec) / sum(w[p] for p in ec)
    return np.column_stack([sig(k_), sig(-k_ + lam * D[wp]), sig(e_), sig(-np.mean([D[d] for d in kern + [wp]], axis=0))])


def main():
    import config
    import monte_carlo_baender as mc
    s = mc.lade_schicht()
    P = mc.PLAETZE
    ok(len(P) == 18 and P == [p for ps in config.INDICATOR_DIMENSIONS.values() for p in ps] + config.INDICATORS_WITHOUT_DIMENSION, "die 18 Plaetze in der Reihenfolge der Dimensionen")

    # M1: Wortlaut und Konstanten
    quelle = (HIER / "v26_entwicklung" / "entblinden.py").read_text(encoding="utf-8")
    eigen = (HIER / "monte_carlo_baender.py").read_text(encoding="utf-8")
    a, b = quelle.index("def runde(x, k=6):"), quelle.index("def pruefe_freigabe(D):")
    c, d = quelle.index("def mc_baender(X, gueltig, basis):"), quelle.index("# ---------------------------------------------------------------- EFA")
    ok(quelle[a:b].rstrip() in eigen and quelle[c:d].rstrip() in eigen, "M1 runde und mc_baender woertlich wie in entblinden.py")
    zeile = lambda t, name: re.search(r"^%s = .*$" % re.escape(name), t, re.M).group(0)  # noqa: E731
    ok(all(zeile(quelle, n) == zeile(eigen, n) for n in ("K_GITTER, L_GITTER", "MC_LAEUFE, MC_SEED, MC_SPANNE")), "M1 Laeufe, Seed, Spanne und Gitter wie in entblinden.py")
    opt = (HIER / "v26_entwicklung" / "optimismus_phase1.py").read_text(encoding="utf-8")
    m_ = re.search(r"^PLAETZE = \[(.*?)\]", opt, re.M | re.S)
    ok(re.findall(r'"(\w+)"', m_.group(1)) == P, "M1 Reihenfolge der Plaetze wie in V2.6 (optimismus_phase1.PLAETZE)")

    # M2: Gewichte
    rng = np.random.default_rng(20261222)
    groesste, basis_ab = 0.0, 0.0
    for n in (15, 60, 200):
        X = matrix(rng, n, P)
        X["DI2"] = 0.5                                      # ein Platz ohne Streuung: zaehlt in keiner Dimension
        g = s.gueltige(X)
        for _ in range(12):
            u = rng.uniform(0.75, 1.25, size=18)
            k, lam, st = float(rng.choice(mc.K_GITTER)), float(rng.choice(mc.L_GITTER)), ("robust" if rng.random() < 0.5 else "klassisch")
            m = mc.zugehoerigkeit(X, g, k=k, lam=lam, gewicht=dict(zip(P, u)), standard=st)
            soll = nachrechnung(X, g, u, k, lam, st, s.DIMENSIONEN, s.EC, s.KERN, s.WP)
            groesste = max(groesste, float(np.abs(m[mc.KONFIG].values - soll).max()))
        eins = mc.zugehoerigkeit(X, g, k=1.0, lam=0.5, gewicht=dict(zip(P, np.ones(18))), standard="klassisch")
        basis_ab = max(basis_ab, float(np.abs(eins[mc.KONFIG].values - mc.zugehoerigkeit(X, g)[mc.KONFIG].values).max()))
    ok("DI2" not in g and groesste <= 1e-12, f"M2 Zugehoerigkeit mit Gewichten gleicht der unabhaengigen Nachrechnung (groesste Abweichung {groesste:.1e})")
    ok(basis_ab == 0.0, "M2 Gewichte 1, k = 1, lambda = 0,5, klassisch: genau die Grundfassung")

    # M3: Mitschnitt je Lauf
    X = matrix(np.random.default_rng(7), 80, P)
    g = s.gueltige(X)
    basis = mc.zugehoerigkeit(X, g)
    schicht = mc.zugehoerigkeit
    with laeufe_kurz(mc, 200):
        tab_a, zus_a, _ = mc.mc_mit_laeufen(X, g, basis)
        tab_b, zus_b = mc.mc_baender(X, g, basis)
    ok(tab_a.equals(tab_b) and zus_a == zus_b and zus_a["laeufe"] == 200, "M3 mit und ohne Mitschnitt: bitgleiche Tabelle je Topic und gleiche Kennzahlen (200 Laeufe)")
    tab, zus, laeufe = mc.mc_mit_laeufen(X, g, basis)
    ok(mc.zugehoerigkeit is schicht and mc.MC_LAEUFE == 1000, "M3 nach dem Mitschnitt ist die Zugehoerigkeitsschicht wieder die der Pipeline")
    ok(len(laeufe) == 1000 == zus["laeufe"] and {str(k): int((laeufe["k"] == k).sum()) for k in mc.K_GITTER} == zus["verteilung_k"]
       and {str(l_): int((laeufe["lambda"] == l_).sum()) for l_ in mc.L_GITTER} == zus["verteilung_lambda"]
       and round(float((laeufe["standard"] == "robust").mean()), 6) == zus["anteil_robust"], "M3 der Mitschnitt nennt die Parameter der Laeufe von mc_baender")
    ok(0.4 < zus["anteil_robust"] < 0.6 and all(250 < v < 420 for v in list(zus["verteilung_k"].values()) + list(zus["verteilung_lambda"].values())),
       "M3 Gitterwerte und Standardisierung etwa gleich haeufig")
    ok(np.allclose(laeufe[[f"share_{c}" for c in mc.KONFIG]].sum(axis=1), 1.0)
       and abs(laeufe["agreement_with_baseline"].mean() - tab["anteil_gleich_dominant"].mean()) < 1e-12, "M3 je Lauf: Anteile summieren sich zu 1, Uebereinstimmung im Mittel wie je Topic")
    # die Gewichte der Laeufe liegen in der Spanne und folgen dem Seed
    rng_ = np.random.default_rng(mc.MC_SEED)
    u0 = rng_.uniform(*mc.MC_SPANNE, size=18); k0 = float(rng_.choice(mc.K_GITTER)); l0 = float(rng_.choice(mc.L_GITTER)); s0 = "robust" if rng_.random() < 0.5 else "klassisch"
    m0 = mc.zugehoerigkeit(X, g, k=k0, lam=l0, gewicht=dict(zip(P, u0)), standard=s0)
    ok(0.75 <= u0.min() and u0.max() <= 1.25 and [laeufe.at[0, "k"], laeufe.at[0, "lambda"], laeufe.at[0, "standard"]] == [k0, l0, s0]
       and abs(laeufe.at[0, "share_m_ws"] - float((m0["dominant"] == "m_ws").mean())) < 1e-15, "M3 der erste Lauf laesst sich aus dem Seed von Hand nachziehen")

    # M4: Bestimmtheit und Ordnung
    alt = mc.MC_SEED
    try:
        mc.MC_SEED = alt + 1
        with laeufe_kurz(mc, 200):
            tab3, _ = mc.mc_baender(X, g, basis)
    finally:
        mc.MC_SEED = alt
    ok(not tab_a.equals(tab3) and mc.MC_SEED == 1600, "M4 anderer Seed: anderes Ergebnis (200 Laeufe)")
    ok(all((tab[f"{c}_p5"] <= tab[f"{c}_median"]).all() and (tab[f"{c}_median"] <= tab[f"{c}_p95"]).all() and tab[f"{c}_p5"].min() > 0 and tab[f"{c}_p95"].max() < 1 for c in mc.KONFIG)
       and tab["anteil_gleich_dominant"].between(0, 1).all(), "M4 Perzentile geordnet, Werte im Einheitsintervall")
    sp = mc.spearman(basis["margin"].to_numpy(), tab["anteil_gleich_dominant"].to_numpy())
    ok(sp > 0.5, f"M4 Topics mit groesserer Margin behalten ihre Konfiguration oefter (Rangkorrelation {sp:.2f})")
    ok(abs(mc.spearman([1, 2, 3, 4], [1, 3, 2, 4]) - 0.8) < 1e-12 and mc.spearman([1, 2, 3], [5, 5, 5]) != mc.spearman([1, 2, 3], [5, 5, 5]), "M4 Rangkorrelation: Handwert 0,8; ohne Streuung nan")

    # M5: ein Topic tief in Weak Signal, eines auf der Kippe
    X5 = matrix(np.random.default_rng(11), 60, P)
    g5 = s.gueltige(X5)
    kernpl = [p for d in s.KERN for p in s.DIMENSIONEN[d]]
    X5.loc[0, kernpl] = X5[kernpl].max() + 6 * X5[kernpl].std()          # in allen Kerndimensionen weit oben
    X5.loc[0, s.DIMENSIONEN[s.WP]] = X5[s.DIMENSIONEN[s.WP]].min() - 6 * X5[s.DIMENSIONEN[s.WP]].std()
    b5 = mc.zugehoerigkeit(X5, g5)
    with laeufe_kurz(mc, 300):
        t5, _ = mc.mc_baender(X5, g5, b5)
    kippe = b5["margin"].idxmin()
    ok(b5.at[0, "dominant"] == "m_ws" and t5.at[0, "anteil_gleich_dominant"] == 1.0, "M5 Topic weit im Inneren von Weak Signal: in allen Laeufen Weak Signal")
    ok(b5.at[kippe, "margin"] < 0.02 and t5.at[kippe, "anteil_gleich_dominant"] < 0.9, f"M5 Topic auf der Kippe (Margin {b5.at[kippe, 'margin']:.3f}): wechselt in einem Teil der Laeufe")

    # M6: Aufruf wie von der Kommandozeile (im selben Prozess mit 150 Laeufen, damit der Test kurz bleibt)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for nr, n in ((1, 30), (2, 90)):
            o = root / f"output_phase{nr}"
            o.mkdir()
            Xp = matrix(np.random.default_rng(100 + nr), n, P)
            Xp.to_csv(o / config.INDICATOR_FILE)
            s.memberships(Xp).to_csv(o / "signal_memberships.csv")
        argv, laeufe_alt = sys.argv, mc.MC_LAEUFE
        try:
            sys.argv, mc.MC_LAEUFE = ["monte_carlo_baender.py", "--root", str(root), "--code", str(HIER), "--phasen", "1,2"], 150
            mc.main()
            gelaufen = True
        except SystemExit as ex:
            gelaufen = False
            print(ex)
        finally:
            sys.argv, mc.MC_LAEUFE = argv, laeufe_alt
        ok(gelaufen, "M6 Aufruf endet ohne Fehler")
        zf = pd.read_csv(root / "monte_carlo_zusammenfassung.csv")
        b1 = pd.read_csv(root / "output_phase1" / "monte_carlo_baender.csv", index_col="topic")
        l2 = pd.read_csv(root / "output_phase2" / "monte_carlo_laeufe.csv")
        soll_sp = ["configuration", "margin"] + [f"{c}_{q}" for c in mc.KONFIG for q in ("median", "p5", "p95")] + ["anteil_gleich_dominant"]
        ok(list(b1.columns) == soll_sp and len(b1) == 30 and set(b1["configuration"]) <= set(mc.NAME.values()), "M6 monte_carlo_baender.csv: Spalten und Zeilen")
        ok(len(l2) == 150 and {"k", "lambda", "standard", "share_m_ws", "share_margin_below_0_10", "agreement_with_baseline"} <= set(l2.columns), "M6 monte_carlo_laeufe.csv: eine Zeile je Lauf")
        ok(zf["phase"].tolist() == [1, 2] and zf["n_topics"].tolist() == [30, 90] and (zf["runs"] == 150).all() and (zf["n_clear"] + zf["n_close"] == zf["n_topics"]).all()
           and abs(zf.at[0, "mean_share_same_configuration"] - round(b1["anteil_gleich_dominant"].mean(), 6)) < 1e-9
           and abs(zf.at[1, "runs_share_m_ws_median"] - round(float(np.percentile(l2["share_m_ws"], 50)), 6)) < 1e-9
           and abs(zf.at[0, "baseline_share_m_ws"] - round(float((b1["configuration"] == "Weak Signal").mean()), 6)) < 1e-9, "M6 Zusammenfassung passt zu den beiden Dateien")
        mm = pd.read_csv(root / "output_phase1" / "signal_memberships.csv", index_col=0)
        mm.iloc[0, 0] += 0.01
        mm.to_csv(root / "output_phase1" / "signal_memberships.csv")
        r2 = subprocess.run([sys.executable, "-I", "-B", str(HIER / "monte_carlo_baender.py"), "--root", str(root), "--code", str(HIER), "--phasen", "1"], capture_output=True, text=True)
        ok(r2.returncode != 0 and "gibt signal_memberships.csv nicht wieder" in (r2.stderr + r2.stdout), "M6 veraenderte signal_memberships.csv faellt auf (eigener Prozess)")
        Xf = pd.read_csv(root / "output_phase2" / config.INDICATOR_FILE, index_col="topic")
        Xf[list(Xf.columns[::-1])].to_csv(root / "output_phase2" / config.INDICATOR_FILE)
        r3 = subprocess.run([sys.executable, "-I", "-B", str(HIER / "monte_carlo_baender.py"), "--root", str(root), "--code", str(HIER), "--phasen", "2"], capture_output=True, text=True)
        ok(r3.returncode != 0 and "nicht die 18 Plaetze" in (r3.stderr + r3.stdout), "M6 vertauschte Spalten der Indikatormatrix fallen auf (eigener Prozess)")

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
