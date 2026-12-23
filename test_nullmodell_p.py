#!/usr/bin/env python3
"""Test zu den p-Werten der Nullmodelle (Robustheit R.2 und R.3; Pruefbericht vom 21.12.2026, Nr. 27): synthetisch, liest
keine Daten des Projekts.

  N1  p_wert: Anteil nach der Regel des berichteten Laufs; mit dem beobachteten Wert (1 + Zahl) / (1 + Replikate), nie 0.
  N2  holm: Beispiel von Hand, Reihenfolge der Eingabe, bei 1 gekappt, nie kleiner als der rohe Wert; wie statsmodels,
      wenn das Paket da ist.
  N3  ganze_zahlen: gerundet gelesene Anteile k/n geben k; Anteile, die keine Vielfachen von 1/n sind, brechen ab.
  N4  Klassenanteile nach der neuen Regel gleichen einer Nachrechnung mit Bruechen (exakt, ohne Gleitkommazahlen);
      Holm ueber die acht Tests der Phase; die Regel des berichteten Laufs gibt Byte fuer Byte die bisherige Ausgabe.
  N5  Gleichstaende: Ein realer Anteil, den viele Replikate genau treffen, zaehlt nach der neuen Regel jedes von ihnen mit.
  N6  nullmodel_experiment: dieselben Replikate nach beiden Regeln; p neu = (1 + p alt mal Replikate) / (1 + Replikate);
      Zahl der Tests nur nach der neuen Regel; ohne Angabe in config gilt die Regel des berichteten Laufs.

Aufruf (im Pipelineordner, braucht numpy und pandas):  python3 -I -B test_nullmodell_p.py
"""
import contextlib
import io
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []
COLS = ["m_ws", "m_trend", "m_ec", "m_latent"]


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def still(fn, *a, **k):
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def bisher(root, phasen, out):
    """Die Rechnung von nullmodel_class_shares.py im Stand des berichteten Laufs, woertlich."""
    rows = []
    for ph in phasen:
        d = Path(root) / f'output_phase{ph}'
        sm = pd.read_csv(d / 'signal_memberships.csv')
        am = sm[COLS].idxmax(axis=1)
        real = {c: float((am == c).mean()) for c in COLS}
        rep = pd.read_csv(d / 'nullmodel_replicates.csv')
        for model, sub in rep.groupby('model'):
            for c in COLS:
                x = sub[f'share_{c}'].values
                mu = float(x.mean())
                v = real[c]
                p = float(np.mean(np.abs(x - mu) >= abs(v - mu)))
                lo, hi = np.percentile(x, [2.5, 97.5])
                rows.append(dict(phase=ph, model=model, klasse=c, real=round(v, 4), null_mean=round(mu, 4),
                                 null_p2_5=round(float(lo), 4), null_p97_5=round(float(hi), 4),
                                 p_two_sided=round(p, 3), outside_95=bool(v < lo or v > hi), reps=len(sub)))
    pd.DataFrame(rows).to_csv(out, index=False)


def erfinde_phase(o, n, reps, rng, treffer=None):
    """Zugehoerigkeiten fuer n Topics und Replikate mit Anteilen k/n; treffer: Zahl der Replikate, die den realen Anteil von
    m_ws genau treffen (fuer N5)."""
    o.mkdir(parents=True)
    m = rng.random((n, 4))
    sm = pd.DataFrame(m, columns=COLS)
    sm.insert(0, "topic", range(n))
    sm.to_csv(o / "signal_memberships.csv", index=False)
    real_k = np.bincount(m.argmax(axis=1), minlength=4)
    zeilen = []
    for model in ("independent", "block"):
        for r in range(reps):
            k = rng.multinomial(n, [0.25] * 4)
            if treffer is not None and model == "independent" and r < treffer:
                k = real_k.copy()
            z = {"phase": 1, "model": model, "rep": r}
            z.update({f"share_{c}": float((np.arange(n) < k[i]).mean()) for i, c in enumerate(COLS)})
            zeilen.append(z)
    pd.DataFrame(zeilen).to_csv(o / "nullmodel_replicates.csv", index=False)
    return real_k, pd.DataFrame(zeilen)


def exakt(real_k, rep, n):
    """Zweiseitige p-Werte mit Bruechen: |k - Mittel| >= |k_real - Mittel|, beobachteter Wert mitgezaehlt."""
    aus = {}
    for model, sub in rep.groupby("model"):
        for i, c in enumerate(COLS):
            ks = [Fraction(round(x * n)) for x in sub[f"share_{c}"]]
            mu = sum(ks, Fraction(0)) / len(ks)
            zahl = sum(1 for k in ks if abs(k - mu) >= abs(Fraction(int(real_k[i])) - mu))
            aus[(model, c)] = Fraction(1 + zahl, 1 + len(ks))
    return aus


def rufe(modul, argv, regel):
    """main() eines Skripts mit config.NULLMODELL_P = regel (None: Angabe fehlt in config)."""
    import config
    alt_argv, hatte, alt = sys.argv, hasattr(config, "NULLMODELL_P"), getattr(config, "NULLMODELL_P", None)
    try:
        sys.argv = argv
        if regel is None:
            if hatte:
                del config.NULLMODELL_P
        else:
            config.NULLMODELL_P = regel
        still(modul.main)
    finally:
        sys.argv = alt_argv
        if hatte:
            config.NULLMODELL_P = alt


def main():
    import config
    import nullmodel_class_shares as ncs
    import nullmodel_experiment as ne
    ok(config.NULLMODELL_P == "anteil", "config: Voreinstellung ist die Regel des berichteten Laufs")

    # N1
    t = np.array([True, False, False, True, False])
    ok(ne.p_wert(t, False) == 0.4 and ne.p_wert(t, True) == 3 / 6, "N1 p_wert: Anteil 0,4 oder (1 + 2) / (1 + 5)")
    leer = np.zeros(1000, dtype=bool)
    ok(ne.p_wert(leer, False) == 0.0 and abs(ne.p_wert(leer, True) - 1 / 1001) < 1e-15 and ne.p_wert(~leer, True) == 1.0 and ne.p_wert(~leer, False) == 1.0,
       "N1 kein Replikat erreicht den Wert: 0 nach der alten Regel, 1/1001 nach der neuen; alle erreichen ihn: 1")

    # N2
    p = [0.01, 0.04, 0.03, 0.005]
    ok(np.allclose(ncs.holm(p), [0.03, 0.06, 0.06, 0.02]), "N2 Holm, Beispiel von Hand: 0,03, 0,06, 0,06, 0,02")
    q = np.random.default_rng(1).random(8) * 0.4
    h = ncs.holm(q)
    ok((h >= q - 1e-15).all() and (h <= 1).all() and (np.diff(h[np.argsort(q, kind="stable")]) >= -1e-15).all() and np.allclose(ncs.holm([0.5, 0.9]), [1.0, 1.0])
       and np.allclose(ncs.holm([0.2]), [0.2]), "N2 Holm: nie kleiner als roh, gestuft, bei 1 gekappt, ein einzelner Test bleibt")
    try:
        from statsmodels.stats.multitest import multipletests
        ok(np.allclose(h, multipletests(q, method="holm")[1]) and np.allclose(ncs.holm(p), multipletests(p, method="holm")[1]), "N2 Holm wie statsmodels")
    except ImportError:
        print("Hinweis: statsmodels fehlt, Vergleich ausgelassen")

    # N3
    n = 21
    gerundet = np.array([float("%.12f" % (k / n)) for k in range(n + 1)])
    ok(ncs.ganze_zahlen(gerundet, n, "x").tolist() == list(range(n + 1)), "N3 auf zwoelf Stellen gerundete Anteile k/21 geben k")
    try:
        ncs.ganze_zahlen([0.5, 0.26], n, "Probe")
        ok(False, "N3 Anteile, die keine Vielfachen von 1/n sind, brechen ab")
    except SystemExit as ex:
        ok("keine Vielfachen" in str(ex), "N3 Anteile, die keine Vielfachen von 1/n sind, brechen ab")

    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        rng = np.random.default_rng(5)
        real1, rep1 = erfinde_phase(root / "output_phase1", 21, 1000, rng)
        real2, rep2 = erfinde_phase(root / "output_phase2", 146, 1000, rng)
        # N4 neue Regel gegen die Nachrechnung mit Bruechen
        rufe(ncs, ["x", "--root", str(root), "--out", str(root / "neu.csv"), "--phasen", "1,2"], "mit_beobachtung")
        neu = pd.read_csv(root / "neu.csv")
        ok(list(neu.columns) == ["phase", "model", "klasse", "real", "null_mean", "null_p2_5", "null_p97_5", "p_two_sided", "outside_95", "reps",
                                 "n_topics", "p_holm", "n_tests_phase", "p_rule"] and len(neu) == 16 and (neu["n_tests_phase"] == 8).all()
           and (neu["reps"] == 1000).all() and neu["n_topics"].tolist() == [21] * 8 + [146] * 8, "N4 neue Regel: Spalten, acht Tests je Phase, Zahl der Topics")
        gut = True
        for ph, real_k, rep, n in ((1, real1, rep1, 21), (2, real2, rep2, 146)):
            soll = exakt(real_k, rep, n)
            teil = neu[neu["phase"] == ph]
            for _, z in teil.iterrows():
                gut &= abs(z["p_two_sided"] - round(float(soll[(z["model"], z["klasse"])]), 4)) < 1e-12
            roh = [float(soll[(z["model"], z["klasse"])]) for _, z in teil.iterrows()]
            gut &= np.allclose(teil["p_holm"], np.round(ncs.holm(roh), 4))
            gut &= np.allclose(teil["real"], [round(real_k[COLS.index(c)] / n, 4) for c in teil["klasse"]])
        ok(gut and (neu["p_two_sided"] >= 1 / 1001 - 1e-4).all() and (neu["p_holm"] >= neu["p_two_sided"] - 1e-12).all(),
           "N4 neue Regel: p wie die Nachrechnung mit Bruechen, Holm ueber die acht Tests der Phase, nie 0")
        aussen = True
        for _, z in neu.iterrows():
            rep, n, real_k = (rep1, 21, real1) if z["phase"] == 1 else (rep2, 146, real2)
            ks = np.sort(np.rint(rep[rep["model"] == z["model"]][f"share_{z['klasse']}"].to_numpy() * n))
            lo, hi = np.percentile(ks, [2.5, 97.5])
            kv = real_k[COLS.index(z["klasse"])]
            aussen &= bool(z["outside_95"]) == bool(kv < lo or kv > hi) and abs(z["null_p2_5"] - round(lo / n, 4)) < 1e-12
        ok(aussen, "N4 neue Regel: ausserhalb der mittleren 95 Prozent an ganzen Topic-Zahlen entschieden")
        # Regel des berichteten Laufs: Byte fuer Byte wie bisher, auch ohne Angabe in config
        bisher(root, [1, 2], root / "soll.csv")
        rufe(ncs, ["x", "--root", str(root), "--out", str(root / "alt.csv"), "--phasen", "1,2"], "anteil")
        rufe(ncs, ["x", "--root", str(root), "--out", str(root / "ohne.csv"), "--phasen", "1,2"], None)
        ok((root / "alt.csv").read_bytes() == (root / "soll.csv").read_bytes() == (root / "ohne.csv").read_bytes(),
           "N4 Regel des berichteten Laufs: Ausgabe Byte fuer Byte wie bisher, auch ohne Angabe in config")
        alt = pd.read_csv(root / "alt.csv")
        ok("p_holm" not in alt.columns and len(alt) == 16, "N4 Regel des berichteten Laufs: keine neuen Spalten")
        kleiner = int((alt["p_two_sided"] < neu["p_two_sided"] - 0.0015).sum())
        print(f"Hinweis: In {kleiner} von 16 Zeilen liegt p nach der alten Regel um mehr als 0,0015 unter dem neuen Wert (verlorene Gleichstaende)")

        # N5 Gleichstaende zaehlen mit
        root5 = root / "gleich"
        real5, rep5 = erfinde_phase(root5 / "output_phase1", 21, 400, np.random.default_rng(9), treffer=150)
        rufe(ncs, ["x", "--root", str(root5), "--out", str(root5 / "neu.csv"), "--phasen", "1"], "mit_beobachtung")
        z5 = pd.read_csv(root5 / "neu.csv").set_index(["model", "klasse"])
        soll5 = exakt(real5, rep5, 21)
        ok(abs(z5.at[("independent", "m_ws"), "p_two_sided"] - round(float(soll5[("independent", "m_ws")]), 4)) < 1e-12
           and z5.at[("independent", "m_ws"), "p_two_sided"] >= 151 / 401 - 1e-4,
           f"N5 150 Replikate treffen den realen Anteil genau: alle zaehlen mit (p = {z5.at[('independent', 'm_ws'), 'p_two_sided']})")
        # ein Replikat passt nicht zu den Zugehoerigkeiten
        rep_k = pd.read_csv(root5 / "output_phase1" / "nullmodel_replicates.csv")
        rep_k.loc[3, "share_m_ec"] = 0.123456
        rep_k.to_csv(root5 / "output_phase1" / "nullmodel_replicates.csv", index=False)
        try:
            rufe(ncs, ["x", "--root", str(root5), "--out", str(root5 / "kaputt.csv"), "--phasen", "1"], "mit_beobachtung")
            ok(False, "N5 Replikate einer anderen Topic-Zahl fallen auf")
        except SystemExit as ex:
            ok("keine Vielfachen" in str(ex) and not (root5 / "kaputt.csv").exists(), "N5 Replikate einer anderen Topic-Zahl fallen auf, nichts geschrieben")

        # N6 nullmodel_experiment nach beiden Regeln
        import schicht18
        P = [p_ for ps in config.INDICATOR_DIMENSIONS.values() for p_ in ps]
        je = {}
        for regel in ("anteil", "mit_beobachtung", None):
            r6 = root / f"exp_{regel}"
            o = r6 / "output_phase1"
            o.mkdir(parents=True)
            g = np.random.default_rng(77)
            basis = g.normal(size=(60, 3))
            X = pd.DataFrame(np.column_stack([basis[:, j % 3] * (0.3 + 0.1 * j) + g.normal(size=60) * (0.5 + 0.05 * j) + j for j in range(18)]),
                             index=pd.Index(range(60), name="topic"), columns=P)
            X.to_csv(o / config.INDICATOR_FILE)
            schicht18.memberships(X).to_csv(o / "signal_memberships.csv")
            hatte, alt_wert = hasattr(config, "NULLMODELL_P"), getattr(config, "NULLMODELL_P", None)
            try:
                if regel is None:
                    del config.NULLMODELL_P
                else:
                    config.NULLMODELL_P = regel
                summ, rep, _ = still(ne.run_phase, r6, 1, 200, 20260904)
            finally:
                config.NULLMODELL_P = alt_wert
            je[regel] = (pd.read_csv(o / "nullmodel_summary.csv"), (o / "nullmodel_replicates.csv").read_bytes())
        a, b, c = je["anteil"][0], je["mit_beobachtung"][0], je[None][0]
        ok(je["anteil"][1] == je["mit_beobachtung"][1] == je[None][1], "N6 dieselben Replikate nach beiden Regeln")
        ok(all(np.allclose(b[k], (1 + a[k] * 200) / 201) for k in ne.P_KENNZAHLEN) and (b[list(ne.P_KENNZAHLEN)] > 0).all().all(),
           "N6 p neu = (1 + p alt mal Replikate) / (1 + Replikate), nie 0")
        ok((b["n_tests_phase"] == 10).all() and "n_tests_phase" not in a.columns and list(a.columns) == [k for k in b.columns if k not in ("n_tests_phase", "p_rule")]
           and a.equals(c), "N6 Zahl der Tests nur nach der neuen Regel; ohne Angabe in config wie der berichtete Lauf")
        ok(a.drop(columns=list(ne.P_KENNZAHLEN)).equals(b[a.columns].drop(columns=list(ne.P_KENNZAHLEN))), "N6 alle uebrigen Spalten gleich")
        # N7 jeder p-Wert aus den Replikaten nachgerechnet, in der Richtung der Hypothese
        rep7 = pd.read_csv(root / "exp_mit_beobachtung" / "output_phase1" / "nullmodel_replicates.csv", float_precision="round_trip")
        b7 = pd.read_csv(root / "exp_mit_beobachtung" / "output_phase1" / "nullmodel_summary.csv", float_precision="round_trip").set_index("model")
        richtung = {"p_share_clear": ("share_clear", 1), "p_median_margin": ("median_margin", 1), "p_share_ambiguous": ("share_ambiguous", -1),
                    "p_within_dim_r": ("mean_within_dim_r", 1), "p_r_ws_ec": ("r_ws_ec", 1)}
        gut7, einseitig = True, 0
        for modell, teil in rep7.groupby("model"):
            for p_name, (spalte, vz) in richtung.items():
                real = b7.at[modell, f"real_{spalte}"]
                zahl = int((vz * teil[spalte].to_numpy() >= vz * real).sum())
                gegen = int((vz * teil[spalte].to_numpy() <= vz * real).sum())
                gut7 &= abs(b7.at[modell, p_name] - (1 + zahl) / (1 + len(teil))) < 1e-12 and len(teil) == 200
                einseitig += zahl != gegen
        ok(gut7 and set(richtung) == set(ne.P_KENNZAHLEN) and einseitig >= 8,
           f"N7 jeder der zehn p-Werte wie eine eigene Rechnung aus den Replikaten: Replikate mindestens so extrem wie der reale Wert, "
           f"beim Anteil unklarer Topics hoechstens so gross ({einseitig} von 10 haengen an der Richtung)")

    fehler = [t_ for b_, t_ in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
