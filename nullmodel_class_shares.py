#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Klassenanteile (Argmax der vier Memberships) gegen die Nullmodell-Replikate.

Ergänzt nullmodel_experiment.py um die noch fehlenden p-Werte und 95-Prozent-Intervalle
der vier Klassenanteile. Liest nur nullmodel_replicates.csv und signal_memberships.csv
(abgeleitete Größen, keine Rohdaten).

Aufruf:  python3 nullmodel_class_shares.py --root /pfad/zur/pipeline [--out klassenanteile_null.csv]
   root enthält output_phase1/ und output_phase2/ mit nullmodel_replicates.csv und signal_memberships.csv.

p-Wert: zweiseitig, Anteil der Replikate, deren Abstand vom Nullmittel mindestens so groß ist wie der
des realen Werts. Intervall: Perzentile 2,5 und 97,5 der Replikate.

Nach den neuen Rechenregeln (config.NULLMODELL_P = "mit_beobachtung"; Pruefbericht vom 21.12.2026, Nr. 27):
Die Anteile werden als ganze Topic-Zahlen verglichen. Beim Einlesen gerundete Anteile k/n verlieren sonst
Gleichstaende mit dem realen Anteil, der p-Wert faellt dann zu klein aus; dasselbe gilt fuer die Angabe, ob der
reale Anteil ausserhalb der mittleren 95 Prozent liegt. Der beobachtete Wert zaehlt mit:
p = (1 + Zahl) / (1 + Replikate). Dazu je Phase die Zahl der Tests (vier Konfigurationen mal zwei Nullmodelle)
und die nach Holm ueber diese Tests berichtigten p-Werte.
"""
import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

COLS = ['m_ws', 'm_trend', 'm_ec', 'm_latent']
TOL = 1e-9          # Vergleich ganzer Topic-Zahlen mit ihrem Mittel


def regel():
    """config.NULLMODELL_P; ohne config (Aufruf ausserhalb der Pipeline) die Regel des berichteten Laufs."""
    try:
        import config
    except ImportError:
        return "anteil"
    return getattr(config, "NULLMODELL_P", "anteil")


def holm(p):
    """Nach Holm berichtigte p-Werte (absteigend gestuft, bei 1 gekappt), in der Reihenfolge der Eingabe."""
    p = np.asarray(p, dtype=float)
    m = p.size
    folge = np.argsort(p, kind="stable")
    aus, bisher = np.empty(m), 0.0
    for rang, i in enumerate(folge):
        bisher = max(bisher, min(1.0, (m - rang) * p[i]))
        aus[i] = bisher
    return aus


def ganze_zahlen(anteile, n, name):
    """Anteile k/n als ganze Zahlen k; bricht ab, wenn ein Anteil kein Vielfaches von 1/n ist."""
    x = np.asarray(anteile, dtype=float) * n
    k = np.rint(x)
    if x.size and np.abs(x - k).max() > 1e-6:
        raise SystemExit(f"{name}: Anteile sind keine Vielfachen von 1/{n}; passen die Replikate zu den Zugehoerigkeiten?")
    return k


def phase_nach_regel(d, ph):
    """Zeilen einer Phase nach den neuen Rechenregeln."""
    sm = pd.read_csv(d / 'signal_memberships.csv', float_precision="round_trip")
    rep = pd.read_csv(d / 'nullmodel_replicates.csv', float_precision="round_trip")
    n = len(sm)
    am = sm[COLS].idxmax(axis=1)
    rows = []
    for model, sub in rep.groupby('model'):
        for c in COLS:
            kx = ganze_zahlen(sub[f'share_{c}'].values, n, f"Phase {ph}, {model}, {c}")
            kv = int((am == c).sum())
            mu = float(kx.mean())
            zahl = int((np.abs(kx - mu) >= abs(kv - mu) - TOL).sum())
            lo, hi = np.percentile(kx, [2.5, 97.5])
            rows.append(dict(phase=ph, model=model, klasse=c, real=round(kv / n, 4), null_mean=round(mu / n, 4),
                             null_p2_5=round(float(lo) / n, 4), null_p97_5=round(float(hi) / n, 4),
                             p_two_sided=(1 + zahl) / (1 + len(kx)), outside_95=bool(kv < lo - TOL or kv > hi + TOL),
                             reps=len(sub), n_topics=n))
    korr = holm([z["p_two_sided"] for z in rows])
    for z, q in zip(rows, korr):
        z["p_holm"] = round(float(q), 4)
        z["p_two_sided"] = round(z["p_two_sided"], 4)
        z["n_tests_phase"] = len(rows)
        z["p_rule"] = "(1 + count) / (1 + replicates)"
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', required=True)
    ap.add_argument('--out', default='klassenanteile_null.csv')
    ap.add_argument('--phasen', default='1,2', help='Nummern der Phasen, durch Komma getrennt')
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    mit = regel() == "mit_beobachtung"
    rows = []
    for ph in [int(x) for x in a.phasen.split(',')]:
        d = Path(a.root) / f'output_phase{ph}'
        if mit:
            rows += phase_nach_regel(d, ph)
            continue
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
    out = pd.DataFrame(rows)
    out.to_csv(a.out, index=False)
    print(out.to_string(index=False))


if __name__ == '__main__':
    main()
