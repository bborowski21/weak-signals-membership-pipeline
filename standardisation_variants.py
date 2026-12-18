# -*- coding: utf-8 -*-
"""Zusatzprüfung: Wie stark hängen die Memberships von der Standardisierung der Indikatoren ab?
(Ab Pipeline V2.7: die 18 Plätze aus config; Variante A ist die Schicht von V2.6, schicht18.memberships.)

Hintergrund: Die Thesis (Gl. 3.6) beschreibt eine robuste Standardisierung (Median, IQR/2) aller 16 Indikatoren
vor der Dimensionsaggregation. Der Pipeline-Code (step02_indicators.compute_dimension_scores) standardisiert die
Indikatoren klassisch (StandardScaler: Mittelwert, SD) und wendet robust-z erst auf die Dimensionsscores und die
vier EC-Subindikatoren an (step02_memberships.compute_memberships). Hier werden drei Varianten verglichen:

  A  Code wie implementiert (Referenz, reproduziert signal_memberships.csv)
  B  robust-z auf den 16 Indikatoren, Dimensionsmittel, dann wie im Code robust-z auf Dimensionsebene und Sigmoid
  C  robust-z auf den 16 Indikatoren, Dimensionsmittel, Sigmoid direkt (ohne zweite Standardisierung)

Aufruf: python3 standardisation_variants.py --root work --code /pfad/zur/pipeline
"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd

MEMB = ["m_ws", "m_trend", "m_ec", "m_latent"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--code", default=None)
    ap.add_argument("--phasen", default="1,2", help="Nummern der Phasen, durch Komma getrennt")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    sys.path.insert(0, str(Path(a.code).resolve() if a.code else root))
    import indikatoren
    import schicht18
    from schicht18 import robust_z, sigmoid
    from config import MEMBERSHIP_LAMBDA_WP, MEMBERSHIP_SIGMOID_K
    from scipy.stats import spearmanr
    CORE_DIMS, WP_DIM, EC_SUBINDICATORS = schicht18.KERN, schicht18.WP, schicht18.EC

    def memberships_direct(ind, dims):        # Variante C: keine zweite Standardisierung auf Dimensionsebene
        z_ec = ind[EC_SUBINDICATORS].apply(robust_z, axis=0)
        core = dims[CORE_DIMS].mean(axis=1); wp = dims[WP_DIM]; allm = dims[CORE_DIMS + [WP_DIM]].mean(axis=1)
        k, lam = MEMBERSHIP_SIGMOID_K, MEMBERSHIP_LAMBDA_WP
        m = pd.DataFrame({"m_ws": sigmoid(core, k), "m_trend": sigmoid(-core + lam * wp, k),
                          "m_ec": sigmoid(z_ec.mean(axis=1), k), "m_latent": sigmoid(-allm, k)}, index=ind.index)
        sv = np.sort(m.values, axis=1); m["margin"] = sv[:, -1] - sv[:, -2]
        return m

    rows = []
    for phase in [int(x) for x in a.phasen.split(",")]:
        ind = indikatoren.lade(root / f"output_phase{phase}")
        ref = pd.read_csv(root / f"output_phase{phase}" / "signal_memberships.csv", index_col=0)
        gueltig = schicht18.gueltige(ind)             # gueltige Plaetze der Phase, gelten fuer alle Varianten
        A = schicht18.memberships(ind, gueltig)
        assert np.abs(A[MEMB].values - ref.loc[A.index, MEMB].values).max() < 1e-6
        B = schicht18.memberships(ind, gueltig, standard="robust")
        C = memberships_direct(ind, schicht18.dimensionswerte(ind, gueltig, standard="robust"))
        argA = A[MEMB].values.argmax(axis=1)
        for name, V in (("B robust-z Indikatoren + robust-z Dimensionen", B), ("C robust-z Indikatoren, Sigmoid direkt", C)):
            argV = V[MEMB].values.argmax(axis=1)
            row = {"phase": phase, "variant": name, "n": len(ind),
                   "argmax_agreement": (argA == argV).mean(),
                   "mean_abs_shift": np.abs(V[MEMB].values - A[MEMB].values).mean(),
                   "p95_abs_shift": np.percentile(np.abs(V[MEMB].values - A[MEMB].values), 95),
                   "share_margin_lt_0.05": (V["margin"] < 0.05).mean(), "share_margin_lt_0.10": (V["margin"] < 0.10).mean(),
                   "median_margin": V["margin"].median()}
            for m in MEMB:
                row[f"rho_{m}"] = spearmanr(A[m], V[m]).correlation
            for i, m in enumerate(MEMB):
                row[f"share_{m}"] = (argV == i).mean()
            rows.append(row)
        rows.append({"phase": phase, "variant": "A Code (Referenz)", "n": len(ind), "argmax_agreement": 1.0, "mean_abs_shift": 0.0,
                     "p95_abs_shift": 0.0, "share_margin_lt_0.05": (A["margin"] < 0.05).mean(),
                     "share_margin_lt_0.10": (A["margin"] < 0.10).mean(), "median_margin": A["margin"].median(),
                     **{f"rho_{m}": 1.0 for m in MEMB}, **{f"share_{m}": (argA == i).mean() for i, m in enumerate(MEMB)}})
    out = pd.DataFrame(rows)
    out.to_csv(root / "standardisation_variants.csv", index=False)
    pd.set_option("display.width", 250)
    print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
