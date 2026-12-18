#!/usr/bin/env python3
"""T1 zur Zugehoerigkeitsschicht der Pipeline V2.7 (schicht18.py): synthetisch, liest keine Daten des Projekts.

  Z1  Die Funktionen in schicht18.py stehen woertlich wie in v26_entwicklung/entblinden.py.
  Z2  Mit den Dimensionen und EC-Indikatoren von v2.5.2 liefert die Schicht dasselbe wie die Funktionen von v2.5.2
      (step02_indicators.compute_dimension_scores, step02_memberships.compute_memberships): an der unveraenderten
      Matrix und unter Rauschen, Abweichung hoechstens 1e-12.
  Z3  dimensionswerte() gibt die Dimensionswerte, aus denen zugehoerigkeit() rechnet; standard="robust" gleicht der
      Variante B von standardisation_variants.py (v2.5.2).
  Z4  Die Menge der gueltigen Plaetze: ein Platz ohne Streuung zaehlt nicht mit; die uebergebene Menge gilt auch fuer
      eine veraenderte Matrix.
  Z5  Mit den 18 Plaetzen aus config laeuft die Schicht und haelt die Formeln ein (Stichprobe von Hand nachgerechnet).

Aufruf (im Pipelineordner, braucht numpy, pandas, scikit-learn):  python3 -I -B test_schicht18.py
"""
import sys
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
    """Synthetische Indikatormatrix: korrelierte Spalten mit verschiedenen Skalen, ohne fehlende Werte."""
    basis = rng.normal(size=(n, 3))
    v = np.column_stack([basis[:, j % 3] * (0.3 + 0.1 * j) + rng.normal(size=n) * (0.5 + 0.05 * j) + j
                         for j in range(len(spalten))])
    return pd.DataFrame(v, index=pd.Index(range(n), name="topic"), columns=spalten)


def main():
    import config
    import schicht18 as s
    M = s.KONFIG + ["margin"]

    # Z1: Wortlaut
    quelle = (HIER / "v26_entwicklung" / "entblinden.py").read_text(encoding="utf-8")
    eigen = (HIER / "schicht18.py").read_text(encoding="utf-8")
    a, b = quelle.index("def robust_z(s, eps=1e-9):"), quelle.index("def fassungswerte(D):")
    c, d = quelle.index("def gueltige(X):"), quelle.index("def residualisiert(X, logn):")
    ok(quelle[a:b].rstrip() in eigen and quelle[c:d].rstrip() in eigen,
       "Z1 robust_z, klassisch_z, sigmoid, gueltige und zugehoerigkeit woertlich wie in entblinden.py")

    # Z2, Z3: gegen die Funktionen von v2.5.2 mit den 16 Indikatoren von v2.5.2
    from step02_indicators import compute_dimension_scores
    from step02_memberships import compute_memberships, robust_z, EC_SUBINDICATORS
    alt_dim = {"Epistemische Offenheit": ["keyword_volatility", "disciplinary_entropy", "semantic_incoherence"],
               "Wahrnehmbarkeit": ["relative_proportion_inv", "noise_ratio", "journal_specificity"],
               "Entwicklungsphase": ["temporal_novelty", "terminological_instability", "review_absence"],
               "Diffusion": ["author_concentration", "institutional_concentration", "geographic_concentration",
                             "citation_concentration"],
               "Wirkungspotenzial": ["growth_rate", "citation_momentum", "field_breadth"]}
    spalten = [i for inds in alt_dim.values() for i in inds]
    import step02_indicators as s2
    neu_dim, neu_s2 = s.DIMENSIONEN, s2.INDICATOR_DIMENSIONS
    rng = np.random.default_rng(20261217)
    groesste, groesste_r, groesste_b = 0.0, 0.0, 0.0
    try:
        s2.INDICATOR_DIMENSIONS = alt_dim                  # die Funktionen von v2.5.2 lesen ihre Dimensionen aus config
        for n in (12, 60, 240):
            ind = matrix(rng, n, spalten)
            g = s.gueltige(ind)
            alt = compute_memberships(ind, compute_dimension_scores(ind))
            neu = s.zugehoerigkeit(ind, g, dimensionen=alt_dim, ec_liste=EC_SUBINDICATORS)
            groesste = max(groesste, float(np.abs(alt[M].values - neu[M].values).max()))
            for _ in range(20):
                pert = pd.DataFrame(ind.values + rng.normal(size=ind.shape) * (0.2 * ind.std(axis=0).values),
                                    index=ind.index, columns=ind.columns)
                x = compute_memberships(pert, compute_dimension_scores(pert))
                y = s.zugehoerigkeit(pert, g, dimensionen=alt_dim, ec_liste=EC_SUBINDICATORS)
                groesste_r = max(groesste_r, float(np.abs(x[M].values - y[M].values).max()))
            # Variante B von standardisation_variants.py: robust-z auf den Indikatoren
            z = ind.apply(robust_z, axis=0)
            dr = pd.DataFrame({dname: z[cols].mean(axis=1) for dname, cols in alt_dim.items()})
            xb = compute_memberships(ind, dr)
            yb = s.zugehoerigkeit(ind, g, standard="robust", dimensionen=alt_dim, ec_liste=EC_SUBINDICATORS)
            groesste_b = max(groesste_b, float(np.abs(xb[M].values - yb[M].values).max()))
    finally:
        s2.INDICATOR_DIMENSIONS = neu_s2
    ok(groesste <= 1e-12, f"Z2 unveraenderte Matrix: Schicht gleich den Funktionen von v2.5.2 (groesste Abweichung {groesste:.1e})")
    ok(groesste_r <= 1e-12, f"Z2 unter Rauschen (60 Matrizen): gleich (groesste Abweichung {groesste_r:.1e})")
    ok(groesste_b <= 1e-12, f"Z3 standard='robust' gleich der Variante B von v2.5.2 (groesste Abweichung {groesste_b:.1e})")

    # Z3, Z4, Z5: die 18 Plaetze aus config
    plaetze = [p for ps in config.INDICATOR_DIMENSIONS.values() for p in ps]
    ok(len(plaetze) == 18 and s.DIMENSIONEN is config.INDICATOR_DIMENSIONS and s.EC == config.EC_SUBINDICATORS
       and (s.K_BASIS, s.L_BASIS) == (config.MEMBERSHIP_SIGMOID_K, config.MEMBERSHIP_LAMBDA_WP),
       "Z5 Dimensionen, EC-Plaetze und Parameter aus config (18 Plaetze)")
    X = matrix(rng, 80, plaetze)
    X["DI2"] = 0.5 + rng.normal(size=80) * 0.001                    # ohne nennenswerte Streuung: nicht gueltig
    g = s.gueltige(X)
    ok("DI2" not in g and len(g) == 17, "Z4 Platz mit Standardabweichung unter 0,01 ist nicht gueltig")
    m = s.memberships(X, g)
    dims = s.dimensionswerte(X, g)
    zd = dims.apply(s.robust_z, axis=0)
    kern = zd[s.KERN].mean(axis=1)
    hand = pd.DataFrame({"m_ws": s.sigmoid(kern, 1.0), "m_trend": s.sigmoid(-kern + 0.5 * zd[s.WP], 1.0),
                         "m_ec": s.sigmoid(X[s.EC].apply(s.robust_z, axis=0).mean(axis=1), 1.0),
                         "m_latent": s.sigmoid(-zd[s.KERN + [s.WP]].mean(axis=1), 1.0)})
    ok(float(np.abs(hand[s.KONFIG].values - m[s.KONFIG].values).max()) <= 1e-12 and list(m.columns) == M,
       "Z3 dimensionswerte() traegt die Zugehoerigkeiten; Z5 Formeln von Hand nachgerechnet")
    diff = dims["Diffusion"]
    zk = X[["DI1", "DI3", "DI4"]].apply(s.klassisch_z, axis=0).mean(axis=1)
    ok(float(np.abs(diff.values - zk.values).max()) <= 1e-12, "Z4 Diffusion aus den drei gueltigen Plaetzen, ohne DI2")
    Y = X.copy()
    Y["DI2"] = rng.normal(size=80)                                   # in der veraenderten Matrix streut DI2
    m_fest, m_neu = s.memberships(Y, g), s.memberships(Y)
    ok(float(np.abs(m_fest[M].values - m[M].values).max()) <= 1e-12
       and float(np.abs(m_neu[M].values - m[M].values).max()) > 1e-6,
       "Z4 die uebergebene Menge gilt auch fuer die veraenderte Matrix; ohne sie zaehlt DI2 dort mit")
    s_k = np.sort(m[s.KONFIG].values, axis=1)
    ok(float(np.abs(m["margin"].values - (s_k[:, -1] - s_k[:, -2])).max()) == 0.0, "Z5 Margin: staerkste minus zweitstaerkste")

    fehler = [t for b, t in ERGEBNIS if not b]
    print(f"T1 Zugehoerigkeitsschicht: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
