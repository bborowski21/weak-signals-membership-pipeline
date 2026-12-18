# -*- coding: utf-8 -*-
"""schicht18.py: die Zugehoerigkeitsschicht von V2.6 fuer die Auswertungen der Pipeline V2.7.

Die Funktionen robust_z, klassisch_z, sigmoid, gueltige und zugehoerigkeit stehen hier woertlich wie in
v26_entwicklung/entblinden.py (Stand 4949eada3b289cee); dort haengen sie am Phasenschalter und lassen sich nicht einzeln laden.
test_schicht18.py prueft, dass beide Texte gleich sind. Dimensionen, EC-Plaetze und Parameter kommen aus config.

Schritt 2 (phasenschalter/schritt2_18.py) rechnet die Zugehoerigkeiten weiter mit der Batterie von V2.6. Dieses Modul
dient den Auswertungen, die Zugehoerigkeiten fuer veraenderte Indikatormatrizen neu rechnen (Perturbation, Nullmodelle,
Standardisierungsvarianten, Sensitivitaet). Wie in V2.6 gilt die Menge der gueltigen Plaetze einer Phase (Standard-
abweichung der Rohwerte ueber 0,01) fuer alle Varianten dieser Phase; sie wird an der unveraenderten Matrix bestimmt.

  memberships(ind, gueltig=None, standard="klassisch")      m_ws, m_trend, m_ec, m_latent, margin je Topic
  dimensionswerte(ind, gueltig=None, standard="klassisch")  die fuenf Dimensionswerte vor der zweiten Standardisierung
"""
import numpy as np
import pandas as pd

import config

DIMENSIONEN = config.INDICATOR_DIMENSIONS
KERN = ["Epistemische Offenheit", "Wahrnehmbarkeit", "Entwicklungsphase", "Diffusion"]
WP = "Wirkungspotenzial"
EC = config.EC_SUBINDICATORS
K_BASIS, L_BASIS = config.MEMBERSHIP_SIGMOID_K, config.MEMBERSHIP_LAMBDA_WP
MIN_SD = 0.01
KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]


# ---------------------------------------------------------------- woertlich aus v26_entwicklung/entblinden.py

def robust_z(s, eps=1e-9):
    """Wie step02_memberships.robust_z: (x - Median) / (IQR / 2), lineare Quantile."""
    med = s.median()
    iqr = s.quantile(0.75) - s.quantile(0.25)
    return (s - med) / max(iqr / 2.0, eps)


def klassisch_z(s):
    """Wie StandardScaler in step02_indicators.compute_dimension_scores: Standardabweichung mit n im Nenner."""
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd > 0 else 1.0)


def sigmoid(x, k):
    return 1.0 / (1.0 + np.exp(-k * x))


def gueltige(X):
    """Fassungen mit Standardabweichung ueber 0,01 (Rohwerte, wie v2.5); dieselbe Menge gilt in allen Varianten."""
    return [p for p in X.columns if X[p].std() > MIN_SD]


def zugehoerigkeit(X, gueltig, k=K_BASIS, lam=L_BASIS, gewicht=None, standard="klassisch", ohne=(), eo_nur=None,
                   dimensionen=None, ec_liste=None):
    """Vier Zugehoerigkeiten, Margin und dominante Konfiguration je Topic (Schicht von v2.5).

    gewicht: Gewicht je Platz (Monte-Carlo), sonst gleiche Gewichte; standard: Standardisierung der Fassungen
    'klassisch' (z wie StandardScaler) oder 'robust' (Median, halber IQR); ohne: weggelassene Plaetze; eo_nur: Plaetze der
    Offenheit fuer die Variante 'nur EO1 bis EO3'. dimensionen und ec_liste nur fuer den Test gegen v2.5."""
    dimensionen = DIMENSIONEN if dimensionen is None else dimensionen
    w = pd.Series(1.0, index=X.columns) if gewicht is None else pd.Series(gewicht, dtype=float)
    Z = X.apply(klassisch_z if standard == "klassisch" else robust_z, axis=0)
    dims = pd.DataFrame(index=X.index)
    for d, ps in dimensionen.items():
        ps = [p for p in ps if p in gueltig and p not in ohne]
        if d == "Epistemische Offenheit" and eo_nur is not None:
            ps = [p for p in ps if p in eo_nur]
        dims[d] = (Z[ps] * w[ps]).sum(axis=1) / w[ps].sum() if ps else 0.0
    zd = dims.apply(robust_z, axis=0)
    ec = [p for p in (EC if ec_liste is None else ec_liste) if p not in ohne]
    zec = X[ec].apply(robust_z, axis=0)
    kern = zd[KERN].mean(axis=1)
    m = pd.DataFrame({"m_ws": sigmoid(kern, k),
                      "m_trend": sigmoid(-kern + lam * zd[WP], k),
                      "m_ec": sigmoid((zec * w[ec]).sum(axis=1) / w[ec].sum(), k),
                      "m_latent": sigmoid(-zd[KERN + [WP]].mean(axis=1), k)}, index=X.index)
    s = np.sort(m[KONFIG].values, axis=1)
    m["margin"] = s[:, -1] - s[:, -2]
    m["dominant"] = m[KONFIG].idxmax(axis=1)
    return m


# ---------------------------------------------------------------- Zugang fuer die Auswertungen

def memberships(ind, gueltig=None, standard="klassisch"):
    """Zugehoerigkeiten und Margin wie signal_memberships.csv; gueltig: Plaetze der unveraenderten Matrix der Phase."""
    g = gueltige(ind) if gueltig is None else gueltig
    return zugehoerigkeit(ind, g, standard=standard)[KONFIG + ["margin"]]


def dimensionswerte(ind, gueltig=None, standard="klassisch"):
    """Die fuenf Dimensionswerte (Mittel der standardisierten gueltigen Plaetze), wie in zugehoerigkeit()."""
    g = gueltige(ind) if gueltig is None else gueltig
    Z = ind.apply(klassisch_z if standard == "klassisch" else robust_z, axis=0)
    dims = pd.DataFrame(index=ind.index)
    for d, ps in DIMENSIONEN.items():
        ps = [p for p in ps if p in g]
        dims[d] = Z[ps].sum(axis=1) / float(len(ps)) if ps else 0.0
    return dims
