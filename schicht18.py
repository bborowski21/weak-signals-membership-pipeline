# -*- coding: utf-8 -*-
"""schicht18.py: from the indicator values of a phase to memberships, margin and dominant configuration (the label).

Since V2.8 every part of the pipeline computes its labels here: step 2 (phasenschalter/schritt2_18.py), the sensitivity
analyses (phasenschalter/rechner18.py) and all later evaluations. Which indicators enter is set by the label rule in
config.LABEL_RULE; the calculation is the same for both rules. Under rule "2.7" it gives the numbers of pipeline V2.7 digit
for digit, whose layer is frozen in v26_entwicklung/entblinden.py (test_schicht18.py compares the two).

  zugehoerigkeit(X, gueltig, ...)      memberships, margin and dominant configuration; every setting as an argument
  memberships(ind, gueltig=None)       the same with the settings of the main analysis, without the dominant configuration
  dimensionswerte(ind, gueltig=None)   scores of the five dimensions before the second standardisation
  varianten()                          the variants of the rule in force, each with its settings
  multiversum(X, gueltig, logn, basis) dominant configuration of every topic in all variants
  regel(name)                          settings of a label rule as arguments for zugehoerigkeit()

An indicator counts in a phase if the standard deviation of its raw values exceeds 0.01. This set is determined once, from
the unchanged matrix of the phase, and holds for all variants of that phase.
"""
import itertools

import numpy as np
import pandas as pd

import config

DIMENSIONEN = config.INDICATOR_DIMENSIONS
KERN = config.LABEL_CORE
WP = "Wirkungspotenzial"
EO = "Epistemische Offenheit"
EC = config.EC_SUBINDICATORS
K_BASIS, L_BASIS = config.MEMBERSHIP_SIGMOID_K, config.MEMBERSHIP_LAMBDA_WP
K_GITTER, L_GITTER = [0.5, 1.0, 2.0], [0.3, 0.5, 0.7]
MIN_SD = 0.01
KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]
# Indicators that passed the checks of V2.6 only with restrictions (entblinden.EINGESCHRAENKT); one variant omits them
EINGESCHRAENKT = ["EO3", "PE2", "DS1", "DS2", "DI1", "DI2"]
EO_NUR = ["EO1", "EO2", "EO3"]                       # variant of rule 2.7: openness from its first three indicators


# ---------------------------------------------------------------- calculation

def robust_z(s, eps=1e-9):
    """(x - median) / (interquartile range / 2), quartiles by linear interpolation."""
    med = s.median()
    iqr = s.quantile(0.75) - s.quantile(0.25)
    return (s - med) / max(iqr / 2.0, eps)


def klassisch_z(s):
    """Mean zero, standard deviation one (n in the denominator)."""
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd > 0 else 1.0)


def sigmoid(x, k):
    return 1.0 / (1.0 + np.exp(-k * x))


def log_sigmoid(x, k):
    """Logarithm of the logistic function, accurate for large negative values."""
    return -np.logaddexp(0.0, -k * x)


def gueltige(X):
    """Indicators that vary across the topics of the phase: standard deviation (n - 1) of the raw values above 0.01."""
    return [p for p in X.columns if X[p].std() > MIN_SD]


def zugehoerigkeit(X, gueltig, k=K_BASIS, lam=L_BASIS, gewicht=None, standard="klassisch", ohne=(), eo_nur=None,
                   dimensionen=None, ec_liste=None, kern_dims=None, ausgleich=True):
    """Four memberships, margin and dominant configuration of every topic.

    gewicht      weight per indicator (Monte Carlo analysis), otherwise equal weights
    standard     standardisation of the indicators: 'klassisch' (mean, standard deviation) or 'robust' (median, half the
                 interquartile range)
    ohne         indicators left out; eo_nur: indicators of openness that are kept
    dimensionen, ec_liste, kern_dims   another label rule than the one in force, see regel()
    ausgleich    True: the logistic function is applied to the mean of the components, so that a strong feature can offset
                 a weak one. False: it is applied to every component first, and the membership is the weighted geometric mean
                 of the results, which falls as soon as one component is low. The weights are the same; for Trend they are
                 divided by their sum (1 + lam), so that a topic at the median in every respect still gets 0.5."""
    dimensionen = DIMENSIONEN if dimensionen is None else dimensionen
    kern_dims = KERN if kern_dims is None else kern_dims
    w = pd.Series(1.0, index=X.columns) if gewicht is None else pd.Series(gewicht, dtype=float)
    Z = X.apply(klassisch_z if standard == "klassisch" else robust_z, axis=0)
    dims = pd.DataFrame(index=X.index)
    for d, ps in dimensionen.items():
        ps = [p for p in ps if p in gueltig and p not in ohne]
        if d == EO and eo_nur is not None:
            ps = [p for p in ps if p in eo_nur]
        dims[d] = (Z[ps] * w[ps]).sum(axis=1) / w[ps].sum() if ps else 0.0
    zd = dims.apply(robust_z, axis=0)
    ec = [p for p in (EC if ec_liste is None else ec_liste) if p not in ohne]
    zec = X[ec].apply(robust_z, axis=0)
    if ausgleich:
        kern = zd[kern_dims].mean(axis=1)
        m = pd.DataFrame({"m_ws": sigmoid(kern, k),
                          "m_trend": sigmoid(-kern + lam * zd[WP], k),
                          "m_ec": sigmoid((zec * w[ec]).sum(axis=1) / w[ec].sum(), k),
                          "m_latent": sigmoid(-zd[kern_dims + [WP]].mean(axis=1), k)}, index=X.index)
    else:
        def log_mittel(z):
            return log_sigmoid(z, k).mean(axis=1)
        m = pd.DataFrame({"m_ws": np.exp(log_mittel(zd[kern_dims])),
                          "m_trend": np.exp((log_mittel(-zd[kern_dims]) + lam * log_sigmoid(zd[WP], k)) / (1.0 + lam)),
                          "m_ec": np.exp((log_sigmoid(zec, k) * w[ec]).sum(axis=1) / w[ec].sum()),
                          "m_latent": np.exp(log_mittel(-zd[kern_dims + [WP]]))}, index=X.index)
    s = np.sort(m[KONFIG].values, axis=1)
    m["margin"] = s[:, -1] - s[:, -2]
    m["dominant"] = m[KONFIG].idxmax(axis=1)
    return m


def regel(name):
    """A label rule of config.LABEL_RULES as arguments for zugehoerigkeit()."""
    r = config.LABEL_RULES[name]
    return {"kern_dims": list(r["core"]), "dimensionen": {**DIMENSIONEN, WP: list(r["impact"])}, "ec_liste": list(r["emergent"])}


def plaetze_des_etiketts():
    """Indicators that enter a membership under the rule in force, in the order EO1 to IP3."""
    drin = {p for d in KERN + [WP] for p in DIMENSIONEN[d]} | set(EC)
    return [p for ps in DIMENSIONEN.values() for p in ps if p in drin]


# ---------------------------------------------------------------- variants

def residualisiert(X, logn):
    """Variant: every indicator except PE1 replaced by the residuals of its least-squares regression on log n."""
    A = np.column_stack([np.ones(len(X)), logn.loc[X.index].to_numpy(float)])
    R = X.copy()
    for p in X.columns:
        if p == "PE1":
            continue
        y = X[p].to_numpy(float)
        beta, *_ = np.linalg.lstsq(A, y, rcond=None)
        R[p] = y - A @ beta
    return R


def varianten():
    """The variants of the rule in force as (name, settings), in a fixed order.

    Rule 2.7: the 30 variants of V2.6. Rule 2.8: 20 variants, all of which can change a label: the two other weights of impact
    potential, twelve that omit one indicator each, the set without the restricted indicators, indicators adjusted for topic
    size, the two versions between the rules (with openness, with IP3), the rule of V2.7 and the geometric mean. The steepness
    k is not among them, because it cannot change which membership is highest."""
    plaetze = [p for ps in DIMENSIONEN.values() for p in ps] + list(config.INDICATORS_WITHOUT_DIMENSION)
    if config.LABEL_RULE == "2.7":
        v = [(f"k={k} lambda={lam}", {"k": k, "lam": lam}) for k, lam in itertools.product(K_GITTER, L_GITTER)]
        v += [(f"ohne {p}", {"ohne": (p,)}) for p in plaetze]
        v += [("ohne eingeschraenkte", {"ohne": tuple(EINGESCHRAENKT)}),
              ("Offenheit nur EO1 bis EO3", {"eo_nur": EO_NUR}),
              ("Residualisierung auf log n", {"resid": True})]
        assert len(v) == 30
        return v
    drin, eigen, alt = plaetze_des_etiketts(), regel(config.LABEL_RULE), regel("2.7")
    v = [(f"lambda={lam}", {"lam": lam}) for lam in L_GITTER if lam != L_BASIS]
    v += [(f"ohne {p}", {"ohne": (p,)}) for p in drin]
    v += [("ohne eingeschraenkte", {"ohne": tuple(p for p in EINGESCHRAENKT if p in drin)}),
          ("Residualisierung auf log n", {"resid": True}),
          ("mit Offenheit", {**eigen, "kern_dims": alt["kern_dims"]}),
          ("mit IP3", {**alt, "kern_dims": eigen["kern_dims"]}),
          ("Regel V2.7", alt),
          ("ohne Ausgleich", {"ausgleich": False})]
    assert len(v) == 20 and len(drin) == 12
    return v


def _runde(x, k=6):
    return None if x is None or x != x else round(float(x), k)


def multiversum(X, gueltig, logn, basis):
    """Dominant configuration of every topic in all variants, a table per variant, the topics whose configuration never
    changes, and a summary (as entblinden.multiversum)."""
    dom = pd.DataFrame(index=X.index)
    zeilen = []
    for name, par in varianten():
        par = dict(par)
        Xv = residualisiert(X, logn) if par.pop("resid", False) else X
        m = zugehoerigkeit(Xv, gueltig, **par)
        dom[name] = m["dominant"]
        zeilen.append({"variante": name, "uebereinstimmung": float((m["dominant"] == basis["dominant"]).mean()),
                       **{f"anteil_{c}": float((m["dominant"] == c).mean()) for c in KONFIG}})
    tab = pd.DataFrame(zeilen)
    stabil = dom.eq(basis["dominant"], axis=0).all(axis=1)
    zus = {"varianten": len(tab), "anteil_topics_stabil_in_allen": _runde(stabil.mean()),
           "uebereinstimmung_median": _runde(tab["uebereinstimmung"].median()),
           "uebereinstimmung_min": _runde(tab["uebereinstimmung"].min()),
           "uebereinstimmung_max": _runde(tab["uebereinstimmung"].max())}
    return dom, tab, stabil, zus


# ---------------------------------------------------------------- access for the evaluations

def memberships(ind, gueltig=None, standard="klassisch"):
    """Memberships and margin as in signal_memberships.csv; gueltig: indicators that count in the unchanged matrix."""
    g = gueltige(ind) if gueltig is None else gueltig
    return zugehoerigkeit(ind, g, standard=standard)[KONFIG + ["margin"]]


def dimensionswerte(ind, gueltig=None, standard="klassisch"):
    """Scores of the five dimensions (means of the standardised indicators that count), as in zugehoerigkeit()."""
    g = gueltige(ind) if gueltig is None else gueltig
    Z = ind.apply(klassisch_z if standard == "klassisch" else robust_z, axis=0)
    dims = pd.DataFrame(index=ind.index)
    for d, ps in DIMENSIONEN.items():
        ps = [p for p in ps if p in g]
        dims[d] = Z[ps].sum(axis=1) / float(len(ps)) if ps else 0.0
    return dims


def beschreibung():
    """The rule in force, for the result files."""
    return {"regel": config.LABEL_RULE, "kern": list(KERN), "wirkung": list(DIMENSIONEN[WP]), "emergent": list(EC),
            "indikatoren": plaetze_des_etiketts(), "ohne_dimension": list(config.INDICATORS_WITHOUT_DIMENSION)}
