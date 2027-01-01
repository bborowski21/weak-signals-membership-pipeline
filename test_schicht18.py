#!/usr/bin/env python3
"""Tests of the label layer of pipeline V2.8 (schicht18.py): synthetic, reads no project data.

  Z1  Under label rule "2.7" the layer gives exactly (bit for bit) what the frozen layer of V2.6 and V2.7 gives
      (v26_entwicklung/entblinden.py): memberships, margin and dominant configuration with every setting, the 30 variants
      and their summary.
  Z2  With the dimensions and Emergent indicators of v2.5.2 it gives the same as the functions of v2.5.2
      (step02_indicators.compute_dimension_scores, step02_memberships.compute_memberships), up to 1e-12.
  Z3  dimensionswerte() gives the scores from which zugehoerigkeit() calculates; standard="robust" equals variant B of
      standardisation_variants.py (v2.5.2).
  Z4  The set of indicators that count: one without variation does not count; the set passed on also holds for a changed
      matrix.
  Z5  Both rules keep their formulas: recalculated by hand from the numbers alone.
  Z6  Rule "2.8": openness and IP3 cannot change a membership; each of the 12 other indicators can. The steepness k cannot
      change a dominant configuration. regel("2.7") gives under rule "2.8" what the layer gives under rule "2.7".
  Z7  Rule "2.8": 20 variants, each recalculated by hand; the geometric mean gives 0.5 for a topic at the median of its phase.

Call (in the pipeline folder; needs numpy, pandas, scikit-learn):  python3 -I -B test_schicht18.py
"""
import ast
import itertools
import sys
import types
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
    """Synthetic indicator matrix: correlated columns on different scales, no missing values."""
    basis = rng.normal(size=(n, 3))
    v = np.column_stack([basis[:, j % 3] * (0.3 + 0.1 * j) + rng.normal(size=n) * (0.5 + 0.05 * j) + j
                         for j in range(len(spalten))])
    return pd.DataFrame(v, index=pd.Index(range(n), name="topic"), columns=spalten)


def schicht(name):
    """schicht18 under the given label rule, as a module of its own with its own config."""
    quelle = (HIER / "config.py").read_text(encoding="utf-8")
    zeilen = [z for z in quelle.splitlines() if z.startswith("LABEL_RULE = ")]
    assert len(zeilen) == 1, "config.py sets LABEL_RULE exactly once"
    c = types.ModuleType("config")
    c.__file__ = str(HIER / "config.py")
    exec(compile(quelle.replace(zeilen[0], f'LABEL_RULE = "{name}"'), "config.py", "exec"), c.__dict__)
    vorher = sys.modules.get("config")
    sys.modules["config"] = c
    try:
        m = types.ModuleType("schicht18_" + name)
        exec(compile((HIER / "schicht18.py").read_text(encoding="utf-8"), "schicht18.py", "exec"), m.__dict__)
    finally:
        if vorher is not None:
            sys.modules["config"] = vorher
        else:
            del sys.modules["config"]
    return m


def eingefroren(s):
    """The functions of the frozen layer, without the module around them (it needs a phase of a run)."""
    q = (HIER / "v26_entwicklung" / "entblinden.py").read_text(encoding="utf-8")
    namen = {"robust_z", "klassisch_z", "sigmoid", "gueltige", "zugehoerigkeit", "residualisiert", "varianten", "multiversum", "runde"}
    werte = {"DIMENSIONEN", "KERN", "WP", "EC", "EO_NUR", "K_BASIS", "K_GITTER", "MIN_SD", "KONFIG"}
    knoten = [k for k in ast.parse(q).body if (isinstance(k, ast.FunctionDef) and k.name in namen)
              or (isinstance(k, ast.Assign) and any(isinstance(n, ast.Name) and n.id in werte for t in k.targets for n in ast.walk(t)))]
    plaetze = [p for ps in s.DIMENSIONEN.values() for p in ps]
    raum = {"np": np, "pd": pd, "itertools": itertools, "PLAETZE": plaetze, "EINGESCHRAENKT": ["EO3", "PE2", "DS1", "DS2", "DI1", "DI2"]}
    exec(compile(ast.Module(knoten, []), "entblinden.py", "exec"), raum)
    assert namen <= set(raum) and werte <= set(raum), sorted((namen | werte) - set(raum))
    assert "assert EINGESCHRAENKT == " + str(raum["EINGESCHRAENKT"]).replace("'", '"') in q
    return raum


def gleich(a, b):
    """Two tables with the same columns, the same index and bitwise the same values."""
    return list(a.columns) == list(b.columns) and a.index.equals(b.index) and all(
        (a[c].to_numpy() == b[c].to_numpy()).all() for c in a.columns)


# ---------------------------------------------------------------- calculation by hand, without the layer and without pandas

def hand(X, gueltig, rolle, k=1.0, lam=0.5, ohne=(), ausgleich=True):
    """Memberships from the numbers alone. rolle: {"kern": lists of indicators per core dimension, "wirkung": list,
    "emergent": list}."""
    def z1(v):
        sd = v.std()
        return (v - v.mean()) / (sd if sd > 0 else 1.0)

    def z2(v):
        q = np.percentile(v, [25, 50, 75])
        return (v - q[1]) / max((q[2] - q[0]) / 2, 1e-9)

    def dim(ps):
        ps = [p for p in ps if p in gueltig and p not in ohne]
        return z2(np.mean([z1(X[p].to_numpy(float)) for p in ps], axis=0) if ps else np.zeros(len(X)))
    kern = np.array([dim(ps) for ps in rolle["kern"]])
    wp = dim(rolle["wirkung"])
    ec = np.array([z2(X[p].to_numpy(float)) for p in rolle["emergent"] if p not in ohne])
    s = lambda x: 1 / (1 + np.exp(-k * x))                                                         # noqa: E731
    if ausgleich:
        q = kern.mean(axis=0)
        return np.column_stack([s(q), s(-q + lam * wp), s(ec.mean(axis=0)), s(-(len(kern) * q + wp) / (len(kern) + 1))])
    g = lambda werte: np.prod(werte, axis=0) ** (1 / len(werte))                                   # noqa: E731
    return np.column_stack([g(s(kern)), (g(s(-kern)) * s(wp) ** lam) ** (1 / (1 + lam)), g(s(ec)),
                            g(np.vstack([s(-kern), s(-wp)[None, :]]))])


ROLLE = {"2.7": {"kern": [["EO1", "EO2", "EO3", "EO4", "EO5"], ["PE1", "PE2", "PE3"], ["DS1", "DS2", "DS3"], ["DI1", "DI2", "DI3", "DI4"]],
                 "wirkung": ["IP1", "IP2", "IP3"], "emergent": ["DS1", "IP1", "IP2", "IP3"]},
         "2.8": {"kern": [["PE1", "PE2", "PE3"], ["DS1", "DS2", "DS3"], ["DI1", "DI2", "DI3", "DI4"]],
                 "wirkung": ["IP1", "IP2"], "emergent": ["DS1", "IP1", "IP2"]}}


def main():
    import config
    import indikatoren
    import schicht18 as s
    M = s.KONFIG + ["margin"]
    neu, alt = schicht("2.8"), schicht("2.7")
    P = indikatoren.namen()
    ok(config.LABEL_RULE == "2.8" and P == ["EO1", "EO2", "EO3", "EO4", "EO5", "PE1", "PE2", "PE3", "DS1", "DS2", "DS3", "DI1", "DI2", "DI3", "DI4",
                                            "IP1", "IP2", "IP3"], "Z0 rule 2.8 is in force; the matrix keeps its 18 indicators in their order")
    rng = np.random.default_rng(20270101)

    # Z1: rule 2.7 against the frozen layer
    e = eingefroren(alt)
    zahl, falsch = 0, 0
    for n in (12, 60, 146, 271):
        X = matrix(rng, n, P)
        if n == 60:
            X["DI2"] = 0.5 + rng.normal(size=n) * 0.001
        g = alt.gueltige(X)
        falsch += g != e["gueltige"](X)
        basis = alt.zugehoerigkeit(X, g)
        u = dict(zip(P, rng.uniform(0.75, 1.25, size=18)))
        for par in ({}, {"k": 2.0, "lam": 0.3}, {"standard": "robust"}, {"gewicht": u}, {"gewicht": u, "standard": "robust", "k": 0.5, "lam": 0.7},
                    {"ohne": ("IP3",)}, {"ohne": ("DS1", "EO2")}, {"eo_nur": ["EO1", "EO2", "EO3"]}):
            zahl += 1
            falsch += not gleich(alt.zugehoerigkeit(X, g, **par), e["zugehoerigkeit"](X, g, **par))
        logn = pd.Series(np.log(rng.integers(25, 900, size=n).astype(float)), index=X.index)
        a_, b_ = alt.multiversum(X, g, logn, basis), e["multiversum"](X, g, logn, basis)
        falsch += not (gleich(a_[0], b_[0]) and gleich(a_[1], b_[1]) and (a_[2] == b_[2]).all() and a_[3] == b_[3])
        zahl += 1
    ok(falsch == 0 and [v for v, _ in alt.varianten()] == [v for v, _ in e["varianten"]()],
       f"Z1 rule 2.7: {zahl} calculations bit for bit like entblinden.py, with its 30 variants")

    # Z2, Z3: against the functions of v2.5.2 with their 16 indicators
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
    neu_s2 = s2.INDICATOR_DIMENSIONS
    regel_alt = {"dimensionen": alt_dim, "ec_liste": EC_SUBINDICATORS, "kern_dims": config.LABEL_RULES["2.7"]["core"]}
    groesste, groesste_r, groesste_b = 0.0, 0.0, 0.0
    try:
        s2.INDICATOR_DIMENSIONS = alt_dim                  # the functions of v2.5.2 read their dimensions from config
        for n in (12, 60, 240):
            ind = matrix(rng, n, spalten)
            g = s.gueltige(ind)
            x = compute_memberships(ind, compute_dimension_scores(ind))
            groesste = max(groesste, float(np.abs(x[M].values - s.zugehoerigkeit(ind, g, **regel_alt)[M].values).max()))
            for _ in range(20):
                pert = pd.DataFrame(ind.values + rng.normal(size=ind.shape) * (0.2 * ind.std(axis=0).values),
                                    index=ind.index, columns=ind.columns)
                x = compute_memberships(pert, compute_dimension_scores(pert))
                groesste_r = max(groesste_r, float(np.abs(x[M].values - s.zugehoerigkeit(pert, g, **regel_alt)[M].values).max()))
            z = ind.apply(robust_z, axis=0)
            dr = pd.DataFrame({dname: z[cols].mean(axis=1) for dname, cols in alt_dim.items()})
            xb = compute_memberships(ind, dr)
            groesste_b = max(groesste_b, float(np.abs(xb[M].values - s.zugehoerigkeit(ind, g, standard="robust", **regel_alt)[M].values).max()))
    finally:
        s2.INDICATOR_DIMENSIONS = neu_s2
    ok(groesste <= 1e-12, f"Z2 unchanged matrix: like the functions of v2.5.2 (largest difference {groesste:.1e})")
    ok(groesste_r <= 1e-12, f"Z2 with noise (60 matrices): the same (largest difference {groesste_r:.1e})")
    ok(groesste_b <= 1e-12, f"Z3 standard='robust' like variant B of v2.5.2 (largest difference {groesste_b:.1e})")

    # Z3, Z4, Z5: both rules with the 18 indicators
    for name, m_ in (("2.7", alt), ("2.8", neu)):
        X = matrix(rng, 80, P)
        X["DI2"] = 0.5 + rng.normal(size=80) * 0.001                    # hardly any variation: does not count
        g = m_.gueltige(X)
        ok("DI2" not in g and len(g) == 17, f"Z4 rule {name}: an indicator with a standard deviation below 0.01 does not count")
        m = m_.memberships(X, g)
        ok(float(np.abs(hand(X, g, ROLLE[name]) - m[m_.KONFIG].values).max()) <= 1e-12 and list(m.columns) == M,
           f"Z5 rule {name}: memberships recalculated by hand")
        zd = m_.dimensionswerte(X, g).apply(m_.robust_z, axis=0)
        ok(list(zd.columns) == list(config.INDICATOR_DIMENSIONS) and
           float(np.abs(m_.sigmoid(zd[m_.KERN].mean(axis=1), 1.0).values - m["m_ws"].values).max()) <= 1e-12,
           f"Z3 rule {name}: dimensionswerte() gives the five scores behind the memberships")
        zk = X[["DI1", "DI3", "DI4"]].apply(m_.klassisch_z, axis=0).mean(axis=1)
        ok(float(np.abs(m_.dimensionswerte(X, g)["Diffusion"].values - zk.values).max()) <= 1e-12, f"Z4 rule {name}: diffusion from the three indicators that count")
        Y = X.copy()
        Y["DI2"] = rng.normal(size=80)                                   # in the changed matrix DI2 varies
        m_fest, m_frei = m_.memberships(Y, g), m_.memberships(Y)
        ok(float(np.abs(m_fest[M].values - m[M].values).max()) <= 1e-12 and float(np.abs(m_frei[M].values - m[M].values).max()) > 1e-6,
           f"Z4 rule {name}: the set passed on also holds for the changed matrix; without it DI2 counts there")
        s_k = np.sort(m[m_.KONFIG].values, axis=1)
        ok(float(np.abs(m["margin"].values - (s_k[:, -1] - s_k[:, -2])).max()) == 0.0, f"Z5 rule {name}: margin is the highest minus the second-highest membership")

    # Z6: what rule 2.8 reads and what not
    X = matrix(rng, 150, P)
    g = neu.gueltige(X)
    basis = neu.zugehoerigkeit(X, g)
    fest, wirkt = [], []
    for p in P:
        Y = X.copy()
        Y[p] = rng.permutation(Y[p].to_numpy())
        (fest if gleich(neu.zugehoerigkeit(Y, g), basis) else wirkt).append(p)
    ok(fest == ["EO1", "EO2", "EO3", "EO4", "EO5", "IP3"] and wirkt == neu.plaetze_des_etiketts() and len(wirkt) == 12,
       "Z6 rule 2.8: openness and IP3 change no membership, each of the other 12 indicators does")
    ok(all((neu.zugehoerigkeit(X, g, k=k)["dominant"] == basis["dominant"]).all() for k in (0.25, 0.5, 2.0, 4.0)),
       "Z6 the steepness k changes no dominant configuration")
    ok(gleich(neu.zugehoerigkeit(X, g, **neu.regel("2.7")), alt.zugehoerigkeit(X, g)) and gleich(alt.zugehoerigkeit(X, g, **alt.regel("2.8")), basis),
       "Z6 regel(): each rule gives the other one bit for bit")
    ok(gleich(s.zugehoerigkeit(X, g), basis) and s.beschreibung() == neu.beschreibung() and s.beschreibung()["ohne_dimension"] == ["IP3"],
       "Z6 the module of the pipeline calculates rule 2.8 and says so")

    # Z7: the 20 variants of rule 2.8
    logn = pd.Series(np.log(rng.integers(25, 900, size=150).astype(float)), index=X.index)
    dom, tab, stabil, zus = neu.multiversum(X, g, logn, basis)
    r = ROLLE["2.8"]
    hier = {"lambda=0.3": {"lam": 0.3}, "lambda=0.7": {"lam": 0.7}, **{f"ohne {p}": {"ohne": (p,)} for p in wirkt},
            "ohne eingeschraenkte": {"ohne": ("PE2", "DS1", "DS2", "DI1", "DI2")}, "ohne Ausgleich": {"ausgleich": False},
            "mit Offenheit": {"rolle": {**r, "kern": ROLLE["2.7"]["kern"]}}, "mit IP3": {"rolle": {**ROLLE["2.7"], "kern": r["kern"]}},
            "Regel V2.7": {"rolle": ROLLE["2.7"]}, "Residualisierung auf log n": {"resid": True}}
    abw = []
    for name in dom.columns:
        par = dict(hier[name])
        Xv = X
        if par.pop("resid", False):
            Xv = X.copy()
            for p in P:
                if p != "PE1":
                    b1, b0 = np.polyfit(logn.to_numpy(), X[p].to_numpy(float), 1)
                    Xv[p] = X[p] - b0 - b1 * logn
        h = hand(Xv, g, par.pop("rolle", r), **par)
        if [neu.KONFIG[i] for i in h.argmax(axis=1)] != dom[name].tolist():
            abw.append(name)
    ok(not abw and list(dom.columns) == list(hier)[:14] + ["ohne eingeschraenkte", "Residualisierung auf log n", "mit Offenheit", "mit IP3", "Regel V2.7", "ohne Ausgleich"],
       "Z7 20 variants in their order, every dominant configuration recalculated by hand" + (f": {abw}" if abw else ""))
    ok((tab["uebereinstimmung"] < 1).all() and zus["varianten"] == 20 and (stabil == dom.eq(basis["dominant"], axis=0).all(axis=1)).all(),
       "Z7 every variant changes some label here; summary over 20 variants")
    geo = neu.zugehoerigkeit(X, g, ausgleich=False)
    ok(float(np.abs(hand(X, g, r, ausgleich=False) - geo[neu.KONFIG].values).max()) <= 1e-12, "Z7 geometric mean recalculated by hand")
    M3 = pd.DataFrame({p: np.r_[0.0, rng.permutation(np.r_[np.linspace(-1, 1, 40)])] for p in P})   # topic 0 lies at the median of every indicator
    d3 = neu.zugehoerigkeit(M3, neu.gueltige(M3), ausgleich=False)
    zd = neu.dimensionswerte(M3).apply(neu.robust_z, axis=0)
    ok(float(np.abs(hand(M3, neu.gueltige(M3), r, ausgleich=False)[0] - d3[neu.KONFIG].values[0]).max()) <= 1e-12
       and float(abs(np.exp(neu.log_sigmoid(0.0, 1.0)) - 0.5)) <= 1e-15 and zd.shape == (41, 5), "Z7 a component at its median contributes 0.5")
    ok(bool((geo["m_ws"] <= basis["m_ws"] + 1e-12).mean() > 0.95) and geo["dominant"].isin(neu.KONFIG).all(),
       "Z7 without offsetting, membership in Weak Signal is hardly ever higher than with it")

    fehler = [t for b, t in ERGEBNIS if not b]
    print(f"T1 label layer: {len(ERGEBNIS)} checks, {len(fehler)} failures")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
