#!/usr/bin/env python3
"""Bilanz v2.5.2 gegen V2.6 (explorativ nach der Bestaetigung; Protokoll V2.6, Abschnitt 2, Punkt 11).

Liest nur abgeleitete Ergebnisse beider Versionen und beider Phasen (Indikatoren je Topic, Zugehoerigkeiten,
EFA-Zusammenfassungen, Guetekriterien, Paare fuer B5); jeder Lesezugriff steht vorher in
output_v26_explorativ/zugriffsprotokoll.jsonl. Rechnet mit eigenem Code und gleicht dabei die gespeicherten Kennzahlen ab:
(1) Faktorzahl nach Kaiser, Parallelanalyse am Mittel und am 95. Perzentil (wie entblinden.efa_bericht und
    step03_efa_pca: klassische z-Werte, Pearson, 200 Wiederholungen, Seed 42, konsekutiv) und Velicers MAP; KMO, Bartlett.
(2) Loesungen mit 3, 4 und 5 Faktoren (minres, Oblimin): Muster, Kommunalitaeten, Zuordnung zu Dimensionen,
    Groessenbezug der Faktorwerte, Tucker-Kongruenz zwischen den Phasen je Version.
(3) Korrelationen der fuenf Dimensionswerte und ihre effektive Zahl; Groessenbezug von Indikatoren, Dimensionen und
    Zugehoerigkeiten.
(4) B5 mit den Zugehoerigkeiten von v2.5 auf denselben Paaren (Test wie bestaetigung.teil_b5).
(5) Zusatz zur Offenheit: Pruefung auf ein Groessenartefakt.
(6) Guetekriterien K2, K4, K5, K6 je Platz fuer v2.5 und V2.6 in beiden Phasen.
Ausgabe: output_v26_explorativ/bilanz/bilanz_ergebnis.json, nur Kennzahlen (keine Namen, keine Topicwerte).
Aendert nichts an V2.6 (eingefroren) und nichts an v2.5.2.
"""
import contextlib
import inspect
import io
import itertools
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import chi2, mannwhitneyu, rankdata, spearmanr

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import zugriff as zg  # noqa: E402

V26 = zg.V26
SKRIPT = "v26_explorativ/bilanz_v26.py"
OUT = zg.AUS / "bilanz"
OUT.mkdir(parents=True, exist_ok=True)
LAUF = V26 / "output_neulauf_v2.5" / "prior"
V26_ORDNER = {1: V26 / "output_v26_entblinden" / "phase1", 2: V26 / "output_v26_bestaetigung" / "phase2" / "entblinden"}
PLAETZE = ["EO1", "EO2", "EO3", "EO4", "EO5", "PE1", "PE2", "PE3", "DS1", "DS2", "DS3", "DI1", "DI2", "DI3", "DI4",
           "IP1", "IP2", "IP3"]
V25_SPALTE = {"EO1": "keyword_volatility", "EO2": "disciplinary_entropy", "EO3": "semantic_incoherence",
              "PE1": "relative_proportion_inv", "PE2": "noise_ratio", "PE3": "journal_specificity",
              "DS1": "temporal_novelty", "DS2": "terminological_instability", "DS3": "review_absence",
              "DI1": "author_concentration", "DI2": "institutional_concentration", "DI3": "geographic_concentration",
              "DI4": "citation_concentration", "IP1": "growth_rate", "IP2": "citation_momentum", "IP3": "field_breadth"}
DIMS = ["EO", "PE", "DS", "DI", "IP"]
KERN = ["EO", "PE", "DS", "DI"]
KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]
PA_ITER, PA_SEED = 200, 42
MIN_SD = 0.01
B5_PERM, B5_SEED, BOOT, BOOT_SEED = 10000, 2601, 2000, 7


def lies(p, zweck):
    return zg.lies(p, zweck, SKRIPT)


def r(x, k=6):
    """Rundung fuer die Ausgabe; mindestens sechs Stellen, damit die Darstellung mit zwei oder drei Stellen richtig rundet."""
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, max(k, 6))


# ---------------------------------------------------------------- Laden (nur abgeleitete Ergebnisse)
D = {}
for ph in (1, 2):
    v25 = LAUF / f"output_phase{ph}"
    p, s_ind = lies(v25 / "indicators_16.csv", "Bilanz: Indikatoren v2.5 je Topic (EFA, Dimensionen, Groessenbezug)")
    ind25 = pd.read_csv(p, index_col="topic")
    p, s_mem = lies(v25 / "signal_memberships.csv", "Bilanz: Zugehoerigkeiten v2.5 (Verteilung, B5 mit v2.5)")
    mem25 = pd.read_csv(p, index_col="topic")
    p, s_dim = lies(v25 / "dimension_scores.csv", "Bilanz: Dimensionswerte v2.5 (Abgleich)")
    dim25 = pd.read_csv(p, index_col="topic")
    p, s_efa = lies(v25 / "efa_summary.json", "Bilanz: EFA v2.5 (Abgleich)")
    efa25 = json.loads(p.read_text(encoding="utf-8"))
    p, s_zug = lies(V26_ORDNER[ph] / "zugehoerigkeiten.csv", "Bilanz: Fassungswerte und Zugehoerigkeiten V2.6 je Topic")
    zug26 = pd.read_csv(p, index_col="topic")
    p, s_erg = lies(V26_ORDNER[ph] / "entblinden_ergebnis.json", "Bilanz: Kennzahlen V2.6 (Abgleich)")
    erg26 = json.loads(p.read_text(encoding="utf-8"))
    p, s_ses = lies(V26_ORDNER[ph] / "ses_offenheit.csv", "Bilanz: nullreferenzierte Offenheit (Zusatz, Groessenpruefung)")
    ses26 = pd.read_csv(p, index_col="topic")
    kenn = (V26 / "output_v26_entwicklung" / "backtest_phase1" / "backtest_phase1_kennzahlen.csv") if ph == 1 else \
        (V26 / "output_v26_bestaetigung" / "phase2" / "backtest" / "backtest_phase2_kennzahlen.csv")
    p, s_kenn = lies(kenn, "Bilanz: Guetekriterien der 16 Indikatoren von v2.5")
    kenn25 = pd.read_csv(p)
    assert sorted(ind25.index) == sorted(zug26.index) == sorted(mem25.index)
    idx = sorted(ind25.index)
    D[ph] = {"ind25": ind25.loc[idx], "mem25": mem25.loc[idx], "dim25": dim25.loc[idx], "efa25": efa25,
             "zug26": zug26.loc[idx], "erg26": erg26, "ses26": ses26.loc[idx], "kenn25": kenn25,
             "logn": np.log(zug26.loc[idx, "n"].astype(float)),
             "quellen": {"indicators_16": s_ind, "signal_memberships": s_mem, "dimension_scores": s_dim,
                         "efa_summary": s_efa, "zugehoerigkeiten_v26": s_zug, "entblinden_ergebnis": s_erg,
                         "ses_offenheit": s_ses, "kennzahlen_v25": s_kenn}}
p, s_be = lies(V26 / "output_v26_bestaetigung" / "phase2" / "bestaetigung_ergebnis.json", "Bilanz: B1, B2, B5 (Abgleich)")
BE = json.loads(p.read_text(encoding="utf-8"))
p, s_pa = lies(V26 / "output_v26_bestaetigung" / "phase2" / "b5_paare.csv", "Bilanz: Paare und g fuer B5 (auch mit v2.5)")
PAARE = pd.read_csv(p)


def X25(ph):
    X = D[ph]["ind25"][[V25_SPALTE[k] for k in V25_SPALTE]].astype(float).copy()
    X.columns = list(V25_SPALTE)
    return X


def X26(ph):
    X = D[ph]["zug26"][[f"wert_{k}" for k in PLAETZE]].astype(float).copy()
    X.columns = PLAETZE
    return X


# ---------------------------------------------------------------- EFA wie entblinden.efa_bericht, erweitert
def klassisch_z(s):
    sd = s.std(ddof=0)
    return (s - s.mean()) / (sd if sd > 0 else 1.0)


def robust_z(s, eps=1e-9):
    iqr = s.quantile(0.75) - s.quantile(0.25)
    return (s - s.median()) / max(iqr / 2.0, eps)


def kmo(c):
    n = c.shape[0]
    try:
        inv = np.linalg.inv(c)
    except np.linalg.LinAlgError:
        inv = np.linalg.pinv(c)
    d = np.diag(1.0 / np.sqrt(np.diag(inv)))
    pk = -d @ inv @ d
    np.fill_diagonal(pk, 0)
    r2 = np.sum(c ** 2) - n
    return float(r2 / (r2 + np.sum(pk ** 2)))


def bartlett(c, n_obs):
    p = c.shape[0]
    det = np.linalg.det(c)
    x2 = -(n_obs - 1 - (2 * p + 5) / 6) * np.log(det)
    return float(x2), float(1 - chi2.cdf(x2, p * (p - 1) / 2))


def parallelanalyse(n_obs, n_var):
    rng = np.random.RandomState(PA_SEED)
    eig = np.zeros((PA_ITER, n_var))
    for i in range(PA_ITER):
        rc = np.corrcoef(rng.normal(size=(n_obs, n_var)), rowvar=False)
        eig[i] = np.sort(np.linalg.eigvalsh(rc))[::-1]
    return eig.mean(axis=0), np.percentile(eig, 95, axis=0)


def n_konsekutiv(e, s):
    n = 0
    for a, b in zip(e, s):
        if a > b:
            n += 1
        else:
            break
    return n


def velicer_map(c):
    """Velicers MAP: mittleres quadriertes (und viertes Potenz) Partialkorrelationsquadrat nach m Hauptkomponenten."""
    p = c.shape[0]
    w, v = np.linalg.eigh(c)
    o = np.argsort(w)[::-1]
    w, v = w[o], v[:, o]
    a = v * np.sqrt(np.clip(w, 0, None))
    f2 = [(np.sum(c ** 2) - p) / (p * (p - 1))]
    f4 = [(np.sum(c ** 4) - p) / (p * (p - 1))]
    for m in range(1, p - 1):
        pc = c - a[:, :m] @ a[:, :m].T
        dg = np.diag(pc)
        if np.any(dg <= 1e-12):
            break
        d = np.diag(1.0 / np.sqrt(dg))
        pr = d @ pc @ d
        f2.append((np.sum(pr ** 2) - p) / (p * (p - 1)))
        f4.append((np.sum(pr ** 4) - p) / (p * (p - 1)))
    return int(np.argmin(f2)), int(np.argmin(f4))


def _kompat_sklearn():
    import factor_analyzer.factor_analyzer as fa_modul
    import sklearn.utils.validation as v
    if "force_all_finite" in inspect.signature(v.check_array).parameters:
        return
    orig = v.check_array

    def check_array(*args, force_all_finite=None, **kwargs):
        if force_all_finite is not None and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = force_all_finite
        return orig(*args, **kwargs)
    fa_modul.check_array = check_array


def phi_von(fa, k):
    phi, st = getattr(fa, "phi_", None), getattr(fa, "structure_", None)
    if phi is None:
        return np.eye(k)
    if st is None or k == 1:
        return np.asarray(phi)
    beste, rest = None, np.inf
    for perm in itertools.permutations(range(k)):
        kand = phi[np.ix_(perm, perm)]
        rr = float(np.abs(st - fa.loadings_ @ kand).max())
        if rr < rest:
            beste, rest = kand, rr
    return beste


def efa(X, logn):
    from factor_analyzer import FactorAnalyzer
    _kompat_sklearn()
    sd = X.std()
    aus = [p for p in X.columns if not sd[p] >= MIN_SD]
    Xv = X.drop(columns=aus)
    Z = Xv.apply(klassisch_z, axis=0)
    c = np.corrcoef(Z.to_numpy(float), rowvar=False)
    eig = np.sort(np.linalg.eigvalsh(c))[::-1]
    pa_m, pa_95 = parallelanalyse(len(Xv), Xv.shape[1])
    map2, map4 = velicer_map(c)
    x2, pb = bartlett(c, len(Xv))
    e = {"variablen": list(Xv.columns), "ausgeschlossen": aus, "n": int(len(Xv)), "kmo": r(kmo(c)), "bartlett_chi2": r(x2, 1),
         "eigenwerte": [r(x) for x in eig], "pa_mittel": [r(x) for x in pa_m], "pa_p95": [r(x) for x in pa_95],
         "n_kaiser": int((eig > 1).sum()), "n_pa_mittel": n_konsekutiv(eig, pa_m), "n_pa_p95": n_konsekutiv(eig, pa_95),
         "n_map": map2, "n_map4": map4, "anteil_erster_eigenwert": r(eig[0] / len(eig)),
         "mittlere_abs_korrelation": r(np.abs(c[np.triu_indices_from(c, 1)]).mean()), "loesungen": {}}
    for k in (3, 4, 5):
        with warnings.catch_warnings(), contextlib.redirect_stdout(io.StringIO()):
            warnings.simplefilter("ignore")
            fa = FactorAnalyzer(n_factors=k, method="minres", rotation="oblimin")
            fa.fit(Z.to_numpy(float))
        L = fa.loadings_
        ph = phi_von(fa, k)
        komm = (L * (L @ ph)).sum(axis=1)
        S = L @ ph
        W = np.linalg.solve(c, S)                      # Regressionsgewichte (Thurstone)
        F = Z.to_numpy(float) @ W
        groesse = [r(spearmanr(F[:, j], logn)[0]) for j in range(k)]
        e["loesungen"][str(k)] = {"muster": L, "phi": ph, "kommunalitaeten": komm, "groesse_faktorwerte": groesse}
    return e, c


def struktur(L, variablen, schwelle=0.40):
    """Zuordnung der Variablen zu Faktoren; Reinheit nach Dimension; Buendelung der Dimensionen."""
    k = L.shape[1]
    haupt = np.argmax(np.abs(L), axis=1)
    faktoren = []
    for j in range(k):
        sal = [(variablen[i], round(float(L[i, j]), 2)) for i in range(len(variablen)) if abs(L[i, j]) >= schwelle]
        sal.sort(key=lambda t: -abs(t[1]))
        dims = [v[:2] for v, _ in sal]
        modal = max(set(dims), key=dims.count) if dims else None
        faktoren.append({"faktor": j + 1, "ladungen": sal, "dimension_modal": modal,
                         "reinheit": r(dims.count(modal) / len(dims)) if dims else None})
    buendel = {}
    for d in DIMS:
        ii = [i for i, v in enumerate(variablen) if v[:2] == d]
        if len(ii) >= 2:
            h = [int(haupt[i]) for i in ii]
            buendel[d] = r(max(h.count(x) for x in set(h)) / len(h))
    ohne = [variablen[i] for i in range(len(variablen)) if np.abs(L[i]).max() < schwelle]
    sal_n = sum(len(f["ladungen"]) for f in faktoren)
    rein = sum(f["reinheit"] * len(f["ladungen"]) for f in faktoren if f["reinheit"] is not None) / sal_n if sal_n else None
    return {"faktoren": faktoren, "reinheit_gewichtet": r(rein), "buendelung_je_dimension": buendel,
            "ohne_ladung_ab_schwelle": ohne}


def tucker(L1, L2):
    num = L1.T @ L2
    den = np.sqrt(np.outer((L1 ** 2).sum(axis=0), (L2 ** 2).sum(axis=0)))
    C = num / den
    zi, sp = linear_sum_assignment(-np.abs(C))
    werte = sorted([abs(float(C[i, j])) for i, j in zip(zi, sp)], reverse=True)
    return {"kongruenz": [r(x, 3) for x in werte], "mittel": r(np.mean(werte), 3), "min": r(min(werte), 3)}


def dimensionen(X, version):
    Z = X.apply(klassisch_z, axis=0)
    gueltig = [p for p in X.columns if X[p].std() > MIN_SD]
    dm = pd.DataFrame({d: Z[[p for p in gueltig if p[:2] == d]].mean(axis=1) for d in DIMS})
    return dm


def eff_zahl(c):
    w = np.clip(np.linalg.eigvalsh(c), 0, None)
    return r((w.sum() ** 2) / (w ** 2).sum(), 3)


def membership(X, dims_fn=None):
    """Schicht von v2.5/V2.6 (wie entblinden.zugehoerigkeit mit k = 1, lambda = 0,5) fuer den Abgleich."""
    dm = dimensionen(X, None)
    zd = dm.apply(robust_z, axis=0)
    zec = X[["DS1", "IP1", "IP2", "IP3"]].apply(robust_z, axis=0)
    kern = zd[KERN].mean(axis=1)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
    m = pd.DataFrame({"m_ws": sig(kern), "m_trend": sig(-kern + 0.5 * zd["IP"]), "m_ec": sig(zec.mean(axis=1)),
                      "m_latent": sig(-zd[KERN + ["IP"]].mean(axis=1))}, index=X.index)
    return m


ERG = {"skript": SKRIPT, "quellen": {ph: D[ph]["quellen"] for ph in (1, 2)},
       "quellen_gemeinsam": {"bestaetigung_ergebnis": s_be, "b5_paare": s_pa}}

# ---------------------------------------------------------------- (1) und (2) Faktorbefund
EFA = {}
for ph in (1, 2):
    for ver, X in (("v2.5", X25(ph)), ("V2.6", X26(ph))):
        e, c = efa(X, D[ph]["logn"].to_numpy())
        EFA[(ver, ph)] = (e, c)
ERG["efa"] = {}
for (ver, ph), (e, c) in EFA.items():
    gesp = D[ph]["efa25"] if ver == "v2.5" else D[ph]["erg26"]["efa"]
    abgl = {"kmo_gespeichert": r(gesp.get("kmo")), "n_kaiser_gespeichert": gesp.get("n_kaiser"),
            "n_pa_mittel_gespeichert": gesp.get("n_parallel"), "n_pa_p95_gespeichert": gesp.get("n_parallel_p95")}
    loes = {}
    for k, l in e["loesungen"].items():
        st = struktur(l["muster"], e["variablen"])
        loes[k] = {"muster": {v: [r(x, 3) for x in zeile] for v, zeile in zip(e["variablen"], l["muster"])},
                   "kommunalitaeten": {v: r(x, 3) for v, x in zip(e["variablen"], l["kommunalitaeten"])},
                   "struktur": st, "kommunalitaet_median": r(np.median(l["kommunalitaeten"])),
                   "kommunalitaet_unter_0_3": int((l["kommunalitaeten"] < 0.3).sum()),
                   "gemeinsame_varianz": r(l["kommunalitaeten"].mean()),
                   "phi_max_abs": r(np.abs(l["phi"][np.triu_indices_from(l["phi"], 1)]).max()) if int(k) > 1 else None,
                   "groesse_faktorwerte": l["groesse_faktorwerte"],
                   "groesse_max_abs": r(max(abs(x) for x in l["groesse_faktorwerte"] if x is not None))}
    ERG["efa"][f"{ver} P{ph}"] = {kk: vv for kk, vv in e.items() if kk != "loesungen"} | {"abgleich": abgl, "loesungen": loes}
ERG["kongruenz_phasen"] = {}
for ver in ("v2.5", "V2.6"):
    e1, e2 = EFA[(ver, 1)][0], EFA[(ver, 2)][0]
    assert e1["variablen"] == e2["variablen"]
    ERG["kongruenz_phasen"][ver] = {k: tucker(e1["loesungen"][k]["muster"], e2["loesungen"][k]["muster"]) for k in ("3", "4", "5")}

# Indikatorebene: Korrelation innerhalb und zwischen Dimensionen
def innen_aussen(c, variablen):
    innen, aussen = [], []
    for i, j in itertools.combinations(range(len(variablen)), 2):
        (innen if variablen[i][:2] == variablen[j][:2] else aussen).append(abs(c[i, j]))
    return {"innen_mittel_abs": r(np.mean(innen)), "aussen_mittel_abs": r(np.mean(aussen))}
ERG["korrelation_innen_aussen"] = {f"{ver} P{ph}": innen_aussen(EFA[(ver, ph)][1], EFA[(ver, ph)][0]["variablen"])
                                   for ver in ("v2.5", "V2.6") for ph in (1, 2)}

# ---------------------------------------------------------------- (3) Dimensionen und Groesse
ERG["dimensionen"] = {}
ERG["groesse"] = {}
for ph in (1, 2):
    logn = D[ph]["logn"]
    for ver, X in (("v2.5", X25(ph)), ("V2.6", X26(ph))):
        dm = dimensionen(X, ver)
        if ver == "v2.5":
            gesp = D[ph]["dim25"].copy()
            gesp.columns = DIMS
            abgl = r((dm - gesp).abs().max().max(), 10)
        else:
            abgl = None
        rho = dm.rank().corr().to_numpy()
        paare = {f"{a}-{b}": r(rho[i, j], 3) for (i, a), (j, b) in itertools.combinations(list(enumerate(DIMS)), 2)}
        imax = max(paare, key=lambda k: abs(paare[k]))
        # Offenheit: mittlere Interkorrelation der Facetten und Korrelation jeder Facette mit dem Dimensionsmittel
        eo = [p for p in X.columns if p.startswith("EO")]
        Zeo = X[eo].apply(klassisch_z, axis=0)
        ceo = Zeo.corr().to_numpy()
        einfluss = {p: r(spearmanr(Zeo[p], dm["EO"])[0], 3) for p in eo}
        ERG["dimensionen"][f"{ver} P{ph}"] = {"abgleich_dimension_scores_max": abgl, "spearman_paare": paare,
                                              "max_abs_paar": imax, "max_abs": r(abs(paare[imax]), 3),
                                              "mittel_abs": r(np.mean([abs(v) for v in paare.values()]), 3),
                                              "effektive_zahl": eff_zahl(dm.rank().corr().to_numpy()),
                                              "groesse_rho": {d: r(spearmanr(dm[d], logn)[0], 3) for d in DIMS},
                                              "offenheit_facetten_mittlere_r": r(ceo[np.triu_indices_from(ceo, 1)].mean(), 3),
                                              "offenheit_einfluss_rho": einfluss}
        ind_rho = {p: r(spearmanr(X[p], logn)[0], 3) for p in X.columns}
        ohne_pe1 = [abs(v) for k, v in ind_rho.items() if k != "PE1" and v is not None]
        ERG["groesse"][f"{ver} P{ph}"] = {"indikatoren_rho_logn": ind_rho, "median_abs_ohne_PE1": r(np.median(ohne_pe1), 3),
                                          "ueber_0_2_ohne_PE1": int(sum(v > 0.2 for v in ohne_pe1)), "von": len(ohne_pe1)}

# ---------------------------------------------------------------- Zugehoerigkeiten (Abgleich und Vergleich)
ERG["zugehoerigkeiten"] = {}
for ph in (1, 2):
    logn = D[ph]["logn"]
    z = D[ph]["zug26"]
    m26 = membership(X26(ph))
    abgl26 = r((m26[KONFIG] - z[KONFIG]).abs().max().max(), 10)
    m25 = D[ph]["mem25"]
    dom25 = m25[KONFIG].idxmax(axis=1)
    s25 = np.sort(m25[KONFIG].values, axis=1)
    ERG["zugehoerigkeiten"][f"P{ph}"] = {
        "abgleich_v26_neu_gerechnet_max": abgl26,
        "besetzung_v25": {k: int((dom25 == k).sum()) for k in KONFIG},
        "besetzung_v26": {k: int((z["dominant"] == k).sum()) for k in KONFIG},
        "dominant_v25_wie_gespeichert": bool((dom25 == z["dominant_v25"]).all()),
        "anteil_gewechselt": r((z["dominant"] != dom25).mean()),
        "margin_median_v25": r(np.median(s25[:, -1] - s25[:, -2])),
        "margin_unter_0_1_v25": r(((s25[:, -1] - s25[:, -2]) < 0.1).mean()),
        "margin_median_v26": r(z["margin"].median()), "margin_unter_0_1_v26": r((z["margin"] < 0.1).mean()),
        "groesse_rho_v25": {k: r(spearmanr(m25[k], logn)[0], 3) for k in KONFIG},
        "groesse_rho_v26": {k: r(spearmanr(z[k], logn)[0], 3) for k in KONFIG},
        "rho_v25_v26": {k: r(spearmanr(m25[k], z[k])[0], 3) for k in KONFIG}}

# ---------------------------------------------------------------- (4) B5 mit den Zugehoerigkeiten beider Versionen
def partiell(rx, ry, rz):
    c = np.corrcoef(np.vstack([rx, ry, rz]))
    a, b, d = c[0, 1], c[0, 2], c[1, 2]
    return float((a - b * d) / np.sqrt((1 - b ** 2) * (1 - d ** 2)))


def b5(dom1, mws1, ip1):
    d = PAARE[["phase1_topic", "g"]].copy()
    d["dom"] = d["phase1_topic"].map(dom1)
    d["mws"] = d["phase1_topic"].map(mws1)
    d["ip1"] = d["phase1_topic"].map(ip1)
    ws = d.loc[d["dom"] == "m_ws", "g"].to_numpy(float)
    lat = d.loc[d["dom"] == "m_latent", "g"].to_numpy(float)
    u = mannwhitneyu(ws, lat, alternative="greater")
    gt, lt = (ws[:, None] > lat[None, :]).sum(), (ws[:, None] < lat[None, :]).sum()
    rx, ry, rz = (rankdata(d[c].to_numpy(float)) for c in ("mws", "g", "ip1"))
    r_obs = partiell(rx, ry, rz)
    rng = np.random.default_rng(B5_SEED)
    perm = np.array([partiell(rx, rng.permutation(ry), rz) for _ in range(B5_PERM)])
    p2 = (1 + int((perm >= r_obs).sum())) / (B5_PERM + 1)
    return {"gruppen": {k: int((d["dom"] == k).sum()) for k in KONFIG},
            "g_median_je_gruppe": {k: r(d.loc[d["dom"] == k, "g"].median()) for k in KONFIG},
            "test1": {"n_ws": int(len(ws)), "n_latent": int(len(lat)), "U": r(u.statistic, 1), "p": r(u.pvalue, 6),
                      "cliffs_delta": r((gt - lt) / (len(ws) * len(lat)))},
            "test2": {"n": int(len(d)), "partielle_spearman": r(r_obs), "p": r(p2, 6)},
            "spearman_mws_g": r(spearmanr(d["mws"], d["g"])[0])}

z1 = D[1]["zug26"]
b26 = b5(z1["dominant"], z1["m_ws"], z1["wert_IP1"])
m25_1 = D[1]["mem25"]
b25 = b5(m25_1[KONFIG].idxmax(axis=1), m25_1["m_ws"], D[1]["ind25"]["growth_rate"])
ERG["b5"] = {"V2.6": b26, "v2.5": b25, "gespeichert_V2.6": {"U": BE["b5"]["test1"]["U"], "p1": BE["b5"]["test1"]["p"],
             "delta": BE["b5"]["test1"]["cliffs_delta"], "partiell": BE["b5"]["test2"]["partielle_spearman"],
             "p2": BE["b5"]["test2"]["p"]},
             "ip1_gleich_v25": r((z1["wert_IP1"] - D[1]["ind25"]["growth_rate"]).abs().max(), 10)}

# ---------------------------------------------------------------- (5) Zusatz zur Offenheit: Groessenartefakt?
def boot_ci(x, y):
    rng = np.random.default_rng(BOOT_SEED)
    bs = []
    for _ in range(BOOT):
        i = rng.integers(0, len(x), len(x))
        if np.ptp(x[i]) > 0 and np.ptp(y[i]) > 0:
            bs.append(spearmanr(x[i], y[i])[0])
    return [r(q, 3) for q in np.quantile(bs, [0.025, 0.975])]

s1, s2 = D[1]["ses26"], D[2]["ses26"]
n1 = D[1]["zug26"]["n"].astype(float)
n2 = D[2]["zug26"]["n"].astype(float)
pp = PAARE.copy()
g = pp["g"].to_numpy(float)
zus = {"innerhalb_phase_rho_ses_logn": {f"P{ph}": {c: r(spearmanr(D[ph]["ses26"][c], D[ph]["logn"])[0], 3)
                                                   for c in D[ph]["ses26"].columns} for ph in (1, 2)}}
varianten = {}
for name, f1, f2 in (
        ("wie_berichtet", s1["EO_SES_MITTEL"], s2["EO_SES_MITTEL"]),
        ("je_wurzel_n", s1["EO_SES_MITTEL"] / np.sqrt(n1), s2["EO_SES_MITTEL"] / np.sqrt(n2))):
    dlt = pp["phase2_topic"].map(f2).to_numpy(float) - pp["phase1_topic"].map(f1).to_numpy(float)
    varianten[name] = {"spearman": r(spearmanr(g, dlt)[0], 3), "ci95": boot_ci(g, dlt)}
# Residuen auf log n je Phase (lineare Regression), dann Differenz
def resid(s, logn):
    A = np.vstack([np.ones(len(logn)), logn.to_numpy(float)]).T
    b = np.linalg.lstsq(A, s.to_numpy(float), rcond=None)[0]
    return pd.Series(s.to_numpy(float) - A @ b, index=s.index)
r1, r2 = resid(s1["EO_SES_MITTEL"], D[1]["logn"]), resid(s2["EO_SES_MITTEL"], D[2]["logn"])
dlt = pp["phase2_topic"].map(r2).to_numpy(float) - pp["phase1_topic"].map(r1).to_numpy(float)
varianten["residuen_auf_logn"] = {"spearman": r(spearmanr(g, dlt)[0], 3), "ci95": boot_ci(g, dlt)}
# je Facette (wie berichtet und je Wurzel n)
facetten = {}
for c in [c for c in s1.columns if c != "EO_SES_MITTEL"]:
    d0 = pp["phase2_topic"].map(s2[c]).to_numpy(float) - pp["phase1_topic"].map(s1[c]).to_numpy(float)
    dn = pp["phase2_topic"].map(s2[c] / np.sqrt(n2)).to_numpy(float) - pp["phase1_topic"].map(s1[c] / np.sqrt(n1)).to_numpy(float)
    ok0, okn = np.isfinite(d0), np.isfinite(dn)
    facetten[c] = {"wie_berichtet": r(spearmanr(g[ok0], d0[ok0])[0], 3), "je_wurzel_n": r(spearmanr(g[okn], dn[okn])[0], 3)}
zus["varianten"] = varianten
zus["facetten"] = facetten
zus["abgleich_berichtet"] = {"spearman_gespeichert": BE["b5"]["zusatz_offenheit"]["spearman"],
                             "ci95_gespeichert": BE["b5"]["zusatz_offenheit"]["ci95"]}
ERG["zusatz_offenheit"] = zus

# ---------------------------------------------------------------- (6) Guetekriterien je Platz
def status(k, v, platz):
    if v is None or not np.isfinite(v):
        return None
    if k == "K2":
        return "gut" if v >= 0.75 else ("bedingt" if v >= 0.5 else "verfehlt")
    if k == "K4":
        return None if platz == "PE1" else ("erfuellt" if abs(v) < 0.2 else "verfehlt")
    if k == "K5":
        return None if platz == "PE1" else ("erfuellt" if v <= 0.5 else "verfehlt")
    if k == "K6":
        return "erfuellt" if abs(v) <= 0.9 else "verfehlt"

krit = []
fass = {f["platz"]: f for f in BE["b1"]["fassungen"]}
for ph in (1, 2):
    k25 = D[ph]["kenn25"].set_index("Indikator")
    for platz in PLAETZE:
        if platz in k25.index:
            z = k25.loc[platz]
            w25 = {"K2": float(z["K2_spearman_brown"]), "K4": float(z["K4_rho_logn"]), "K5": float(z["K5_null_r2"]),
                   "K6": float(z["K6_max_abs_rho"])}
        else:
            w25 = None
        w26 = fass[platz][f"werte_phase{ph}"]
        krit.append({"phase": ph, "platz": platz, "fassung_v26": fass[platz]["fassung"],
                     "v25": {k: r(v, 3) for k, v in w25.items()} if w25 else None,
                     "v26": {k: r(w26.get(k), 3) for k in ("K2", "K3", "K4", "K5", "K6")},
                     "status_v25": {k: status(k, v, platz) for k, v in w25.items()} if w25 else None,
                     "status_v26": {k: status(k, w26.get(k), platz) for k in ("K2", "K4", "K5", "K6")}})
zsf = {}
for ph in (1, 2):
    for ver in ("v25", "v26"):
        zeilen = [x for x in krit if x["phase"] == ph and x[f"status_{ver}"]]
        zsf[f"{ver} P{ph}"] = {k: {s: sum(1 for x in zeilen if x[f"status_{ver}"].get(k) == s)
                                   for s in ("gut", "bedingt", "erfuellt", "verfehlt")} for k in ("K2", "K4", "K5", "K6")}
        zsf[f"{ver} P{ph}"]["indikatoren"] = len(zeilen)
        k2 = [x[ver]["K2"] for x in zeilen if x[ver] and x[ver].get("K2") is not None]
        k4 = [abs(x[ver]["K4"]) for x in zeilen if x[ver] and x[ver].get("K4") is not None and x["platz"] != "PE1"]
        zsf[f"{ver} P{ph}"]["K2_median"] = r(np.median(k2), 3)
        zsf[f"{ver} P{ph}"]["K4_median_abs_ohne_PE1"] = r(np.median(k4), 3)
ERG["kriterien"] = {"je_platz": krit, "zusammenfassung": zsf,
                    "b1": {"repliziert": BE["b1"]["repliziert"], "von": BE["b1"]["von"],
                           "nicht_repliziert": [{"platz": f["platz"], "fassung": f["fassung"], "verfehlt": f["phase2_verfehlt"]}
                                                for f in BE["b1"]["fassungen"] if not f["repliziert"]]}}


# ---------------------------------------------------------------- (7) Multiversum, gemeinsamer Teil beider Versionen
def zug_var(X, ohne=(), lam=0.5):
    """Schicht wie membership(), mit weggelassenen Plaetzen und anderem lambda (k aendert die dominante Konfiguration nicht)."""
    Xs = X.drop(columns=[c for c in ohne if c in X.columns])
    Z = Xs.apply(klassisch_z, axis=0)
    gueltig = [c for c in Xs.columns if Xs[c].std() > MIN_SD]
    dm = pd.DataFrame({d: (Z[[c for c in gueltig if c[:2] == d]].mean(axis=1)
                           if any(c[:2] == d for c in gueltig) else pd.Series(0.0, index=X.index)) for d in DIMS})
    zd = dm.apply(robust_z, axis=0)
    ec = [c for c in ["DS1", "IP1", "IP2", "IP3"] if c not in ohne]
    zec = Xs[ec].apply(robust_z, axis=0)
    kern = zd[KERN].mean(axis=1)
    sig = lambda x: 1.0 / (1.0 + np.exp(-x))  # noqa: E731
    m = pd.DataFrame({"m_ws": sig(kern), "m_trend": sig(-kern + lam * zd["IP"]), "m_ec": sig(zec.mean(axis=1)),
                      "m_latent": sig(-zd[KERN + ["IP"]].mean(axis=1))}, index=X.index)
    return m[KONFIG].idxmax(axis=1)


def resid_alle(X, logn):
    A = np.column_stack([np.ones(len(X)), logn.to_numpy(float)])
    R = X.copy()
    for c in X.columns:
        if c == "PE1":
            continue
        y = X[c].to_numpy(float)
        R[c] = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    return R


ERG["multiversum_gemeinsam"] = {}
for ph in (1, 2):
    for ver, X in (("v2.5", X25(ph)), ("V2.6", X26(ph))):
        basis = zug_var(X)
        var = {"lambda=0.3": zug_var(X, lam=0.3), "lambda=0.7": zug_var(X, lam=0.7)}
        for c in X.columns:
            var[f"ohne {c}"] = zug_var(X, ohne=(c,))
        var["Residualisierung auf log n"] = zug_var(resid_alle(X, D[ph]["logn"]))
        dom = pd.DataFrame(var)
        ueb = {k: float((v == basis).mean()) for k, v in var.items()}
        stabil = dom.eq(basis, axis=0).all(axis=1)
        schlecht = sorted(ueb.items(), key=lambda kv: kv[1])[:3]
        ERG["multiversum_gemeinsam"][f"{ver} P{ph}"] = {
            "varianten": len(var), "anteil_topics_stabil_in_allen": r(stabil.mean()),
            "uebereinstimmung_median": r(np.median(list(ueb.values()))), "uebereinstimmung_min": r(min(ueb.values())),
            "schwaechste_varianten": [[k, r(v)] for k, v in schlecht],
            "residualisierung": r(ueb["Residualisierung auf log n"])}

# ---------------------------------------------------------------- (8) K6 im gewaehlten Satz (nicht gegen verworfene Kandidaten)
ERG["k6_im_satz"] = {}
for ph in (1, 2):
    for ver, X in (("v2.5", X25(ph)), ("V2.6", X26(ph))):
        c = X.rank().corr().to_numpy()
        np.fill_diagonal(c, 0)
        cols = list(X.columns)
        paare = [[cols[i], cols[j], r(c[i, j], 3)] for i, j in itertools.combinations(range(len(cols)), 2) if abs(c[i, j]) > 0.8]
        ERG["k6_im_satz"][f"{ver} P{ph}"] = {"max_abs": r(np.abs(c).max(), 3), "ueber_0_9": sum(1 for x in paare if abs(x[2]) > 0.9),
                                             "paare_ueber_0_8": sorted(paare, key=lambda x: -abs(x[2]))}


# ---------------------------------------------------------------- (9) Nachpruefungen nach der Zweitpruefung vom 18.10.
def resid_auf(y, Z):
    A = np.column_stack([np.ones(len(y))] + [z for z in Z])
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


def partiell_mehr(x, y, kontrollen):
    """Partielle Rangkorrelation von x und y bei Kontrolle mehrerer Groessen (Raenge, Residuen nach OLS)."""
    rx, ry = rankdata(x), rankdata(y)
    Z = [rankdata(k) for k in kontrollen]
    return float(np.corrcoef(resid_auf(rx, Z), resid_auf(ry, Z))[0, 1])


def delta_cliff(g, dom):
    ws, lat = g[dom == "m_ws"], g[dom == "m_latent"]
    if len(ws) < 2 or len(lat) < 2:
        return np.nan
    return float(((ws[:, None] > lat[None, :]).sum() - (ws[:, None] < lat[None, :]).sum()) / (len(ws) * len(lat)))


NACH = {}
# (A) B5 gegen den Groesseneffekt und als Unterschied
pa = PAARE.copy()
pa["logn1"] = np.log(pa["n1"].astype(float))
m25_1 = D[1]["mem25"]
ver = {"V2.6": (z1["dominant"], z1["m_ws"]), "v2.5": (m25_1[KONFIG].idxmax(axis=1), m25_1["m_ws"])}
gg = pa["g"].to_numpy(float)
ip1 = pa["phase1_topic"].map(z1["wert_IP1"]).to_numpy(float)
ln1 = pa["logn1"].to_numpy(float)
b5x = {"rho_g_logn1": r(spearmanr(gg, ln1)[0], 3)}
for v, (dom, mws) in ver.items():
    dv = pa["phase1_topic"].map(dom).to_numpy()
    mv_ = pa["phase1_topic"].map(mws).to_numpy(float)
    rx, ry, rz, rn = rankdata(mv_), rankdata(gg), rankdata(ip1), rankdata(ln1)
    r_ip_n = partiell_mehr(mv_, gg, [ip1, ln1])
    rng = np.random.default_rng(B5_SEED)
    perm = np.array([float(np.corrcoef(resid_auf(rx, [rz, rn]), resid_auf(rng.permutation(ry), [rz, rn]))[0, 1]) for _ in range(B5_PERM)])
    b5x[v] = {"partiell_ip1": r(partiell_mehr(mv_, gg, [ip1])), "partiell_ip1_logn1": r(r_ip_n),
              "p_ip1_logn1": r((1 + int((perm >= r_ip_n).sum())) / (B5_PERM + 1)),
              "rho_mws_logn1": r(spearmanr(mv_, ln1)[0], 3)}
rng = np.random.default_rng(BOOT_SEED)
dd, dp1, dp2 = [], [], []
dom26 = pa["phase1_topic"].map(ver["V2.6"][0]).to_numpy()
dom25 = pa["phase1_topic"].map(ver["v2.5"][0]).to_numpy()
mw26 = pa["phase1_topic"].map(ver["V2.6"][1]).to_numpy(float)
mw25 = pa["phase1_topic"].map(ver["v2.5"][1]).to_numpy(float)
for _ in range(BOOT):
    i = rng.integers(0, len(pa), len(pa))
    dd.append(delta_cliff(gg[i], dom26[i]) - delta_cliff(gg[i], dom25[i]))
    dp1.append(partiell_mehr(mw26[i], gg[i], [ip1[i]]) - partiell_mehr(mw25[i], gg[i], [ip1[i]]))
    dp2.append(partiell_mehr(mw26[i], gg[i], [ip1[i], ln1[i]]) - partiell_mehr(mw25[i], gg[i], [ip1[i], ln1[i]]))
q = lambda a: [r(x, 3) for x in np.nanquantile(np.asarray(a, float), [0.025, 0.975])]  # noqa: E731
b5x["differenz_v26_minus_v25"] = {"cliffs_delta": {"wert": r(b5n_ := (delta_cliff(gg, dom26) - delta_cliff(gg, dom25)), 3), "ci95": q(dd)},
                                  "partiell_ip1": {"wert": r(partiell_mehr(mw26, gg, [ip1]) - partiell_mehr(mw25, gg, [ip1]), 3), "ci95": q(dp1)},
                                  "partiell_ip1_logn1": {"wert": r(partiell_mehr(mw26, gg, [ip1, ln1]) - partiell_mehr(mw25, gg, [ip1, ln1]), 3), "ci95": q(dp2)},
                                  "bootstrap": BOOT, "seed": BOOT_SEED}
NACH["b5_groesse_und_differenz"] = b5x

# (B) Zusatz zur Offenheit: Eignung der Bereinigung und groessenneutrale Pruefung
zb = {"rho_ses_je_wurzel_n_mit_logn": {}}
for ph in (1, 2):
    nn = D[ph]["zug26"]["n"].astype(float)
    zb["rho_ses_je_wurzel_n_mit_logn"][f"P{ph}"] = {c: r(spearmanr(D[ph]["ses26"][c] / np.sqrt(nn), D[ph]["logn"])[0], 3)
                                                     for c in D[ph]["ses26"].columns}
roh = {}
for c in ["EO1", "EO2", "EO3", "EO4", "EO5"]:
    w1, w2 = D[1]["zug26"][f"wert_{c}"].astype(float), D[2]["zug26"][f"wert_{c}"].astype(float)
    d_roh = pa["phase2_topic"].map(w2).to_numpy(float) - pa["phase1_topic"].map(w1).to_numpy(float)
    p1r, p2r = w1.rank(pct=True), w2.rank(pct=True)
    d_rang = pa["phase2_topic"].map(p2r).to_numpy(float) - pa["phase1_topic"].map(p1r).to_numpy(float)
    roh[c] = {"rho_g_delta_roh": r(spearmanr(gg, d_roh)[0], 3), "ci95_roh": boot_ci(gg, d_roh),
              "rho_g_delta_rangprozent": r(spearmanr(gg, d_rang)[0], 3),
              "k4_p1": r(spearmanr(w1, D[1]["logn"])[0], 3), "k4_p2": r(spearmanr(w2, D[2]["logn"])[0], 3)}
def eo_z(ph, plaetze):
    X = D[ph]["zug26"][[f"wert_{c}" for c in plaetze]].astype(float)
    return X.apply(klassisch_z, axis=0).mean(axis=1)
for name, pl in (("EO_alle_fuenf", ["EO1", "EO2", "EO3", "EO4", "EO5"]), ("EO2_EO4_EO5_groessenneutral", ["EO2", "EO4", "EO5"])):
    e1z, e2z = eo_z(1, pl), eo_z(2, pl)
    d = pa["phase2_topic"].map(e2z).to_numpy(float) - pa["phase1_topic"].map(e1z).to_numpy(float)
    roh[name] = {"rho_g_delta_z": r(spearmanr(gg, d)[0], 3), "ci95": boot_ci(gg, d)}
zb["rohwerte_und_raenge"] = roh
NACH["zusatz_offenheit_nachpruefung"] = zb

# (C) Trennung der Dimensionen bei kontrollierter Groesse, mit Bootstrap ueber Topics
def dim_kennzahlen(dm, logn, partiell):
    R_ = dm.rank()
    if partiell:
        ln = rankdata(logn)
        R_ = pd.DataFrame({c: resid_auf(R_[c].to_numpy(float), [ln]) for c in dm.columns})
    c = np.corrcoef(R_.to_numpy(float), rowvar=False)
    iu = np.triu_indices_from(c, 1)
    return float(np.abs(c[iu]).mean()), float(25.0 / (5 + 2 * (c[iu] ** 2).sum()))
trennung = {}
for ph in (1, 2):
    logn = D[ph]["logn"].to_numpy(float)
    d25, d26 = dimensionen(X25(ph), None), dimensionen(X26(ph), None)
    eintrag = {}
    for part in (False, True):
        a25, e25 = dim_kennzahlen(d25, logn, part)
        a26, e26 = dim_kennzahlen(d26, logn, part)
        rng = np.random.default_rng(BOOT_SEED)
        diff = []
        for _ in range(1000):
            i = rng.integers(0, len(logn), len(logn))
            diff.append(dim_kennzahlen(d26.iloc[i].reset_index(drop=True), logn[i], part)[0]
                        - dim_kennzahlen(d25.iloc[i].reset_index(drop=True), logn[i], part)[0])
        eintrag["partiell_logn" if part else "roh"] = {"mittel_abs_v25": r(a25, 3), "mittel_abs_v26": r(a26, 3),
                                                      "eff_v25": r(e25, 2), "eff_v26": r(e26, 2),
                                                      "differenz_mittel_abs_ci95": q(diff)}
    trennung[f"P{ph}"] = eintrag
NACH["dimensionen_trennung"] = trennung

# (D) Innenkorrelation je Dimension
innen = {}
for (v, ph), (e, c) in EFA.items():
    var = e["variablen"]
    je = {}
    for d in DIMS:
        ii = [i for i, x in enumerate(var) if x[:2] == d]
        vals = [abs(c[i, j]) for i, j in itertools.combinations(ii, 2)]
        je[d] = r(np.mean(vals), 3) if vals else None
    rest = [abs(c[i, j]) for i, j in itertools.combinations(range(len(var)), 2) if var[i][:2] == var[j][:2] and var[i][:2] != "EO"]
    je["ohne_EO"] = r(np.mean(rest), 3)
    innen[f"{v} P{ph}"] = je
NACH["innenkorrelation_je_dimension"] = innen

# (E) Tucker mit vier Faktoren: zugeordnete Faktoren und ihre Leitvariablen
def leit(L, var, j):
    o = np.argsort(-np.abs(L[:, j]))[:2]
    return [f"{var[i]} {L[i, j]:+.2f}" for i in o]
tk4 = {}
for v in ("v2.5", "V2.6"):
    e1, e2 = EFA[(v, 1)][0], EFA[(v, 2)][0]
    L1, L2 = e1["loesungen"]["4"]["muster"], e2["loesungen"]["4"]["muster"]
    C = (L1.T @ L2) / np.sqrt(np.outer((L1 ** 2).sum(axis=0), (L2 ** 2).sum(axis=0)))
    zi, sp = linear_sum_assignment(-np.abs(C))
    tk4[v] = [{"p1": leit(L1, e1["variablen"], i), "p2": leit(L2, e2["variablen"], j), "kongruenz": r(abs(C[i, j]), 3)}
              for i, j in zip(zi, sp)]
NACH["tucker_vier_faktoren"] = tk4

# (F) Offenheit: Facette gegen das Mittel der uebrigen Facetten
rest_eo = {}
for ph in (1, 2):
    for v, X in (("v2.5", X25(ph)), ("V2.6", X26(ph))):
        eo = [c for c in X.columns if c.startswith("EO")]
        Z = X[eo].apply(klassisch_z, axis=0)
        rest_eo[f"{v} P{ph}"] = {c: r(spearmanr(Z[c], Z[[x for x in eo if x != c]].mean(axis=1))[0], 3) for c in eo}
NACH["offenheit_restkorrelation"] = rest_eo

# (G) Multiversum: V2.6 mit denselben 19 Varianten wie v2.5 und Bootstrap ueber Topics
mvx = {}
for ph in (1, 2):
    res = {}
    for v, X, ohne_neu in (("v2.5", X25(ph), []), ("V2.6", X26(ph), ["EO4", "EO5"])):
        basis = zug_var(X)
        var = {"lambda=0.3": zug_var(X, lam=0.3), "lambda=0.7": zug_var(X, lam=0.7)}
        for c in X.columns:
            if c not in ohne_neu:
                var[f"ohne {c}"] = zug_var(X, ohne=(c,))
        var["Residualisierung auf log n"] = zug_var(resid_alle(X, D[ph]["logn"]))
        dom = pd.DataFrame(var)
        res[v] = {"stabil": dom.eq(basis, axis=0).all(axis=1).to_numpy(), "resid": (var["Residualisierung auf log n"] == basis).to_numpy(),
                  "varianten": len(var)}
    rng = np.random.default_rng(BOOT_SEED)
    n = len(res["v2.5"]["stabil"])
    ds, dr = [], []
    for _ in range(2000):
        i = rng.integers(0, n, n)
        ds.append(res["V2.6"]["stabil"][i].mean() - res["v2.5"]["stabil"][i].mean())
        dr.append(res["V2.6"]["resid"][i].mean() - res["v2.5"]["resid"][i].mean())
    mvx[f"P{ph}"] = {"varianten": {v: res[v]["varianten"] for v in res},
                     "stabil_v25": r(res["v2.5"]["stabil"].mean(), 4), "stabil_v26_19": r(res["V2.6"]["stabil"].mean(), 4),
                     "differenz_stabil_ci95": q(ds),
                     "resid_v25": r(res["v2.5"]["resid"].mean(), 4), "resid_v26": r(res["V2.6"]["resid"].mean(), 4),
                     "differenz_resid_ci95": q(dr)}
NACH["multiversum_19_gegen_19"] = mvx

# (H) Offenheit gegen Wirkung ohne IP3
eoip = {}
for ph in (1, 2):
    for v, X in (("v2.5", X25(ph)), ("V2.6", X26(ph))):
        dm = dimensionen(X, None)
        Z = X.apply(klassisch_z, axis=0)
        ip_ohne = Z[["IP1", "IP2"]].mean(axis=1)
        eoip[f"{v} P{ph}"] = {"eo_ip": r(spearmanr(dm["EO"], dm["IP"])[0], 3), "eo_ip_ohne_ip3": r(spearmanr(dm["EO"], ip_ohne)[0], 3),
                              "eo_ip3": r(spearmanr(dm["EO"], Z["IP3"])[0], 3)}
NACH["offenheit_wirkung"] = eoip

# (I) B1-Gegenstueck fuer v2.5 (K2, K4, K5; K2 bedingt gilt als erfuellt; PE1 ohne K4 und K5)
def erfuellt(k, v, platz):
    if v is None:
        return None
    if k == "K2":
        return v >= 0.5
    if platz == "PE1":
        return None
    return abs(v) < 0.2 if k == "K4" else v <= 0.5
b1v = {}
for v, schl in (("v2.5", "v25"), ("V2.6", "v26")):
    rep, ges, fehl = 0, 0, []
    for platz in PLAETZE:
        z1_, z2_ = [x for x in krit if x["platz"] == platz and x["phase"] == 1], [x for x in krit if x["platz"] == platz and x["phase"] == 2]
        if not z1_ or not z1_[0][schl]:
            continue
        ges += 1
        ok = True
        for k in ("K2", "K4", "K5"):
            a, b = erfuellt(k, z1_[0][schl].get(k), platz), erfuellt(k, z2_[0][schl].get(k), platz)
            if a and not b:
                ok = False
                fehl.append(f"{platz} {k}")
        rep += int(ok)
    b1v[v] = {"repliziert": rep, "von": ges, "verfehlt": fehl}
NACH["b1_analog_ohne_k3"] = b1v
ERG["nachpruefung"] = NACH


def jsonfest(o):
    if isinstance(o, dict):
        return {str(k): jsonfest(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [jsonfest(v) for v in o]
    if isinstance(o, np.ndarray):
        return [jsonfest(v) for v in o.tolist()]
    if isinstance(o, (np.floating,)):
        return r(o)
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o

ERG = jsonfest(ERG)
(OUT / "bilanz_ergebnis.json").write_text(json.dumps(ERG, ensure_ascii=False, indent=1), encoding="utf-8")
print("geschrieben", OUT / "bilanz_ergebnis.json")
