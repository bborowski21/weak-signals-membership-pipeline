#!/usr/bin/env python3
"""Lauf 1 des Pruefprogramms (V2.6, Validierungsrahmen (d), Pruefungen (3), (4) und (5)), Laufkennung L1-20261020.

Vorabfestlegung: Analysen/V2.6/Pruefprogramm/Vorabfestlegung_Lauf1.md (SHA-256 95279c57ddc5a591), im Protokoll vor
jeder Rechnung eingetragen (Eintrag vom 20.10.2026 zu Lauf 1). Aendert nichts an V2.6.

  (3) Effektive Gewichte (linearer Haupteffekt nach Paruolo et al. 2013), Korrelation jeder Fassung mit ihrer Dimension
      und mit dem Rest der Dimension, Varianzanteil, Redundanz innerhalb der Dimension und Groessenbezug (Spearman mit
      log n), je Phase mit Bootstrap-Intervallen (2.000 Ziehungen ueber Topics, Seed 7).
  (4) Mehrwert der Konfigurationsschicht: k naechste Nachbarn mit Auslassen des Topics (k = round(sqrt(N))) aus je
      einem Dimensionswert und aus log n mit IP1; Trefferquote, Cohens kappa, Anteile nicht getroffener Topics.
  (5) Neuzaehlung von Teil C nach (k): Kontrolle gegen struktur_ergebnis.json (19.10.); Z1 Ereignisse je geordnetem
      Dimensionspaar; Z2 Kalibrierung per Bollen-Stine-Bootstrap unter dem fest gleich gewichteten Kompositmodell
      (2.000 Ziehungen, Seed 11); Z3 Profiltest T = Delta(x, l) r(D_j, D_k) - Delta(x, k) r(D_j, D_l) mit den
      Ziehungen von Teil C (Seed 7); Z4 Rangtransformation an schwachen Naehten (|r(D_j, D_k)| < 0,2 in einer Phase).
Vor jeder Rechnung: Pruefung beider Phasen, Abgleich der Grundfassung mit den gespeicherten Zugehoerigkeiten und die
Kontrolle von Teil C; jede Verletzung bricht ab, bevor (3) bis (5) gerechnet werden.

Liest zugehoerigkeiten.csv beider Phasen und struktur_ergebnis.json; jeder Lesezugriff steht vorher mit Laufkennung im
Zugriffsprotokoll der explorativen Auswertungen. Ausgabe output_v26_explorativ/lauf1/lauf1_ergebnis.json, nur
Kennzahlen, keine Werte je Topic; eine vorhandene Ausgabe wird nicht ueberschrieben.

Aufruf: python3 lauf1_v26.py rechnen   (auf Bens Mac, einmal)
        python3 lauf1_v26.py test      (synthetische Daten, liest und schreibt nichts im Projekt)
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import struktur_v26 as st  # noqa: E402  (Schicht, Pruefungen und Teil C wie am 19.10.)

SKRIPT = "v26_explorativ/lauf1_v26.py"
LAUF = "L1-20261020"
VORAB = "Analysen/V2.6/Pruefprogramm/Vorabfestlegung_Lauf1.md"
VORAB_SHA16 = "95279c57ddc5a591"
PLAETZE, DIMS, KONFIG, V26 = st.PLAETZE, st.DIMS, st.KONFIG, st.V26
BOOT, BOOT_SEED = 2000, 7
BS_N, BS_SEED = 2000, 11
ANTEIL_ENDLICH = 0.99
# (3)
R_TRAEGT, R_DOMINANT, R_NEGATIV = 0.3, 0.95, -0.3
G_UEBER, G_UNTER = 2.0, 0.5
REDUNDANT = 0.92
GROESSE = 0.2
EINGESCHRAENKT = ["EO3", "PE2", "DS1", "DS2", "DI1", "DI2"]
# (4)
KAPPA_ERHEBLICH, KAPPA_VOLL = 0.61, 0.81
QUELLE_GW = "Groesse_und_Wachstum"
# (5)
DELTA = 0.20
PARTNER_MIN = 0.3
SCHWACHE_NAHT = 0.2
EIGENWERT_MIN = 1e-10
H0_TOLERANZ = 1e-8               # Delta unter H0 in der vollen Stichprobe muss bis auf Rundung 0 sein

r = st.r
abbruch = st.abbruch


def ci(lo, hi):
    return [r(lo), r(hi)]


def zstd(A):
    """Klassische z-Werte je Spalte (Standardabweichung mit n); eine konstante Spalte wird 0."""
    A = np.asarray(A, float)
    sd = A.std(axis=0)
    return np.where(sd > 0, (A - A.mean(axis=0)) / np.where(sd > 0, sd, 1.0), 0.0)


def spearman(a, b):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        with np.errstate(invalid="ignore", divide="ignore"):
            return st.spearman(a, b)


# ---------------------------------------------------------------- (3) effektive Gewichte
def kennzahlen_3(Xa, ln, gidx, konst=None):
    """Alle Kennzahlen von (3) fuer eine Stichprobe als Woerterbuch {(Gegenstand, Kennzahl): Wert}."""
    Z, dm = st.z_und_dim(Xa, gidx, konst)
    w = {}
    for jd, d in enumerate(DIMS):
        cols = gidx[d]
        m = len(cols)
        Dj = dm[:, jd]
        varD = float(Dj.var())
        S = {}
        for c in cols:
            zx = Z[:, c]
            p = PLAETZE[c]
            re_ = st.pearson(zx, Dj)
            rest = [q for q in cols if q != c]
            w[(p, "r_eigen")] = re_
            w[(p, "r_rest")] = st.pearson(zx, Z[:, rest].mean(axis=1)) if rest else np.nan
            w[(p, "b")] = float(((zx - zx.mean()) * (Dj - Dj.mean())).mean() / (m * varD)) if varD > 0 else np.nan
            S[p] = re_ ** 2
        summe = float(np.sum(list(S.values())))
        for p, s in S.items():
            w[(p, "S")] = s
            w[(p, "S_norm")] = s / summe if summe > 0 else np.nan
            w[(p, "g")] = s / summe * m if summe > 0 else np.nan
        for a, b in itertools.combinations(cols, 2):
            w[(f"{PLAETZE[a]}-{PLAETZE[b]}", "r_paar")] = st.pearson(Z[:, a], Z[:, b])
        w[(d, "rho_groesse_dimension")] = spearman(Dj, ln)
    for c in sorted(set(sum(gidx.values(), []))):
        w[(PLAETZE[c], "rho_groesse")] = spearman(Xa[:, c], ln)
    return w


def pruefung_3(X, gueltig, logn, boot):
    Xa0 = X[PLAETZE].to_numpy(float)
    ln = np.asarray(logn, float)
    gidx = st.spalten(gueltig)
    with np.errstate(invalid="ignore", divide="ignore"):
        voll = kennzahlen_3(Xa0, ln, gidx)
        keys = list(voll)
        rng = np.random.default_rng(BOOT_SEED)
        B = np.empty((boot, len(keys)))
        for t in range(boot):
            i = rng.integers(0, len(Xa0), len(Xa0))
            Xr = Xa0[i]
            konst = Xr.max(axis=0) == Xr.min(axis=0)
            wz = kennzahlen_3(Xr, ln[i], gidx, konst)
            B[t] = [wz.get(k, np.nan) for k in keys]
    lo, hi, fin = st.intervall(B)
    out = {"fassungen": {}, "paare": {}, "dimensionen": {}}
    for n_, (g, kz) in enumerate(keys):
        v = voll[(g, kz)]
        eintrag = {"wert": r(v), "ci95": ci(lo[n_], hi[n_]), "bestimmbar": bool(np.isfinite(v) and fin[n_] >= ANTEIL_ENDLICH)}
        if kz == "r_paar":
            out["paare"][g] = eintrag
        elif kz == "rho_groesse_dimension":
            out["dimensionen"][g] = eintrag
        else:
            out["fassungen"].setdefault(g, {"dimension": st.eigene_dim(g), "m": len(gidx[st.eigene_dim(g)]),
                                            "eingeschraenkt": g in EINGESCHRAENKT})[kz] = eintrag
    return out


def wert(e, k):
    v = e.get(k, {}).get("wert")
    return None if v is None else float(v)


def klasse_fassung(r1, r2, rr1, rr2):
    rs = (r1, r2)
    if any(v is None for v in rs + (rr1, rr2)):
        return "nicht bestimmbar"
    if any(v < R_NEGATIV for v in rs):
        return "negativ"
    if any(v > R_DOMINANT for v in rs):
        return "dominierend"
    if all(R_TRAEGT <= v <= R_DOMINANT for v in rs) and rr1 >= 0 and rr2 >= 0:
        return "traegt"
    if all(R_NEGATIV <= v < R_TRAEGT for v in rs):
        return "schwach"
    return "uneinheitlich"


def wert_b(e, k):
    """Wert fuer die Lesart: None, wenn die Kennzahl nicht bestimmbar ist (weniger als 99 % endliche Ziehungen)."""
    x = e.get(k, {})
    return None if x.get("wert") is None or not x.get("bestimmbar", False) else float(x["wert"])


def lage_g(g):
    return None if g is None else "ueber" if g >= G_UEBER else "unter" if g <= G_UNTER else "im"


def lesart_3(P3):
    je = {}
    for p in PLAETZE:
        in1, in2 = p in P3[1]["fassungen"], p in P3[2]["fassungen"]
        if not (in1 and in2):
            if in1 or in2:
                je[p] = {"klasse": "nicht bestimmbar", "gewicht": "nicht bestimmbar",
                         "grund": f"nur in Phase {1 if in1 else 2} gueltig"}
            continue
        a, b = P3[1]["fassungen"][p], P3[2]["fassungen"][p]
        g1, g2 = wert(a, "g"), wert(b, "g")
        l1, l2 = lage_g(wert_b(a, "g")), lage_g(wert_b(b, "g"))
        gewicht = ("nicht bestimmbar" if None in (l1, l2) else "uebergewichtet" if l1 == l2 == "ueber" else
                   "untergewichtet" if l1 == l2 == "unter" else "ausserhalb, wechselnd" if "im" not in (l1, l2)
                   else "im Rahmen")
        je[p] = {"klasse": klasse_fassung(wert_b(a, "r_eigen"), wert_b(b, "r_eigen"), wert_b(a, "r_rest"),
                                          wert_b(b, "r_rest")),
                 "gewicht": gewicht, "g": [r(g1, 3), r(g2, 3)],
                 "r_eigen": [r(wert(a, "r_eigen"), 3), r(wert(b, "r_eigen"), 3)],
                 "r_rest": [r(wert(a, "r_rest"), 3), r(wert(b, "r_rest"), 3)],
                 "gegenlaeufig_zum_rest": [None if wert_b(e_, "r_rest") is None else bool(wert_b(e_, "r_rest") < 0)
                                           for e_ in (a, b)]}
    redundant = sorted({g for ph in (1, 2) for g, e in P3[ph]["paare"].items()
                        if e["wert"] is not None and e["wert"] >= REDUNDANT})
    groesse = {}
    for p in PLAETZE:
        e2 = P3[2]["fassungen"].get(p, {}).get("rho_groesse")
        e1 = P3[1]["fassungen"].get(p, {}).get("rho_groesse")
        if e2 and e2["wert"] is not None and abs(e2["wert"]) >= GROESSE:
            groesse[p] = {"phase2": e2["wert"], "ci95_phase2": e2["ci95"], "phase1": None if not e1 else e1["wert"],
                          "eingeschraenkt": p in EINGESCHRAENKT, "groesse_gewollt": p == "PE1",
                          "bestimmbar_phase2": e2["bestimmbar"]}
    abweichend = {p: v for p, v in je.items() if v["klasse"] != "traegt" or v["gewicht"] != "im Rahmen"}
    return {"je_fassung": je, "gesamt": "Gewichte im Rahmen" if not abweichend else "abweichende Fassungen",
            "abweichend": sorted(abweichend), "redundante_paare": redundant,
            "groessenabhaengig_phase2": groesse,
            "eingeschraenkt_aber_groessenneutral_phase2": sorted(
                p for p in EINGESCHRAENKT if p in P3[2]["fassungen"] and P3[2]["fassungen"][p]["rho_groesse"]["wert"] is not None
                and abs(P3[2]["fassungen"][p]["rho_groesse"]["wert"]) < GROESSE)}


# ---------------------------------------------------------------- (4) Mehrwert der Konfigurationsschicht
def knn_loo(P, y, k):
    """k naechste Nachbarn mit Auslassen des Topics selbst; euklidischer Abstand; bei gleichem Abstand entscheidet die
    Reihenfolge der Topics; Mehrheit, bei Gleichstand kleinerer mittlerer Abstand der Nachbarn, dann Reihenfolge KONFIG."""
    P = np.asarray(P, float)
    if P.ndim == 1:
        P = P[:, None]
    N = len(P)
    D = np.sqrt(((P[:, None, :] - P[None, :, :]) ** 2).sum(axis=2))
    idx = np.arange(N)
    pred = np.empty(N, dtype=int)
    for t in range(N):
        d = np.round(D[t], 12)
        d[t] = np.inf
        nb = np.lexsort((idx, d))[:k]
        yy = y[nb]
        cnt = np.bincount(yy, minlength=len(KONFIG))
        cand = np.flatnonzero(cnt == cnt.max())
        if len(cand) > 1:
            md = np.round(np.array([d[nb][yy == c].mean() for c in cand]), 10)
            cand = cand[md == md.min()]
        pred[t] = int(cand.min())
    return pred


def kappa(y, p, K=len(KONFIG)):
    po = float((y == p).mean())
    pe = float(sum((y == c).mean() * (p == c).mean() for c in range(K)))
    return (po - pe) / (1.0 - pe) if pe < 1 else float("nan")


def pruefung_4(X, gueltig, logn, dominant):
    Xa = X[PLAETZE].to_numpy(float)
    Z, dm = st.z_und_dim(Xa, st.spalten(gueltig))
    y = np.array([KONFIG.index(c) for c in dominant])
    N = len(y)
    k = int(round(np.sqrt(N)))
    quellen = {d: zstd(dm[:, [j]]) for j, d in enumerate(DIMS)}
    quellen[QUELLE_GW] = zstd(np.column_stack([np.asarray(logn, float), X["IP1"].to_numpy(float)]))
    ref = zstd(np.column_stack([dm] + [Z[:, PLAETZE.index(p)] for p in st.EC]))
    treffer = {}
    out = {"topics": N, "k": k, "anteile_konfiguration": {c: r((y == i).mean()) for i, c in enumerate(KONFIG)},
           "basis_haeufigste": r(np.bincount(y, minlength=len(KONFIG)).max() / N), "quellen": {}}
    for q, P in quellen.items():
        pr = knn_loo(P, y, k)
        treffer[q] = pr == y
        out["quellen"][q] = {"trefferquote": r(treffer[q].mean()), "kappa": r(kappa(y, pr))}
    pr = knn_loo(ref, y, k)
    out["referenz_alle_eingaben"] = {"trefferquote": r((pr == y).mean()), "kappa": r(kappa(y, pr))}
    dim_any = np.any([treffer[d] for d in DIMS], axis=0)
    out["anteil_von_keiner_dimension_getroffen"] = r((~dim_any).mean())
    out["anteil_von_groesse_und_wachstum_nicht_getroffen"] = r((~treffer[QUELLE_GW]).mean())
    out["anteil_von_keiner_quelle_getroffen"] = r((~(dim_any | treffer[QUELLE_GW])).mean())
    return out


def lesart_4(P4):
    quellen = list(DIMS) + [QUELLE_GW]
    k = {q: [P4[ph]["quellen"][q]["kappa"] for ph in (1, 2)] for q in quellen}
    voll = [q for q, v in k.items() if all(x is not None and x >= KAPPA_VOLL for x in v)]
    erheblich = sorted(q for q, v in k.items() if any(x is not None and x >= KAPPA_ERHEBLICH for x in v))
    if voll:
        les = "nicht gestuetzt"
    elif all(all(x is not None and x < KAPPA_ERHEBLICH for x in v) for v in k.values()):
        les = "Mehrwert gestuetzt"
    else:
        les = "teilweise gestuetzt"
    return {"lesart": les, "kappa_je_quelle": k, "quellen_ab_0_61": erheblich, "quellen_ab_0_81_in_beiden": voll}


# ---------------------------------------------------------------- (5) Neuzaehlung von Teil C
def teil_c_ziehungen(X, gueltig, boot, rang=False):
    """Teil C (roh) wie st.teil_c mit denselben Ziehungen (Seed 7), mit Rueckgabe aller Ziehungen. rang=True ersetzt die
    Werte jeder Fassung je Stichprobe durch mittlere Raenge (Z4); die Konstanz wird an den Rohwerten bestimmt."""
    gidx = st.spalten(gueltig)
    gcols = [PLAETZE.index(p) for p in gueltig]
    own = np.array([DIMS.index(st.eigene_dim(p)) for p in gueltig])
    Xa0 = X[PLAETZE].to_numpy(float)
    konst0 = Xa0.max(axis=0) == Xa0.min(axis=0)
    T0 = rankdata(Xa0, axis=0) if rang else Xa0
    robs, rerw, dlt, rjk = st.c_deltas(T0, gidx, gcols, own, konst0)
    rng = np.random.default_rng(BOOT_SEED)
    bd = np.empty((boot,) + dlt.shape)
    br = np.empty((boot,) + dlt.shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in range(boot):
            i = rng.integers(0, len(Xa0), len(Xa0))
            Xr = Xa0[i]
            konst = Xr.max(axis=0) == Xr.min(axis=0)
            _, _, d_, rj_ = st.c_deltas(rankdata(Xr, axis=0) if rang else Xr, gidx, gcols, own, konst)
            bd[t], br[t] = d_, rj_
    lo, hi, fin = st.intervall(bd)
    return {"gueltig": list(gueltig), "own": own, "robs": robs, "rerw": rerw, "dlt": dlt, "rjk": rjk, "bd": bd, "br": br,
            "lo": lo, "hi": hi, "fin": fin}


def zelle(C, p, k):
    ip, kk = C["gueltig"].index(p), DIMS.index(k)
    d = float(C["dlt"][ip, kk])
    lo, hi, fin = float(C["lo"][ip, kk]), float(C["hi"][ip, kk]), float(C["fin"][ip, kk])
    bestimmbar = bool(np.isfinite(d) and fin >= ANTEIL_ENDLICH)
    return {"ip": ip, "kk": kk, "delta": d, "lo": lo, "hi": hi, "bestimmbar": bestimmbar,
            "abweichung": bool(bestimmbar and abs(d) >= DELTA and (lo > 0 or hi < 0))}


def kontrolle_c(C, gespeichert, ph):
    """Vergleicht die neu gerechneten Zellen von Teil C (roh) mit struktur_ergebnis.json; jede Abweichung bricht ab."""
    zeilen = gespeichert["phasen"][str(ph)]["C"]["roh"]["zeilen"]
    if len(zeilen) != len(C["gueltig"]) * (len(DIMS) - 1):
        abbruch(f"Phase {ph}: Zahl der Zellen von Teil C weicht ab")
    for z in zeilen:
        p, k = z["fassung"], z["fremde"]
        if p not in C["gueltig"]:
            abbruch(f"Phase {ph}: {p} nicht gueltig")
        ip, kk = C["gueltig"].index(p), DIMS.index(k)
        neu = {"delta": r(C["dlt"][ip, kk]), "ci95": ci(C["lo"][ip, kk], C["hi"][ip, kk]),
               "r_dimensionen": r(C["rjk"][ip, kk]), "r_beobachtet": r(C["robs"][ip, kk]),
               "r_erwartet": r(C["rerw"][ip, kk]), "abweichung": zelle(C, p, k)["abweichung"]}
        for key, v in neu.items():
            if z[key] != v:
                abbruch(f"Phase {ph}: Teil C weicht bei {p} mit {k} in {key} ab ({z[key]} gegen {v})")
    return {"zellen": len(zeilen), "gleich": True}


def bollen_stine(X, gueltig, n_ziehungen, seed):
    """Z2: 95-%-Quantil des groessten |Delta| unter dem fest gleich gewichteten Kompositmodell (Bollen-Stine)."""
    gidx = st.spalten(gueltig)
    gcols = [PLAETZE.index(p) for p in gueltig]
    own = np.array([DIMS.index(st.eigene_dim(p)) for p in gueltig])
    Z = zstd(X[gueltig].to_numpy(float))
    S = np.corrcoef(Z, rowvar=False)
    bl = {d: [gueltig.index(p) for p in V26[d] if p in gueltig] for d in DIMS}
    lam, s11 = {}, {}
    for d, ix in bl.items():
        Sjj = S[np.ix_(ix, ix)]
        s11[d] = float(Sjj.sum())
        lam[d] = Sjj.sum(axis=1) / np.sqrt(s11[d])
    S0 = S.copy()
    for a, b in itertools.permutations(DIMS, 2):
        rho = float(S[np.ix_(bl[a], bl[b])].sum()) / np.sqrt(s11[a] * s11[b])
        S0[np.ix_(bl[a], bl[b])] = rho * np.outer(lam[a], lam[b])
    w0, V0 = np.linalg.eigh(S0)
    if w0.min() <= EIGENWERT_MIN:
        return {"bestimmbar": False, "kleinster_eigenwert": r(w0.min(), 12)}
    ws, Vs = np.linalg.eigh(S)
    if ws.min() <= EIGENWERT_MIN:
        return {"bestimmbar": False, "kleinster_eigenwert_S": r(ws.min(), 12)}
    S_mh = Vs @ np.diag(ws ** -0.5) @ Vs.T
    S0_h = V0 @ np.diag(w0 ** 0.5) @ V0.T
    Y = Z @ S_mh @ S0_h
    Yv = np.zeros((len(Y), len(PLAETZE)))
    Yv[:, gcols] = Y
    maske = np.ones((len(gcols), len(DIMS)), bool)
    maske[np.arange(len(gcols)), own] = False
    d0 = st.c_deltas(Yv, gidx, gcols, own)[2]
    rng = np.random.default_rng(seed)
    maxima = np.empty(n_ziehungen)
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in range(n_ziehungen):
            i = rng.integers(0, len(Yv), len(Yv))
            Yr = Yv[i]
            konst = Yr.max(axis=0) == Yr.min(axis=0)
            dl = st.c_deltas(Yr, gidx, gcols, own, konst)[2]
            maxima[t] = np.nanmax(np.abs(dl[maske]))
    h0 = float(np.nanmax(np.abs(d0[maske])))
    if not h0 <= H0_TOLERANZ:
        return {"bestimmbar": False, "grund": "Delta unter H0 in der vollen Stichprobe nicht 0",
                "max_abs_delta_unter_h0_voll": h0}
    return {"bestimmbar": True, "q95": float(np.quantile(maxima, 0.95)), "median_max": float(np.median(maxima)),
            "max_abs_delta_unter_h0_voll": h0, "kleinster_eigenwert": float(w0.min())}


def r_dim(C, a, b):
    """r(D_a, D_b) aus einer Teil-C-Rechnung: Zeile einer gueltigen Fassung der Dimension a."""
    ip = next(i for i, p in enumerate(C["gueltig"]) if st.eigene_dim(p) == a)
    return float(C["rjk"][ip, DIMS.index(b)])


def profil_t(C, ip, j, k, l):
    """Z3: T = Delta(x, l) r(D_j, D_k) - Delta(x, k) r(D_j, D_l) in der vollen Stichprobe und in den Ziehungen."""
    jk, jl = DIMS.index(k), DIMS.index(l)
    t0 = C["dlt"][ip, jl] * C["rjk"][ip, jk] - C["dlt"][ip, jk] * C["rjk"][ip, jl]
    tb = C["bd"][:, ip, jl] * C["br"][:, ip, jk] - C["bd"][:, ip, jk] * C["br"][:, ip, jl]
    lo, hi, fin = st.intervall(tb[:, None])
    return float(t0), float(lo[0]), float(hi[0]), float(fin[0])


def pruefung_5(Cs, BS, Rs=None):
    """Cs: {Phase: Teil C roh mit Ziehungen}; BS: {Phase: Z2}; Rs: {Phase: Teil C auf Raengen} fuer Z4 (bei Bedarf)."""
    ereignisse, zellen_16 = [], 0
    for j in DIMS:
        for k in DIMS:
            if j == k:
                continue
            zaehlend = []
            for p in V26[j]:
                if not all(p in Cs[ph]["gueltig"] for ph in (1, 2)):
                    continue
                z1, z2 = zelle(Cs[1], p, k), zelle(Cs[2], p, k)
                if z1["abweichung"] and z2["abweichung"] and np.sign(z1["delta"]) == np.sign(z2["delta"]):
                    zaehlend.append((p, (abs(z1["delta"]) + abs(z2["delta"])) / 2.0))
            zellen_16 += len(zaehlend)
            if not zaehlend:
                continue
            x = max(zaehlend, key=lambda a: a[1])[0]
            vz = float(np.sign(zelle(Cs[1], x, k)["delta"]))
            e = {"paar": f"{j} mit {k}", "eigene": j, "fremde": k, "traeger": x,
                 "zaehlende_fassungen": [a[0] for a in zaehlend], "je_phase": {}, "geschwister": {}}
            for ph in (1, 2):
                C = Cs[ph]
                zx = zelle(C, x, k)
                ip = zx["ip"]
                rjk = float(C["rjk"][ip, DIMS.index(k)])
                rxj = float(C["robs"][ip, DIMS.index(j)])
                rxk = float(C["robs"][ip, DIMS.index(k)])
                partner = [(l, abs(float(C["rjk"][ip, DIMS.index(l)]))) for l in DIMS if l not in (j, k)]
                partner = [a for a in partner if a[1] >= PARTNER_MIN]
                eph = {"r_dimensionen": r(rjk), "delta": r(zx["delta"]), "ci95": ci(zx["lo"], zx["hi"]),
                       "quotient": r(zx["delta"] / rjk) if rjk != 0 else None,
                       "partialform": r(zx["delta"] / np.sqrt((1 - rxj ** 2) * (1 - rjk ** 2))),
                       "r_x_eigene": r(rxj), "r_x_fremde": r(rxk), "fremd_enger": bool(abs(rxk) > abs(rxj))}
                bs = BS[ph]
                eph["ueber_q95"] = bool(bs.get("bestimmbar") and abs(zx["delta"]) > bs["q95"])
                if partner:
                    l = max(partner, key=lambda a: a[1])[0]
                    t0, lo, hi, fin = profil_t(C, ip, j, k, l)
                    rjl = float(C["rjk"][ip, DIMS.index(l)])
                    eph["profiltest"] = {"partner": l, "r_partner": r(rjl), "T": r(t0),
                                         "ci95": ci(lo, hi), "anteil_endlich": r(fin, 4),
                                         "klasse": ("nicht bestimmbar" if fin < ANTEIL_ENDLICH else
                                                    "Gewichtsmuster" if lo <= 0 <= hi else "spezifischer Querbezug"),
                                         # nur berichtet: Trennschaerfe r_jl - r_jk * r_kl (bei einer reinen
                                         # Querladung auf k ist T = -b * Trennschaerfe)
                                         "trennschaerfe": r(rjl - rjk * r_dim(C, k, l))}
                else:
                    eph["profiltest"] = {"partner": None, "klasse": "kein Partner"}
                e["je_phase"][str(ph)] = eph
            for y in V26[j]:
                if y == x or not all(y in Cs[ph]["gueltig"] for ph in (1, 2)):
                    continue
                dy = [zelle(Cs[ph], y, k)["delta"] for ph in (1, 2)]
                e["geschwister"][y] = {"delta": [r(v) for v in dy],
                                       "spiegel": bool(all(np.sign(v) == -vz and v != 0 for v in dy))}
            k1, k2 = (e["je_phase"][str(ph)]["profiltest"]["klasse"] for ph in (1, 2))
            e["z2_kalibriert"] = (bool(e["je_phase"]["1"]["ueber_q95"] and e["je_phase"]["2"]["ueber_q95"])
                                  if all(BS[ph].get("bestimmbar") for ph in (1, 2)) else None)
            e["z3"] = k1 if k1 == k2 and k1 in ("Gewichtsmuster", "spezifischer Querbezug") else "nicht entscheidbar"
            e["hinweis_fehlzuordnung"] = bool(e["je_phase"]["1"]["fremd_enger"] and e["je_phase"]["2"]["fremd_enger"])
            schwach = any(abs(float(Cs[ph]["rjk"][zelle(Cs[ph], x, k)["ip"], DIMS.index(k)])) < SCHWACHE_NAHT for ph in (1, 2))
            e["schwache_naht"] = schwach
            if schwach:
                if Rs is None:
                    abbruch("Z4 braucht die Rangrechnung")
                bleibt = True
                rang_ph = {}
                for ph in (1, 2):
                    zr = zelle(Rs[ph], x, k)
                    rang_ph[str(ph)] = {"delta": r(zr["delta"]), "ci95": ci(zr["lo"], zr["hi"])}
                    if not (zr["abweichung"] and np.sign(zr["delta"]) == vz):
                        bleibt = False
                zr_ = [(p, (abs(zelle(Rs[1], p, k)["delta"]) + abs(zelle(Rs[2], p, k)["delta"])) / 2.0) for p in V26[j]
                       if all(p in Rs[ph]["gueltig"] for ph in (1, 2))
                       and all(zelle(Rs[ph], p, k)["abweichung"] for ph in (1, 2))
                       and np.sign(zelle(Rs[1], p, k)["delta"]) == np.sign(zelle(Rs[2], p, k)["delta"])]
                e["z4"] = {"raenge": rang_ph, "klasse": "spezifisch" if bleibt else "Artefakt der Verteilung",
                           "traeger_unter_raengen": max(zr_, key=lambda a: a[1])[0] if zr_ else None}
                e["klasse"] = e["z4"]["klasse"]
            else:
                e["z4"] = None
                e["klasse"] = e["z3"]
            if Rs is not None:  # nur berichtet: Rangpruefung fuer jedes Ereignis, aendert die Klasse nicht
                rr = [zelle(Rs[ph], x, k) for ph in (1, 2)]
                e["raenge_berichtet"] = {"delta": [r(z_["delta"]) for z_ in rr],
                                         "bleibt": bool(all(z_["abweichung"] and np.sign(z_["delta"]) == vz for z_ in rr))}
            ereignisse.append(e)
    gm_bloecke = sorted({e["eigene"] for e in ereignisse if e["klasse"] == "Gewichtsmuster"})
    zaehlung = {"zaehlende_zellen_wie_19_10": zellen_16, "ereignisse": len(ereignisse),
                "kalibrierte_ereignisse": sum(1 for e in ereignisse if e["z2_kalibriert"] is True),
                "kalibrierung_nicht_bestimmbar": sum(1 for e in ereignisse if e["z2_kalibriert"] is None),
                "gewichtsmuster_bloecke": gm_bloecke,
                "spezifische_querbezuege": [e["paar"] for e in ereignisse if e["klasse"] in ("spezifischer Querbezug", "spezifisch")],
                "nicht_entscheidbar": [e["paar"] for e in ereignisse if e["klasse"] == "nicht entscheidbar"],
                "artefakte": [e["paar"] for e in ereignisse if e["klasse"] == "Artefakt der Verteilung"],
                "hinweise_fehlzuordnung": [e["paar"] for e in ereignisse if e["hinweis_fehlzuordnung"]]}
    zaehlung["ursachen_je_kategorie"] = {"gewichtsmuster_bloecke": len(gm_bloecke),
                                         "spezifische_querbezuege": len(zaehlung["spezifische_querbezuege"]),
                                         "nicht_entscheidbar": len(zaehlung["nicht_entscheidbar"]),
                                         "artefakte": len(zaehlung["artefakte"])}
    zaehlung["ursachen"] = sum(zaehlung["ursachen_je_kategorie"].values())
    paare = {}
    for j in DIMS:
        for k in DIMS:
            if j != k:
                rr = []
                for ph in (1, 2):
                    ip = next(i for i, p in enumerate(Cs[ph]["gueltig"]) if st.eigene_dim(p) == j)
                    rr.append(r(Cs[ph]["rjk"][ip, DIMS.index(k)]))
                paare[f"{j} mit {k}"] = {"r_dimensionen": rr, "ereignis": any(e["paar"] == f"{j} mit {k}" for e in ereignisse)}
    return {"ereignisse": ereignisse, "zaehlung": zaehlung, "paare": paare,
            "z2": {str(ph): {k_: (r(v, 6) if isinstance(v, float) else v) for k_, v in BS[ph].items()} for ph in (1, 2)}}


# ---------------------------------------------------------------- Ablauf
def auswerten(daten, gespeichert, boot=BOOT, bs_n=BS_N):
    """daten: {Phase: (X, logn, gespeicherte Zugehoerigkeiten oder None)}; gespeichert: struktur_ergebnis.json.
    Erst alle Pruefungen, Abgleiche und die Kontrolle von Teil C, dann (3), (4), (5)."""
    if sorted(daten) != [1, 2]:
        abbruch("es werden genau die Phasen 1 und 2 erwartet")
    vorab, Cs = {}, {}
    for ph, (X, logn, gesp) in daten.items():
        gueltig = st.pruefe_eingabe(ph, X, logn)
        basis = st.zugehoerigkeit(X, gueltig, st.struktur(V26))
        abgl = None if gesp is None else st.abgleich(ph, basis, gesp)
        vorab[ph] = (gueltig, basis, abgl)
    kontrolle = {}
    for ph, (X, logn, _) in daten.items():
        Cs[ph] = teil_c_ziehungen(X, vorab[ph][0], boot)
        kontrolle[ph] = kontrolle_c(Cs[ph], gespeichert, ph)
    erg = {"skript": SKRIPT, "lauf": LAUF, "vorabfestlegung": {"datei": VORAB, "sha256_16": VORAB_SHA16},
           "parameter": {"bootstrap": boot, "seed": BOOT_SEED, "bollen_stine": bs_n, "seed_bollen_stine": BS_SEED,
                         "schwellen_3": {"r_traegt": R_TRAEGT, "r_dominant": R_DOMINANT, "r_negativ": R_NEGATIV,
                                         "g_ueber": G_UEBER, "g_unter": G_UNTER, "redundant": REDUNDANT, "groesse": GROESSE},
                         "schwellen_4": {"kappa_erheblich": KAPPA_ERHEBLICH, "kappa_voll": KAPPA_VOLL},
                         "schwellen_5": {"delta": DELTA, "partner": PARTNER_MIN, "schwache_naht": SCHWACHE_NAHT}},
           "phasen": {}}
    P3, P4 = {}, {}
    for ph, (X, logn, _) in daten.items():
        gueltig, basis, abgl = vorab[ph]
        P3[ph] = pruefung_3(X, gueltig, logn, boot)
        P4[ph] = pruefung_4(X, gueltig, logn, basis["dominant"].tolist())
        erg["phasen"][str(ph)] = {"topics": int(len(X)), "gueltige_fassungen": gueltig, "abgleich_grundfassung": abgl,
                                  "kontrolle_teil_c": kontrolle[ph]}
    erg["pruefung_3"] = {"je_phase": {str(ph): P3[ph] for ph in (1, 2)}, "lesart": lesart_3(P3)}
    erg["pruefung_4"] = {"je_phase": {str(ph): P4[ph] for ph in (1, 2)}, "lesart": lesart_4(P4)}
    BS = {ph: bollen_stine(daten[ph][0], vorab[ph][0], bs_n, BS_SEED) for ph in (1, 2)}
    Rs = {ph: teil_c_ziehungen(daten[ph][0], vorab[ph][0], boot, rang=True) for ph in (1, 2)}
    erg["pruefung_5"] = pruefung_5(Cs, BS, Rs)
    return erg


def lade_echt(zg):
    """Wie st.lade_echt, mit Laufkennung im Zugriffsprotokoll."""
    quellen = {}
    p, s = zg.lies(zg.AUS / "struktur" / "struktur_ergebnis.json", "Lauf 1: Kontrolle der Neuberechnung von Teil C "
                   "gegen das Ergebnis vom 19.10.", SKRIPT, lauf=LAUF)
    gespeichert = json.loads(Path(p).read_text(encoding="utf-8"))
    quellen["struktur_ergebnis"] = s
    um = gespeichert.get("umgebung", {})
    if um.get("skript_sha256") not in (None, st.sha256(HIER / "struktur_v26.py")):
        abbruch("struktur_v26.py ist nicht die Fassung des Laufs vom 19.10.")
    jetzt = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "scipy": scipy.__version__}
    anders = {k: (um.get(k), v) for k, v in jetzt.items() if um.get(k) not in (None, v)}
    if anders:
        print("Hinweis: Umgebung weicht vom 19.10. ab (gespeichert, jetzt):", anders)
    ordner = {1: zg.V26 / "output_v26_entblinden" / "phase1", 2: zg.V26 / "output_v26_bestaetigung" / "phase2" / "entblinden"}
    daten = {}
    for ph, o in ordner.items():
        p, s = zg.lies(o / "zugehoerigkeiten.csv", "Lauf 1 (Prüfungen 3 bis 5): Fassungswerte, Topicgröße und "
                       "Zugehörigkeiten V2.6 je Topic, nur Kennzahlen", SKRIPT, lauf=LAUF)
        try:
            z = pd.read_csv(p, index_col="topic", usecols=st.SPALTEN, float_precision="round_trip")
        except ValueError as ex:
            abbruch(f"Phase {ph}: Spalten fehlen ({ex})")
        X = z[[f"wert_{k}" for k in PLAETZE]].astype(float)
        X.columns = PLAETZE
        daten[ph] = (X, st.logn_aus(z["n"]), z[KONFIG + ["margin", "dominant"]])
        quellen[f"zugehoerigkeiten_phase{ph}"] = s
    return daten, gespeichert, quellen


def rechnen():
    zg = st.zugriffsmodul()
    ziel = zg.AUS / "lauf1" / "lauf1_ergebnis.json"
    if ziel.exists():
        abbruch(f"{ziel.name} liegt schon vor und wird nicht ueberschrieben")
    daten, gespeichert, quellen = lade_echt(zg)
    erg = auswerten(daten, gespeichert)
    erg["quellen"] = quellen
    erg["umgebung"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                       "scipy": scipy.__version__, "skript_sha256": st.sha256(Path(__file__)),
                       "struktur_v26_sha256": st.sha256(HIER / "struktur_v26.py")}
    st.schreibe(ziel, erg)
    kurz = {"kontrolle": {ph: erg["phasen"][ph]["kontrolle_teil_c"] for ph in ("1", "2")},
            "3": {k: erg["pruefung_3"]["lesart"][k] for k in ("gesamt", "abweichend", "redundante_paare")},
            "4": erg["pruefung_4"]["lesart"], "5": erg["pruefung_5"]["zaehlung"]}
    print(json.dumps(kurz, ensure_ascii=False))
    return erg


# ---------------------------------------------------------------- Tests mit synthetischen Daten
def synth_gewicht(n, seed, phi=0.5, ladungen=None, quer=(), ausreisser=None):
    """Bloecke mit gemeinsamem Faktor je Dimension (Korrelation phi); ladungen={Fassung: Ladung} (sonst 0,7);
    quer=[(Fassung, Dimension, Staerke), ...] gibt spezifische Querbezuege (eine negative Staerke bei einem Geschwister
    haelt den Dimensionswert frei davon); ausreisser=(Fassung, Gegenfassung, Dimension, Topics, Wert) verschiebt einige
    Topics in der Fassung nach oben, in der Gegenfassung desselben Blocks nach unten und in allen Fassungen der
    Dimension nach oben (Verteilungsartefakt an einer schwachen Naht)."""
    rng = np.random.default_rng(seed)
    C = np.full((5, 5), phi)
    np.fill_diagonal(C, 1.0)
    F = rng.multivariate_normal(np.zeros(5), C, size=n)
    X = pd.DataFrame(index=[f"t{i}" for i in range(n)])
    for j, d in enumerate(DIMS):
        for p in V26[d]:
            a = (ladungen or {}).get(p, 0.7)
            X[p] = a * F[:, j] + np.sqrt(max(1 - a * a, 0.05)) * rng.normal(0, 1, n)
    for p, d, s in quer:
        X[p] = X[p] + s * F[:, DIMS.index(d)]
    if ausreisser:
        p, gegen, d, m, v = ausreisser
        X.iloc[:m, X.columns.get_loc(p)] += v
        X.iloc[:m, X.columns.get_loc(gegen)] -= v
        for q in V26[d]:
            X.iloc[:m, X.columns.get_loc(q)] += v
    return X, rng.normal(4, 1, n)


def test(boot=300, bs_n=300):
    import time
    t0 = time.time()
    ok = []
    # 3: Summen, Klassen, Redundanz
    X, logn = synth_gewicht(220, 1)
    X["EO5"] = -X["EO5"]
    X["EO2"] = X["EO1"] + np.random.default_rng(9).normal(0, 0.05, len(X))
    g = st.gueltige(X)
    p3 = pruefung_3(X, g, logn, 100)
    for d in DIMS:
        ps = [p for p in V26[d] if p in g]
        ok.append((f"(3) S_norm summiert zu 1 in {d}", abs(sum(p3["fassungen"][p]["S_norm"]["wert"] for p in ps) - 1) < 1e-5))
        ok.append((f"(3) b summiert zu 1 in {d}", abs(sum(p3["fassungen"][p]["b"]["wert"] for p in ps) - 1) < 1e-5))
    ok.append(("(3) EO5 negativ", klasse_fassung(*(p3["fassungen"]["EO5"][k]["wert"] for k in ("r_eigen", "r_eigen", "r_rest", "r_rest"))) == "negativ"))
    ok.append(("(3) EO1-EO2 redundant", p3["paare"]["EO1-EO2"]["wert"] >= REDUNDANT))
    l3 = lesart_3({1: p3, 2: p3})
    ok.append(("(3) Lesart nennt EO5 und Redundanz", "EO5" in l3["abweichend"] and "EO1-EO2" in l3["redundante_paare"]))
    ok.append(("(3) Klassen", klasse_fassung(0.5, 0.6, 0.2, 0.1) == "traegt" and klasse_fassung(0.2, 0.25, 0.1, 0.0) == "schwach"
               and klasse_fassung(0.97, 0.5, 0.3, 0.3) == "dominierend" and klasse_fassung(0.5, 0.6, -0.1, 0.2) == "uneinheitlich"))
    # 4: kNN-Regeln, kappa, Lesart
    P = np.array([[0.0], [1.0], [1.0], [2.0], [5.0]])
    y = np.array([0, 1, 1, 0, 3])
    ok.append(("(4) kNN Auslassen und Reihenfolge", knn_loo(P, y, 1).tolist() == [1, 1, 1, 1, 0]))
    ok.append(("(4) kappa perfekt", abs(kappa(np.array([0, 1, 2, 3] * 5), np.array([0, 1, 2, 3] * 5)) - 1) < 1e-12))
    Xk, lk = synth_gewicht(200, 2)
    gk = st.gueltige(Xk)
    _, dmk = st.z_und_dim(Xk[PLAETZE].to_numpy(float), st.spalten(gk))
    ip = dmk[:, DIMS.index("IP")]
    dom_ip = [KONFIG[int(v)] for v in np.digitize(ip, np.quantile(ip, [0.25, 0.5, 0.75]))]
    p4 = pruefung_4(Xk, gk, lk, dom_ip)
    ok.append(("(4) Konfiguration aus IP: kappa IP ab 0,81", p4["quellen"]["IP"]["kappa"] >= KAPPA_VOLL))
    ok.append(("(4) Lesart nicht gestuetzt", lesart_4({1: p4, 2: p4})["lesart"] == "nicht gestuetzt"))
    zuf = [KONFIG[i] for i in np.random.default_rng(4).integers(0, 4, len(Xk))]
    p4z = pruefung_4(Xk, gk, lk, zuf)
    ok.append(("(4) Zufallskonfiguration: alle kappa unter 0,61", lesart_4({1: p4z, 2: p4z})["lesart"] == "Mehrwert gestuetzt"))
    # 5: Bollen-Stine, Profiltest, Z4, Kontrolle
    Xb, _ = synth_gewicht(250, 3, quer=[("DS2", "EO", 0.6)])
    bs = bollen_stine(Xb, st.gueltige(Xb), bs_n, BS_SEED)
    ok.append(("(5) Bollen-Stine: Delta unter H0 exakt 0", bs["bestimmbar"] and bs["max_abs_delta_unter_h0_voll"] < 1e-10))
    ok.append(("(5) Bollen-Stine: q95 plausibel", 0.05 < bs["q95"] < 0.35))

    def zwei(seed1, seed2, **kw):
        out = {}
        for ph, s in ((1, seed1), (2, seed2)):
            Xs, ls = synth_gewicht(260, s, **kw)
            out[ph] = (Xs, ls, None)
        return out

    def p5(daten):
        Cs = {ph: teil_c_ziehungen(d[0], st.gueltige(d[0]), boot) for ph, d in daten.items()}
        BS = {ph: bollen_stine(d[0], st.gueltige(d[0]), bs_n, BS_SEED) for ph, d in daten.items()}
        Rs = {ph: teil_c_ziehungen(d[0], st.gueltige(d[0]), boot, rang=True) for ph, d in daten.items()}
        return pruefung_5(Cs, BS, Rs)

    q = p5(zwei(11, 12, quer=[("DS2", "EO", 0.6)]))
    e = [x for x in q["ereignisse"] if x["paar"] == "DS mit EO"]
    ok.append(("(5) Querbezug DS2 mit EO: Ereignis, Traeger DS2", len(e) == 1 and e[0]["traeger"] == "DS2"))
    ok.append(("(5) Querbezug: Profiltest spezifisch", bool(e) and e[0]["z3"] == "spezifischer Querbezug"))
    ok.append(("(5) berichtet: Trennschaerfe und Rangpruefung je Ereignis", bool(e)
               and e[0]["je_phase"]["1"]["profiltest"].get("trennschaerfe") is not None
               and e[0].get("raenge_berichtet", {}).get("bleibt") is True))
    ok.append(("(5) alle 20 Paare mit r je Phase", len(q["paare"]) == 20 and all(len(v["r_dimensionen"]) == 2 for v in q["paare"].values())))
    w = p5(zwei(13, 14, ladungen={"PE1": 0.95, "PE2": 0.15, "PE3": 0.15}, phi=0.8))
    ew = [x for x in w["ereignisse"] if x["eigene"] == "PE"]
    ok.append(("(5) Gewichtsmuster in PE: Ereignisse mit Traeger PE1", bool(ew) and all(x["traeger"] == "PE1" for x in ew)))
    ok.append(("(5) Gewichtsmuster: Profiltest Gewichtsmuster", bool(ew) and all(x["z3"] == "Gewichtsmuster" for x in ew)))
    ok.append(("(5) Gewichtsmuster: eine Ursache je Block", w["zaehlung"]["gewichtsmuster_bloecke"] == ["PE"]))
    a = p5(zwei(15, 16, phi=0.0, ausreisser=("DS2", "DS3", "EO", 5, 25.0)))
    ea = [x for x in a["ereignisse"] if x["paar"] == "DS mit EO"]
    ok.append(("(5) Ausreisser an schwacher Naht: Artefakt", len(ea) == 1 and ea[0]["schwache_naht"]
               and ea[0]["klasse"] == "Artefakt der Verteilung"))
    s = p5(zwei(17, 18, phi=0.0, quer=[("DS2", "EO", 0.6), ("DS3", "EO", -0.6)]))
    es = [x for x in s["ereignisse"] if x["paar"] == "DS mit EO"]
    ok.append(("(5) echter Querbezug an schwacher Naht: spezifisch", len(es) == 1 and es[0]["schwache_naht"]
               and es[0]["klasse"] == "spezifisch"))
    # Ende zu Ende mit Kontrolle gegen ein Ergebnis im Format von struktur_ergebnis.json
    daten = zwei(21, 22, quer=[("DS2", "EO", 1.0)])
    gesp = json.loads(json.dumps(st.auswerten(daten, boot=boot), ensure_ascii=False))
    erg = auswerten(daten, gesp, boot=boot, bs_n=bs_n)
    ok.append(("Ende zu Ende: Kontrolle bestanden", all(erg["phasen"][ph]["kontrolle_teil_c"]["gleich"] for ph in ("1", "2"))))
    za = {(z_["fassung"], z_["fremde"]): z_ for z_ in gesp["phasen"]["1"]["C"]["roh"]["zeilen"]}
    zb = {(z_["fassung"], z_["fremde"]): z_ for z_ in gesp["phasen"]["2"]["C"]["roh"]["zeilen"]}
    n_reg = sum(1 for k_, v in za.items() if v["abweichung"] and zb[k_]["abweichung"] and v["vorzeichen"] == zb[k_]["vorzeichen"])
    ok.append(("Ende zu Ende: zaehlende Zellen wie die registrierte Regel", n_reg > 0
               and erg["pruefung_5"]["zaehlung"]["zaehlende_zellen_wie_19_10"] == n_reg))
    z = gesp["phasen"]["1"]["C"]["roh"]["zeilen"][0]
    z["delta"] = (z["delta"] or 0) + 0.001
    ok.append(("Kontrolle bricht bei Abweichung ab", st.bricht_ab(auswerten, daten, gesp, boot, bs_n)))
    ok.append(("keine Werte je Topic in der Ausgabe", "t0" not in json.dumps(erg)))
    for name, b in ok:
        print(("OK    " if b else "FEHLER") + "  " + name)
    print(f"{sum(b for _, b in ok)} von {len(ok)} Tests bestanden ({time.time() - t0:.1f} s)")
    return all(b for _, b in ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modus", choices=["rechnen", "test"])
    a = ap.parse_args()
    if a.modus == "rechnen":
        rechnen()
    else:
        sys.exit(0 if test() else 1)


if __name__ == "__main__":
    main()
