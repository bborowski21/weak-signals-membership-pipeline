#!/usr/bin/env python3
"""Lauf 2 des Pruefprogramms (V2.6, Validierungsrahmen (d), Pruefungen (2) und (1)), Laufkennung L2-20261020.

Vorabfestlegung: Analysen/V2.6/Pruefprogramm/Vorabfestlegung_Lauf2.md (SHA-256 c448b21bbce5915b), im Protokoll vor jeder
Rechnung eingetragen (Eintrag vom 20.10.2026 zu Lauf 2). Aendert nichts an V2.6.

  (2) Unsicherheits- und Sensitivitaetsanalyse: sechs Faktorgruppen (Gewichte, k, lambda, Standardisierung, Ausschluss
      je einer Fassung, Topic-Modell-Lauf), Saltelli-Schema mit N = 2.048 Zeilen je Matrix aus einer gestreuten
      Sobol-Folge (Seed 1700), totale Indizes nach Jansen und Indizes erster Ordnung nach Saltelli 2010, Intervalle aus
      500 Bootstrap-Ziehungen der Zeilen (Seed 1701); Design (I) mit Seeds auf der gemeinsamen Menge C, Design (II) ohne
      Seeds auf allen Topics; Stabilitaetsanteil je Topic (A- und B-Zeilen) mit den Klassen 0,9 und 0,5.
  (1) Teil E: Erwartungsmatrix E1 bis E8 (Vorhersage von g gegen die naive Fortschreibung, CTW und RTW als
      Aussenkriterien, Schliessung der Offenheit), Klassen bestaetigt, vereinbar, unbestimmt, widersprochen, Bilanz
      "k von n"; Stichprobe fuer das Expertenurteil je Dimension (12 Topics je Phase, Seed 2603).
Vor jeder Rechnung: Pruefung beider Phasen, Abgleich der Grundfassung, Nachbau von EO4 R3b gegen wert_EO4, Nachrechnung
der K3-Rangkorrelationen je Seed, Nachrechnung von g und der Paare, Abgleich der Topics; jede Verletzung bricht ab.

Liest nur abgeleitete Groessen (Topicwerte, Labels, Dokumentwerte von EO4, je Publikation Year, topic, RTW, CTW und
Times Cited); jeder Lesezugriff steht vorher mit Laufkennung im Zugriffsprotokoll der explorativen Auswertungen.
Ausgabe output_v26_explorativ/lauf2/lauf2_ergebnis.json, nur Kennzahlen und je Topic Stabilitaetsanteil und Klasse;
eine vorhandene Ausgabe wird nicht ueberschrieben.

Aufruf: python3 lauf2_v26.py vorpruefung   (nur die Kontrollen, keine Kennzahl zu einer Behauptung)
        python3 lauf2_v26.py rechnen       (auf Bens Mac, einmal)
        python3 lauf2_v26.py test          (synthetische Daten, liest und schreibt nichts im Projekt)

Korrekturprobe der getrennten Pruefinstanz (20.10.2026), vier Stellen, mit "Korrektur nach Pruefung" markiert:
partiell_raenge (Entartung ergibt NaN statt Zufallszahl), kontrolle_paare (NaN rutscht nicht durch, Paare eindeutig),
vorbereiten (Anbindung je Referenztopic eindeutig, Topics bekannt), nur berichtete Kennzahlen mit Anteil endlich.
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
from scipy.stats import qmc, rankdata, spearmanr  # noqa: E402

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import struktur_v26 as st  # noqa: E402

SKRIPT = "v26_explorativ/lauf2_v26.py"
LAUF = "L2-20261020"
VORAB = "Analysen/V2.6/Pruefprogramm/Vorabfestlegung_Lauf2.md"
VORAB_SHA16 = "c448b21bbce5915b"
PLAETZE, DIMS, KONFIG, V26, EC, KERN = st.PLAETZE, st.DIMS, st.KONFIG, st.V26, st.EC, st.KERN
WP = "IP"
MIN_SD = st.MIN_SD
abbruch, r = st.abbruch, st.r

# Topic-Modell-Laeufe (K3) und Fassungen
SEEDS = (0, 1, 7, 2026)
LAEUFE = ("referenz",) + SEEDS
K3_KAND = {"EO1": "EO1_A1", "EO2": "EO2_A1", "EO3": "EO3_A1", "EO5": "EO5_A1", "DS2": "DS2_A3", "DI1": "DI1_A1",
           "DI2": "DI2_A1", "DI4": "DI4_A4", "IP2": "IP2_A4", "IP3": "IP3_A1"}
K3_BEST = {"PE1": "relative_proportion_inv", "PE2": "noise_ratio", "PE3": "journal_specificity", "DS1": "temporal_novelty",
           "DS3": "review_absence", "DI3": "geographic_concentration", "IP1": "growth_rate"}
K3_CODE = {**K3_KAND, **K3_BEST, "EO4": "EO4_R3B"}
EO4_MIN_WOERTER = 20                      # backtest_kandidaten.MIN_ABSTRACT
TOL_EO4, TOL_K3, TOL_PAARE = 1e-9, 1e-6, 1e-9

# (2) Sobol
N_SOBOL, SEED_SOBOL, BOOT_SOBOL, SEED_BOOT_SOBOL = 2048, 1700, 500, 1701
GEWICHT_SPANNE = (0.75, 1.25)
K_GITTER, L_GITTER = [0.5, 1.0, 2.0], [0.3, 0.5, 0.7]
K_BASIS, L_BASIS = 1.0, 0.5
SOBOL_VERNACHLAESSIGBAR = 0.05
STABIL, UNSICHER = 0.9, 0.5
ROBUST_STABIL_MIN, ROBUST_INSTABIL_MAX, INSTABIL_MAX_C = 0.5, 0.1, 0.25
ANTEIL_ENDLICH = 0.99
FAKTOREN = ["F1_gewichte", "F2_k", "F3_lambda", "F4_standardisierung", "F5_ausschluss", "F6_topic_modell"]

# (1) Teil E
BOOT_E, SEED_E, PERM_E, SEED_PERM = 2000, 2602, 10000, 2601
CTW_PHASE2_BIS = 2022
MIN_PUB_MASS = 10
EXPERTEN_JE_PHASE, EXPERTEN_MIN_N, SEED_EXPERTEN = 12, 25, 2603
EO_OHNE_EO2 = ["EO1", "EO3", "EO4", "EO5"]
EO_NEUTRAL = ["EO2", "EO4", "EO5"]
MIN_GRUPPE = 5
PARTIELL_ENTARTET = 1e-9                  # Residuenquadratsumme der Raenge relativ zur Gesamtquadratsumme: darunter entartet


def ci(lo, hi):
    return [r(lo), r(hi)]


def klassisch_z_np(A):
    A = np.asarray(A, float)
    sd = A.std(axis=0)
    return np.where(sd > 0, (A - A.mean(axis=0)) / np.where(sd > 0, sd, 1.0), 0.0)


def robust_z_np(A, eps=1e-9):
    """Wie entblinden.robust_z: (x - Median) / max(IQR / 2, eps), Quantile linear."""
    A = np.asarray(A, float)
    med = np.median(A, axis=0)
    iqr = np.quantile(A, 0.75, axis=0) - np.quantile(A, 0.25, axis=0)
    return (A - med) / np.maximum(iqr / 2.0, eps)


def sigmoid(x, k):
    return 1.0 / (1.0 + np.exp(-k * x))


# ---------------------------------------------------------------- Schicht wie entblinden.zugehoerigkeit, in numpy
class Lauf:
    """Fassungswerte eines Topic-Modell-Laufs (Topics x 18) mit vorbereiteten Standardisierungen."""

    def __init__(self, X, gueltig):
        self.X = X
        self.topics = list(X.index)
        self.gueltig = list(gueltig)
        A = X[PLAETZE].to_numpy(float)
        self.Zk = klassisch_z_np(A)
        self.Zr = robust_z_np(A)
        self.Xec_r = robust_z_np(A[:, [PLAETZE.index(p) for p in EC]])
        self.ec_idx = [PLAETZE.index(p) for p in EC]
        self.dim_idx = {d: [PLAETZE.index(p) for p in V26[d] if p in self.gueltig] for d in DIMS}

    def zugehoerigkeit(self, k=K_BASIS, lam=L_BASIS, gewicht=None, standard="klassisch", ohne=()):
        w = np.ones(len(PLAETZE)) if gewicht is None else np.asarray(gewicht, float)
        Z = self.Zk if standard == "klassisch" else self.Zr
        dims = np.zeros((len(Z), len(DIMS)))
        for j, d in enumerate(DIMS):
            cols = [c for c in self.dim_idx[d] if PLAETZE[c] not in ohne]
            if cols:
                dims[:, j] = (Z[:, cols] * w[cols]).sum(axis=1) / w[cols].sum()
        zd = robust_z_np(dims)
        ec_cols = [i for i, c in enumerate(self.ec_idx) if PLAETZE[c] not in ohne]
        wec = w[[self.ec_idx[i] for i in ec_cols]]
        kern = zd[:, [DIMS.index(d) for d in KERN]].mean(axis=1)
        wp = zd[:, DIMS.index(WP)]
        m = np.column_stack([sigmoid(kern, k), sigmoid(-kern + lam * wp, k),
                             sigmoid((self.Xec_r[:, ec_cols] * wec).sum(axis=1) / wec.sum(), k),
                             sigmoid(-zd[:, [DIMS.index(d) for d in KERN + [WP]]].mean(axis=1), k)])
        return m, m.argmax(axis=1)


def zugehoerigkeit_pandas(X, gueltig, k=K_BASIS, lam=L_BASIS, gewicht=None, standard="klassisch", ohne=()):
    """Referenz: Wortlaut von entblinden.zugehoerigkeit (pandas), fuer den Test und den Abgleich."""
    w = pd.Series(1.0, index=X.columns) if gewicht is None else pd.Series(gewicht, index=PLAETZE, dtype=float)
    Z = X.apply(st.klassisch_z if standard == "klassisch" else st.robust_z, axis=0)
    dims = pd.DataFrame(index=X.index)
    for d, ps in V26.items():
        ps = [p for p in ps if p in gueltig and p not in ohne]
        dims[d] = (Z[ps] * w[ps]).sum(axis=1) / w[ps].sum() if ps else 0.0
    zd = dims.apply(st.robust_z, axis=0)
    ec = [p for p in EC if p not in ohne]
    zec = X[ec].apply(st.robust_z, axis=0)
    kern = zd[KERN].mean(axis=1)
    m = pd.DataFrame({"m_ws": sigmoid(kern, k), "m_trend": sigmoid(-kern + lam * zd[WP], k),
                      "m_ec": sigmoid((zec * w[ec]).sum(axis=1) / w[ec].sum(), k),
                      "m_latent": sigmoid(-zd[KERN + [WP]].mean(axis=1), k)}, index=X.index)
    m["dominant"] = m[KONFIG].idxmax(axis=1)
    return m


# ---------------------------------------------------------------- EO4 R3b fuer Topic-Modell-Laeufe (Nachbau)
def eo4_dokumente(meta, werte, vermerk, a2):
    """EO4 A1b und A2b je Dokument wie auswertung_eo4_k3.eo4_dokumente (bereinigte Fassungen)."""
    doc, nr, bef = meta["doc"].astype(np.int64), meta["nr"].astype(np.int64), meta["befund"].astype(bool)
    w = np.asarray(werte, np.float64)
    n_dok = len(a2["woerter"])
    if not (len(w) == len(doc) == len(vermerk)):
        abbruch("EO4: Satzdateien passen nicht zusammen")
    if doc.min() < 0 or doc.max() >= n_dok:
        abbruch("EO4: Dokumentindex ausserhalb des Korpus")
    k = ~np.asarray(vermerk, bool)
    dk, nk, wk, bk_ = doc[k], nr[k], w[k], bef[k]
    c_k = np.bincount(dk, minlength=n_dok).astype(float)
    cb_k = np.bincount(dk, weights=bk_.astype(float), minlength=n_dok)
    sb_k = np.bincount(dk, weights=wk * bk_, minlength=n_dok)
    o = np.lexsort((nk, dk))
    do, wo = dk[o], wk[o]
    s_lk = np.zeros(n_dok)
    if len(do):
        ende = np.r_[np.where(np.diff(do) != 0)[0], len(do) - 1]
        s_lk[do[ende]] = wo[ende]
    hk = c_k > 0
    a1b = np.full(n_dok, np.nan)
    a1b[hk] = -np.where(cb_k[hk] > 0, sb_k[hk] / np.maximum(cb_k[hk], 1.0), s_lk[hk])
    wa = a2["woerter"].astype(float)
    a2b = np.where(wa >= EO4_MIN_WOERTER, 1000 * a2["hedge"] / np.maximum(wa, 1.0), np.nan)
    return a1b, a2b


def topicwerte(x, lab):
    """Mittel je Topic ueber Dokumente mit Wert (wie auswertung_eo4_k3.topicwerte)."""
    tids = sorted(set(lab[lab >= 0].tolist()))
    ok = (lab >= 0) & ~np.isnan(x)
    return pd.Series(x[ok]).groupby(lab[ok]).mean().reindex(tids)


def eo4_r3b(a1b, a2b, lab):
    """R3b je Topic: Mittel der z-Werte (Standardabweichung mit n) von A1b und A2b ueber die Topics (wie mit_r3)."""
    d = pd.DataFrame({"A1B": topicwerte(a1b, lab), "A2B": topicwerte(a2b, lab)})
    z = lambda s: (s - s.mean()) / s.std(ddof=0)  # noqa: E731
    return (z(d["A1B"]) + z(d["A2B"])) / 2


def fassungswerte_lauf(kand, best, r3b, lab):
    """Topics x PLAETZE eines Seed-Laufs; fehlende Werte durch den Median ersetzt (wie entblinden.fassungswerte)."""
    tids = sorted(set(lab[lab >= 0].tolist()))
    X = pd.DataFrame(index=pd.Index(tids, name="topic"))
    for p in PLAETZE:
        if p == "EO4":
            X[p] = r3b.reindex(tids).astype(float)
        elif p in K3_KAND:
            X[p] = kand[K3_KAND[p]].reindex(tids).astype(float)
        else:
            X[p] = best[K3_BEST[p]].reindex(tids).astype(float)
    fehlt = X.isna()
    for p in PLAETZE:
        if fehlt[p].any():
            med = X[p].median()
            X.loc[fehlt[p], p] = 0.5 if pd.isna(med) else med
    return X, {p: int(fehlt[p].sum()) for p in PLAETZE if fehlt[p].any()}


# ---------------------------------------------------------------- (2) Sobol
def sobol_matrizen(n, gruppen, seed):
    """Zwei Matrizen A und B aus einer gestreuten Sobol-Folge; Spalten je Gruppe: 18 (Gewichte) oder 1."""
    dim = sum(gruppen.values())
    sampler = qmc.Sobol(d=2 * dim, scramble=True, seed=seed)
    U = sampler.random(n)
    return U[:, :dim], U[:, dim:]


def gruppen_spalten(gruppen):
    out, i = {}, 0
    for g, d in gruppen.items():
        out[g] = list(range(i, i + d))
        i += d
    return out


def parameter(u, gruppen, laeufe):
    """Zeile der Einheitsmatrix in Parameter: Gewichte, k, lambda, Standardisierung, Ausschluss, Topic-Modell-Lauf."""
    sp = gruppen_spalten(gruppen)
    lo, hi = GEWICHT_SPANNE
    w = lo + (hi - lo) * u[sp["F1_gewichte"]]
    k = K_GITTER[min(int(u[sp["F2_k"][0]] * len(K_GITTER)), len(K_GITTER) - 1)]
    lam = L_GITTER[min(int(u[sp["F3_lambda"][0]] * len(L_GITTER)), len(L_GITTER) - 1)]
    standard = "klassisch" if u[sp["F4_standardisierung"][0]] < 0.5 else "robust"
    a = min(int(u[sp["F5_ausschluss"][0]] * (len(PLAETZE) + 1)), len(PLAETZE))
    ohne = () if a == 0 else (PLAETZE[a - 1],)
    lauf = laeufe[0]
    if "F6_topic_modell" in sp:
        lauf = laeufe[min(int(u[sp["F6_topic_modell"][0]] * len(laeufe)), len(laeufe) - 1)]
    return {"gewicht": w, "k": k, "lam": lam, "standard": standard, "ohne": ohne, "lauf": lauf}


class Auswertung:
    """Ausgaben Y_A und Y_B einer Parameterzeile gegen die Grundfassung auf einer festen Topicmenge."""

    def __init__(self, laeufe, anbindung, menge):
        """laeufe: {name: Lauf}; anbindung: {seed: {ref_topic: seed_topic}}; menge: Referenztopics der Auswertung."""
        self.laeufe = laeufe
        self.menge = list(menge)
        ref = laeufe["referenz"]
        m0, d0 = ref.zugehoerigkeit()
        pos_ref = {t: i for i, t in enumerate(ref.topics)}
        self.basis_dom = d0[[pos_ref[t] for t in self.menge]]
        self.basis_mws = m0[[pos_ref[t] for t in self.menge], 0]
        self.zeilen = {"referenz": np.array([pos_ref[t] for t in self.menge])}
        for s, ab in anbindung.items():
            pos = {t: i for i, t in enumerate(laeufe[s].topics)}
            self.zeilen[s] = np.array([pos[ab[t]] for t in self.menge])

    def __call__(self, par):
        L = self.laeufe[par["lauf"]]
        m, d = L.zugehoerigkeit(par["k"], par["lam"], par["gewicht"], par["standard"], par["ohne"])
        z = self.zeilen[par["lauf"]]
        gleich = d[z] == self.basis_dom
        return float(1.0 - gleich.mean()), float(np.abs(m[z, 0] - self.basis_mws).mean()), gleich


def sobol_indizes(fA, fB, fAB, boot, seed):
    """Totale Indizes nach Jansen, erste Ordnung nach Saltelli 2010; Intervalle aus Bootstrap der Zeilen."""
    fA, fB = np.asarray(fA, float), np.asarray(fB, float)
    n = len(fA)

    def schaetzer(idx):
        a, b = fA[idx], fB[idx]
        v = np.concatenate([a, b]).var()
        if not v > 0:
            return {g: (np.nan, np.nan) for g in fAB}
        out = {}
        for g, f in fAB.items():
            fi = np.asarray(f, float)[idx]
            out[g] = (float(np.mean(b * (fi - a)) / v), float(np.mean((a - fi) ** 2) / (2.0 * v)))
        return out

    voll = schaetzer(np.arange(n))
    rng = np.random.default_rng(seed)
    B = {g: [] for g in fAB}
    for _ in range(boot):
        idx = rng.integers(0, n, n)
        e = schaetzer(idx)
        for g in fAB:
            B[g].append(e[g])
    erg = {}
    for g in fAB:
        arr = np.array(B[g])
        s1, st_ = voll[g]
        lo1, hi1, fin1 = st.intervall(arr[:, [0]])
        loT, hiT, finT = st.intervall(arr[:, [1]])
        erg[g] = {"S_total": r(st_), "ci95_total": ci(loT[0], hiT[0]), "S_erste": r(s1), "ci95_erste": ci(lo1[0], hi1[0]),
                  "bestimmbar": bool(np.isfinite(st_) and finT[0] >= ANTEIL_ENDLICH),
                  "einflussreich": bool(np.isfinite(st_) and st_ >= SOBOL_VERNACHLAESSIGBAR)}
    return erg


def design(ausw, gruppen, laeufe, n=N_SOBOL, seed=SEED_SOBOL, boot=BOOT_SOBOL, seed_boot=SEED_BOOT_SOBOL):
    """Saltelli-Schema fuer eine Topicmenge: A, B und A_B^(i) je Gruppe; Ausgaben, Indizes, Stabilitaet je Topic."""
    A, B = sobol_matrizen(n, gruppen, seed)
    sp = gruppen_spalten(gruppen)

    def werte(M):
        ya, yb, gl = [], [], []
        for row in M:
            a, b, g = ausw(parameter(row, gruppen, laeufe))
            ya.append(a)
            yb.append(b)
            gl.append(g)
        return np.array(ya), np.array(yb), np.array(gl)

    yA = werte(A)
    yB = werte(B)
    fAB_A, fAB_B, stufen = {}, {}, {}
    for g in gruppen:
        M = A.copy()
        M[:, sp[g]] = B[:, sp[g]]
        ya, yb, _ = werte(M)
        fAB_A[g], fAB_B[g] = ya, yb
    indizes = {"Y_A_anteil_andere_konfiguration": sobol_indizes(yA[0], yB[0], fAB_A, boot, seed_boot),
               "Y_B_mittlere_aenderung_m_ws": sobol_indizes(yA[1], yB[1], fAB_B, boot, seed_boot)}
    # Stabilitaet je Topic ueber A und B
    gleich = np.vstack([yA[2], yB[2]])
    anteil = gleich.mean(axis=0)
    klasse = np.where(anteil >= STABIL, "stabil", np.where(anteil >= UNSICHER, "unsicher", "instabil"))
    # bedingte Mittel je Stufe (nur berichtet)
    par_AB = [parameter(row, gruppen, laeufe) for row in np.vstack([A, B])]
    y_AB = np.concatenate([yA[0], yB[0]])
    for g, schl in (("F3_lambda", "lam"), ("F4_standardisierung", "standard"), ("F5_ausschluss", "ohne"), ("F6_topic_modell", "lauf")):
        if g not in gruppen:
            continue
        st_ = {}
        for p_, y_ in zip(par_AB, y_AB):
            key = p_[schl]
            key = "keine" if key == () else (key[0] if isinstance(key, tuple) else str(key))
            st_.setdefault(key, []).append(1.0 - y_)
        stufen[g] = {k_: {"uebereinstimmung_mittel": r(np.mean(v)), "zeilen": len(v)} for k_, v in sorted(st_.items())}
    return {"zeilen_je_matrix": int(n), "auswertungen": int(n * (len(gruppen) + 2)), "topics": len(ausw.menge),
            "Y_A": {"mittel_A_und_B": r(y_AB.mean()), "sd": r(y_AB.std())},
            "Y_B": {"mittel_A_und_B": r(np.concatenate([yA[1], yB[1]]).mean()), "sd": r(np.concatenate([yA[1], yB[1]]).std())},
            "indizes": indizes, "stufen": stufen,
            "stabilitaet": {"anteil": anteil, "klasse": klasse, "topics": ausw.menge, "basis_dom": ausw.basis_dom}}


def stabilitaet_zusammenfassung(stab):
    kl = stab["klasse"]
    out = {"topics": int(len(kl)), "anteil_stabil": r((kl == "stabil").mean()), "anteil_unsicher": r((kl == "unsicher").mean()),
           "anteil_instabil": r((kl == "instabil").mean()), "stabilitaetsanteil_mittel": r(stab["anteil"].mean()),
           "stabilitaetsanteil_median": r(np.median(stab["anteil"])), "je_konfiguration": {}}
    for i, c in enumerate(KONFIG):
        m = stab["basis_dom"] == i
        if m.any():
            out["je_konfiguration"][c] = {"topics": int(m.sum()), "anteil_stabil": r((kl[m] == "stabil").mean()),
                                          "anteil_unsicher": r((kl[m] == "unsicher").mean()),
                                          "anteil_instabil": r((kl[m] == "instabil").mean())}
    return out


def lesart_2(P):
    """Eigene Setzung (Vorabfestlegung, Abschnitt 2)."""
    robust, nicht = True, False
    for ph in (1, 2):
        z2 = P[ph]["design_II"]["stabilitaet_zusammenfassung"]
        z1 = P[ph]["design_I"]["stabilitaet_zusammenfassung"]
        if not (z2["anteil_stabil"] >= ROBUST_STABIL_MIN and z2["anteil_instabil"] <= ROBUST_INSTABIL_MAX
                and z1["anteil_instabil"] <= INSTABIL_MAX_C):
            robust = False
        if z2["anteil_instabil"] > INSTABIL_MAX_C or z1["anteil_instabil"] > INSTABIL_MAX_C:
            nicht = True
    einfluss = sorted({g for ph in (1, 2) for dn in ("design_I", "design_II") for y, ind in P[ph][dn]["indizes"].items()
                       for g, e in ind.items() if e["einflussreich"]})
    return {"lesart": "nicht robust" if nicht else "robust" if robust else "eingeschraenkt robust",
            "einflussreiche_faktoren": einfluss}


# ---------------------------------------------------------------- (1) Teil E: Hilfen
def partiell_raenge(x, y, kontrollen):
    """Partielle Spearman-Korrelation nach der Residuenmethode: Raenge von x und y auf die Raenge der Kontrollen
    (mit Achsenabschnitt) regressiert, dann Pearson der Residuen. Einzelne Kontrolle: identisch mit der Formel."""
    rx, ry = rankdata(x), rankdata(y)
    C = np.column_stack([np.ones(len(rx))] + [rankdata(c) for c in kontrollen])
    ex = rx - C @ np.linalg.lstsq(C, rx, rcond=None)[0]
    ey = ry - C @ np.linalg.lstsq(C, ry, rcond=None)[0]
    # Entartung (Korrektur nach Pruefung): Raenge konstant oder exakt durch die Kontrollen bestimmt (etwa eine Fassung,
    # die eine Funktion von n ist, bei Kontrolle von log n); die Residuen sind dann nur numerisches Rauschen und die
    # Korrelation ist nicht bestimmbar (NaN) statt einer Zufallszahl.
    for e, rr in ((ex, rx), (ey, ry)):
        tss = float(((rr - rr.mean()) ** 2).sum())
        if tss == 0.0 or float(e @ e) <= PARTIELL_ENTARTET * tss:
            return float("nan")
    return st.pearson(ex, ey)


def boot_stat(f, n, boot, seed):
    rng = np.random.default_rng(seed)
    vals = np.empty(boot)
    with np.errstate(invalid="ignore", divide="ignore"):
        for t in range(boot):
            vals[t] = f(rng.integers(0, n, n))
    lo, hi, fin = st.intervall(vals[:, None])
    return float(lo[0]), float(hi[0]), float(fin[0])


def zelle(name, kennzahl, erwartung, wert, lo, hi, fin, vorwissen=None, **extra):
    bestimmbar = bool(np.isfinite(wert) and fin >= ANTEIL_ENDLICH)
    if not bestimmbar:
        klasse = "nicht bestimmbar"
    else:
        richtig = (wert > 0) if erwartung == ">0" else (wert < 0)
        ohne_null = (lo > 0) or (hi < 0)
        klasse = ("bestaetigt" if richtig and ohne_null else "vereinbar" if richtig else
                  "widersprochen" if ohne_null else "unbestimmt")
    z = {"zelle": name, "kennzahl": kennzahl, "erwartung": erwartung, "wert": r(wert), "ci95": ci(lo, hi),
         "anteil_endlich": r(fin, 4), "klasse": klasse, "vorwissen": vorwissen}
    z.update(extra)
    return z


def loo_r2(Xm, y):
    """Leave-one-out-R^2 der linearen Regression (Hut-Matrix): e_i / (1 - h_ii)."""
    Xm = np.asarray(Xm, float)
    y = np.asarray(y, float)
    beta, *_ = np.linalg.lstsq(Xm, y, rcond=None)
    e = y - Xm @ beta
    XtX_inv = np.linalg.pinv(Xm.T @ Xm)
    h = np.einsum("ij,jk,ik->i", Xm, XtX_inv, Xm)
    e_loo = e / np.clip(1.0 - h, 1e-12, None)
    return float(1.0 - (e_loo ** 2).sum() / ((y - y.mean()) ** 2).sum()), float(spearmanr(y - e_loo, y)[0])


def residual_auf(y, Xk):
    A = np.column_stack([np.ones(len(y))] + [np.asarray(c, float) for c in Xk])
    y = np.asarray(y, float)
    return y - A @ np.linalg.lstsq(A, y, rcond=None)[0]


# ---------------------------------------------------------------- (1) Teil E: Rechnungen
def teil_e_vorhersage(paare, dims1, mem1):
    """E1 bis E3 auf den Paaren: g gegen naive Fortschreibung (log n1, IP1), V_dim, V_konf; partielle Rangkorrelation."""
    d = paare.copy()
    g = d["g"].to_numpy(float)
    logn1 = np.log(d["n1"].to_numpy(float))
    ip1 = d["ip1_1"].to_numpy(float)
    mws = d["m_ws1"].to_numpy(float)
    D1 = dims1.loc[d["phase1_topic"].to_numpy(int)].to_numpy(float)
    M1 = mem1.loc[d["phase1_topic"].to_numpy(int), KONFIG].to_numpy(float)
    n = len(g)
    eins = np.ones(n)
    XN = np.column_stack([eins, logn1, ip1])
    XD = np.column_stack([XN, D1])
    XK = np.column_stack([XN, M1])

    def delta(idx, Xv):
        return loo_r2(Xv[idx], g[idx])[0] - loo_r2(XN[idx], g[idx])[0]

    rN, sN = loo_r2(XN, g)
    rD, sD = loo_r2(XD, g)
    rK, sK = loo_r2(XK, g)
    zellen = []
    for name, Xv, rv in (("E1", XD, rD), ("E2", XK, rK)):
        lo, hi, fin = boot_stat(lambda idx, Xv=Xv: delta(idx, Xv), n, BOOT_E, SEED_E)
        zellen.append(zelle(name, f"Delta R2_LOO ({'V_dim' if name == 'E1' else 'V_konf'} gegen N)", ">0", rv - rN, lo, hi, fin,
                            vorwissen="keines"))
    rp = partiell_raenge(mws, g, [ip1, logn1])
    lo, hi, fin = boot_stat(lambda idx: partiell_raenge(mws[idx], g[idx], [ip1[idx], logn1[idx]]), n, BOOT_E, SEED_E)
    rng = np.random.default_rng(SEED_PERM)
    perm = np.array([partiell_raenge(mws, rng.permutation(g), [ip1, logn1]) for _ in range(PERM_E)])
    p = (1 + int((perm >= rp).sum())) / (PERM_E + 1)
    zellen.append(zelle("E3", "partielle Rangkorrelation m_ws mit g ueber IP1 und log n1", ">0", rp, lo, hi, fin,
                        vorwissen="0,13 (p = 0,090), Bilanz vom 18.10.", p_permutation=r(p, 6), permutationen=PERM_E))
    return {"paare": int(n), "zellen": zellen,
            "berichtet": {"R2_LOO": {"N": r(rN), "V_dim": r(rD), "V_konf": r(rK)},
                          "spearman_vorhersage_mit_g": {"N": r(sN), "V_dim": r(sD), "V_konf": r(sK)}}}


def aussenmasse(pub, phase):
    """Je Topic Median der residualisierten Masse (c auf ln(1 + TC) und Year, r auf Year), Zahl der Publikationen,
    mittleres Jahr; CTW in Phase 2 nur bis CTW_PHASE2_BIS; roh (Median) nur berichtet."""
    pub = pub.copy()
    pub["jahr"] = pd.to_numeric(pub["Year"], errors="coerce")
    pub["ctw"] = pd.to_numeric(pub["CTW"], errors="coerce")
    pub["rtw"] = pd.to_numeric(pub["RTW"], errors="coerce")
    pub["tc"] = pd.to_numeric(pub["Times Cited, WoS Core"], errors="coerce")
    zu = pub[pub["topic"] >= 0]
    jahr_mittel = zu.groupby("topic")["jahr"].mean()
    n_pub = zu.groupby("topic").size()
    # CTW
    pc = pub.dropna(subset=["jahr", "ctw", "tc"])
    if phase == 2:
        pc = pc[pc["jahr"] <= CTW_PHASE2_BIS]
    c_res = residual_auf(np.log1p(pc["ctw"].to_numpy(float)), [np.log1p(pc["tc"].to_numpy(float)), pc["jahr"].to_numpy(float)])
    pc = pc.assign(c_res=c_res)
    pc = pc[pc["topic"] >= 0]
    gc = pc.groupby("topic")
    ctw_res = gc["c_res"].median()
    ctw_roh = gc["ctw"].median()
    n_c = gc.size()
    ctw_res[n_c < MIN_PUB_MASS] = np.nan
    ctw_roh[n_c < MIN_PUB_MASS] = np.nan
    # RTW
    pr = pub.dropna(subset=["jahr", "rtw"])
    r_res = residual_auf(np.log1p(pr["rtw"].to_numpy(float)), [pr["jahr"].to_numpy(float)])
    pr = pr.assign(r_res=r_res)
    pr = pr[pr["topic"] >= 0]
    gr = pr.groupby("topic")
    rtw_res = gr["r_res"].median()
    rtw_roh = gr["rtw"].median()
    n_r = gr.size()
    rtw_res[n_r < MIN_PUB_MASS] = np.nan
    rtw_roh[n_r < MIN_PUB_MASS] = np.nan
    return pd.DataFrame({"ctw_res": ctw_res, "ctw_roh": ctw_roh, "n_ctw": n_c, "rtw_res": rtw_res, "rtw_roh": rtw_roh,
                         "n_rtw": n_r, "jahr_mittel": jahr_mittel, "n_pub": n_pub})


def teil_e_aussen(X, gueltig, logn, masse, phase):
    """E4 bis E7 je Phase und die berichteten Zellen: partielle Spearman-Korrelation bei Kontrolle von log n und
    mittlerem Jahr; Bootstrap ueber Topics."""
    Z, dm = st.z_und_dim(X[PLAETZE].to_numpy(float), st.spalten(gueltig))
    dims = pd.DataFrame(dm, index=X.index, columns=DIMS)
    zdf = pd.DataFrame(Z, index=X.index, columns=PLAETZE)
    eo_ohne = zdf[[p for p in EO_OHNE_EO2 if p in gueltig]].mean(axis=1)
    groessen = {d: dims[d] for d in DIMS}
    groessen["EO_ohne_EO2"] = eo_ohne
    for p in PLAETZE:
        groessen[p] = X[p]
    masse = masse.reindex(X.index)
    ln = pd.Series(np.asarray(logn, float), index=X.index)

    def rechne(gname, mname):
        y = masse[mname]
        ok = y.notna() & masse["jahr_mittel"].notna()
        x = groessen[gname][ok].to_numpy(float)
        yy = y[ok].to_numpy(float)
        k1, k2 = ln[ok].to_numpy(float), masse.loc[ok, "jahr_mittel"].to_numpy(float)
        if ok.sum() < 10:
            return np.nan, np.nan, np.nan, 0.0, int(ok.sum())
        v = partiell_raenge(x, yy, [k1, k2])
        lo, hi, fin = boot_stat(lambda idx: partiell_raenge(x[idx], yy[idx], [k1[idx], k2[idx]]), len(x), BOOT_E, SEED_E)
        return v, lo, hi, fin, int(ok.sum())

    erwartet = [("E4", "IP", "ctw_res", ">0", "IP1 alt mit CTW roh 0,395 und 0,231"),
                ("E5", "IP3", "ctw_res", ">0", "IP3 alt mit CTW roh 0,161 und 0,032"),
                ("E6", "DI", "ctw_res", "<0", "DI1 bis DI4 alt mit CTW roh -0,32 bis 0,03"),
                ("E7", "EO_ohne_EO2", "rtw_res", ">0", "EO2 alt mit RTW roh 0,425 und 0,210")]
    zellen = []
    for name, gname, mname, erw, vw in erwartet:
        v, lo, hi, fin, n_ = rechne(gname, mname)
        zellen.append(zelle(f"{name}_P{phase}", f"{gname} mit {mname}, partiell auf log n und mittleres Jahr", erw, v, lo, hi, fin,
                            vorwissen=vw, topics=n_))
    def eintrag(v, lo, hi, fin, n_=None):
        # Korrektur nach Pruefung: auch nur berichtete Kennzahlen tragen den Anteil endlicher Ziehungen und das
        # Urteil "bestimmbar" (Abschnitt 1, Intervalle: unter 99 % endlich gilt als nicht bestimmbar)
        e = {"wert": r(v), "ci95": ci(lo, hi), "anteil_endlich": r(fin, 4),
             "bestimmbar": bool(np.isfinite(v) and fin >= ANTEIL_ENDLICH)}
        if n_ is not None:
            e["topics"] = n_
        return e

    berichtet = {}
    for gname in ["EO", "EO2", "IP3", "PE", "DS", "DI", "IP", "EO_ohne_EO2"]:
        for mname in ("rtw_res", "ctw_res"):
            if (gname, mname) in {("IP", "ctw_res"), ("IP3", "ctw_res"), ("DI", "ctw_res"), ("EO_ohne_EO2", "rtw_res")}:
                continue
            v, lo, hi, fin, n_ = rechne(gname, mname)
            berichtet[f"{gname} mit {mname}"] = eintrag(v, lo, hi, fin, n_)
    je_fassung = {}
    for p in PLAETZE:
        je_fassung[p] = {}
        for mname in ("rtw_res", "ctw_res", "rtw_roh", "ctw_roh"):
            v, lo, hi, fin, n_ = rechne(p, mname)
            je_fassung[p][mname] = eintrag(v, lo, hi, fin)
    roh = {}
    for gname in ["EO", "EO_ohne_EO2", "EO2", "IP", "IP3", "DI"]:
        for mname in ("rtw_roh", "ctw_roh"):
            v, lo, hi, fin, n_ = rechne(gname, mname)
            roh[f"{gname} mit {mname}"] = eintrag(v, lo, hi, fin, n_)
    return {"zellen": zellen, "berichtet": berichtet, "roh_berichtet": roh, "je_fassung": je_fassung,
            "topics_mit_mass": {"ctw": int(masse["ctw_res"].notna().sum()), "rtw": int(masse["rtw_res"].notna().sum())},
            "publikationen_ctw": int(masse["n_ctw"].fillna(0).sum()), "publikationen_rtw": int(masse["n_rtw"].fillna(0).sum())}


def teil_e_schliessung(paare, X1, g1, logn1, X2, g2, logn2, dom1, dom2):
    """E8: Delta der auf log n residualisierten Offenheit (Phase 2 minus Phase 1) mit g, partiell auf log n1."""
    def eo_res(X, gueltig, logn, fassungen=None):
        Z, dm = st.z_und_dim(X[PLAETZE].to_numpy(float), st.spalten(gueltig))
        if fassungen is None:
            eo = dm[:, DIMS.index("EO")]
        else:
            cols = [PLAETZE.index(p) for p in fassungen if p in gueltig]
            eo = Z[:, cols].mean(axis=1)
        return pd.Series(residual_auf(eo, [np.asarray(logn, float)]), index=X.index)

    d = paare.copy()
    g = d["g"].to_numpy(float)
    ln1 = np.log(d["n1"].to_numpy(float))
    p1, p2 = d["phase1_topic"].to_numpy(int), d["phase2_topic"].to_numpy(int)
    out = {}
    for name, fass in (("alle", None), ("EO2_EO4_EO5", EO_NEUTRAL)):
        e1, e2 = eo_res(X1, g1, logn1, fass), eo_res(X2, g2, logn2, fass)
        dEO = e2.loc[p2].to_numpy(float) - e1.loc[p1].to_numpy(float)
        v = partiell_raenge(dEO, g, [ln1])
        lo, hi, fin = boot_stat(lambda idx: partiell_raenge(dEO[idx], g[idx], [ln1[idx]]), len(g), BOOT_E, SEED_E)
        out[name] = (v, lo, hi, fin, dEO)
    v, lo, hi, fin, dEO = out["alle"]
    z8 = zelle("E8", "Delta Offenheit (auf log n residualisiert) mit g, partiell auf log n1", "<0", v, lo, hi, fin,
               vorwissen="-0,843 (Groessenartefakt), -0,06 mit EO2, EO4 und EO5")
    vb, lob, hib, finb, dEOb = out["EO2_EO4_EO5"]
    ueberg = {}
    tr = pd.Series([f"{dom1[a]} -> {dom2[b]}" for a, b in zip(p1, p2)])
    for k_, idx in tr.groupby(tr).groups.items():
        if len(idx) >= MIN_GRUPPE:
            ueberg[k_] = {"paare": int(len(idx)), "median_delta_EO": r(np.median(dEO[list(idx)]))}
    return {"zelle": z8, "berichtet": {"EO2_EO4_EO5": {"wert": r(vb), "ci95": ci(lob, hib), "anteil_endlich": r(finb, 4),
                                                      "bestimmbar": bool(np.isfinite(vb) and finb >= ANTEIL_ENDLICH)},
                                       "je_uebergang": ueberg}}


def experten_stichprobe(n_je_topic, seed=SEED_EXPERTEN):
    """12 Topics ab 25 Dokumenten, geschichtet nach Terzilen von n, je vier; nutzt nur n."""
    s = n_je_topic[n_je_topic >= EXPERTEN_MIN_N].sort_index()
    q1, q2 = np.quantile(s.to_numpy(float), [1 / 3, 2 / 3])
    schichten = [s[s <= q1], s[(s > q1) & (s <= q2)], s[s > q2]]
    rng = np.random.default_rng(seed)
    out = []
    for sch in schichten:
        ids = sorted(int(t) for t in sch.index)
        k = min(EXPERTEN_JE_PHASE // 3, len(ids))
        out += sorted(int(t) for t in rng.choice(ids, k, replace=False))
    return {"topics": out, "schichtgrenzen_n": [r(q1, 1), r(q2, 1)], "topics_ab_min": int(len(s))}


def bilanz(zellen):
    mit = [z for z in zellen if z["klasse"] != "nicht bestimmbar"]
    k = {c: sum(1 for z in mit if z["klasse"] == c) for c in ("bestaetigt", "vereinbar", "unbestimmt", "widersprochen")}
    return {"n": len(mit), "nicht_bestimmbar": len(zellen) - len(mit), **k, "bilanz": f"{k['bestaetigt']} von {len(mit)} bestaetigt"}


def lesart_e(zellen):
    by = {z["zelle"]: z["klasse"] for z in zellen}
    e12 = any(by.get(n) == "bestaetigt" for n in ("E1", "E2"))
    rest = [k for n, k in by.items() if n.startswith(("E4", "E5", "E6", "E7", "E8"))]
    keine_wid = not any(k == "widersprochen" for k in rest)
    alle = [k for k in by.values() if k != "nicht bestimmbar"]
    haelfte = sum(1 for k in alle if k in ("bestaetigt", "vereinbar")) >= len(alle) / 2.0 if alle else False
    if e12 and keine_wid:
        les = "gestuetzt"
    elif haelfte:
        les = "teilweise gestuetzt"
    else:
        les = "nicht gestuetzt"
    return {"I4": les, "widersprochen": sorted(n for n, k in by.items() if k == "widersprochen"),
            "I5": "traegt ueber E2 und Lauf 1, Pruefung (4)"}


# ---------------------------------------------------------------- Kontrollen und Laden
def kontrolle_eo4(r3b_ref, X_ref):
    d = (r3b_ref.reindex(X_ref.index) - X_ref["EO4"]).abs()
    if d.isna().any() or d.max() >= TOL_EO4:
        abbruch(f"EO4 R3b aus den Dokumentwerten weicht von wert_EO4 ab (max {d.max()})")
    return {"max_abs": float(f"{d.max():.3e}"), "gleich": True}


def kontrolle_k3(ref_tab, seed_tabs, anb, k3_json):
    """Rangkorrelationen je Fassung und Seed wie auswertung_eo4_k3.teil_k3report, gegen k3_ergebnis.json."""
    abw = {}
    n = 0
    for s, tab in seed_tabs.items():
        paare = anb[s]
        for p, code in K3_CODE.items():
            a = ref_tab[p].reindex(paare["ref"]).to_numpy(float)
            b = tab[p].reindex(paare["seed"]).to_numpy(float)
            ok = ~np.isnan(a) & ~np.isnan(b)
            gesp = k3_json["k3"][code]["rho_je_seed"].get(str(s))
            neu = float(spearmanr(a[ok], b[ok])[0]) if ok.sum() > 10 else None   # ungerundet gegen den gerundeten Wert
            n += 1
            if gesp is None and neu is None:
                continue
            if gesp is None or neu is None or abs(gesp - neu) > TOL_K3:
                abw[f"{p} seed {s}"] = [gesp, neu]
    if abw:
        abbruch(f"K3-Rangkorrelationen nicht reproduziert: {abw}")
    return {"geprueft": n, "gleich": True}


def kontrolle_paare(paare, n1, n2, N1, N2, z1):
    d = paare.copy()
    n1_neu = d["phase1_topic"].map(n1).astype(float)
    n2_neu = d["phase2_topic"].map(n2).astype(float)
    g_neu = np.log((n2_neu / N2) / (n1_neu / N1))
    m_neu = d["phase1_topic"].map(z1["m_ws"]).astype(float)
    i_neu = d["phase1_topic"].map(z1["wert_IP1"]).astype(float)
    # Korrektur nach Pruefung: max(skipna=False), damit ein unbekanntes Topic (NaN beim Zuordnen) oder ein fehlender
    # Wert in der Paardatei nicht durchrutscht; Paare und beide Seiten eindeutig (Mutual Best ist eins zu eins)
    fehler = {"n1": float((n1_neu - d["n1"]).abs().max(skipna=False)), "n2": float((n2_neu - d["n2"]).abs().max(skipna=False)),
              "g": float((g_neu - d["g"]).abs().max(skipna=False)), "m_ws1": float((m_neu - d["m_ws1"]).abs().max(skipna=False)),
              "ip1_1": float((i_neu - d["ip1_1"]).abs().max(skipna=False))}
    if any(not v < TOL_PAARE for v in fehler.values()) or (d["n1"] < 20).any() or (d["n2"] < 20).any():
        abbruch(f"Paare nicht reproduziert: {fehler}")
    if not (d["phase1_topic"].is_unique and d["phase2_topic"].is_unique):
        abbruch("Paare nicht eindeutig (ein Topic in mehr als einem Paar)")
    return {"paare": int(len(d)), "N1": int(N1), "N2": int(N2), "gleich": True}


def kontrolle_topics(pub, X, n):
    zu = pub[pub["topic"] >= 0]
    cnt = zu.groupby("topic").size()
    if sorted(cnt.index.astype(int)) != sorted(int(t) for t in X.index):
        abbruch("Topics der Zuordnung und der Zugehoerigkeiten stimmen nicht ueberein")
    if (cnt.reindex(X.index).to_numpy(float) != np.asarray(n, float)).any():
        abbruch("Topicgroessen n stimmen nicht ueberein")
    return {"topics": int(len(cnt)), "publikationen": int(len(pub)), "gleich": True}


PFADE = {
    1: {"zug": "output_v26_entblinden/phase1/zugehoerigkeiten.csv", "seeds": "output_v26_seeds/phase1",
        "k3": "output_v26_entwicklung/kandidaten_phase1/k3", "k3_json": "output_v26_entwicklung/kandidaten_phase1/k3_ergebnis.json",
        "kand_ref": "output_v26_entwicklung/kandidaten_phase1/referenz.csv", "best_ref": "output_v26_entwicklung/backtest_phase1/referenz.csv",
        "zert": "output_v26_zertifiziertheit/phase1", "a2": "output_v26_entwicklung/kandidaten_phase1/eo4/a2_bereinigt.npz",
        "pub": "output_neulauf_v2.5/prior/output_phase1/topic_assignments.csv"},
    2: {"zug": "output_v26_bestaetigung/phase2/entblinden/zugehoerigkeiten.csv", "seeds": "output_v26_bestaetigung/phase2/seeds",
        "k3": "output_v26_bestaetigung/phase2/kandidaten/k3", "k3_json": "output_v26_bestaetigung/phase2/kandidaten/k3_ergebnis.json",
        "kand_ref": "output_v26_bestaetigung/phase2/kandidaten/referenz.csv", "best_ref": "output_v26_bestaetigung/phase2/backtest/referenz.csv",
        "zert": "output_v26_bestaetigung/phase2/zertifiziertheit", "a2": "output_v26_bestaetigung/phase2/kandidaten/eo4/a2_bereinigt.npz",
        "pub": "output_neulauf_v2.5/prior/output_phase2/topic_assignments.csv"},
}
PAARE_DATEI = "output_v26_bestaetigung/phase2/b5_paare.csv"
PUB_SPALTEN = ["Year", "topic", "RTW", "CTW", "Times Cited, WoS Core"]


def lade_echt(zg):
    """Alle Eingaben beider Phasen; jeder Lesezugriff vorher im Zugriffsprotokoll mit Laufkennung."""
    def lies(rel, zweck):
        return zg.lies(zg.V26 / rel, zweck, SKRIPT, lauf=LAUF)

    D, quellen = {}, {}
    for ph in (1, 2):
        pf = PFADE[ph]
        d = {}
        p, s = lies(pf["zug"], "Lauf 2: Fassungswerte, Topicgroesse und Zugehoerigkeiten V2.6 je Topic")
        z = pd.read_csv(p, index_col="topic", usecols=st.SPALTEN, float_precision="round_trip")
        quellen[f"zugehoerigkeiten_phase{ph}"] = s
        X = z[[f"wert_{k}" for k in PLAETZE]].astype(float)
        X.columns = PLAETZE
        d["X"], d["n"], d["gesp"] = X, z["n"].astype(float), z[KONFIG + ["margin", "dominant"]]
        d["labels"] = {}
        for s_ in ("42_kontrolle",) + tuple(str(x) for x in SEEDS):
            p, sh = lies(f"{pf['seeds']}/labels_seed{s_}.npy", "Lauf 2: Topic-Labels eines Topic-Modell-Laufs (Faktor F6)")
            d["labels"][s_] = np.load(p).astype(np.int64)
            quellen[f"labels_seed{s_}_phase{ph}"] = sh
        p, sh = lies(f"{pf['zert']}/saetze_meta.npz", "Lauf 2: Satzindex der Zertifiziertheit (EO4 fuer Seed-Topics)")
        meta = np.load(p)
        d["meta"] = {k: meta[k] for k in ("doc", "nr", "anz", "befund")}
        quellen[f"saetze_meta_phase{ph}"] = sh
        p, sh = lies(f"{pf['zert']}/werte.npy", "Lauf 2: Zertifiziertheitswerte je Satz (EO4 fuer Seed-Topics)")
        d["werte"] = np.load(p)
        quellen[f"werte_phase{ph}"] = sh
        p, sh = lies(f"{pf['zert']}/saetze_vermerk.npy", "Lauf 2: Vermerksaetze (EO4 fuer Seed-Topics)")
        d["vermerk"] = np.load(p)
        quellen[f"vermerk_phase{ph}"] = sh
        p, sh = lies(pf["a2"], "Lauf 2: Hedge-Zaehlung je Dokument (EO4 A2b fuer Seed-Topics)")
        a2 = np.load(p)
        d["a2"] = {k: a2[k] for k in ("hedge", "woerter")}
        quellen[f"a2_phase{ph}"] = sh
        d["kand"], d["best"], d["anb"] = {}, {}, {}
        for s_ in SEEDS:
            p, sh = lies(f"{pf['k3']}/seed{s_}_kand.csv", "Lauf 2: Kandidatenfassungen der Seed-Topics (K3)")
            d["kand"][s_] = pd.read_csv(p, index_col=0)
            quellen[f"kand_seed{s_}_phase{ph}"] = sh
            p, sh = lies(f"{pf['k3']}/seed{s_}_best.csv", "Lauf 2: bestehende Fassungen der Seed-Topics (K3)")
            d["best"][s_] = pd.read_csv(p, index_col=0)
            quellen[f"best_seed{s_}_phase{ph}"] = sh
            p, sh = lies(f"{pf['k3']}/anbindung_seed{s_}.csv", "Lauf 2: Anbindung der Seed-Topics an die Referenz (K3)")
            d["anb"][s_] = pd.read_csv(p)
            quellen[f"anbindung_seed{s_}_phase{ph}"] = sh
        p, sh = lies(pf["kand_ref"], "Lauf 2: Kandidatenfassungen der Referenz (Kontrolle gegen K3)")
        d["kand_ref"] = pd.read_csv(p, index_col=0)
        quellen[f"kand_ref_phase{ph}"] = sh
        p, sh = lies(pf["best_ref"], "Lauf 2: bestehende Fassungen der Referenz (Kontrolle gegen K3)")
        d["best_ref"] = pd.read_csv(p, index_col=0)
        quellen[f"best_ref_phase{ph}"] = sh
        p, sh = lies(pf["k3_json"], "Lauf 2: K3-Ergebnis (Kontrolle der Rangkorrelationen je Seed)")
        d["k3_json"] = json.loads(Path(p).read_text(encoding="utf-8"))
        quellen[f"k3_ergebnis_phase{ph}"] = sh
        p, sh = lies(pf["pub"], "Lauf 2: je Publikation nur Year, topic, RTW, CTW und Times Cited (Aussenkriterien)")
        d["pub"] = pd.read_csv(p, usecols=PUB_SPALTEN, low_memory=False)
        quellen[f"topic_assignments_phase{ph}"] = sh
        D[ph] = d
    p, sh = lies(PAARE_DATEI, "Lauf 2: Mutual-Best-Paare mit g aus B5")
    D["paare"] = pd.read_csv(p)
    quellen["b5_paare"] = sh
    return D, quellen


def vorbereiten(D):
    """Kontrollen, Laeufe je Phase, Masse; bricht bei jeder Verletzung ab, bevor gerechnet wird."""
    V = {"kontrollen": {}, "phasen": {}}
    for ph in (1, 2):
        d = D[ph]
        X, n = d["X"], d["n"]
        logn = st.logn_aus(n)
        gueltig = st.pruefe_eingabe(ph, X, logn)
        basis = st.zugehoerigkeit(X, gueltig, st.struktur(V26))
        abgl = st.abgleich(ph, basis, d["gesp"])
        # EO4 je Dokument und R3b je Lauf
        a1b, a2b = eo4_dokumente(d["meta"], d["werte"], d["vermerk"], d["a2"])
        lab_ref = d["labels"]["42_kontrolle"]
        if len(lab_ref) != len(a1b):
            abbruch(f"Phase {ph}: Labels passen nicht zum Korpus")
        r3b_ref = eo4_r3b(a1b, a2b, lab_ref)
        if sorted(r3b_ref.index) != sorted(int(t) for t in X.index):
            abbruch(f"Phase {ph}: Topics der Kontrolllabels weichen von den Zugehoerigkeiten ab")
        k_eo4 = kontrolle_eo4(r3b_ref, X)
        # Referenztabelle fuer K3-Kontrolle (wie teil_k3report: Kandidaten und bestehende der Referenz, EO4 aus mit_r3)
        ref_tab = pd.DataFrame(index=X.index)
        for p in PLAETZE:
            if p == "EO4":
                ref_tab[p] = r3b_ref.reindex(X.index)
            elif p in K3_KAND:
                ref_tab[p] = d["kand_ref"][K3_KAND[p]].reindex(X.index)
            else:
                ref_tab[p] = d["best_ref"][K3_BEST[p]].reindex(X.index)
        abw_ref = (ref_tab - X).abs().max()
        laeufe = {"referenz": Lauf(X, gueltig)}
        seed_tabs, anb, fehlend = {}, {}, {}
        for s in SEEDS:
            lab = d["labels"][str(s)]
            if len(lab) != len(a1b):
                abbruch(f"Phase {ph}: Labels von Seed {s} passen nicht zum Korpus")
            r3b = eo4_r3b(a1b, a2b, lab)
            Xs, fehl = fassungswerte_lauf(d["kand"][s], d["best"][s], r3b, lab)
            tab = Xs.copy()
            tab["EO4"] = r3b.reindex(Xs.index)       # fuer die K3-Kontrolle ohne Medianersatz
            for p in PLAETZE:
                if p != "EO4":
                    src = d["kand"][s][K3_KAND[p]] if p in K3_KAND else d["best"][s][K3_BEST[p]]
                    tab[p] = src.reindex(Xs.index).astype(float)
            seed_tabs[s] = tab
            fehlend[s] = fehl
            a = d["anb"][s]
            if not a["seed"].is_unique or (a["jaccard"] < 0.75).any():
                abbruch(f"Phase {ph}: Anbindung von Seed {s} nicht eindeutig oder unter 0,75")
            # Korrektur nach Pruefung: auch je Referenztopic hoechstens ein Seed-Topic, und alle angebundenen Topics
            # muessen in den Laeufen vorkommen (sonst KeyError erst in auswerten)
            if not a["ref"].is_unique or not set(a["ref"].astype(int)) <= set(int(t) for t in X.index) \
                    or not set(a["seed"].astype(int)) <= set(int(t) for t in Xs.index):
                abbruch(f"Phase {ph}: Anbindung von Seed {s} nicht eindeutig je Referenztopic oder mit unbekannten Topics")
            anb[s] = a
            g_s = st.gueltige(Xs)
            if any(not any(p in g_s for p in V26[dd]) for dd in DIMS):
                abbruch(f"Phase {ph}: Seed {s} ohne gueltige Fassung in einer Dimension")
            laeufe[s] = Lauf(Xs, g_s)
        k_k3 = kontrolle_k3(ref_tab, seed_tabs, anb, d["k3_json"])
        anbindung = {s: dict(zip(anb[s]["ref"].astype(int), anb[s]["seed"].astype(int))) for s in SEEDS}
        C = sorted(set.intersection(*[set(anbindung[s]) for s in SEEDS]))
        k_top = kontrolle_topics(d["pub"], X, n)
        masse = aussenmasse(d["pub"], ph)
        V["kontrollen"][ph] = {"abgleich_grundfassung": abgl, "eo4_r3b": k_eo4, "k3_rangkorrelationen": k_k3,
                               "referenztabellen_gegen_zugehoerigkeiten_max_abs": {p: float(f"{v:.3e}") for p, v in abw_ref.items()},
                               "topics_zuordnung": k_top, "fehlende_werte_seed_topics": {str(s): v for s, v in fehlend.items()},
                               "gemeinsame_menge_C": len(C), "angebunden_je_seed": {str(s): int(len(anb[s])) for s in SEEDS}}
        V["phasen"][ph] = {"X": X, "n": n, "logn": logn, "gueltig": gueltig, "basis": basis, "laeufe": laeufe,
                           "anbindung": anbindung, "C": C, "masse": masse, "pub": d["pub"]}
    z1 = D[1]["gesp"].join(D[1]["X"].add_prefix("wert_"))
    n1 = D[1]["pub"][D[1]["pub"]["topic"] >= 0].groupby("topic").size()
    n2 = D[2]["pub"][D[2]["pub"]["topic"] >= 0].groupby("topic").size()
    V["kontrollen"]["paare"] = kontrolle_paare(D["paare"], n1, n2, len(D[1]["pub"]), len(D[2]["pub"]), z1)
    V["paare"] = D["paare"]
    return V


def auswerten(V, n_sobol=N_SOBOL, boot_sobol=BOOT_SOBOL, boot_e=BOOT_E, perm_e=PERM_E):
    global BOOT_E, PERM_E
    BOOT_E, PERM_E = boot_e, perm_e
    erg = {"skript": SKRIPT, "lauf": LAUF, "vorabfestlegung": {"datei": VORAB, "sha256_16": VORAB_SHA16},
           "parameter": {"sobol": {"zeilen": n_sobol, "seed": SEED_SOBOL, "bootstrap": boot_sobol, "seed_bootstrap": SEED_BOOT_SOBOL,
                                   "gewichte": GEWICHT_SPANNE, "k": K_GITTER, "lambda": L_GITTER, "vernachlaessigbar": SOBOL_VERNACHLAESSIGBAR,
                                   "klassen": {"stabil": STABIL, "unsicher": UNSICHER}},
                         "teil_e": {"bootstrap": boot_e, "seed": SEED_E, "permutationen": perm_e, "seed_permutation": SEED_PERM,
                                    "ctw_phase2_bis": CTW_PHASE2_BIS, "min_publikationen": MIN_PUB_MASS,
                                    "experten": {"je_phase": EXPERTEN_JE_PHASE, "min_n": EXPERTEN_MIN_N, "seed": SEED_EXPERTEN}}},
           "kontrollen": V["kontrollen"], "pruefung_2": {"je_phase": {}}, "pruefung_1": {}}
    # (2)
    P2 = {}
    stab_topics = {}
    for ph in (1, 2):
        Pp = V["phasen"][ph]
        gr6 = {"F1_gewichte": 18, "F2_k": 1, "F3_lambda": 1, "F4_standardisierung": 1, "F5_ausschluss": 1, "F6_topic_modell": 1}
        gr5 = {k: v for k, v in gr6.items() if k != "F6_topic_modell"}
        awI = Auswertung(Pp["laeufe"], Pp["anbindung"], Pp["C"])
        awII = Auswertung({"referenz": Pp["laeufe"]["referenz"]}, {}, list(Pp["X"].index))
        dI = design(awI, gr6, LAEUFE, n_sobol, boot=boot_sobol)
        dII = design(awII, gr5, ("referenz",), n_sobol, boot=boot_sobol)
        P2[ph] = {}
        for name, dd in (("design_I", dI), ("design_II", dII)):
            stabz = stabilitaet_zusammenfassung(dd["stabilitaet"])
            P2[ph][name] = {k: v for k, v in dd.items() if k != "stabilitaet"}
            P2[ph][name]["stabilitaet_zusammenfassung"] = stabz
            stab_topics[f"phase{ph}_{name}"] = {str(t): {"anteil": r(a), "klasse": str(k), "basis": KONFIG[int(b)]}
                                                 for t, a, k, b in zip(dd["stabilitaet"]["topics"], dd["stabilitaet"]["anteil"],
                                                                       dd["stabilitaet"]["klasse"], dd["stabilitaet"]["basis_dom"])}
        erg["pruefung_2"]["je_phase"][str(ph)] = P2[ph]
    erg["pruefung_2"]["lesart"] = lesart_2(P2)
    erg["pruefung_2"]["stabilitaet_je_topic"] = stab_topics
    # (1)
    P1v = V["phasen"][1]
    P2v = V["phasen"][2]
    Z1, dm1 = st.z_und_dim(P1v["X"][PLAETZE].to_numpy(float), st.spalten(P1v["gueltig"]))
    dims1 = pd.DataFrame(dm1, index=P1v["X"].index, columns=DIMS)
    vor = teil_e_vorhersage(V["paare"], dims1, P1v["basis"])
    aus = {ph: teil_e_aussen(V["phasen"][ph]["X"], V["phasen"][ph]["gueltig"], V["phasen"][ph]["logn"], V["phasen"][ph]["masse"], ph)
           for ph in (1, 2)}
    schl = teil_e_schliessung(V["paare"], P1v["X"], P1v["gueltig"], P1v["logn"], P2v["X"], P2v["gueltig"], P2v["logn"],
                              P1v["basis"]["dominant"], P2v["basis"]["dominant"])
    zellen = vor["zellen"] + aus[1]["zellen"] + aus[2]["zellen"] + [schl["zelle"]]
    erg["pruefung_1"] = {"vorhersage": vor, "aussenkriterien": {str(ph): aus[ph] for ph in (1, 2)}, "schliessung": schl,
                         "erwartungsmatrix": zellen, "bilanz": bilanz(zellen), "lesart": lesart_e(zellen),
                         "experten_stichprobe": {str(ph): experten_stichprobe(V["phasen"][ph]["n"]) for ph in (1, 2)}}
    return erg


def rechnen(nur_vorpruefung=False):
    zg = st.zugriffsmodul()
    ziel = zg.AUS / "lauf2" / "lauf2_ergebnis.json"
    if ziel.exists():
        abbruch(f"{ziel.name} liegt schon vor und wird nicht ueberschrieben")
    D, quellen = lade_echt(zg)
    V = vorbereiten(D)
    if nur_vorpruefung:
        print(json.dumps({"vorpruefung": "bestanden", "kontrollen": V["kontrollen"]}, ensure_ascii=False, default=str))
        return None
    erg = auswerten(V)
    erg["quellen"] = quellen
    erg["umgebung"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                       "scipy": scipy.__version__, "skript_sha256": st.sha256(Path(__file__)),
                       "struktur_v26_sha256": st.sha256(HIER / "struktur_v26.py")}
    st.schreibe(ziel, erg)
    kurz = {"2": {ph: {dn: {"stabil": P[dn]["stabilitaet_zusammenfassung"]["anteil_stabil"],
                            "instabil": P[dn]["stabilitaet_zusammenfassung"]["anteil_instabil"],
                            "S_total_YA": {g: e["S_total"] for g, e in P[dn]["indizes"]["Y_A_anteil_andere_konfiguration"].items()}}
                       for dn in ("design_I", "design_II")} for ph, P in erg["pruefung_2"]["je_phase"].items()},
            "2_lesart": erg["pruefung_2"]["lesart"],
            "1": {z["zelle"]: (z["wert"], z["ci95"], z["klasse"]) for z in erg["pruefung_1"]["erwartungsmatrix"]},
            "1_bilanz": erg["pruefung_1"]["bilanz"], "1_lesart": erg["pruefung_1"]["lesart"]}
    print(json.dumps(kurz, ensure_ascii=False))
    return erg


# ---------------------------------------------------------------- Tests mit synthetischen Daten
def synth_korpus(n_dok, n_topics, seed, saetze_je_dok=(2, 6)):
    """Synthetischer Korpus: Labels, Satzwerte (Zertifiziertheit), Vermerke, Hedge-Zaehlung."""
    rng = np.random.default_rng(seed)
    lab = rng.integers(-1, n_topics, n_dok).astype(np.int64)
    anz = rng.integers(saetze_je_dok[0], saetze_je_dok[1] + 1, n_dok)
    anz[rng.random(n_dok) < 0.03] = 0
    doc = np.repeat(np.arange(n_dok), anz)
    nr = np.concatenate([np.arange(a) for a in anz]) if anz.sum() else np.array([], int)
    bef = rng.random(len(doc)) < 0.4
    w = rng.uniform(1, 6, len(doc))
    vermerk = rng.random(len(doc)) < 0.1
    meta = {"doc": doc.astype(np.int32), "nr": nr.astype(np.int16), "anz": anz[doc].astype(np.int16), "befund": bef}
    a2 = {"hedge": rng.integers(0, 30, n_dok), "woerter": rng.integers(5, 300, n_dok)}
    return lab, meta, w, vermerk, a2


def eo4_naiv(meta, w, vermerk, a2, lab):
    """Unabhaengige, langsame Nachrechnung von A1b, A2b und R3b je Topic (Schleifen je Dokument)."""
    n_dok = len(a2["woerter"])
    a1b = np.full(n_dok, np.nan)
    for i in range(n_dok):
        idx = [j for j in range(len(w)) if meta["doc"][j] == i and not vermerk[j]]
        if not idx:
            continue
        bef = [j for j in idx if meta["befund"][j]]
        if bef:
            a1b[i] = -np.mean([w[j] for j in bef])
        else:
            last = max(idx, key=lambda j: meta["nr"][j])
            a1b[i] = -w[last]
    a2b = np.array([1000 * a2["hedge"][i] / max(a2["woerter"][i], 1) if a2["woerter"][i] >= 20 else np.nan for i in range(n_dok)])
    tids = sorted(set(lab[lab >= 0].tolist()))
    A1 = pd.Series({t: np.nanmean(a1b[lab == t]) if np.any(~np.isnan(a1b[lab == t])) else np.nan for t in tids})
    A2 = pd.Series({t: np.nanmean(a2b[lab == t]) if np.any(~np.isnan(a2b[lab == t])) else np.nan for t in tids})
    z = lambda s: (s - s.mean()) / s.std(ddof=0)  # noqa: E731
    return (z(A1) + z(A2)) / 2


def synth_lauf(n, seed, phi=0.5):
    """Synthetische Fassungswerte eines Laufs (Kompositmodell)."""
    X, logn = st.synth(n=n, seed=seed, phi=phi)
    return X, logn


def test(n_sobol=64, boot_sobol=50, boot_e=100, perm_e=200):
    import time
    t0 = time.time()
    ok = []
    # 1 Schicht: numpy gleich pandas (entblinden-Wortlaut), auch mit Gewichten, robust und Ausschluss
    X, logn = synth_lauf(120, 1)
    g = st.gueltige(X)
    L = Lauf(X, g)
    rng = np.random.default_rng(5)
    for par in ({}, {"k": 2.0, "lam": 0.3}, {"gewicht": rng.uniform(0.75, 1.25, 18), "standard": "robust"},
                {"ohne": ("IP3",), "gewicht": rng.uniform(0.75, 1.25, 18), "k": 0.5, "lam": 0.7, "standard": "robust"}):
        m_np, d_np = L.zugehoerigkeit(**par)
        m_pd = zugehoerigkeit_pandas(X, g, **par)
        ok.append((f"Schicht numpy wie pandas {par.keys() or 'Grundfassung'}",
                   float(np.abs(m_np - m_pd[KONFIG].to_numpy()).max()) < 1e-12
                   and all(KONFIG[i] == c for i, c in zip(d_np, m_pd["dominant"]))))
    m0, _ = L.zugehoerigkeit()
    ok.append(("Grundfassung gleich struktur_v26.zugehoerigkeit",
               float(np.abs(m0 - st.zugehoerigkeit(X, g, st.struktur(V26))[KONFIG].to_numpy()).max()) < 1e-12))
    # 2 EO4-Nachbau gegen naive Rechnung
    lab, meta, w, vermerk, a2 = synth_korpus(400, 12, 2)
    a1b, a2b = eo4_dokumente(meta, w, vermerk, a2)
    r3 = eo4_r3b(a1b, a2b, lab)
    r3n = eo4_naiv(meta, w, vermerk, a2, lab)
    ok.append(("EO4 R3b wie naive Nachrechnung", float((r3 - r3n.reindex(r3.index)).abs().max()) < 1e-10))
    # 3 Parameterabbildung
    gr6 = {"F1_gewichte": 18, "F2_k": 1, "F3_lambda": 1, "F4_standardisierung": 1, "F5_ausschluss": 1, "F6_topic_modell": 1}
    u = np.zeros(23)
    p0 = parameter(u, gr6, LAEUFE)
    u1 = np.full(23, 0.999999)
    p1 = parameter(u1, gr6, LAEUFE)
    ok.append(("Parameter: Raender", p0["k"] == 0.5 and p0["lam"] == 0.3 and p0["standard"] == "klassisch" and p0["ohne"] == ()
               and p0["lauf"] == "referenz" and p1["k"] == 2.0 and p1["ohne"] == ("IP3",) and p1["lauf"] == 2026
               and abs(p0["gewicht"][0] - 0.75) < 1e-12 and abs(p1["gewicht"][0] - 1.25) < 1e-6))
    # 4 Sobol-Schaetzer an einem additiven Modell mit bekannten Indizes (Y = a x1 + b x2, Gleichverteilung): S_i = a^2/(a^2+b^2)
    rng = np.random.default_rng(7)
    nn = 4096
    A_, B_ = rng.random((nn, 2)), rng.random((nn, 2))
    f = lambda M: 3.0 * M[:, 0] + 1.0 * M[:, 1]  # noqa: E731
    fAB = {}
    for i, gname in enumerate(("x1", "x2")):
        M = A_.copy()
        M[:, i] = B_[:, i]
        fAB[gname] = f(M)
    ind = sobol_indizes(f(A_), f(B_), fAB, 50, 1)
    ok.append(("Sobol: additives Modell", abs(ind["x1"]["S_total"] - 0.9) < 0.03 and abs(ind["x2"]["S_total"] - 0.1) < 0.03
               and abs(ind["x1"]["S_erste"] - 0.9) < 0.03 and ind["x1"]["einflussreich"] and ind["x2"]["einflussreich"]))
    ind0 = sobol_indizes(f(A_), f(B_), {"x1": fAB["x1"], "x3": f(A_)}, 50, 1)
    ok.append(("Sobol: Faktor ohne Einfluss nahe 0", abs(ind0["x3"]["S_total"]) < 1e-12 and not ind0["x3"]["einflussreich"]))
    # 5 Design mit zwei Laeufen und Anbindung; k ohne Einfluss auf Y_A; Stabilitaet je Topic in [0, 1]
    Xr, _ = synth_lauf(100, 3)
    Xs, _ = synth_lauf(90, 4)
    laeufe = {"referenz": Lauf(Xr, st.gueltige(Xr)), 0: Lauf(Xs, st.gueltige(Xs)), 1: Lauf(Xs, st.gueltige(Xs)),
              7: Lauf(Xr, st.gueltige(Xr)), 2026: Lauf(Xr, st.gueltige(Xr))}
    anb = {s: {t: t for t in list(Xr.index)[:70]} for s in SEEDS}
    for s in (0, 1):
        anb[s] = {t: list(Xs.index)[i] for i, t in enumerate(list(Xr.index)[:70])}
    C = sorted(set.intersection(*[set(anb[s]) for s in SEEDS]))
    aw = Auswertung(laeufe, anb, C)
    dI = design(aw, gr6, LAEUFE, n=n_sobol, boot=boot_sobol)
    ok.append(("Design I: Auswertungen und Topics", dI["auswertungen"] == n_sobol * 8 and dI["topics"] == 70))
    ok.append(("Design I: k ohne Einfluss auf Y_A",
               abs(dI["indizes"]["Y_A_anteil_andere_konfiguration"]["F2_k"]["S_total"]) < 1e-9))
    ok.append(("Design I: Topic-Modell einflussreich auf Y_A",
               dI["indizes"]["Y_A_anteil_andere_konfiguration"]["F6_topic_modell"]["S_total"] > 0.05))
    stab = dI["stabilitaet"]
    ok.append(("Stabilitaet je Topic in [0, 1] und Klassen", bool(((stab["anteil"] >= 0) & (stab["anteil"] <= 1)).all())
               and set(stab["klasse"]).issubset({"stabil", "unsicher", "instabil"})))
    awII = Auswertung({"referenz": laeufe["referenz"]}, {}, list(Xr.index))
    dII = design(awII, {k: v for k, v in gr6.items() if k != "F6_topic_modell"}, ("referenz",), n=n_sobol, boot=boot_sobol)
    ok.append(("Design II: Grundfassung ergibt Y = 0",
               aw({"gewicht": None, "k": 1.0, "lam": 0.5, "standard": "klassisch", "ohne": (), "lauf": "referenz"})[0] == 0.0
               and awII({"gewicht": None, "k": 1.0, "lam": 0.5, "standard": "klassisch", "ohne": (), "lauf": "referenz"})[1] == 0.0))
    zs = stabilitaet_zusammenfassung(dII["stabilitaet"])
    ok.append(("Stabilitaet: Anteile summieren zu 1", abs(zs["anteil_stabil"] + zs["anteil_unsicher"] + zs["anteil_instabil"] - 1) < 1e-6))
    # 6 Teil E Hilfen: partielle Korrelation mit einer Kontrolle gleich der Formel; LOO-R2 gleich expliziter Schleife
    x, y, z_ = rng.normal(size=80), rng.normal(size=80), rng.normal(size=80)
    y = y + 0.5 * x + 0.3 * z_
    rx, ry, rz = rankdata(x), rankdata(y), rankdata(z_)
    c = np.corrcoef(np.vstack([rx, ry, rz]))
    formel = (c[0, 1] - c[0, 2] * c[1, 2]) / np.sqrt((1 - c[0, 2] ** 2) * (1 - c[1, 2] ** 2))
    ok.append(("partielle Rangkorrelation gleich Formel", abs(partiell_raenge(x, y, [z_]) - formel) < 1e-10))
    Xm = np.column_stack([np.ones(80), x, z_])
    r2, _ = loo_r2(Xm, y)
    e_loo = []
    for i in range(80):
        m = np.ones(80, bool)
        m[i] = False
        b, *_ = np.linalg.lstsq(Xm[m], y[m], rcond=None)
        e_loo.append(y[i] - Xm[i] @ b)
    r2_s = 1 - np.sum(np.square(e_loo)) / np.sum((y - y.mean()) ** 2)
    ok.append(("LOO-R2 gleich expliziter Schleife", abs(r2 - r2_s) < 1e-10))
    # 7 Zellenklassen
    ok.append(("Zellenklassen", zelle("t", "", ">0", 0.3, 0.1, 0.5, 1.0)["klasse"] == "bestaetigt"
               and zelle("t", "", ">0", 0.3, -0.1, 0.5, 1.0)["klasse"] == "vereinbar"
               and zelle("t", "", ">0", -0.3, -0.5, -0.1, 1.0)["klasse"] == "widersprochen"
               and zelle("t", "", "<0", 0.1, -0.1, 0.3, 1.0)["klasse"] == "unbestimmt"
               and zelle("t", "", "<0", -0.3, -0.5, -0.1, 1.0)["klasse"] == "bestaetigt"
               and zelle("t", "", ">0", 0.3, 0.1, 0.5, 0.5)["klasse"] == "nicht bestimmbar"))
    # 8 Aussenmasse: Residualisierung und Mindestzahl; Phase 2 nur bis 2022
    nP = 3000
    pub = pd.DataFrame({"Year": rng.integers(2016, 2026, nP), "topic": rng.integers(-1, 40, nP),
                        "Times Cited, WoS Core": rng.poisson(5, nP)})
    pub["CTW"] = np.minimum(pub["Times Cited, WoS Core"], rng.poisson(4, nP))
    pub["RTW"] = rng.poisson(10, nP)
    pub.loc[pub["topic"] == 3, "topic"] = -1  # Topic 3 ohne Publikationen
    ms = aussenmasse(pub, 2)
    ok.append(("Aussenmasse Phase 2: nur bis 2022 fuer CTW", int(ms["n_ctw"].sum()) == int(((pub["Year"] <= 2022) & (pub["topic"] >= 0)).sum())
               and int(ms["n_rtw"].sum()) == int((pub["topic"] >= 0).sum())))
    ok.append(("Aussenmasse: Mindestzahl", ms.loc[ms["n_ctw"] < 10, "ctw_res"].isna().all()))
    # 9 Expertenstichprobe: nur n, geschichtet, reproduzierbar
    nser = pd.Series(rng.integers(10, 400, 150), index=range(150))
    e1, e2 = experten_stichprobe(nser), experten_stichprobe(nser)
    ok.append(("Expertenstichprobe: 12 Topics ab 25, reproduzierbar", e1 == e2 and len(e1["topics"]) == 12
               and all(nser[t] >= 25 for t in e1["topics"])))
    # 10 Ende zu Ende auf synthetischen Phasen (Teil E): Paare, Kontrollen, Zellen
    X1, l1 = synth_lauf(146, 11)
    X2, l2 = synth_lauf(256, 12)
    X1.index = pd.Index(range(146), name="topic")
    X2.index = pd.Index(range(256), name="topic")
    n1 = pd.Series(rng.integers(25, 300, 146), index=X1.index)
    n2 = pd.Series(rng.integers(25, 300, 256), index=X2.index)
    N1, N2 = int(n1.sum() * 1.3), int(n2.sum() * 1.3)
    pa = pd.DataFrame({"phase1_topic": np.arange(105), "phase2_topic": np.arange(105) * 2})
    pa["n1"] = n1.loc[pa["phase1_topic"]].to_numpy()
    pa["n2"] = n2.loc[pa["phase2_topic"]].to_numpy()
    pa["g"] = np.log((pa["n2"] / N2) / (pa["n1"] / N1))
    b1 = st.zugehoerigkeit(X1, st.gueltige(X1), st.struktur(V26))
    b2 = st.zugehoerigkeit(X2, st.gueltige(X2), st.struktur(V26))
    pa["m_ws1"] = b1.loc[pa["phase1_topic"], "m_ws"].to_numpy()
    pa["ip1_1"] = X1.loc[pa["phase1_topic"], "IP1"].to_numpy()
    _, dm1 = st.z_und_dim(X1[PLAETZE].to_numpy(float), st.spalten(st.gueltige(X1)))
    vor = teil_e_vorhersage(pa, pd.DataFrame(dm1, index=X1.index, columns=DIMS), b1)
    ok.append(("Teil E Vorhersage: drei Zellen mit Klasse", len(vor["zellen"]) == 3 and all(z["klasse"] for z in vor["zellen"])))
    z1 = b1.join(X1.add_prefix("wert_"))
    ok.append(("Kontrolle Paare besteht", kontrolle_paare(pa, n1, n2, N1, N2, z1)["gleich"]))
    pa_f = pa.copy()
    pa_f.loc[0, "g"] += 1e-6
    ok.append(("Kontrolle Paare bricht bei Abweichung ab", st.bricht_ab(kontrolle_paare, pa_f, n1, n2, N1, N2, z1)))
    pub1 = pd.DataFrame({"Year": rng.integers(2000, 2016, int(n1.sum())), "topic": np.repeat(n1.index.to_numpy(), n1.to_numpy()),
                         "Times Cited, WoS Core": rng.poisson(8, int(n1.sum()))})
    pub1["CTW"] = np.minimum(pub1["Times Cited, WoS Core"], rng.poisson(6, len(pub1)))
    pub1["RTW"] = rng.poisson(9, len(pub1))
    ok.append(("Kontrolle Topics besteht", kontrolle_topics(pub1, X1, n1.to_numpy(float))["gleich"]))
    ms1 = aussenmasse(pub1, 1)
    au = teil_e_aussen(X1, st.gueltige(X1), np.log(n1.to_numpy(float)), ms1, 1)
    ok.append(("Teil E Aussenkriterien: vier Zellen, berichtete Zellen, je Fassung", len(au["zellen"]) == 4
               and len(au["je_fassung"]) == 18 and "EO2 mit rtw_res" in au["berichtet"]))
    sc = teil_e_schliessung(pa, X1, st.gueltige(X1), np.log(n1.to_numpy(float)), X2, st.gueltige(X2), np.log(n2.to_numpy(float)),
                            b1["dominant"], b2["dominant"])
    ok.append(("Teil E Schliessung: Zelle E8 und Uebergaenge", sc["zelle"]["zelle"] == "E8" and isinstance(sc["berichtet"]["je_uebergang"], dict)))
    zl = vor["zellen"] + au["zellen"] + [sc["zelle"]]
    bz = bilanz(zl)
    ok.append(("Bilanz zaehlt alle Klassen", bz["n"] + bz["nicht_bestimmbar"] == len(zl)
               and bz["bestaetigt"] + bz["vereinbar"] + bz["unbestimmt"] + bz["widersprochen"] == bz["n"]))
    ok.append(("Lesart I4 liefert Urteil", lesart_e(zl)["I4"] in ("gestuetzt", "teilweise gestuetzt", "nicht gestuetzt")))
    # 11 Lesart (2) Grenzfaelle
    def P_(s2, i2, i1):
        return {ph: {"design_II": {"stabilitaet_zusammenfassung": {"anteil_stabil": s2, "anteil_instabil": i2}, "indizes": {}},
                     "design_I": {"stabilitaet_zusammenfassung": {"anteil_instabil": i1}, "indizes": {}}} for ph in (1, 2)}
    ok.append(("Lesart (2): robust, eingeschraenkt, nicht robust",
               lesart_2(P_(0.6, 0.05, 0.2))["lesart"] == "robust" and lesart_2(P_(0.4, 0.05, 0.2))["lesart"] == "eingeschraenkt robust"
               and lesart_2(P_(0.6, 0.05, 0.3))["lesart"] == "nicht robust"))
    # 12 keine Werte je Dokument oder Topic ausser Stabilitaet in der Ausgabe (Struktur)
    s = json.dumps({"a": au, "v": vor, "s": sc}, ensure_ascii=False, default=str)
    ok.append(("Ausgabe Teil E ohne Listen je Topic", "topic_" not in s and len(s) < 200000))
    for name, b in ok:
        print(("OK    " if b else "FEHLER") + "  " + name)
    print(f"{sum(b for _, b in ok)} von {len(ok)} Tests bestanden ({time.time() - t0:.1f} s)")
    return all(b for _, b in ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modus", choices=["rechnen", "vorpruefung", "test"])
    a = ap.parse_args()
    if a.modus == "rechnen":
        rechnen()
    elif a.modus == "vorpruefung":
        rechnen(nur_vorpruefung=True)
    else:
        sys.exit(0 if test() else 1)


if __name__ == "__main__":
    main()
