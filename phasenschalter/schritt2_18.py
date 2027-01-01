#!/usr/bin/env python3
"""Schritt 2 mit den 18 Fassungen von V2.6 (Bauplan 18 Indikatoren vom 4.12.2026; Ben am 4.12.2026: die laufende Pipeline
rechnet nur noch mit den 18). Ersetzt Schritt 2 von v2.5.2 (run_phase_indicators: 16 Indikatoren, indicators_16.csv,
Zugehoerigkeiten nach v2.5.2).

Je Feld und Phase im Modus rechnung des Phasenschalters (v26_entwicklung/phase.py, V26_MODUS=rechnung). Eingaben aus
<Basis> (--basis, sonst wurzel der Tabelle): WoS-Export der Phase und model_results.pkl aus Schritt 1. Teile je Phase, jeder
als eigener Prozess mit PYTHONHASHSEED=0 wie in der Bestaetigung:
  satzprobe  nur mit --satzprobe N, vor dem Modelllauf: zertifiziertheit_mac.py auf den ersten N Abstracts (Laufzeit,
             Schaetzung fuer die ganze Phase; bei Phasen mit eingefrorenen Satzwerten deren Abweichung von der Probe). Nur
             zur Information: ein Fehler hier haelt die uebrigen Teile nicht auf
  satzwerte  EO4: Zertifiziertheit je Satz mit zertifiziertheit_mac.py (Modell lokal, CPU). Mit --satzwerte-eingefroren
             statt dessen Uebernahme der Satzwerte des eingefrorenen Modelllaufs der Phase (fuer T2 auf quantum_bisher)
  cache      Feldmatrizen der Phase (backtest_kandidaten.py cache)
  vermerke   Verlagsvermerke je Satz, Hedges ohne Vermerke (auswertung_eo4_k3.py vermerke)
  rechnen    die 18 Fassungen und die Zugehoerigkeiten
Gerechnet werden nur die 18 Fassungen: die sieben bestehenden Indikatoren (PE1 bis PE3, DS1, DS3, DI3, IP1) mit den
Funktionen aus step02_indicators.py wie in backtest_phase1.indikatoren, die zehn Kandidaten mit den Formeln aus
backtest_kandidaten.kandidaten (unveraendert uebernommen, ohne die uebrigen Kandidaten), EO4 R3B aus den bereinigten
Fassungen A1B und A2B wie in auswertung_eo4_k3.mit_r3. Die Zwischendateien liegen wie in der V2.6-Batterie
(backtest/referenz.csv, kandidaten/referenz.csv, kandidaten/eo4/referenz.csv, jeweils nur mit den benoetigten Spalten); die
18 Werte werden wie dort aus diesen Dateien gelesen. Monte-Carlo-Baender, EFA und der Zusatz zur Offenheit gehoeren zu den
Auswertungen danach.

Since V2.8 the memberships come from schicht18.py (until V2.7: entblinden.py, which stays frozen). Which of the 18 indicators
enter them is set by config.LABEL_RULE; all 18 are computed and written under both rules. Main analysis: k = 1, lambda = 0.5;
the variants are listed in schicht18.varianten() (20 under rule 2.8, 30 under rule 2.7).

Ausgaben je Phase unter <Wurzel>/phase<N>/ (Wurzel: --ausgabe oder <Basis>/<variante>/v26/<Laufkennung>):
  indicators_18.csv          Topic mal 18 Fassungen, Rohwerte so, wie V2.6 sie fuer die Zugehoerigkeiten aus den
                             Zwischendateien liest (fehlende Werte leer; genau wieder einlesen mit float_precision="round_trip")
  dimension_scores.csv       fuenf Dimensionen der Grundfassung (Mittel der z-Werte der gueltigen Fassungen); under rule 2.8
                             impact potential is the mean of IP1 and IP2, IP3 belongs to no dimension
  signal_memberships.csv     m_ws, m_trend, m_ec, m_latent und margin der Grundfassung (Spalten wie in v2.5.2)
  zugehoerigkeiten.csv       wie entblinden.py: n, Werte nach Ersetzung, Ersetzungen, Zugehoerigkeiten, Margin, dominante
                             Konfiguration, Stabilitaet im Multiversum; ohne die Spalten zum Wechsel gegenueber v2.5
  multiversum_dominant.csv, multiversum_varianten.csv   dominant configuration in every variant, one row per variant
  schritt2_18_ergebnis.json  Kennzahlen, Pruefsummen der Ausgaben, Schalter; etikett names the label rule and its indicators,
                             ausgefallene_plaetze the indicators that do not count in this phase, with the reason
Jeder Lesezugriff auf die Eingaben steht vorher mit Laufkennung und Feld im Zugriffsprotokoll der explorativen
Auswertungen (ueber phase.py; die Uebernahme eingefrorener Satzwerte ueber dieses Skript).

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/schritt2_18.py plan  --feld <Feld> --lauf <Laufkennung> [--basis <Ordner>] [--ausgabe <Ordner>]
  python3 -I -B phasenschalter/schritt2_18.py alles --feld <Feld> --lauf <Laufkennung> [--basis <Ordner>] [--ausgabe <Ordner>]
          [--phase N] [--satzwerte-eingefroren] [--satzprobe <Abstracts>]
  python3 -I -B phasenschalter/schritt2_18.py satzprobe --feld <Feld> --lauf <eigene Laufkennung> --abstracts 300 [--phase N]
          (nur die Probe des Modelllaufs, eigener Lauf; fuer die Planung der Rechenzeit vor dem vollen Lauf)
Ein abgebrochener Lauf setzt mit demselben Aufruf beim fehlenden Teil fort.

Pipeline V2.7 (Bauplan Sensitivitaet vom 17.12.2026), zwei Schalter fuer "alles":
  --sensitivitaet        weiterer Teil je Phase nach rechnen: Sensitivitaet mit den 18 Fassungen (step05_sensitivity.analysen
                         mit dem Rechner aus rechner18.py); Ausgaben unter <Wurzel>/phase<N>/sensitivitaet/. Der Teil prueft
                         zuerst, ob der Rechner die Ausgaben des Teils rechnen wiedergibt. --sens-nur waehlt Analysen,
                         --sens-raster klein rechnet je Parameter nur einen Wert (fuer Proben)
  --satzwerte-von LAUF   der Teil satzwerte uebernimmt die Satzwerte eines abgeschlossenen Laufs desselben Feldes und
                         derselben Basis (Kopie mit Pruefsumme, Lesezugriff vorher im Zugriffsprotokoll). So faellt der
                         Modelllauf nicht erneut an, wenn die Sensitivitaet zu einem abgeschlossenen Lauf nachgerechnet wird
"""
import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26 = HIER.parent
SKRIPTE = V26 / "v26_entwicklung"
sys.path.insert(0, str(HIER))
import phasen  # noqa: E402

PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
LAUF_MUSTER = r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?"
ZERT_DATEIEN = ("werte.npy", "saetze_meta.npz", "zertifiziertheit_{p}.json")
GRUND = "Schritt 2 mit den 18 Fassungen von V2.6 (schritt2_18.py)"

# Die 18 Fassungen (optimismus_phase1.AUSWAHL_E9, eingefroren mit dem Tag v2.6-frozen), in der Reihenfolge der Plaetze
FASSUNGEN = ["EO1_A1", "EO2_A1", "EO3_A1", "EO4_R3B", "EO5_A1", "PE1_BEST", "PE2_BEST", "PE3_BEST", "DS1_BEST", "DS2_A3",
             "DS3_BEST", "DI1_A1", "DI2_A1", "DI3_BEST", "DI4_A4", "IP1_BEST", "IP2_A4", "IP3_A1"]
# die sieben bestehenden Indikatoren von v2.5 darunter (Spaltennamen von step02_indicators, Reihenfolge wie bt.IND)
BESTEHENDE = ["relative_proportion_inv", "noise_ratio", "journal_specificity", "temporal_novelty", "review_absence",
              "geographic_concentration", "growth_rate"]
BESTEHENDE_CODE = dict(zip(BESTEHENDE, ["PE1_BEST", "PE2_BEST", "PE3_BEST", "DS1_BEST", "DS3_BEST", "DI3_BEST", "IP1_BEST"]))
# die zehn Kandidaten aus backtest_kandidaten darunter (Reihenfolge wie bk.KCODES)
KANDIDATEN = ["EO1_A1", "EO2_A1", "EO3_A1", "EO5_A1", "DS2_A3", "DI1_A1", "DI2_A1", "DI4_A4", "IP2_A4", "IP3_A1"]
# die bereinigten EO4-Fassungen, aus denen EO4 R3B entsteht (Eintrag vom 17.10., Bereinigung)
EO4_TEILE = ["EO4_A1B", "EO4_A2B"]
AUSGABEN = ("indicators_18.csv", "dimension_scores.csv", "signal_memberships.csv", "zugehoerigkeiten.csv",
            "multiversum_dominant.csv", "multiversum_varianten.csv")


class Abbruch(SystemExit):
    pass


def jetzt():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def uhr(t0, text):
    print(f"[{time.time() - t0:7.1f} s] {text}", flush=True)


def protokolliere(pfad, zweck, lauf, feld, phase):
    """Lesezugriff ausserhalb von phase.lies (Satzwerte eines eingefrorenen Modelllaufs) vorher ins Zugriffsprotokoll der
    explorativen Auswertungen, im Format von wiedergabe.protokolliere."""
    p = Path(pfad).resolve()
    e = {"zeit_utc": jetzt(), "datei": os.path.relpath(p, V26.resolve()), "groesse": p.stat().st_size, "sha256": sha(p),
         "zweck": zweck, "skript": "phasenschalter/schritt2_18.py", "phase": phase, "lauf": lauf, "feld": feld}
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with open(PROTOKOLL, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


# ---------------------------------------------------------------- Rechnung (laeuft im Modus rechnung des Schalters)

def etikett():
    """The label layer schicht18.py from the pipeline folder (rule in force: config.LABEL_RULE)."""
    if str(V26) not in sys.path:
        sys.path.append(str(V26))
    import indikatoren
    import schicht18
    if indikatoren.namen() != [c.split("_")[0] for c in FASSUNGEN]:
        raise SystemExit("config names other indicators, or the 18 in another order, than this script")
    return schicht18


def pruefe_auswahl(eb, opt, bt, bk):
    """Die 18 Fassungen dieses Skripts gleichen der eingefrorenen Auswahl; sonst Abbruch vor jeder Rechnung."""
    soll = [opt.AUSWAHL_E9[p][0] for p in opt.PLAETZE]
    best = [bt.CODE[c] + "_BEST" for c in BESTEHENDE]
    if (FASSUNGEN != soll or best != [BESTEHENDE_CODE[c] for c in BESTEHENDE] or FASSUNGEN != [eb.FASSUNG[p] for p in eb.PLAETZE]
            or BESTEHENDE != [c for c in bt.IND if c in BESTEHENDE] or KANDIDATEN != [c for c in bk.KCODES if c in KANDIDATEN]
            or sorted(best + KANDIDATEN + ["EO4_R3B"]) != sorted(FASSUNGEN)):
        raise SystemExit("Die 18 Fassungen dieses Skripts weichen von der eingefrorenen Auswahl (AUSWAHL_E9) ab")


def bestehende(bt, df, labels, red):
    """Die sieben bestehenden Indikatoren unter den 18, Zeile fuer Zeile wie backtest_phase1.indikatoren, ohne die
    uebrigen neun Indikatoren von v2.5. Unter den sieben ist keiner, dessen fehlende Werte dort ersetzt werden.
    DS1 misst das mittlere Erscheinungsjahr nach den neuen Rechenregeln an der Spanne der Phase (config.DS1_SPANNE)."""
    import config
    import pandas as pd
    s2 = bt.s2
    ds1_jahre = (bt.phs.JAHR_MIN, bt.phs.JAHR_MAX) if config.DS1_SPANNE == "phase" else None
    tem_df, prop = bt.tem(df, labels)
    prop.columns = prop.columns.astype(int)
    tids = sorted(set(labels[labels >= 0]))
    with contextlib.redirect_stdout(io.StringIO()):
        werte = {
            "relative_proportion_inv": s2.compute_relative_proportion(prop, tids),
            "noise_ratio": s2.compute_noise_ratio(labels, red, tids),
            "journal_specificity": s2.compute_journal_specificity(df, tids, labels),
            "temporal_novelty": s2.compute_temporal_novelty(df, tids, labels, jahre=ds1_jahre),
            "review_absence": s2.compute_review_absence(df, tids, labels),
            "geographic_concentration": s2.compute_geographic_concentration(df, tids, labels),
            "growth_rate": s2.compute_growth_rate(tem_df, tids),
        }
    ind = pd.DataFrame({k: [v.get(t, 0.5) for t in tids] for k, v in werte.items()}, index=pd.Index(tids, name="topic"))
    return ind[BESTEHENDE]


def kandidaten(bk, K, keep, lab, lauf_seed):
    """Die zehn Kandidaten unter den 18, mit den Formeln aus backtest_kandidaten.kandidaten (Zeilen unveraendert
    uebernommen), ohne die uebrigen Kandidaten und ohne Hilfswerte. Zufallszahlen je Topic und Kandidat wie dort."""
    import numpy as np
    import pandas as pd
    from scipy.sparse.csgraph import connected_components
    from scipy.stats import kendalltau, norm
    keep = np.asarray(keep)
    tids = sorted(set(lab[lab >= 0].tolist()))
    pos = {t: np.where(lab == t)[0] for t in tids}
    voll = {t: keep[pos[t]] for t in tids}
    jahr_k = K.jahr[keep]
    R = {c: {} for c in KANDIDATEN}

    # IP2 A4 und DI4 A4: Rang der Zitationen je Jahrgang, Zitationen geteilt durch das Jahrgangsmittel
    tc_k = K.tc[keep]
    pct_jahr = np.zeros(len(keep))
    tc_norm = np.zeros(len(keep))
    for y in np.unique(jahr_k):
        w = np.where(jahr_k == y)[0]
        rk = pd.Series(tc_k[w]).rank(method="average").values / len(w)
        pct_jahr[w] = rk
        mu = tc_k[w].mean()
        tc_norm[w] = tc_k[w] / mu if mu > 0 else 0.0
    # DS2 A3: Erstjahr jeder Phrase im Pseudokorpus, Anteil neuer Phrasen je Dokument, normiert je Jahrgang
    Pk = K.M["phrasen"][keep]
    Pc = Pk.tocsc()
    erst = np.full(Pc.shape[1], 10 ** 6, dtype=np.int64)
    belegt = np.diff(Pc.indptr) > 0
    if belegt.any():
        erst[belegt] = np.minimum.reduceat(jahr_k[Pc.indices], Pc.indptr[:-1][belegt])
    zeile = np.repeat(np.arange(len(keep)), np.diff(Pk.indptr))
    neu = erst[Pk.indices] >= (jahr_k[zeile] - bk.NEU_FENSTER)
    laenge_p = np.diff(Pk.indptr).astype(float)
    mit_p = laenge_p > 0
    anteil_neu = np.full(len(keep), np.nan)
    anteil_neu[mit_p] = np.bincount(zeile, weights=neu, minlength=len(keep))[mit_p] / laenge_p[mit_p]
    neu_norm = np.full(len(keep), np.nan)
    for y in np.unique(jahr_k[mit_p]):
        w = np.where(mit_p & (jahr_k == y))[0]
        neu_norm[w] = anteil_neu[w] - anteil_neu[w].mean()
    # DI1 A1: m = min(25, kleinste Topicgroesse mit Autoren)
    n_aut = {t: int((K.L["autoren"][voll[t]] > 0).sum()) for t in tids}
    m_grp = int(min(bk.M_RARE, min(n_aut.values())))
    # EO5 A1: Summenvektoren und Dokumentzahlen je Wort im Pseudokorpus
    E_k = K.E[keep]
    U_k = K.U[keep]
    E64 = E_k.astype(np.float64)
    n_w = np.asarray(U_k.sum(axis=0)).ravel()
    S_w = np.asarray(U_k.T @ E64)

    for t in tids:
        fi = voll[t]
        p = pos[t]
        n = len(fi)
        jt = K.jahr[fi]
        # EO1 A1, EO2 A1, IP3 A1, DI2 A1
        R["EO1_A1"][t] = bk.renyi2(K.M["phrasen"][fi])
        Mk = K.M["kategorien"][fi]
        r2 = bk.renyi2(Mk)
        R["EO2_A1"][t] = r2 / K.ln_k if r2 == r2 else np.nan
        R["IP3_A1"][t] = bk.renyi2(K.M["kwplus"][fi])
        R["DI2_A1"][t] = bk.lam2(K.M["institutionen"][fi])
        # EO3 A1
        v = K.E[fi].astype(np.float64)
        sv = v.sum(axis=0)
        s_beob = (sv @ sv - n) / (n * (n - 1))
        c = np.bincount(K.lbin[fi], minlength=K.G.shape[0]).astype(float)
        s_erw = (c @ K.G @ c - c @ np.diag(K.G)) / (n * (n - 1))
        R["EO3_A1"][t] = float(s_erw - s_beob)
        # DI1 A1
        Ma = K.M["autoren"][fi]
        Ma = Ma[np.asarray(Ma.sum(axis=1)).ravel() > 0]
        na = Ma.shape[0]
        rng = np.random.default_rng([lauf_seed, int(t), 4])
        if na >= m_grp >= 2:
            ks = []
            for _ in range(1 if na == m_grp else bk.R_ZIEH):
                sel = np.arange(na) if na == m_grp else rng.choice(na, m_grp, replace=False)
                S = Ma[sel]
                ks.append(connected_components(S @ S.T, directed=False)[0])
            R["DI1_A1"][t] = float(1 - (np.mean(ks) - 1) / (m_grp - 1))
        else:
            R["DI1_A1"][t] = np.nan
        # DS2 A3 (Ergaenzung 17.10.)
        okn = (jt >= bk.NEU_AB) & ~np.isnan(neu_norm[p])
        R["DS2_A3"][t] = float(neu_norm[p][okn].mean()) if okn.any() else np.nan
        # IP2 A4 (Ergaenzung 17.10.)
        R["IP2_A4"][t] = (float(kendalltau(jt, pct_jahr[p])[0]) if n >= 4 and len(np.unique(jt)) >= 2 else np.nan)
        # DI4 A4 (Ergaenzung 17.10.)
        x = tc_norm[p]
        if n >= 3 and x.sum() > 0:
            R["DI4_A4"][t] = float(2 * norm.cdf(np.std(np.log1p(x), ddof=1) / np.sqrt(2)) - 1)
        else:
            R["DI4_A4"][t] = np.nan
        # EO5 A1 (Ergaenzung 17.10.): semantische Diversitaet der Woerter ohne die Dokumente des eigenen Topics
        Ut = U_k[p]
        cols = np.unique(Ut.indices)
        if len(cols):
            Utc = Ut[:, cols].tocsr()
            m_w = n_w[cols] - np.asarray(Utc.sum(axis=0)).ravel()
            Sd = S_w[cols] - np.asarray(Utc.T @ E64[p])
            gueltig = m_w >= bk.SEMD_MIN
            semd = np.full(len(cols), np.nan)
            mm = m_w[gueltig].astype(float)
            cbar = (np.einsum("ij,ij->i", Sd[gueltig], Sd[gueltig]) - mm) / (mm * (mm - 1))
            semd[gueltig] = -np.log(np.maximum(cbar, bk.SEMD_BODEN))
            W = Utc[:, np.where(gueltig)[0]]
            anz = np.asarray(W.sum(axis=1)).ravel()
            summe = np.asarray(W @ semd[gueltig]).ravel()
            ok5 = anz >= bk.SEMD_MIN_WOERTER
            R["EO5_A1"][t] = float((summe[ok5] / anz[ok5]).mean()) if ok5.any() else np.nan
        else:
            R["EO5_A1"][t] = np.nan

    return pd.DataFrame({c: [R[c].get(t, np.nan) for t in tids] for c in KANDIDATEN}, index=pd.Index(tids, name="topic"))


def zitationsindikatoren(jahr, tc, labels, tids):
    """IP2 A4 und DI4 A4 je Topic mit den Formeln aus kandidaten() fuer eine Auswahl von Dokumenten: jahr, tc und labels
    enthalten nur die Dokumente, die zaehlen. Fuer alle Dokumente der Phase gleich den Spalten von kandidaten()."""
    import numpy as np
    import pandas as pd
    from scipy.stats import kendalltau, norm
    jahr, tc, labels = np.asarray(jahr), np.asarray(tc), np.asarray(labels)
    rang, anteil = np.zeros(len(jahr)), np.zeros(len(jahr))
    for y in np.unique(jahr):
        w = np.where(jahr == y)[0]
        rang[w] = pd.Series(tc[w]).rank(method="average").values / len(w)
        mu = tc[w].mean()
        anteil[w] = tc[w] / mu if mu > 0 else 0.0
    zeilen = []
    for t in tids:
        p = np.where(labels == t)[0]
        x = anteil[p]
        zeilen.append({
            "DI4_A4": (float(2 * norm.cdf(np.std(np.log1p(x), ddof=1) / np.sqrt(2)) - 1) if len(p) >= 3 and x.sum() > 0
                       else np.nan),
            "IP2_A4": (float(kendalltau(jahr[p], rang[p])[0]) if len(p) >= 4 and len(np.unique(jahr[p])) >= 2 else np.nan)})
    return pd.DataFrame(zeilen, index=pd.Index(list(tids), name="topic"), columns=["DI4_A4", "IP2_A4"])


def tabelle_18(bt, bk, ak):
    """Die 18 Fassungen aus den Zwischendateien, gelesen wie optimismus_phase1.tabelle (bt.lies, bk.lies_k,
    ak.lies_mit_eo4); EO4 R3B mit dem Ausdruck aus ak.mit_r3."""
    import pandas as pd
    best = pd.read_csv(bt.OUT / "referenz.csv", index_col=0)[BESTEHENDE]
    best.columns = [bt.CODE[c] + "_BEST" for c in best.columns]
    kand = bk.lies_k("referenz")[KANDIDATEN]
    e4 = pd.read_csv(ak.OUT_EO4 / "referenz.csv", index_col=0)[EO4_TEILE]
    e4["EO4_R3B"] = (ak.z(e4["EO4_A1B"]) + ak.z(e4["EO4_A2B"])) / 2
    return pd.concat([best, kand, e4], axis=1)[FASSUNGEN]


def ausgefallene(X, fehlt, gueltig, plaetze):
    """Indicators that do not count in this phase, with the reason: no values (a data field is missing, for instance) or a
    standard deviation below 0.01 across the topics (rule of V2.6). Independent of the label rule."""
    aus = {}
    for p in plaetze:
        if p not in gueltig:
            aus[p] = ("ohne Werte" if bool(fehlt[p].astype(bool).all())
                      else f"streut zu wenig, Standardabweichung {float(X[p].std()):.4f}")
    return aus


def runde(x, k=6):
    return None if x is None or x != x else round(float(x), k)


def teil_rechnen():
    """Laeuft als eigener Prozess im Modus rechnung: die 18 Fassungen und die Zugehoerigkeiten einer Phase."""
    import numpy as np
    import pandas as pd
    sys.path.insert(0, str(SKRIPTE))
    import entblinden as eb
    opt, ak, bk, bt = eb.opt, eb.ak, eb.bk, eb.bt
    phs = bt.phs
    if phs.MODUS != "rechnung":
        raise SystemExit("_rechnen nur im Modus rechnung des Phasenschalters")
    phs.aktiver_lauf()
    pruefe_auswahl(eb, opt, bt, bk)
    schicht18 = etikett()
    t0 = time.time()
    W = phs.WURZEL / phs.P
    # 1. die sieben bestehenden Indikatoren
    df, labels, _, red = bt.lade()
    bt.OUT.mkdir(parents=True, exist_ok=True)
    phs.csv_atomar(bestehende(bt, df, labels, red), bt.OUT / "referenz.csv")
    uhr(t0, f"Sieben bestehende Indikatoren: {len(df)} Dokumente, {int((labels >= 0).sum())} zugeordnet")
    # 2. die zehn Kandidaten (Zwischenspeicher aus dem Teil cache)
    K = bk.Korpus(t0)
    bk.OUT.mkdir(parents=True, exist_ok=True)
    kandidaten(bk, K, np.arange(len(K.labels)), K.labels, 0).to_csv(bk.OUT / "referenz.csv")
    uhr(t0, "Zehn Kandidaten gerechnet")
    # 3. EO4 R3B aus den Satzwerten (Teil satzwerte) und den Hedges ohne Verlagsvermerke (Teil vermerke)
    lauf_z = ak.ZERT / f"zertifiziertheit_{phs.P}.json"
    if not lauf_z.exists():
        raise SystemExit(f"Satzwerte fehlen: {lauf_z}")
    z_l = json.loads(lauf_z.read_text(encoding="utf-8"))
    x, info = ak.eo4_dokumente(len(labels))
    fehlend = [c for c in EO4_TEILE if c not in x]
    if fehlend:
        raise SystemExit(f"{', '.join(fehlend)} fehlen: zuerst den Teil vermerke rechnen")
    if z_l.get("saetze") != info["saetze"]:
        raise SystemExit("Satzzahl im Modelllauf weicht von werte.npy ab")
    ak.OUT_EO4.mkdir(parents=True, exist_ok=True)
    ak.topicwerte({c: x[c] for c in EO4_TEILE}, np.arange(len(labels)), labels).to_csv(ak.OUT_EO4 / "referenz.csv")
    uhr(t0, "EO4 A1B und A2B je Topic")
    # 4. die 18 Fassungen, gelesen wie in der V2.6-Batterie
    ref = tabelle_18(bt, bk, ak)
    # 5. memberships, margin and label (schicht18.py), then the variants
    tids = sorted(set(labels[labels >= 0].tolist()))
    D = {"tids": tids, "n": pd.Series(labels[labels >= 0]).value_counts().reindex(tids), "ref": ref}
    X, fehlt = eb.fassungswerte(D)
    gueltig = schicht18.gueltige(X)
    n = D["n"].loc[X.index]
    logn = np.log(n.astype(float))
    basis = schicht18.zugehoerigkeit(X, gueltig)
    dom, tab_mv, stabil, zus_mv = schicht18.multiversum(X, gueltig, logn, basis)
    uhr(t0, f"Zugehoerigkeiten nach Regel {schicht18.config.LABEL_RULE}: {len(X)} Topics, gueltige Fassungen {len(gueltig)} von "
            f"{len(eb.PLAETZE)}, {len(tab_mv)} Varianten")
    ausfall = ausgefallene(X, fehlt, gueltig, eb.PLAETZE)
    for p, grund in ausfall.items():
        print(f"ACHTUNG Phase {phs.PHASE}: {p} zaehlt nicht mit ({grund})", flush=True)
    zt = pd.concat([n.rename("n"), X.add_prefix("wert_"), fehlt.add_prefix("ersetzt_").astype(int), basis], axis=1)
    zt["stabil_im_multiversum"] = stabil.astype(int)
    W.mkdir(parents=True, exist_ok=True)
    ref.rename_axis("topic").to_csv(W / "indicators_18.csv")
    schicht18.dimensionswerte(X, gueltig).rename_axis("topic").to_csv(W / "dimension_scores.csv")
    basis[schicht18.KONFIG + ["margin"]].rename_axis("topic").to_csv(W / "signal_memberships.csv")
    zt.rename_axis("topic").to_csv(W / "zugehoerigkeiten.csv")
    dom.rename_axis("topic").to_csv(W / "multiversum_dominant.csv")
    tab_mv.to_csv(W / "multiversum_varianten.csv", index=False)
    sha_m = z_l.get("modell_sha16", {}).get("pytorch_model.bin")
    erg = {"feld": phs.FELD.name, "phase": phs.PHASE, "lauf": phs.LAUF_ID, "fassungen": FASSUNGEN,
           "dokumente": int(len(df)), "zugeordnet": int((labels >= 0).sum()), "topics": int(len(X)),
           "gueltige_fassungen": gueltig, "ausgefallene_plaetze": ausfall, "ersetzt_durch_median": {p: int(fehlt[p].sum()) for p in eb.PLAETZE if fehlt[p].any()},
           "fehlend_roh": {c: int(ref[c].isna().sum()) for c in FASSUNGEN if ref[c].isna().any()},
           "etikett": schicht18.beschreibung(), "parameter": {"k": schicht18.K_BASIS, "lambda": schicht18.L_BASIS},
           "besetzung": {c: int((basis["dominant"] == c).sum()) for c in schicht18.KONFIG},
           "anteile": {c: runde((basis["dominant"] == c).mean()) for c in schicht18.KONFIG},
           "margin": {"median": runde(basis["margin"].median()), "anteil_unter_0_10": runde((basis["margin"] < 0.10).mean())},
           "multiversum": zus_mv,
           "eo4": {k: info[k] for k in ("saetze", "dokumente_mit_satz", "dokumente", "anteil_befundsaetze", "vermerke")
                   if k in info},
           "modelllauf": {"saetze": z_l.get("saetze"), "abstracts": z_l.get("abstracts"), "sekunden": z_l.get("sekunden"),
                          "pytorch_model_sha16": sha_m, "sha_wie_hugging_face": sha_m == ak.HF_SHA16,
                          "versionen": z_l.get("versionen"), "plattform": z_l.get("plattform")},
           "quellen": {"daten_sha16": K.meta["daten_sha16"], "model_results_sha16": K.meta["labels_sha16"]},
           "dateien": {name: sha(W / name)[:16] for name in AUSGABEN},
           "zwischendateien": {str(f.relative_to(W)): sha(f)[:16] for f in (bt.OUT / "referenz.csv", bk.OUT / "referenz.csv",
                                                                         ak.OUT_EO4 / "referenz.csv")},
           "schalter": phs.beschreibung(), "sekunden": round(time.time() - t0, 1)}
    (W / "schritt2_18_ergebnis.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: erg[k] for k in ("phase", "topics", "gueltige_fassungen", "besetzung", "margin")},
                     ensure_ascii=False))


def teil_sensitivitaet(nur=None, raster=None):
    """Laeuft als eigener Prozess im Modus rechnung, nach dem Teil rechnen: Sensitivitaet einer Phase mit den 18
    Fassungen (step05_sensitivity.analysen mit dem Rechner aus rechner18.py)."""
    import pandas as pd
    sys.path.insert(0, str(SKRIPTE))
    import entblinden as eb
    phs = eb.bt.phs
    if phs.MODUS != "rechnung":
        raise SystemExit("_sensitivitaet nur im Modus rechnung des Phasenschalters")
    phs.aktiver_lauf()
    pruefe_auswahl(eb, eb.opt, eb.bt, eb.bk)
    t0 = time.time()
    W = phs.WURZEL / phs.P
    if not (W / "indicators_18.csv").exists():
        raise SystemExit("Die 18 Fassungen der Phase fehlen: zuerst den Teil rechnen")
    sys.path.insert(0, str(HIER))
    sys.path.insert(0, str(V26))
    import rechner18
    import step05_sensitivity as s5
    R = rechner18.Rechner18(eb)
    uhr(t0, f"Rechner bereit: {len(R.labels)} Dokumente, {len(R.X0)} Topics, {len(R.gueltig0)} gueltige Plaetze")
    endlich = lambda d: {k: (None if isinstance(v, float) and v != v or v in (float("inf"),) else v) for k, v in d.items()}
    probe = endlich(R.selbsttest(W))
    uhr(t0, "Selbsttest des Rechners: " + json.dumps(probe, ensure_ascii=False))
    if not probe["bestanden"]:
        raise SystemExit("Der Rechner gibt die 18 Fassungen oder die Zugehoerigkeiten des Teils rechnen nicht wieder")
    # Nach einer Uebernahme der Satzwerte: gibt dieser Lauf die Ausgaben des frueheren Laufs wieder?
    frueher = None
    ueb = eb.ak.ZERT / "uebernommen.json"
    if ueb.exists() and json.loads(ueb.read_text(encoding="utf-8")).get("lauf"):
        alt = json.loads(ueb.read_text(encoding="utf-8"))["lauf"]
        Wa = phs.WURZEL.parent / alt / phs.P
        frueher = {"lauf": alt}
        for name in ("indicators_18.csv", "signal_memberships.csv"):
            if (Wa / name).exists():
                x = pd.read_csv(W / name, index_col=0, float_precision="round_trip")
                y = pd.read_csv(Wa / name, index_col=0, float_precision="round_trip")
                gleich = sha(W / name) == sha(Wa / name)
                d = rechner18._abstand(x.to_numpy(float), y.to_numpy(float)) if x.shape == y.shape else float("inf")
                frueher[name] = {"bytegleich": gleich, "max_abweichung": None if d == float("inf") else d}
            else:
                frueher[name] = None
        uhr(t0, "Vergleich mit dem frueheren Lauf: " + json.dumps(frueher, ensure_ascii=False))
    out = W / "sensitivitaet"
    out.mkdir(parents=True, exist_ok=True)
    auswahl = [x.strip() for x in (nur or "").split(",") if x.strip()] or None
    erg = s5.analysen(R, out, nur=auswahl, raster=raster, melde=lambda text: uhr(t0, text))
    dateien = {f.name: sha(f)[:16] for f in sorted(out.iterdir()) if f.is_file() and f.name != "sensitivitaet_ergebnis.json"}
    bericht = {"feld": phs.FELD.name, "phase": phs.PHASE, "lauf": phs.LAUF_ID, "rechner": R.name,
               "analysen": sorted(erg), "auswahl": auswahl, "raster": raster or "voll", "selbsttest": probe,
               "frueherer_lauf": frueher, "dateien": dateien, "schalter": phs.beschreibung(),
               "sekunden": round(time.time() - t0, 1)}
    (out / "sensitivitaet_ergebnis.json").write_text(json.dumps(bericht, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps({k: bericht[k] for k in ("phase", "analysen", "raster", "sekunden")}, ensure_ascii=False))


def teil_satzprobe(abstracts):
    """Laeuft als eigener Prozess im Modus rechnung: zertifiziertheit_mac.main unveraendert auf den ersten N Abstracts der
    Phase (Ausgaben in satzprobe/). Laufzeit und Schaetzung fuer alle Saetze der Phase; hat die Phase eingefrorene
    Satzwerte (Tabelle), sonst schon eigene (Teil satzwerte), auch die Abweichung der Probe von ihnen."""
    import numpy as np
    sys.path.insert(0, str(SKRIPTE))
    import backtest_phase1 as bt
    phs = bt.phs
    if phs.MODUS != "rechnung":
        raise SystemExit("_satzprobe nur im Modus rechnung des Phasenschalters")
    phs.aktiver_lauf()
    import zertifiziertheit_mac as zm
    aus = phs.ordner("", "satzprobe")
    marke = aus / "probe.json"  # Fortsetzung nach einem Abbruch nur mit derselben Zahl an Abstracts
    if aus.exists() and (not marke.exists() or json.loads(marke.read_text(encoding="utf-8")).get("abstracts") != abstracts):
        raise SystemExit(f"{aus} stammt von einer anderen Probe; eine neue Probe braucht eine neue Laufkennung")
    aus.mkdir(parents=True, exist_ok=True)
    marke.write_text(json.dumps({"abstracts": abstracts}), encoding="utf-8")
    voll = {}
    lade = bt.lade

    def lade_teil():
        df, labels, emb, red = lade()
        voll["abstracts"] = int(len(df))
        voll["saetze"] = int(sum(len([s for s in zm.saetze(ab) if len(s.split()) >= zm.MIN_WOERTER])
                                 for ab in df["Abstract"].fillna("").astype(str)))
        voll["t_geladen"] = time.time()
        k = min(int(abstracts), len(df))
        return df.iloc[:k].reset_index(drop=True), labels[:k], emb[:k], red[:k]

    bt.lade = lade_teil
    zm.OUT = aus
    t0 = time.time()
    zm.main()
    t1 = time.time()
    res = json.loads((aus / f"zertifiziertheit_{phs.P}.json").read_text(encoding="utf-8"))
    n_probe = int(res["saetze"])
    je_satz = (t1 - voll["t_geladen"]) / max(n_probe, 1)
    erg = {"phase": phs.PHASE, "abstracts_probe": min(int(abstracts), voll["abstracts"]), "saetze_probe": n_probe,
           "abstracts_phase": voll["abstracts"], "saetze_phase": voll["saetze"],
           "sekunden_laden": round(voll["t_geladen"] - t0, 1), "sekunden_probe_nach_dem_laden": round(t1 - voll["t_geladen"], 1),
           "sekunden_je_1000_saetze": round(1000 * je_satz, 2),
           "schaetzung_minuten_ganze_phase": round(((voll["t_geladen"] - t0) + je_satz * voll["saetze"]) / 60, 1),
           "versionen": res.get("versionen"), "plattform": res.get("plattform")}
    rel = phs.PHASE_T.eingefroren.get("zertifiziertheit")
    zert = (V26 / rel) if rel else phs.ordner("", "zertifiziertheit")
    if (zert / "werte.npy").exists() and (zert / "saetze_meta.npz").exists():
        if rel:
            for name in ("werte.npy", "saetze_meta.npz"):
                protokolliere(zert / name, "Satzwerte des eingefrorenen Modelllaufs (Abgleich mit der Satzprobe)", phs.LAUF_ID,
                              phs.FELD.name, phs.PHASE)
        w_alt = np.load(zert / "werte.npy").astype(np.float64)[:n_probe]
        w_neu = np.load(aus / "werte.npy").astype(np.float64)
        m_alt, m_neu = np.load(zert / "saetze_meta.npz"), np.load(aus / "saetze_meta.npz")
        meta_gleich = all(np.array_equal(m_alt[k][:n_probe], m_neu[k]) for k in ("doc", "nr", "anz", "woerter", "befund"))
        erg["gegen_vorliegende_satzwerte"] = {
            "quelle": rel or "eigener Teil satzwerte", "saetze_verglichen": int(len(w_alt)), "satzteilung_gleich": bool(meta_gleich),
            "werte_bitgleich": int((w_alt == w_neu).sum()) if len(w_alt) == len(w_neu) else None,
            "max_abweichung": float(np.max(np.abs(w_alt - w_neu))) if len(w_alt) == len(w_neu) and len(w_neu) else None}
    (aus / "satzprobe.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(erg, ensure_ascii=False))


# ---------------------------------------------------------------- Ablauf (ausserhalb des Schalters)

def umgebung(a, nr):
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    env.update({"V26_FELD": a.feld, "V26_MODUS": "rechnung", "V26_LAUF": a.lauf, "V26_PHASE": str(nr),
                "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"})
    if a.basis:
        env["V26_BASIS"] = a.basis
    if a.ausgabe:
        env["V26_AUSGABE"] = a.ausgabe
    if os.environ.get("V26_PHASENTABELLE", "").strip():  # nur fuer synthetische Felder (T1); echte verweigert phase.py
        env["V26_PHASENTABELLE"] = os.environ["V26_PHASENTABELLE"]
    return env


def phs_aufruf(env, code):
    """Kleiner Aufruf von phase.py in der Umgebung der Rechnung (Pfade, Start, Abschluss)."""
    prog = ("import json, sys\nfrom pathlib import Path\nsys.path.insert(0, %r)\nimport phase as phs\n" % str(SKRIPTE)) + code
    r = subprocess.run([sys.executable, "-I", "-B", "-c", prog], cwd=V26, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise Abbruch((r.stdout + r.stderr).strip()[-1500:])
    return r.stdout.strip()


def ort(a, nr):
    out = phs_aufruf(umgebung(a, nr), "print(json.dumps({'wurzel': str(phs.WURZEL), 'p': phs.P, "
                                      "'zert': str(phs.ordner('', 'zertifiziertheit')), 'beschreibung': phs.beschreibung()}))")
    return json.loads(out.splitlines()[-1])


def schritte(a, ph):
    s = [("satzprobe", [str(HIER / "schritt2_18.py"), "_satzprobe", "--abstracts", str(a.satzprobe)])] if a.satzprobe else []
    uebernahme = a.satzwerte_eingefroren or getattr(a, "satzwerte_von", None)
    s += [("satzwerte", None if uebernahme else ["zertifiziertheit_mac.py"]),
          ("cache", ["backtest_kandidaten.py", "cache"]),
          ("vermerke", ["auswertung_eo4_k3.py", "vermerke"]),
          ("rechnen", [str(HIER / "schritt2_18.py"), "_rechnen"])]
    if getattr(a, "sensitivitaet", False):
        s.append(("sensitivitaet", [str(HIER / "schritt2_18.py"), "_sensitivitaet"]
                  + (["--sens-nur", a.sens_nur] if a.sens_nur else [])
                  + (["--sens-raster", a.sens_raster] if a.sens_raster else [])))
    return s


def lies_stand(W):
    f = W / "schritte.json"
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def markiere(W, name, sek, **mehr):
    st = lies_stand(W)
    st[name] = {"fertig_utc": jetzt(), "sekunden": round(sek, 1), **mehr}
    f = W / "schritte.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, f)


def fuehre_aus(env, argv, log):
    """Ein Teil als eigener Prozess (PYTHONHASHSEED=0, daher ohne -I, dafuer mit -B -s); Ausgabe laufend in Konsole und Log."""
    with open(log, "w", encoding="utf-8") as f:
        proc = subprocess.Popen([sys.executable, "-B", "-s"] + argv, cwd=SKRIPTE, env=env, stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True, bufsize=1)
        for zeile in proc.stdout:
            f.write(zeile)
            print("    " + zeile.rstrip("\n"), flush=True)
        return proc.wait()


def satzwerte_kopie(a, ph, ziel):
    """Uebernahme der Satzwerte des eingefrorenen Modelllaufs der Phase (Lesezugriff vorher im Zugriffsprotokoll)."""
    rel = ph.eingefroren.get("zertifiziertheit")
    if not rel:
        raise Abbruch(f"{a.feld}, Phase {ph.nr}: keine eingefrorenen Satzwerte in der Tabelle; ohne --satzwerte-eingefroren "
                      "rechnen")
    quelle = V26 / rel
    ziel.mkdir(parents=True, exist_ok=True)
    kopiert = {}
    for d in ZERT_DATEIEN:
        name = d.format(p=ph.p)
        protokolliere(quelle / name, "Satzwerte des eingefrorenen Modelllaufs (Uebernahme in Schritt 2 mit den 18 Fassungen)",
                      a.lauf, a.feld, ph.nr)
        shutil.copy2(quelle / name, ziel / name)
        if sha(quelle / name) != sha(ziel / name):
            raise Abbruch(f"Kopie weicht ab: {name}")
        kopiert[name] = sha(ziel / name)[:16]
    (ziel / "uebernommen.json").write_text(json.dumps({"quelle": rel, "dateien": kopiert}, ensure_ascii=False, indent=1),
                                           encoding="utf-8")


def satzwerte_von_lauf(a, ph, ziel):
    """Uebernahme der Satzwerte eines abgeschlossenen Laufs desselben Feldes und derselben Basis (Lesezugriff vorher im
    Zugriffsprotokoll). Fuer einen neuen Lauf, der zu einem abgeschlossenen etwas nachrechnet, etwa die Sensitivitaet."""
    import copy
    b = copy.copy(a)
    b.lauf = a.satzwerte_von
    o = ort(b, ph.nr)
    reg = Path(o["wurzel"]) / "lauf.json"
    if not reg.exists():
        raise Abbruch(f"Lauf {a.satzwerte_von} nicht gefunden ({os.path.relpath(reg, V26)})")
    lauf = json.loads(reg.read_text(encoding="utf-8"))["laeufe"][-1]
    if lauf.get("lauf_id") != a.satzwerte_von or not lauf.get("abgeschlossen_utc"):
        raise Abbruch(f"Lauf {a.satzwerte_von} ist nicht abgeschlossen; Satzwerte werden nur aus abgeschlossenen Laeufen "
                      "uebernommen")
    quelle = Path(o["zert"])
    ziel.mkdir(parents=True, exist_ok=True)
    kopiert = {}
    for d in ZERT_DATEIEN:
        name = d.format(p=ph.p)
        protokolliere(quelle / name, f"Satzwerte des Laufs {a.satzwerte_von} (Uebernahme in einen neuen Lauf von Schritt 2)",
                      a.lauf, a.feld, ph.nr)
        shutil.copy2(quelle / name, ziel / name)
        if sha(quelle / name) != sha(ziel / name):
            raise Abbruch(f"Kopie weicht ab: {name}")
        kopiert[name] = sha(ziel / name)[:16]
    (ziel / "uebernommen.json").write_text(json.dumps({"lauf": a.satzwerte_von, "quelle": os.path.relpath(quelle, V26),
                                                       "dateien": kopiert}, ensure_ascii=False, indent=1), encoding="utf-8")


def lauf_sichern(a, F):
    """Startet den Lauf oder setzt den offenen Lauf derselben Kennung fort. Rueckgabe: 'gestartet', 'fortgesetzt' oder
    'abgeschlossen'."""
    o = ort(a, F.phasen[0].nr)
    reg = Path(o["wurzel"]) / "lauf.json"
    if reg.exists():
        lauf = json.loads(reg.read_text(encoding="utf-8"))["laeufe"][-1]
        if lauf.get("lauf_id") == a.lauf and lauf.get("abgeschlossen_utc"):
            return "abgeschlossen"
        phs_aufruf(umgebung(a, F.phasen[0].nr), "phs.aktiver_lauf()")
        return "fortgesetzt"
    grund = GRUND + (f"; {a.grund}" if a.grund else "")
    phs_aufruf(umgebung(a, F.phasen[0].nr), f"print(json.dumps(phs.starte_lauf({grund!r})))")
    return "gestartet"


def teil_plan(a, F):
    for ph in F.phasen:
        o = ort(a, ph.nr)
        st = lies_stand(Path(o["wurzel"]) / o["p"])
        print(f"Phase {ph.nr} ({ph.jahr_min}-{ph.jahr_max}), Ausgaben unter {os.path.relpath(o['wurzel'], V26)}/{o['p']}:")
        for name, argv in schritte(a, ph):
            z = st.get(name)
            print(f"  {'fertig' if z else 'offen ':6s}  {name:10s}  {' '.join(argv) if argv else '(Uebernahme)'}"
                  f"{'  ' + z['fertig_utc'] if z else ''}")
    print(json.dumps(ort(a, F.phasen[0].nr)["beschreibung"], ensure_ascii=False))


def teil_alles(a, F):
    zustand = lauf_sichern(a, F)
    if zustand == "abgeschlossen":
        print(f"Lauf {a.lauf} ist abgeschlossen; nichts zu tun (ein neuer Lauf braucht eine neue Laufkennung)")
        return 0
    print(f"Lauf {a.lauf}: {zustand}", flush=True)
    for ph in F.phasen:
        if a.phase is not None and ph.nr != a.phase:
            continue
        env = umgebung(a, ph.nr)
        o = ort(a, ph.nr)
        W = Path(o["wurzel"]) / o["p"]
        (W / "logs").mkdir(parents=True, exist_ok=True)
        for name, argv in schritte(a, ph):
            if name in lies_stand(W):
                continue
            print(f"Phase {ph.nr}: {name} ...", flush=True)
            t0 = time.time()
            if argv is None:
                (satzwerte_von_lauf if getattr(a, "satzwerte_von", None) else satzwerte_kopie)(a, ph, Path(o["zert"]))
                rc = 0
            else:
                rc = fuehre_aus(env, argv, W / "logs" / f"{name}.log")
            sek = time.time() - t0
            if rc != 0 and name == "satzprobe":
                print(f"Phase {ph.nr}: Satzprobe ohne Ergebnis (Rueckgabe {rc}); nur zur Information, weiter mit den "
                      f"uebrigen Teilen. Protokoll in {W / 'logs'}", flush=True)
                markiere(W, name, sek, fehler=rc)
                continue
            if rc != 0:
                raise Abbruch(f"FEHLER in Phase {ph.nr}, {name} (Rueckgabe {rc}, {sek:.0f} s); Protokoll in {W / 'logs'}")
            markiere(W, name, sek)
            print(f"Phase {ph.nr}: {name} fertig ({sek:.0f} s)", flush=True)
    # Abschluss, sobald alle Phasen fertig sind
    zusammen = {"feld": F.name, "lauf": a.lauf, "phasen": {}}
    for ph in F.phasen:
        o = ort(a, ph.nr)
        W = Path(o["wurzel"]) / o["p"]
        st = lies_stand(W)
        if any(name not in st for name, _ in schritte(a, ph)):
            print(f"Phase {ph.nr} noch offen; der Lauf bleibt offen")
            return 0
        e = json.loads((W / "schritt2_18_ergebnis.json").read_text(encoding="utf-8"))
        zusammen["phasen"][ph.p] = {"topics": e["topics"], "besetzung": e["besetzung"], "gueltige_fassungen":
                                    len(e["gueltige_fassungen"]), "dateien": e["dateien"],
                                    "sekunden": {k: v["sekunden"] for k, v in st.items()}}
    datei = Path(ort(a, F.phasen[0].nr)["wurzel"]) / "schritt2_18_lauf.json"
    datei.write_text(json.dumps(zusammen, ensure_ascii=False, indent=1), encoding="utf-8")
    phs_aufruf(umgebung(a, F.phasen[0].nr),
               f"d = Path({str(datei)!r})\nprint(json.dumps(phs.schliesse_lauf(json.loads(d.read_text(encoding='utf-8')), d)))")
    print(f"Lauf {a.lauf} abgeschlossen: {os.path.relpath(datei, V26)}")
    print(json.dumps({p: {"topics": z["topics"], "besetzung": z["besetzung"]} for p, z in zusammen["phasen"].items()},
                     ensure_ascii=False))
    return 0


def teil_satzprobe_lauf(a, F):
    """Nur die Probe des Modelllaufs, in einem eigenen Lauf (Start, je Phase die Probe, Abschluss)."""
    if lauf_sichern(a, F) == "abgeschlossen":
        print(f"Lauf {a.lauf} ist abgeschlossen; eine neue Probe braucht eine neue Laufkennung")
        return 0
    erg = {}
    for ph in F.phasen:
        if a.phase is not None and ph.nr != a.phase:
            continue
        o = ort(a, ph.nr)
        W = Path(o["wurzel"]) / o["p"]
        (W / "logs").mkdir(parents=True, exist_ok=True)
        rc = fuehre_aus(umgebung(a, ph.nr), [str(HIER / "schritt2_18.py"), "_satzprobe", "--abstracts", str(a.abstracts)],
                        W / "logs" / "satzprobe.log")
        if rc != 0:
            raise Abbruch(f"FEHLER in der Satzprobe, Phase {ph.nr} (Rueckgabe {rc}); Protokoll in {W / 'logs'}")
        erg[ph.p] = json.loads((W / "satzprobe" / "satzprobe.json").read_text(encoding="utf-8"))
    datei = Path(ort(a, F.phasen[0].nr)["wurzel"]) / "satzprobe_lauf.json"
    datei.write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    phs_aufruf(umgebung(a, F.phasen[0].nr),
               f"d = Path({str(datei)!r})\nprint(json.dumps(phs.schliesse_lauf({{'satzprobe': True}}, d)))")
    print(json.dumps(erg, ensure_ascii=False))
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teil", choices=["plan", "alles", "satzprobe", "_rechnen", "_satzprobe", "_sensitivitaet"])
    ap.add_argument("--feld", default=None)
    ap.add_argument("--lauf", default=None)
    ap.add_argument("--basis", default=None, help="Ordner mit den Eingaben des Feldes (Ziel von felder_lauf.py)")
    ap.add_argument("--ausgabe", default=None, help="Ausgabewurzel (Pflicht fuer Felder mit eingefrorenen Ausgaben)")
    ap.add_argument("--phase", type=int, default=None)
    ap.add_argument("--satzwerte-eingefroren", action="store_true")
    ap.add_argument("--satzprobe", type=int, default=0, help="Probe des Modelllaufs auf so vielen Abstracts je Phase")
    ap.add_argument("--abstracts", type=int, default=300)
    ap.add_argument("--grund", default=None)
    ap.add_argument("--satzwerte-von", default=None, help="Satzwerte eines abgeschlossenen Laufs desselben Feldes uebernehmen")
    ap.add_argument("--sensitivitaet", action="store_true", help="nach rechnen die Sensitivitaet der Phase rechnen")
    ap.add_argument("--sens-nur", default=None, help="kommagetrennte Analysen der Sensitivitaet (Standard: alle)")
    ap.add_argument("--sens-raster", default=None, choices=["voll", "klein"])
    a = ap.parse_args()
    if a.teil == "_rechnen":
        teil_rechnen()
        return 0
    if a.teil == "_sensitivitaet":
        teil_sensitivitaet(a.sens_nur, a.sens_raster)
        return 0
    if a.teil == "_satzprobe":
        teil_satzprobe(a.abstracts)
        return 0
    if not a.feld or not a.lauf or not re.fullmatch(LAUF_MUSTER, a.lauf.strip()):
        raise Abbruch("--feld und --lauf angeben (Laufkennung wie im V2.6-Protokoll, etwa R-20261212)")
    a.lauf = a.lauf.strip()
    if a.satzprobe < 0 or a.abstracts < 1:
        raise Abbruch("--satzprobe und --abstracts muessen positiv sein")
    if a.satzwerte_von:
        a.satzwerte_von = a.satzwerte_von.strip()
        if a.satzwerte_eingefroren or not re.fullmatch(LAUF_MUSTER, a.satzwerte_von) or a.satzwerte_von == a.lauf:
            raise Abbruch("--satzwerte-von braucht die Kennung eines anderen, abgeschlossenen Laufs und schliesst "
                          "--satzwerte-eingefroren aus")
    F = phasen.lade().feld(a.feld)
    if a.phase is not None:
        F.phase(a.phase)
    if a.teil == "plan":
        teil_plan(a, F)
        return 0
    if a.teil == "satzprobe":
        return teil_satzprobe_lauf(a, F)
    return teil_alles(a, F)


if __name__ == "__main__":
    sys.exit(main())
