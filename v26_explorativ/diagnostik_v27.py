#!/usr/bin/env python3
"""Diagnostikpaket zur Recherche "Loesungswege V2.7" (Block D der Entscheidungsvorlage vom 28.10.2026; Auftrag Ben vom
29.10.2026). Explorative Anwendung von V2.6 nach der Bestaetigung (Protokoll Abschnitt 2, Punkt 11): aendert nichts an
V2.6, ist kein Prueflauf nach Validierungsrahmen (h)(2) (das Budget bleibt bei 2 von 3) und ist kein Auswahlkriterium.
Jede Kennzahl ist ein eigenes Ergebnis und nach dem Rahmen kein Anlass fuer sich.

Liest nur abgeleitete Groessen: zugehoerigkeiten.csv beider Phasen (Fassungswerte, n, Zugehoerigkeiten); aus
topic_assignments.csv je Publikation nur Year, topic, Document Type, Source Title, Keywords Plus, Times Cited, WoS Core,
Author Full Names und ORCIDs (keine Titel, keine Abstracts, keine Adressen); aus model_results.pkl nur labels,
embeddings_sbert und embeddings_reduced. Jeder Lesezugriff steht vorher im Zugriffsprotokoll der explorativen
Auswertungen (zugriff.lies). Vor jeder Rechnung: Pruefung beider Phasen, Abgleich der neu gerechneten Grundfassung mit
den gespeicherten Zugehoerigkeiten, Abgleich der Labels mit den Topics und Topicgroessen; jede Verletzung bricht ab.

Diagnosen je Phase (Nummern nach der Vorlage):
  K4   Rangkorrelation jeder Fassung mit log n (IP1 war im Register nicht ausgewiesen).
  R01  Keywords Plus: Anteil ohne Eintrag je Dokumenttyp, Zahl je Dokument (Quantile), mittlere Zahl je Topic gegen IP3
       und log n; IP3 gegen EO1, EO2, EO3, EO5, DS3.
  R02  Fenster: Anteil der Topics ohne Dokument im ersten Fensterjahr, Verteilung von Delta t (erstes bis letztes Jahr
       mit Dokument), Zahl der Topics mit Delta t <= 3; Kontrolle DS1 mit IP1 (Rang).
  R03  DI4 gegen mittleres jahrgangsnormiertes Zitationsniveau, Anteil unzitierter Dokumente und log n.
  R04  Review-Anteil je Topic (Quantile), Topics mit Anteil ueber 0,5 (Zahl, Groessen, DS3), DS3 gegen log n und PE1
       bis PE3, DS3 mit der Offenheit partiell auf EO2; Anteil der Dokumente bis 2009 (nur Phase 1).
  R17  Kanaele: Median der Quellengroessen, Anteil der Quellen mit hoechstens zwei Dokumenten, Anteil der Dokumente in
       Einzelquellen, Anteil der Topicdokumente in Einzelquellen gegen PE3, Proceedings-Anteil je Topic gegen PE3 und
       log n; PE2-Schale: Anteile eigen, Rauschen, fremd unter den 2n Nachbarn des Zentroids, gegen PE2 und log n.
  GR   Groesse: Autorenueberlappung je Topic (Anteil der Dokumentpaare mit gemeinsamer Kennung) gegen n; DI1 mit log n
       partiell auf DS1; beobachtete mittlere Kosinusaehnlichkeit je Topic gegen log n; kNN-Kugeln gleicher Groesse um
       zufaellige Korpuspunkte und zufaellige Teilmengen gleicher Groesse (Mittel der paarweisen Aehnlichkeit).
  SENS Sensitivitaeten der Zugehoerigkeit (Teil-D-Form, Uebereinstimmung der dominanten Konfiguration mit V2.6):
       Wahrnehmbarkeit nur aus PE1; Emergent ohne DS1; Emergent mit IP1 residualisiert auf DS1; Diffusion ohne DI4;
       DI4 in der Wirkung.
Nicht in diesem Lauf (braucht Rohexport oder Texte): Zahl der Keywords Plus gegen Referenzzahl, Reviews mit ueber 100
Referenzen vor 2010, Funding-Felder, Phrasenband gegen n.

Ausgabe: output_v26_explorativ/diagnostik_v27/diagnostik_v27_ergebnis.json, nur Kennzahlen (je Topic nur Review-Anteil,
Groesse und DS3 der Topics mit Review-Anteil ueber 0,5); eine vorhandene Ausgabe wird nicht ueberschrieben.

Aufruf (im Ordner v26_explorativ):  PYTHONDONTWRITEBYTECODE=1 python3 diagnostik_v27.py rechnen
                                    PYTHONDONTWRITEBYTECODE=1 python3 diagnostik_v27.py test   (synthetisch, liest nichts)
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import json  # noqa: E402
import pickle  # noqa: E402
import re  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import struktur_v26 as st  # noqa: E402

SKRIPT = "v26_explorativ/diagnostik_v27.py"
ZWECK = ("Diagnostikpaket Loesungswege V2.7 (Block D, Auftrag Ben 29.10.2026): explorative Anwendung, kein Prueflauf, "
         "aendert nichts an V2.6")
PLAETZE, DIMS, KONFIG, KERN, EC = st.PLAETZE, st.DIMS, st.KONFIG, st.KERN, st.EC
V26 = st.V26
abbruch, r = st.abbruch, st.r
SEED = 2910
PUB_SPALTEN = ["Year", "topic", "Document Type", "Source Title", "Keywords Plus", "Times Cited, WoS Core",
               "Author Full Names", "ORCIDs"]
PFADE = {
    1: {"zug": "output_v26_entblinden/phase1/zugehoerigkeiten.csv",
        "pub": "output_neulauf_v2.5/prior/output_phase1/topic_assignments.csv",
        "modell": "output_neulauf_v2.5/prior/output_phase1/model_results.pkl", "fenster": (2000, 2015)},
    2: {"zug": "output_v26_bestaetigung/phase2/entblinden/zugehoerigkeiten.csv",
        "pub": "output_neulauf_v2.5/prior/output_phase2/topic_assignments.csv",
        "modell": "output_neulauf_v2.5/prior/output_phase2/model_results.pkl", "fenster": (2016, 2025)},
}
KUGEL_GROESSEN = (10, 25, 50, 100, 200, 400)
KUGEL_ZIEHUNGEN = 20
PAAR_OBERGRENZE = 60000      # ab so vielen Dokumentpaaren wird die Autorenueberlappung aus gezogenen Paaren geschaetzt
QUANTILE = (0.1, 0.25, 0.5, 0.75, 0.9)

# Sensitivitaeten (Teil-D-Form); "IP1_resid" ersetzt IP1 vor der Schicht durch das Residuum auf DS1
SENS = [
    ("S1", "Wahrnehmbarkeit nur aus PE1", st.struktur(st.ersetze(PE=["PE1"])), None),
    ("S2", "Emergent ohne DS1", st.struktur(V26, ec=["IP1", "IP2", "IP3"]), None),
    ("S3", "Emergent mit IP1 residualisiert auf DS1 (nur in Emergent)", st.struktur(V26), "IP1_resid_ec"),
    ("S4", "Diffusion ohne DI4", st.struktur(st.ersetze(DI=["DI1", "DI2", "DI3"])), None),
    ("S5", "DI4 in der Wirkung", st.struktur(st.ersetze(DI=["DI1", "DI2", "DI3"], IP=V26["IP"] + ["DI4"])), None),
    ("S6", "IP1 ueberall residualisiert auf DS1", st.struktur(V26), "IP1_resid"),
]


# ---------------------------------------------------------------- Hilfen
def spearman(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 3 or np.ptp(a[ok]) == 0 or np.ptp(b[ok]) == 0:
        return None
    return r(float(np.corrcoef(rankdata(a[ok]), rankdata(b[ok]))[0, 1]))


def partiell(a, b, c):
    """Rangkorrelation von a und b nach Residualisierung beider auf den Rang von c (OLS mit Achsenabschnitt)."""
    a, b, c = (np.asarray(x, float) for x in (a, b, c))
    ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(c)
    if ok.sum() < 4:
        return None
    A = np.column_stack([np.ones(ok.sum()), rankdata(c[ok])])
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    ea = ra - A @ np.linalg.lstsq(A, ra, rcond=None)[0]
    eb = rb - A @ np.linalg.lstsq(A, rb, rcond=None)[0]
    if ea.std() == 0 or eb.std() == 0:
        return None
    return r(float(np.corrcoef(ea, eb)[0, 1]))


def quantile(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    if len(x) == 0:
        return None
    return {f"q{int(q * 100)}": r(float(np.quantile(x, q))) for q in QUANTILE}


def ist_review(dt):
    if not isinstance(dt, str):
        return False
    return any(t.strip().lower() == "review" for t in re.split(r"[;|]", dt))


def ist_proceedings(dt):
    return isinstance(dt, str) and "proceedings" in dt.lower()


def dokumenttyp_grob(dt):
    if not isinstance(dt, str) or not dt.strip():
        return "ohne Angabe"
    teile = [t.strip().lower() for t in re.split(r"[;|]", dt) if t.strip()]
    return "; ".join(sorted(set(teile)))


def anzahl_eintraege(s):
    """Zahl der durch ';' getrennten Eintraege; leer oder fehlend ergibt 0."""
    if not isinstance(s, str) or not s.strip():
        return 0
    return sum(1 for t in s.split(";") if t.strip())


def autorenkennungen(namen, orcids):
    """Kennung je Autor: ORCID, wenn vorhanden, sonst der normierte Name (Kleinschreibung, Leerraum vereinheitlicht).
    Vereinfachung gegenueber Praezisierung (6) (dort Zuordnung ORCID zu Name): hier zaehlen ORCIDs und Namen getrennt,
    ein Dokument bringt die Menge beider ein; fuer die Ueberlappung zweier Dokumente reicht eine gemeinsame Kennung."""
    k = set()
    if isinstance(namen, str):
        for t in namen.split(";"):
            t = re.sub(r"\s+", " ", t.strip().lower())
            if t:
                k.add("n:" + t)
    if isinstance(orcids, str):
        for t in re.findall(r"\d{4}-\d{4}-\d{4}-\d{3}[\dX]", orcids.upper()):
            k.add("o:" + t)
    return frozenset(k)


def ueberlappung(kennungen, rng):
    """Anteil der Dokumentpaare mit mindestens einer gemeinsamen Kennung; bei vielen Paaren aus gezogenen Paaren."""
    m = len(kennungen)
    if m < 2:
        return None
    paare = m * (m - 1) // 2
    if paare <= PAAR_OBERGRENZE:
        treffer = 0
        for i in range(m):
            ki = kennungen[i]
            if not ki:
                continue
            for j in range(i + 1, m):
                if ki & kennungen[j]:
                    treffer += 1
        return treffer / paare
    z = PAAR_OBERGRENZE
    i = rng.integers(0, m, size=z)
    j = rng.integers(0, m - 1, size=z)
    j = np.where(j >= i, j + 1, j)
    return float(np.mean([1.0 if (kennungen[a] & kennungen[b]) else 0.0 for a, b in zip(i, j)]))


def normiere(E):
    E = np.asarray(E, np.float64)
    n = np.linalg.norm(E, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return E / n


def mittlere_paarkosinus(E):
    """Mittel der Kosinusaehnlichkeit aller Paare verschiedener Zeilen von E (normiert)."""
    m = len(E)
    if m < 2:
        return None
    s = E.sum(axis=0)
    return float((s @ s - m) / (m * (m - 1)))


# ---------------------------------------------------------------- Kontrollen
def pruefe_pub(ph, pub, X, n, labels):
    fehlt = [c for c in PUB_SPALTEN if c not in pub.columns]
    if fehlt:
        abbruch(f"Phase {ph}: Spalten fehlen in topic_assignments ({fehlt})")
    if len(pub) != len(labels):
        abbruch(f"Phase {ph}: Zahl der Publikationen ({len(pub)}) und Labels ({len(labels)}) verschieden")
    t = pub["topic"].to_numpy()
    if not np.array_equal(t.astype(np.int64), labels.astype(np.int64)):
        abbruch(f"Phase {ph}: topic in topic_assignments und Labels in model_results stimmen nicht ueberein")
    gr = pd.Series(t[t >= 0]).value_counts()
    if sorted(gr.index.tolist()) != sorted(int(x) for x in X.index):
        abbruch(f"Phase {ph}: Topics der Labels und der Zugehoerigkeiten verschieden")
    if not all(int(gr[int(i)]) == int(n[i]) for i in X.index):
        abbruch(f"Phase {ph}: Topicgroessen aus den Labels weichen von n in den Zugehoerigkeiten ab")
    jahr = pd.to_numeric(pub["Year"], errors="coerce")
    if jahr.isna().any():
        abbruch(f"Phase {ph}: Year nicht numerisch")
    return {"publikationen": int(len(pub)), "rauschen": int((t < 0).sum()), "topics": int(len(gr))}


# ---------------------------------------------------------------- Diagnosen
def diag_k4(X, logn):
    return {p: spearman(X[p], logn) for p in PLAETZE}


def diag_r01(pub, X, logn, topic):
    kw = pub["Keywords Plus"].map(anzahl_eintraege).to_numpy()
    dt = pub["Document Type"].map(dokumenttyp_grob)
    je_typ = {}
    for typ, idx in pub.groupby(dt).groups.items():
        k = kw[np.asarray(idx)]
        if len(k) >= 20:
            je_typ[typ] = {"dokumente": int(len(k)), "anteil_ohne_keywords_plus": r(float((k == 0).mean())),
                           "mittel_zahl": r(float(k.mean()))}
    je_topic = pd.Series(kw).groupby(topic).mean()
    je_topic = je_topic.reindex(X.index.astype(int)).to_numpy()
    ohne_topic = pd.Series(kw == 0).groupby(topic).mean().reindex(X.index.astype(int)).to_numpy()
    return {"anteil_ohne_keywords_plus_gesamt": r(float((kw == 0).mean())),
            "zahl_je_dokument_quantile": quantile(kw[kw > 0]),
            "je_dokumenttyp": je_typ,
            "mittlere_zahl_je_topic_mit_IP3": spearman(je_topic, X["IP3"]),
            "mittlere_zahl_je_topic_mit_logn": spearman(je_topic, logn),
            "anteil_ohne_je_topic_mit_IP3": spearman(ohne_topic, X["IP3"]),
            "IP3_mit": {p: spearman(X["IP3"], X[p]) for p in ("EO1", "EO2", "EO3", "EO5", "DS3", "DI4", "IP2")}}


def diag_r02(pub, X, fenster, topic):
    jahr = pd.to_numeric(pub["Year"]).to_numpy()
    erst, letzt, dt = {}, {}, {}
    for t, idx in pd.Series(np.arange(len(topic))).groupby(topic).groups.items():
        if t < 0:
            continue
        j = jahr[np.asarray(idx)]
        erst[t], letzt[t] = int(j.min()), int(j.max())
        dt[t] = int(j.max() - j.min())
    ids = [int(i) for i in X.index]
    d = np.array([dt[i] for i in ids], float)
    return {"anteil_topics_ohne_dokument_im_ersten_fensterjahr": r(float(np.mean([erst[i] > fenster[0] for i in ids]))),
            "anteil_topics_ohne_dokument_im_letzten_fensterjahr": r(float(np.mean([letzt[i] < fenster[1] for i in ids]))),
            "delta_t_quantile": quantile(d), "topics_delta_t_hoechstens_3": int((d <= 3).sum()),
            "erstes_jahr_quantile": quantile([erst[i] for i in ids]),
            "DS1_mit_IP1_rang": spearman(X["DS1"], X["IP1"]), "IP1_mit_erstem_jahr": spearman(X["IP1"], [erst[i] for i in ids]),
            "DS1_mit_erstem_jahr": spearman(X["DS1"], [erst[i] for i in ids])}


def diag_r03(pub, X, logn, topic):
    tc = pd.to_numeric(pub["Times Cited, WoS Core"], errors="coerce").fillna(0.0).to_numpy(float)
    jahr = pd.to_numeric(pub["Year"]).to_numpy()
    mittel_jahr = pd.Series(tc).groupby(jahr).transform("mean").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(mittel_jahr > 0, tc / mittel_jahr, 0.0)
    ids = X.index.astype(int)
    niveau = pd.Series(x).groupby(topic).mean().reindex(ids).to_numpy()
    unzitiert = pd.Series(tc == 0).groupby(topic).mean().reindex(ids).to_numpy()
    median_x = pd.Series(x).groupby(topic).median().reindex(ids).to_numpy()
    return {"anteil_unzitiert_gesamt": r(float((tc == 0).mean())),
            "niveau_je_topic_quantile": quantile(niveau), "unzitiert_je_topic_quantile": quantile(unzitiert),
            "DI4_mit_niveau": spearman(X["DI4"], niveau), "DI4_mit_median_x": spearman(X["DI4"], median_x),
            "DI4_mit_anteil_unzitiert": spearman(X["DI4"], unzitiert), "DI4_mit_logn": spearman(X["DI4"], logn),
            "DI4_mit_IP2": spearman(X["DI4"], X["IP2"]), "niveau_mit_logn": spearman(niveau, logn),
            "IP2_mit_niveau": spearman(X["IP2"], niveau)}


def diag_r04(pub, X, logn, topic, ph, gueltig):
    rev = pub["Document Type"].map(ist_review).to_numpy()
    ids = X.index.astype(int)
    anteil = pd.Series(rev).groupby(topic).mean().reindex(ids)
    zahl = pd.Series(rev).groupby(topic).sum().reindex(ids)
    hoch = anteil[anteil > 0.5]
    dm = st.dimensionswerte(X, gueltig, V26)
    erg = {"anteil_reviews_gesamt": r(float(rev.mean())),
           "review_anteil_je_topic_quantile": quantile(anteil.to_numpy()),
           "topics_ohne_review": int((zahl == 0).sum()),
           "review_topics_ueber_0_5": {"zahl": int(len(hoch)),
                                       "je_topic": [{"topic": int(t), "anteil": r(float(hoch[t])), "n": int(np.exp(logn[list(ids).index(t)])),
                                                     "DS3": r(float(X.loc[t, "DS3"]))} for t in hoch.index]},
           "DS3_mit_logn": spearman(X["DS3"], logn),
           "DS3_mit_PE": {p: spearman(X["DS3"], X[p]) for p in ("PE1", "PE2", "PE3")},
           "DS3_mit_EO_partiell_EO2": partiell(X["DS3"], dm["EO"], X["EO2"]),
           "DS3_mit_EO_roh": spearman(X["DS3"], dm["EO"]),
           "DS3_mit_IP_roh": spearman(X["DS3"], dm["IP"]),
           "review_anteil_mit_logn": spearman(anteil.to_numpy(), logn)}
    if ph == 1:
        jahr = pd.to_numeric(pub["Year"]).to_numpy()
        erg["anteil_dokumente_bis_2009"] = r(float((jahr <= 2009).mean()))
        erg["anteil_reviews_bis_2009_unter_reviews"] = r(float((jahr[rev] <= 2009).mean())) if rev.any() else None
    return erg


def diag_r17(pub, X, logn, topic, labels, emb_red):
    quelle = pub["Source Title"].fillna("").astype(str).str.strip()
    groesse = quelle.map(quelle.value_counts())
    vc = quelle[quelle != ""].value_counts()
    median = float(vc.median()) if len(vc) else None
    ids = X.index.astype(int)
    einzel = (groesse == 1).to_numpy()
    bis_median = (groesse <= (median or 0)).to_numpy()
    proc = pub["Document Type"].map(ist_proceedings).to_numpy()
    einzel_t = pd.Series(einzel).groupby(topic).mean().reindex(ids).to_numpy()
    med_t = pd.Series(bis_median).groupby(topic).mean().reindex(ids).to_numpy()
    proc_t = pd.Series(proc).groupby(topic).mean().reindex(ids).to_numpy()
    erg = {"quellen": int(len(vc)), "median_quellengroesse": median,
           "anteil_quellen_hoechstens_zwei_dokumente": r(float((vc <= 2).mean())) if len(vc) else None,
           "anteil_dokumente_in_einzelquellen": r(float(einzel.mean())),
           "anteil_dokumente_bis_median": r(float(bis_median.mean())),
           "anteil_proceedings_gesamt": r(float(proc.mean())),
           "PE3_mit_anteil_einzelquellen_je_topic": spearman(X["PE3"], einzel_t),
           "PE3_mit_anteil_bis_median_je_topic_kontrolle": spearman(X["PE3"], med_t),
           "PE3_mit_proceedings_anteil": spearman(X["PE3"], proc_t), "PE3_mit_logn": spearman(X["PE3"], logn),
           "proceedings_anteil_mit_logn": spearman(proc_t, logn)}
    # PE2-Schale: 2n naechste Nachbarn des Zentroids in der reduzierten Einbettung
    E = np.asarray(emb_red, np.float64)
    eigen, rausch, fremd = [], [], []
    for t in ids:
        idx = np.where(labels == t)[0]
        n = len(idx)
        z = E[idx].mean(axis=0)
        d = np.linalg.norm(E - z, axis=1)
        k = min(2 * n, len(E))
        nb = np.argpartition(d, k - 1)[:k]
        lab = labels[nb]
        eigen.append(float((lab == t).mean()))
        rausch.append(float((lab < 0).mean()))
        fremd.append(float(((lab >= 0) & (lab != t)).mean()))
    erg["PE2_schale"] = {"anteil_eigen_quantile": quantile(eigen), "anteil_rauschen_quantile": quantile(rausch),
                         "anteil_fremd_quantile": quantile(fremd),
                         "PE2_mit_nachgerechnetem_rauschanteil_kontrolle": spearman(X["PE2"], rausch),
                         "PE2_mit_anteil_fremd": spearman(X["PE2"], fremd), "PE2_mit_anteil_eigen": spearman(X["PE2"], eigen),
                         "anteil_eigen_mit_logn": spearman(eigen, logn), "anteil_fremd_mit_logn": spearman(fremd, logn),
                         "anteil_rauschen_mit_logn": spearman(rausch, logn)}
    return erg


def diag_groesse(pub, X, logn, topic, labels, emb, rng):
    ids = X.index.astype(int)
    kenn = [autorenkennungen(a, o) for a, o in zip(pub["Author Full Names"], pub["ORCIDs"])]
    ue = []
    for t in ids:
        idx = np.where(labels == t)[0]
        ue.append(ueberlappung([kenn[i] for i in idx], rng))
    ue = np.array([np.nan if v is None else v for v in ue], float)
    En = normiere(emb)
    beob = np.array([mittlere_paarkosinus(En[np.where(labels == t)[0]]) for t in ids], float)
    kugeln, teilmengen = {}, {}
    N = len(En)
    for g in KUGEL_GROESSEN:
        if g > N:
            continue
        k_werte, z_werte = [], []
        for _ in range(KUGEL_ZIEHUNGEN):
            c = rng.integers(0, N)
            s = En @ En[c]
            nb = np.argpartition(-s, g - 1)[:g]
            k_werte.append(mittlere_paarkosinus(En[nb]))
            z_werte.append(mittlere_paarkosinus(En[rng.choice(N, size=g, replace=False)]))
        kugeln[str(g)] = r(float(np.mean(k_werte)))
        teilmengen[str(g)] = r(float(np.mean(z_werte)))
    return {"autorenueberlappung_je_topic_quantile": quantile(ue), "autorenueberlappung_mit_logn": spearman(ue, logn),
            "autorenueberlappung_mit_DI1_kontrolle": spearman(ue, X["DI1"]),
            "DI1_mit_logn_partiell_DS1": partiell(X["DI1"], logn, X["DS1"]), "DI1_mit_logn_roh": spearman(X["DI1"], logn),
            "DI2_mit_logn_partiell_DS1": partiell(X["DI2"], logn, X["DS1"]),
            "beobachtete_mittlere_kosinus_je_topic_quantile": quantile(beob),
            "beobachtete_mittlere_kosinus_mit_logn": spearman(beob, logn), "EO3_mit_logn": spearman(X["EO3"], logn),
            "EO3_mit_beobachteter_kosinus": spearman(X["EO3"], beob),
            "knn_kugeln_mittlere_kosinus": kugeln, "zufaellige_teilmengen_mittlere_kosinus": teilmengen,
            "kugel_ziehungen": KUGEL_ZIEHUNGEN}


def diag_sens(X, gueltig, basis):
    erg = {}
    resid = X.copy()
    A = np.column_stack([np.ones(len(X)), X["DS1"].to_numpy(float)])
    y = X["IP1"].to_numpy(float)
    resid["IP1"] = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]
    for kz, name, s, modus in SENS:
        if modus == "IP1_resid":
            Xv = resid
        elif modus == "IP1_resid_ec":
            Xv = X.copy()
            Xv["IP1r"] = resid["IP1"]
            s = st.struktur(V26, ec=["DS1", "IP1r", "IP2", "IP3"])
        else:
            Xv = X
        g = [p for p in gueltig] + (["IP1r"] if "IP1r" in Xv.columns else [])
        m = st.zugehoerigkeit(Xv, g, s)
        ue = float((m["dominant"] == basis["dominant"]).mean())
        erg[kz] = {"variante": name, "uebereinstimmung": r(ue),
                   "anteile": {c: r(float((m["dominant"] == c).mean())) for c in KONFIG},
                   "mittlere_aenderung": {c: r(float((m[c] - basis[c]).abs().mean())) for c in KONFIG},
                   "klasse": "folgenarm" if ue >= st.FOLGEN_ARM else "spürbar" if ue >= st.FOLGEN_STRUKTUR else "Strukturfrage"}
    return erg


# ---------------------------------------------------------------- Ablauf
def auswerten(daten):
    if sorted(daten) != [1, 2]:
        abbruch("es werden genau die Phasen 1 und 2 erwartet")
    erg = {"phasen": {}}
    for ph in (1, 2):
        d = daten[ph]
        X, logn, gesp, pub, labels, emb, emb_red = (d[k] for k in ("X", "logn", "gesp", "pub", "labels", "emb", "emb_red"))
        gueltig = st.pruefe_eingabe(ph, X, logn)
        basis = st.zugehoerigkeit(X, gueltig, st.struktur(V26))
        abgleich = st.abgleich(ph, basis, gesp) if gesp is not None else None
        n = pd.Series(np.exp(logn), index=X.index).round().astype(int)
        kontrolle = pruefe_pub(ph, pub, X, n, labels)
        if len(emb) != len(pub) or len(emb_red) != len(pub):
            abbruch(f"Phase {ph}: Einbettungen und Publikationen verschieden lang")
        topic = pub["topic"].to_numpy().astype(np.int64)
        rng = np.random.default_rng(SEED + ph)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            erg["phasen"][ph] = {
                "abgleich_grundfassung": abgleich, "kontrolle": kontrolle, "gueltige_fassungen": len(gueltig),
                "K4": diag_k4(X, logn),
                "R01": diag_r01(pub, X, logn, topic),
                "R02": diag_r02(pub, X, PFADE[ph]["fenster"], topic),
                "R03": diag_r03(pub, X, logn, topic),
                "R04": diag_r04(pub, X, logn, topic, ph, gueltig),
                "R17": diag_r17(pub, X, logn, topic, labels, emb_red),
                "GR": diag_groesse(pub, X, logn, topic, labels, emb, rng),
                "SENS": diag_sens(X, gueltig, basis),
            }
    return erg


def lade_echt(zg):
    daten, quellen = {}, {}
    for ph in (1, 2):
        p, s = zg.lies(zg.V26 / PFADE[ph]["zug"], ZWECK + "; Fassungswerte, Topicgroesse und Zugehoerigkeiten je Topic", SKRIPT)
        try:
            z = pd.read_csv(p, index_col="topic", usecols=st.SPALTEN, float_precision="round_trip")
        except ValueError as ex:
            abbruch(f"Phase {ph}: Spalten fehlen in zugehoerigkeiten ({ex})")
        X = z[[f"wert_{k}" for k in PLAETZE]].astype(float)
        X.columns = PLAETZE
        logn, gesp = st.logn_aus(z["n"]), z[KONFIG + ["margin", "dominant"]]
        quellen[f"zugehoerigkeiten_phase{ph}"] = s
        p, s = zg.lies(zg.V26 / PFADE[ph]["pub"], ZWECK + "; je Publikation nur " + ", ".join(PUB_SPALTEN), SKRIPT)
        kopf = pd.read_csv(p, nrows=0).columns.tolist()
        fehlt = [c for c in PUB_SPALTEN if c not in kopf and c != "ORCIDs"]
        if fehlt:
            abbruch(f"Phase {ph}: Spalten fehlen in topic_assignments ({fehlt})")
        pub = pd.read_csv(p, usecols=[c for c in PUB_SPALTEN if c in kopf], low_memory=False)
        if "ORCIDs" not in pub.columns:
            pub["ORCIDs"] = ""     # ohne ORCIDs zaehlen nur die normierten Namen als Kennung
        quellen[f"topic_assignments_phase{ph}"] = s
        p, s = zg.lies(zg.V26 / PFADE[ph]["modell"], ZWECK + "; nur labels, embeddings_sbert, embeddings_reduced", SKRIPT)
        with open(p, "rb") as f:
            md = pickle.load(f)
        quellen[f"model_results_phase{ph}"] = s
        daten[ph] = {"X": X, "logn": logn, "gesp": gesp, "pub": pub, "labels": np.asarray(md["labels"]).astype(np.int64),
                     "emb": np.asarray(md["embeddings_sbert"]), "emb_red": np.asarray(md["embeddings_reduced"])}
        del md
    return daten, quellen


def rechnen():
    zg = st.zugriffsmodul()
    ziel = zg.AUS / "diagnostik_v27" / "diagnostik_v27_ergebnis.json"
    if ziel.exists():
        abbruch(f"{ziel.name} liegt schon vor und wird nicht ueberschrieben")
    daten, quellen = lade_echt(zg)
    erg = auswerten(daten)
    erg["quellen"] = quellen
    erg["umgebung"] = st.umgebung()
    erg["umgebung"]["skript"] = SKRIPT
    erg["hinweis"] = ("Explorative Anwendung von V2.6 (Block D der Entscheidungsvorlage vom 28.10.2026); kein Prueflauf, "
                      "kein Auswahlkriterium, aendert nichts an V2.6; nur Kennzahlen.")
    st.schreibe(ziel, erg)
    kurz = {ph: {"kontrolle": erg["phasen"][ph]["kontrolle"], "abgleich": erg["phasen"][ph]["abgleich_grundfassung"],
                 "K4_IP1": erg["phasen"][ph]["K4"]["IP1"], "median_quellengroesse": erg["phasen"][ph]["R17"]["median_quellengroesse"],
                 "review_topics_ueber_0_5": erg["phasen"][ph]["R04"]["review_topics_ueber_0_5"]["zahl"],
                 "DI4_mit_niveau": erg["phasen"][ph]["R03"]["DI4_mit_niveau"],
                 "SENS": {k: v["uebereinstimmung"] for k, v in erg["phasen"][ph]["SENS"].items()}} for ph in (1, 2)}
    print(json.dumps(kurz, ensure_ascii=False))
    return erg


# ---------------------------------------------------------------- Test mit synthetischen Daten
def synth_phase(ph, rng, topics=60, docs=2400):
    fenster = PFADE[ph]["fenster"]
    lab = rng.integers(0, topics, size=docs)
    lab[rng.random(docs) < 0.12] = -1
    jahr = rng.integers(fenster[0], fenster[1] + 1, size=docs)
    typen = rng.choice(["Article", "Review", "Proceedings Paper", "Article; Early Access"], size=docs, p=[0.7, 0.1, 0.15, 0.05])
    quellen = rng.choice([f"Q{i}" for i in range(400)], size=docs, p=np.r_[np.full(50, 0.012), np.full(350, 0.4 / 350)])
    kw = ["; ".join(f"k{rng.integers(0, 300)}" for _ in range(rng.integers(0, 12))) if rng.random() > 0.08 else "" for _ in range(docs)]
    tc = rng.poisson(5, size=docs) * (rng.random(docs) > 0.2)
    namen = ["; ".join(f"Autor {rng.integers(0, 900)}" for _ in range(rng.integers(1, 5))) for _ in range(docs)]
    orc = ["0000-0001-%04d-%04d" % (rng.integers(0, 10000), rng.integers(0, 10000)) if rng.random() < 0.3 else "" for _ in range(docs)]
    pub = pd.DataFrame({"Year": jahr, "topic": lab, "Document Type": typen, "Source Title": quellen, "Keywords Plus": kw,
                        "Times Cited, WoS Core": tc, "Author Full Names": namen, "ORCIDs": orc})
    zentren = rng.normal(size=(topics, 32))
    emb = np.vstack([zentren[t] + 0.8 * rng.normal(size=32) if t >= 0 else rng.normal(size=32) for t in lab])
    emb_red = np.vstack([np.array([t % 8, t // 8]) + 0.4 * rng.normal(size=2) if t >= 0 else 4 * rng.normal(size=2) for t in lab])
    ids = sorted(set(int(t) for t in lab if t >= 0))
    n = pd.Series(lab[lab >= 0]).value_counts().reindex(ids)
    X = pd.DataFrame(rng.normal(size=(len(ids), len(PLAETZE))), index=pd.Index(ids, name="topic"), columns=PLAETZE)
    X["IP1"] = 0.7 * X["DS1"] + 0.3 * rng.normal(size=len(ids))
    logn = np.log(n.to_numpy(float))
    return {"X": X, "logn": logn, "gesp": None, "pub": pub, "labels": lab, "emb": emb, "emb_red": emb_red}


def test():
    rng = np.random.default_rng(1)
    daten = {ph: synth_phase(ph, rng) for ph in (1, 2)}
    erg = auswerten(daten)
    s = json.dumps(erg, ensure_ascii=False)
    assert "NaN" not in s and "Infinity" not in s, "nicht endliche Werte in der Ausgabe"
    for ph in (1, 2):
        e = erg["phasen"][ph]
        assert e["kontrolle"]["topics"] == 60 and set(e["K4"]) == set(PLAETZE)
        assert e["R17"]["PE2_schale"]["anteil_eigen_quantile"]["q50"] > 0.3
        assert abs(e["R02"]["DS1_mit_IP1_rang"]) > 0.5
        assert all(v["uebereinstimmung"] is not None for v in e["SENS"].values())
        k = e["GR"]["knn_kugeln_mittlere_kosinus"]
        assert k["10"] > e["GR"]["zufaellige_teilmengen_mittlere_kosinus"]["10"]
    print("Test ok:", json.dumps({ph: {"K4_IP1": erg["phasen"][ph]["K4"]["IP1"],
                                       "SENS": {k: v["uebereinstimmung"] for k, v in erg["phasen"][ph]["SENS"].items()}}
                                  for ph in (1, 2)}, ensure_ascii=False))


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("modus", choices=["rechnen", "test"])
    a = ap.parse_args()
    if a.modus == "test":
        test()
    else:
        rechnen()


if __name__ == "__main__":
    main()
