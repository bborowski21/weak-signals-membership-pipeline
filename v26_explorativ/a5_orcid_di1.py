#!/usr/bin/env python3
"""A5 (Protokoll V2.6, 1b Punkt 8; explorativ nach der Bestaetigung vom 18.10.2026): ORCID-Zuordnung von DI1 in v2.5.

v2.5 (step02_indicators.compute_author_concentration) ordnet die ORCID eines Autors nach der Position zu: die j-te
Angabe im Feld ORCIDs gilt fuer den j-ten Namen in Author Full Names. Das Feld fuehrt aber nur die Autoren mit ORCID,
als 'Name/ID'. Dieses Skript zaehlt, wie oft die Position stimmt, rechnet DI1 wie v2.5 und mit der ORCID ueber den
Namen (wie backtest_kandidaten.py, Schritt 1b) und prueft die Folge fuer die Zugehoerigkeiten von v2.5
(step02_indicators.compute_dimension_scores und step02_memberships.compute_memberships, unveraendert importiert).

Aufruf: python3 v26_explorativ/a5_orcid_di1.py <1|2>   (Phase 1 ist die Kontrolle gegen 1b: 17.744 von 33.951, rho 0,9995)
Ausgabe: output_v26_explorativ/a5/a5_phase<N>.json, nur Kennzahlen (keine Namen, keine ORCIDs).
Jeder Lesezugriff steht vorher in output_v26_explorativ/zugriffsprotokoll.jsonl (Zeit UTC, Datei, Groesse, SHA-256,
Zweck, Skript). Aendert nichts an V2.6 (eingefroren) und nichts an v2.5.2.
"""
import contextlib
import hashlib
import io
import json
import os
import pickle
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HIER = Path(__file__).resolve().parent
V26 = HIER.parent
sys.path.insert(0, str(V26))
with contextlib.redirect_stdout(io.StringIO()):
    import step02_indicators as s2   # noqa: E402
    import step02_memberships as sm  # noqa: E402

PHASE = int(sys.argv[1])
assert PHASE in (1, 2)
JAHR_MIN, JAHR_MAX = (2000, 2015) if PHASE == 1 else (2016, 2025)
LAUF = V26 / "output_neulauf_v2.5"
DATA = LAUF / ("wos_qc_phase1_2000_2015.csv" if PHASE == 1 else "wos_qc_phase2_2016_2025.csv")
REF = LAUF / "prior" / f"output_phase{PHASE}"
AUS = V26 / "output_v26_explorativ"
OUT = AUS / "a5"
OUT.mkdir(parents=True, exist_ok=True)
PROT = AUS / "zugriffsprotokoll.jsonl"
SKRIPT = "v26_explorativ/a5_orcid_di1.py"
KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def lies(p, zweck):
    s = sha256(p)
    e = {"zeit_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "datei": str(p.relative_to(V26)),
         "groesse": p.stat().st_size, "sha256": s, "zweck": zweck, "skript": SKRIPT, "phase": PHASE}
    with open(PROT, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p, s[:16]


def norm_name(x):
    return re.sub(r"\s+", " ", x.strip().lower())


def zelle_eintraege(x):
    return [e.strip() for e in str(x).split(";") if e.strip()]


def autoren_schluessel(a_str, o_str):
    """Wie backtest_kandidaten.autoren_schluessel: ORCID ueber den Namen, sonst der normierte volle Name."""
    namen = [norm_name(x) for x in str(a_str).split(";") if x.strip()]
    karte = {}
    for e in str(o_str).split(";"):
        e = e.strip()
        if "/" in e:
            nm, oid = e.rsplit("/", 1)
            if oid.strip():
                karte[norm_name(nm)] = oid.strip()
    return [("o:" + karte[n]) if n in karte else ("n:" + n) for n in namen]


def r4(x):
    return None if x is None or (isinstance(x, float) and np.isnan(x)) else round(float(x), 4)


# Daten wie backtest_phase1.lade() bzw. step02_indicators.run(): gleiche Filter und Zeilenfolge wie die Labels
pfad, sha_data = lies(DATA, "A5: Author Full Names und ORCIDs je Dokument; nur Zaehlungen und Gini je Topic")
spalten = {"Year", "Publication Year", "Title", "Abstract", "Author Full Names", "ORCIDs"}
df = pd.read_csv(pfad, usecols=lambda c: c in spalten)
df = df.rename(columns={s: d for s, d in s2.CANON_COLUMNS.items() if s in df.columns})
txt = (df["Title"].fillna("") + ". " + df["Abstract"].fillna("")).apply(
    lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-]", " ", t.lower())).strip() if isinstance(t, str) else "")
df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
m = (df["Year"] >= JAHR_MIN) & (df["Year"] <= JAHR_MAX)
df, txt = df[m].copy(), txt[m]
df = df[(txt.str.split().str.len() >= 10).values].reset_index(drop=True)
df = df.drop(columns=["Title", "Abstract"])
pfad, sha_mr = lies(REF / "model_results.pkl", "A5: Labels des berichteten Laufs (Topic je Dokument)")
with open(pfad, "rb") as f:
    md = pickle.load(f)
labels = np.asarray(md["labels"])
del md
assert len(labels) == len(df), (len(labels), len(df))
pfad, sha_ind = lies(REF / "indicators_16.csv", "A5: Indikatoren von v2.5 (DI1 zum Abgleich, Eingabe der Zugehoerigkeiten)")
ind = pd.read_csv(pfad, index_col="topic")
pfad, sha_mem = lies(REF / "signal_memberships.csv", "A5: Zugehoerigkeiten von v2.5 zum Abgleich")
mem25 = pd.read_csv(pfad, index_col="topic")
tids = sorted(int(t) for t in set(labels[labels >= 0]))
assert tids == sorted(ind.index.astype(int).tolist())

AUT = df["Authors"].fillna("").astype(str).tolist()
ORC = df["ORCIDs"].fillna("").astype(str).tolist()

# Zaehler wie die Zweitumsetzung (autoren_csr), ueber alle Dokumente und ueber die zugeordneten
def zaehle(nur_zugeordnet):
    z = Counter()
    for i, (aut, orc) in enumerate(zip(AUT, ORC)):
        if nur_zugeordnet and labels[i] < 0:
            continue
        namen = [x for x in (norm_name(y) for y in zelle_eintraege(aut)) if x]
        omap, enamen = {}, []
        for e in zelle_eintraege(orc):
            z["orcid_eintraege"] += 1
            if "/" not in e:
                continue
            nm, oid = e.rsplit("/", 1)
            nm, oid = norm_name(nm), oid.strip()
            if not nm or not oid:
                continue
            z["orcid_eintraege_mit_schraegstrich"] += 1
            enamen.append(nm)
            omap[nm] = oid
        nameset = set(namen)
        for j, nm in enumerate(enamen):
            if nm in nameset:
                z["orcid_eintraege_name_passt"] += 1
                if j < len(namen) and namen[j] == nm:
                    z["orcid_eintraege_an_position_des_namens"] += 1
        z["dokumente"] += 1
        z["autorennennungen"] += len(namen)
        z["autorennennungen_mit_orcid_ueber_namen"] += sum(1 for nm in namen if nm in omap)
        if any("/" in e for e in zelle_eintraege(orc)):
            z["dokumente_mit_orcid"] += 1
        # Zuordnung wie v2.5 (nach Position): richtig, falsch (ORCID einer anderen Person), verpasst
        roh = [a.strip() for a in str(aut).split(";") if a.strip()]
        orcs = [o.strip() for o in str(orc).split(";")]
        if any("/" in o for o in orcs):
            z["struktur_dok_mit_orcid"] += 1
            z["struktur_gleich_viele_felder_wie_autoren"] += int(len(orcs) == len(roh))
            z["struktur_mit_leeren_platzhaltern"] += int(any(o == "" for o in orcs))
        pos_key = {}
        for j, name in enumerate(roh):
            if j < len(orcs) and orcs[j] and "/" in orcs[j]:
                teile = orcs[j].split("/")
                if len(teile) >= 2 and teile[-1].strip():
                    z["v25_zuweisungen"] += 1
                    if norm_name("/".join(teile[:-1])) == norm_name(name):
                        z["v25_zuweisungen_richtig"] += 1
                    else:
                        z["v25_zuweisungen_falsch"] += 1
                    pos_key[j] = teile[-1].strip()
        haeufig = Counter(norm_name(x) for x in roh)
        for j, name in enumerate(roh):
            nm = norm_name(name)
            if nm in omap and pos_key.get(j) != omap[nm]:
                z["v25_eigene_orcid_verpasst"] += 1
                z["v25_abweichung_bei_mehrfachem_namen"] += int(haeufig[nm] > 1)
    return dict(z)

z_alle = zaehle(False)
z_zug = zaehle(True)

# DI1 wie v2.5 (Position) und mit ORCID ueber den Namen (wie Schritt 1b)
with contextlib.redirect_stdout(io.StringIO()):
    di1_pos = pd.Series(s2.compute_author_concentration(df, tids, labels)).astype(float)
pro_topic = defaultdict(Counter)
for keys, t in zip((set(autoren_schluessel(a, o)) for a, o in zip(AUT, ORC)), labels):
    if t >= 0:
        pro_topic[int(t)].update(keys)
di1_name = {}
for t in tids:
    cnt = np.array(list(pro_topic[t].values()), dtype=float)
    cnt = cnt[cnt > 0]
    di1_name[t] = 1.0 if cnt.sum() < 2 else max(0.0, min(1.0, s2.gini(cnt)))
di1_name = pd.Series(di1_name).astype(float)
di1_v25 = ind["author_concentration"].astype(float)
di1_v25.index = di1_v25.index.astype(int)
d = (di1_name - di1_v25).abs()

# Folge fuer die Zugehoerigkeiten von v2.5 (Schicht unveraendert importiert)
with contextlib.redirect_stdout(io.StringIO()):
    m25 = sm.compute_memberships(ind, s2.compute_dimension_scores(ind))
    ind_k = ind.copy()
    ind_k["author_concentration"] = di1_name.reindex(ind_k.index.astype(int)).values
    mk = sm.compute_memberships(ind_k, s2.compute_dimension_scores(ind_k))
abgl_mem = float((m25[KONFIG + ["margin"]] - mem25[KONFIG + ["margin"]]).abs().max().max())
dom25, domk = m25[KONFIG].idxmax(axis=1), mk[KONFIG].idxmax(axis=1)
wechsel = int((dom25 != domk).sum())
kreuz = pd.crosstab(dom25, domk).reindex(index=KONFIG, columns=KONFIG, fill_value=0)

erg = {
    "phase": PHASE, "skript": SKRIPT, "stand_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    "quellen_sha256_16": {"wos_export": sha_data, "model_results": sha_mr, "indicators_16": sha_ind,
                          "signal_memberships": sha_mem},
    "dokumente": int(len(df)), "zugeordnete_dokumente": int((labels >= 0).sum()), "topics": len(tids),
    "zaehler_alle_dokumente": z_alle, "zaehler_zugeordnete_dokumente": z_zug,
    "abgleich_di1_v25_neu_gerechnet_gegen_indicators_16_max": r4(float((di1_pos - di1_v25).abs().max())),
    "di1_name_gegen_v25": {"rho": r4(spearmanr(di1_name.loc[tids], di1_v25.loc[tids]).correlation),
                           "max_abweichung": r4(d.max()), "mittlere_abweichung": r4(d.mean()),
                           "median_abweichung": r4(d.median()), "topics_ueber_0_01": int((d > 0.01).sum()),
                           "topics_ueber_0_05": int((d > 0.05).sum()), "mittel_v25": r4(di1_v25.mean()),
                           "mittel_name": r4(di1_name.mean())},
    "zugehoerigkeiten": {"abgleich_neu_gerechnet_gegen_signal_memberships_max": abgl_mem,
                         "dominante_wechsel": wechsel, "anteil_wechsel": r4(wechsel / len(tids)),
                         "kreuztabelle_zeilen_v25_spalten_korrigiert": kreuz.values.tolist(),
                         "reihenfolge": KONFIG,
                         "max_abweichung_je_zugehoerigkeit": {c: r4((mk[c] - m25[c]).abs().max()) for c in KONFIG},
                         "rho_m_ws": r4(spearmanr(mk["m_ws"], m25["m_ws"]).correlation),
                         "margin_unter_0_1_v25": int((m25["margin"] < 0.1).sum()),
                         "margin_unter_0_1_korrigiert": int((mk["margin"] < 0.1).sum())},
}
(OUT / f"a5_phase{PHASE}.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
print(json.dumps({k: erg[k] for k in ("phase", "dokumente", "topics", "abgleich_di1_v25_neu_gerechnet_gegen_indicators_16_max",
                                      "di1_name_gegen_v25", "zugehoerigkeiten")}, ensure_ascii=False, indent=1))
print("Zaehler (alle Dokumente):", json.dumps(z_alle, ensure_ascii=False))
