#!/usr/bin/env python3
"""T1 zum Schritt 2 mit den 18 Fassungen (schritt2_18.py) und zum Vergleich des T2 (t2_schritt2.py): synthetisch, liest
keine Daten des Projekts, schreibt nur in einen temporaeren Ordner.

Ein synthetisches Feld mit zwei Phasen (WoS-aehnliche Exporte, Labels und Einbettungen, Satzwerte eines "eingefrorenen"
Modelllaufs) wird zweimal gerechnet: mit der V2.6-Batterie im Modus test (backtest_phase1.py repro, backtest_kandidaten.py
cache und repro, auswertung_eo4_k3.py vermerke und eo4, dann der kurze Weg der Wiedergabe zu den Zugehoerigkeiten) und
mit schritt2_18.py im Modus rechnung.

  S1  Gleichheit: Vergleich des T2 je Phase ohne Abweichung (sieben bestehende Indikatoren, zehn Kandidaten, EO4 A1B und
      A2B, indicators_18.csv, zugehoerigkeiten.csv ohne die Spalten zu v2.5, Multiversum bytegleich); Zwischenstaende
      bytegleich.
  S2  Der Vergleich erkennt Abweichungen: eine geaenderte Zelle in zugehoerigkeiten.csv, in indicators_18.csv (EO4 R3B)
      und in den Kandidaten, ein geaendertes Byte im Multiversum.
  S3  Ausgaben in sich stimmig: Zugehoerigkeiten aus dimension_scores.csv bitgleich mit der Grundfassung;
      signal_memberships.csv wie die Spalten in zugehoerigkeiten.csv; Rohwerte in indicators_18.csv wie die Werte in
      zugehoerigkeiten.csv, wo nichts ersetzt ist; Pruefsummen im Ergebnis; nur die 18 Fassungen in den Zwischendateien;
      ausgefallene Plaetze mit Grund im Ergebnis und in der Ausgabe; Jahresgrenzen und Rechenregeln im Ergebnis.
  S4  Ablauf: erst Phase 1 (Lauf bleibt offen), dann der Rest (Abschluss im Register mit Ergebnisdatei); erneuter Aufruf
      tut nichts; Zugriffsprotokoll nur mit den Eingaben der Phasen und den uebernommenen Satzwerten; Verweigerungen
      (Feld mit eingefrorenen Ausgaben ohne --ausgabe, Laufkennung in falscher Form, vergebene Kennung).
  S5  Modellweg mit einem Ersatzmodell (Platzhalter fuer torch und transformers): Probe vor dem Modelllauf mit Schaetzung
      und Abgleich gegen die eingefrorenen Satzwerte (im Zugriffsprotokoll), Teil satzwerte ueber zertifiziertheit_mac.py
      mit denselben Werten wie die Probe; ein Fehler der Probe haelt die uebrigen Teile nicht auf; eigener Probelauf.
  S6  DS3 nach der Variante des Feldes: mit alpha5 andere DS3-Werte als mit prior, uebrige Fassungen gleich.
  S7  Sensitivitaet in Schritt 2 (--sensitivitaet) und Uebernahme der Satzwerte eines abgeschlossenen Laufs
      (--satzwerte-von), mit eigener Basis und Ordnern je Lauf: Lauf B uebernimmt die Satzwerte von Lauf A und rechnet
      dieselben Ausgaben (bytegleich), dazu die gewaehlten Analysen; der Bericht des Teils nennt Auswahl, Raster,
      Selbsttest des Rechners, Vergleich mit Lauf A und Pruefsummen; plan zeigt den Teil; die Uebernahme in einen
      Ergebnisordner (ergebnis18.uebernimm_sensitivitaet) prueft die Pruefsummen und erkennt eine veraenderte Datei.
      Verweigert: Satzwerte eines unbekannten oder offenen Laufs, ein unbekanntes Raster.
  S8  Neue Rechenregeln (2026-12) an demselben Korpus: DS1 an der Spanne der Phase, alle uebrigen Fassungen und die
      Zugehoerigkeiten wie nach den Regeln des berichteten Laufs; ein weites Feld laesst DS1 nach den alten Regeln ausfallen,
      nach den neuen nicht. Zitationsindikatoren ohne das laufende Jahr gegen eine eigene Rechnung mit pandas; in einer
      Phase, die vorher endet, nur die Zaehlung. Das Ergebnis nennt die Werte der Rechenregeln.
  S9  Analysen auf Wunsch mit dem Rechner der 18 Fassungen (Rechnungen R2 und R3 vom 23.12.2026): Halbierung mit bestandenem
      Selbsttest (PE1 und IP1 des Laufs auf allen Dokumenten wiedergegeben); DS2 mit dem ersten Jahr aus dem ganzen Feld gegen
      eine eigene Rechnung mit pandas, in der ersten Phase nichts zu rechnen, der Lesezugriff auf die fruehere Phase im
      Zugriffsprotokoll; Kennwerte fuer die Uebergaenge mit Zentroiden wie eine eigene Rechnung und Begriffen wie in
      Schritt 1, also aus der bereinigten Phasendatei und nicht aus der rohen, die Schritt 2 liest (Lesezugriff im
      Zugriffsprotokoll; Abbruch vor der ersten Clusterung, wenn die Begriffe des Laufs nicht wiedergegeben werden oder
      die bereinigte Datei andere Dokumente behaelt). Der Prior nennt, ob DS3 zaehlt; die Uebernahme verweigert eine
      Tabelle ohne diese Angabe, wenn DS3 nicht zaehlt.
  S10 Label rule (since V2.8). S1 to S9 run under rule 2.7, the rule of the V2.6 battery. Under rule 2.8 the 18 values stay
      bytewise the same, the memberships follow the new formula (recalculated here with numpy alone), impact potential is the
      mean of IP1 and IP2, 20 variants are computed, among them the label of rule 2.7, and the result names the rule.
      Every further clustering leaves its 18 values per topic and the assignment of the publications; the analyses wiederkehr and
      uebergaenge computed together give the same files as computed one by one.

Aufruf (im Pipelineordner, braucht numpy, pandas, scipy, scikit-learn):
  python3 -I -B phasenschalter/test_schritt2_18.py [--skripte <V2.6-Skripte>] [--protokoll D]
"""
import argparse
import csv
import hashlib
import json
import os
import pickle
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26_ECHT = HIER.parent
ERGEBNIS = []
LAUF = "R-20991231-T1"


def ok(bed, text):
    ERGEBNIS.append((bool(bed), " ".join(str(text).split())))
    return bed


# ---------------------------------------------------------------- synthetisches Feld

FELD_JSON = {
    "beschreibung": "synthetisch, zwei Phasen, fuer T1 von schritt2_18.py", "synthetisch": True, "wurzel": "output_s18",
    "variante": "prior", "jahre_feld": {"y_min": 2000, "y_max": 2015, "y_cutoff": 2015, "current_year": 2026},
    "kati": {"art": "je_feld", "ordner": "S", "tag": "S_2000-2015", "refs": "S_2000-2015 References.csv"},
    "phasen": [
        {"nr": 1, "jahre": [2000, 2007], "daten_roh": "s_p1.csv", "daten_bereinigt": "s_p1_clean.csv", "ausgabe": "output_phase1",
         "v26": {"neu_ab": 2003, "kohorte_ab": 2004,
                 "eingefroren": {"zertifiziertheit": "output_s18_eingefroren/phase1/zertifiziertheit"}}},
        {"nr": 2, "jahre": [2008, 2015], "daten_roh": "s_p2.csv", "daten_bereinigt": "s_p2_clean.csv", "ausgabe": "output_phase2",
         "v26": {"neu_ab": 2011, "kohorte_ab": 2012,
                 "eingefroren": {"zertifiziertheit": "output_s18_eingefroren/phase2/zertifiziertheit"}}}],
    "paare": [{"von": 1, "nach": 2, "ausgabe": "output_cross_phase"}]}

SATZWERTE = r'''
import json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, "v26_entwicklung")
import zertifiziertheit_mac as zm
csv_pfad, ziel, p = sys.argv[1], sys.argv[2], sys.argv[3]
df = pd.read_csv(csv_pfad)
doc, nr, anz, woerter, befund = [], [], [], [], []
for i, ab in enumerate(df["Abstract"].fillna("").astype(str)):
    ss = [s for s in zm.saetze(ab) if len(s.split()) >= zm.MIN_WOERTER]
    for j, s in enumerate(ss):
        doc.append(i); nr.append(j); anz.append(len(ss)); woerter.append(len(s.split())); befund.append(bool(zm.BEFUND.search(s)))
rng = np.random.default_rng(77 + len(doc))
werte = rng.uniform(1, 6, size=len(doc)).astype(np.float32)
np.savez(ziel + "/saetze_meta.npz", doc=np.array(doc, dtype=np.int32), nr=np.array(nr, dtype=np.int16),
         anz=np.array(anz, dtype=np.int16), woerter=np.array(woerter, dtype=np.int16), befund=np.array(befund, dtype=bool))
np.save(ziel + "/werte.npy", werte)
json.dump({"saetze": len(doc), "abstracts": int(len(df)), "sekunden": 1.0, "modell_sha16": {"pytorch_model.bin": "synthetisch"},
           "versionen": {}, "plattform": "synthetisch"}, open(ziel + f"/zertifiziertheit_{p}.json", "w"))
print(len(doc))
'''


SATZLISTE_PRUEFEN = r'''
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, "v26_entwicklung")
import zertifiziertheit_mac as zm
z, liste = Path(sys.argv[1]), ["Satz eins.", "Satz zwei.", "Satz drei."]
zm.pruefe_satzliste(z, liste)
np.save(z / "werte_0000000.npy", np.zeros(3, dtype=np.float32))
zm.pruefe_satzliste(z, liste)
print(zm.HF_SHA16)
for texte, ohne in ((liste[::-1], False), (liste[:2], False), (liste, True)):
    if ohne:
        (z / zm.SATZLISTE).unlink()
    try:
        zm.pruefe_satzliste(z, texte)
        print(False)
    except SystemExit as ex:
        print("1 Zwischenstaende in" in str(ex) and "neu rechnen" in str(ex))
'''


def korpus(nr, j0, j1, seed):
    """WoS-aehnlicher Export einer Phase (Spaltennamen wie der KATI-Export) mit Labels und Einbettungen."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    n_topics, je, rausch = 6, 64, 48
    labels = np.array(sum([[t] * je for t in range(n_topics)], []) + [-1] * rausch)
    rng.shuffle(labels)
    teilt = [f"w{k:03d}" for k in range(90)]                      # mittlere Haeufigkeit, ueber Topics geteilt
    eigen = {t: [f"t{t}x{k:02d}" for k in range(22)] for t in range(n_topics)}
    eigen[-1] = [f"rz{k:02d}" for k in range(40)]
    hedges = ["may", "might", "suggest", "likely", "possibly", "appear", "perhaps", "could"]
    kats = ["Physics, Applied", "Optics", "Quantum Science & Technology", "Computer Science, Theory & Methods",
            "Physics, Multidisciplinary", "Materials Science, Multidisciplinary", "Engineering, Electrical & Electronic",
            "Mathematics, Applied", "Chemistry, Physical", "Nanoscience & Nanotechnology"]
    journale = [f"JOURNAL OF TOPIC {k}" for k in range(14)]
    laender = ["USA", "China", "Germany", "Japan", "England", "France", "Canada", "Italy", "Spain", "Australia"]
    unis = [f"Univ {k}" for k in range(30)]
    autoren = [f"Autor{k}, V{k % 7}" for k in range(120)]
    zeilen, emb, red = [], [], []
    mitte = rng.normal(size=(n_topics, 24))
    mitte_r = rng.normal(scale=4.0, size=(n_topics, 5))
    for i, t in enumerate(labels):
        tt = int(t)
        jahr = int(rng.integers(j0, j1 + 1)) if tt != 2 else int(min(j1, j0 + rng.poisson(5)))
        saetze = []
        for s in range(int(rng.integers(4, 9))):
            w = list(rng.choice(eigen[tt], size=int(rng.integers(3, 7)))) + list(rng.choice(teilt, size=int(rng.integers(2, 5))))
            if rng.random() < 0.35:
                w.insert(int(rng.integers(0, len(w))), str(rng.choice(hedges)))
            if rng.random() < 0.2:
                w = ["results", "show"] + w
            saetze.append(" ".join(w).capitalize() + ".")
        if rng.random() < 0.15:
            saetze.append(f"(c) {jahr} Elsevier Ltd. All rights reserved.")
        if rng.random() < 0.05:
            saetze.append("Published by AIP Publishing.")
        a_t = list(rng.choice(autoren[(tt % 6) * 20:(tt % 6) * 20 + 30] if tt >= 0 else autoren, size=int(rng.integers(1, 5)),
                              replace=False))
        orcid = "; ".join(f"{a}/0000-0002-{k:04d}-0000" for k, a in enumerate(a_t) if rng.random() < 0.3)
        land = list(rng.choice(laender[(tt % 5):(tt % 5) + 4] if tt >= 0 else laender, size=int(rng.integers(1, 3)), replace=False))
        uni = list(rng.choice(unis[(tt % 6) * 4:(tt % 6) * 4 + 8] if tt >= 0 else unis, size=int(rng.integers(1, 3)), replace=False))
        kat = list(rng.choice(kats[(tt % 4):(tt % 4) + 5] if tt >= 0 else kats, size=int(rng.integers(1, 3)), replace=False))
        zeilen.append({
            "Title": f"On {' '.join(rng.choice(eigen[tt], size=6))} and {' '.join(rng.choice(teilt, size=4))}",
            "Abstract": " ".join(saetze) if rng.random() > 0.03 else "",
            "Publication Year": jahr,
            "Author Full Names": "; ".join(a_t), "ORCIDs": orcid,
            "Affiliations": "; ".join(uni), "Addresses": "; ".join(f"[{a_t[0]}] {u}, City, {l}" for u, l in zip(uni, land)),
            "Country List": "; ".join(land),
            "Source Title": str(rng.choice(journale[(tt % 7):(tt % 7) + 6] if tt >= 0 else journale)),
            "Document Type": str(rng.choice(["Article", "Article", "Article", "Review", "Proceedings Paper"])),
            "WoS Categories": "; ".join(kat),
            "Author Keywords": "; ".join(rng.choice(eigen[tt][:12] + teilt[:20], size=int(rng.integers(2, 6)), replace=False)),
            "Keywords Plus": "; ".join(x.upper() for x in rng.choice(eigen[tt][5:15] + teilt[10:30], size=int(rng.integers(1, 5)),
                                                                     replace=False)),
            "Times Cited, WoS Core": int(rng.negative_binomial(2, 0.1)) * (1 if tt != 3 else 3)})
        v = (mitte[tt] if tt >= 0 else np.zeros(24)) + rng.normal(scale=0.8, size=24)
        emb.append(v / np.linalg.norm(v))
        red.append((mitte_r[tt] if tt >= 0 else np.zeros(5)) + rng.normal(scale=1.0 if tt >= 0 else 3.0, size=5))
    df = pd.DataFrame(zeilen)
    return df, labels, np.array(emb, dtype=np.float32), np.array(red, dtype=np.float64)


def regel(w, name):
    """Sets the label rule in the copy of config.py."""
    f = w / "config.py"
    zeilen = f.read_text(encoding="utf-8").splitlines(keepends=True)
    stellen = [i for i, z in enumerate(zeilen) if z.startswith("LABEL_RULE = ")]
    if len(stellen) != 1:
        raise SystemExit("config.py sets LABEL_RULE not exactly once")
    zeilen[stellen[0]] = f'LABEL_RULE = "{name}"\n'
    f.write_text("".join(zeilen), encoding="utf-8")


def baue_baum(w, skripte):
    import pandas as pd
    (w / "v26_entwicklung").mkdir(parents=True)
    for f in Path(skripte).glob("*.py"):
        if f.name != "phase.py":
            shutil.copy2(f, w / "v26_entwicklung" / f.name)
    shutil.copy2(V26_ECHT / "v26_entwicklung" / "phase.py", w / "v26_entwicklung" / "phase.py")
    (w / "phasenschalter").mkdir()
    for f in ("phasen.py", "phasen.json", "schritt2_18.py", "t2_schritt2.py", "wiedergabe.py", "felder_lauf.py",
              "rechner18.py"):
        shutil.copy2(HIER / f, w / "phasenschalter" / f)
    for f in ("config.py", "step02_indicators.py", "step05_sensitivity.py", "step01c_tem_robustness.py",
              "step01_topic_modeling.py", "schicht18.py", "indikatoren.py"):
        shutil.copy2(V26_ECHT / f, w / f)
    regel(w, "2.7")
    tab = json.loads((HIER / "phasen.json").read_text(encoding="utf-8"))
    f5 = json.loads(json.dumps(FELD_JSON))
    f5.update({"variante": "alpha5"})
    fn = json.loads(json.dumps(FELD_JSON))                     # neue Rechenregeln, 2015 ist das laufende Jahr, weites Feld
    fn.update({"regeln": "2026-12", "jahre_feld": {"y_min": 1000, "y_max": 2015, "y_cutoff": 2015, "current_year": 2015}})
    for ph in fn["phasen"]:
        del ph["v26"]["eingefroren"]
    fw = json.loads(json.dumps(fn))                            # dasselbe weite Feld nach den Regeln des berichteten Laufs
    fw["regeln"] = "berichtet"
    tab["felder"] = {"s18": FELD_JSON, "s18a5": f5, "s18n": fn, "s18w": fw}
    (w / "s18_tabelle.json").write_text(json.dumps(tab, ensure_ascii=False, indent=1), encoding="utf-8")
    for ph in FELD_JSON["phasen"]:
        nr = ph["nr"]
        df, labels, emb, red = korpus(nr, ph["jahre"][0], ph["jahre"][1], 4000 + nr)
        (w / "output_s18").mkdir(exist_ok=True)
        df.to_csv(w / "output_s18" / ph["daten_roh"], index=False)
        for var in ("prior", "alpha5"):
            ref = w / "output_s18" / var / ph["ausgabe"]
            ref.mkdir(parents=True, exist_ok=True)
            with open(ref / "model_results.pkl", "wb") as f:
                pickle.dump({"labels": labels, "embeddings_sbert": emb, "embeddings_reduced": red}, f)
            tids = sorted(set(labels[labels >= 0].tolist()))
            # Platzhalter fuer die Gegenproben der Batterie (Werte ohne Bedeutung)
            ind = pd.DataFrame({c: [0.5] * len(tids) for c in IND16}, index=pd.Index(tids, name="topic"))
            ind.to_csv(ref / "indicators_16.csv")
            pd.DataFrame({c: [0.25] * len(tids) for c in ["m_ws", "m_trend", "m_ec", "m_latent", "margin"]},
                         index=pd.Index(tids, name="topic")).to_csv(ref / "signal_memberships.csv")
        z = w / ph["v26"]["eingefroren"]["zertifiziertheit"]
        z.mkdir(parents=True, exist_ok=True)
        r = lauf_py(w, ["-c", SATZWERTE, str(w / "output_s18" / ph["daten_roh"]), str(z), f"phase{nr}"],
                    {"V26_FELD": "s18", "V26_MODUS": "test", "V26_AUSGABE": "output_t1_hilf", "V26_PHASE": str(nr)})
        if r.returncode != 0:
            raise SystemExit("Satzwerte nicht gebaut: " + (r.stdout + r.stderr)[-800:])
    (w / "output_s18_eingefroren" / "README").write_text("synthetisch", encoding="utf-8")
    (w / "output_v26_explorativ").mkdir()


IND16 = ["keyword_volatility", "disciplinary_entropy", "semantic_incoherence", "relative_proportion_inv", "noise_ratio",
         "journal_specificity", "temporal_novelty", "terminological_instability", "review_absence", "author_concentration",
         "institutional_concentration", "geographic_concentration", "citation_concentration", "growth_rate",
         "citation_momentum", "field_breadth"]


def lauf_py(w, argv, env=None, isoliert=False, cwd=None, pythonpath=None):
    umg = {k: v for k, v in os.environ.items() if not k.startswith(("V26_", "PYTHON"))}
    umg.update({"PYTHONDONTWRITEBYTECODE": "1", "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg",
                "V26_PHASENTABELLE": str(w / "s18_tabelle.json"), **(env or {})})
    if pythonpath:
        umg["PYTHONPATH"] = str(pythonpath)
    cmd = [sys.executable, "-B"] + (["-I"] if isoliert else ["-s"]) + argv
    return subprocess.run(cmd, cwd=cwd or w, env=umg, capture_output=True, text=True)


# ---------------------------------------------------------------- Batterie im Modus test

ZUG = r'''
import sys, json
sys.path.insert(0, ".")
import pandas as pd
import optimismus_phase1 as opt
import entblinden as eb
sys.path.insert(0, %r)
import wiedergabe as wg
phs = opt.phs
phs.aktiver_lauf()
labels = opt.bk.lade_labels()
tids = sorted(set(labels[labels >= 0].tolist()))
D = {"tids": tids, "n": pd.Series(labels[labels >= 0]).value_counts().reindex(tids), "ref": opt.tabelle("referenz")}
wg.zugehoerigkeiten_schreiben(D, opt, eb, phs)
'''


def batterie(w):
    """Die V2.6-Batterie wie in der Wiedergabe, im Modus test (Ausgaben unter output_t1_batterie)."""
    fehler = []
    env1 = {"V26_FELD": "s18", "V26_MODUS": "test", "V26_AUSGABE": "output_t1_batterie", "V26_PHASE": "1"}
    r = lauf_py(w, ["-c", "import sys; sys.path.insert(0, 'v26_entwicklung'); import phase as phs; phs.starte_lauf('T1')"],
                env1, isoliert=True)
    if r.returncode != 0:
        return [r.stderr[-500:]]
    for ph in FELD_JSON["phasen"]:
        nr = ph["nr"]
        env = {**env1, "V26_PHASE": str(nr)}
        ziel = w / "output_t1_batterie" / f"phase{nr}" / "zertifiziertheit"
        ziel.mkdir(parents=True, exist_ok=True)
        for f in ("werte.npy", "saetze_meta.npz", f"zertifiziertheit_phase{nr}.json"):
            shutil.copy2(w / ph["v26"]["eingefroren"]["zertifiziertheit"] / f, ziel / f)
        for argv in (["backtest_phase1.py", "repro"], ["backtest_kandidaten.py", "cache"], ["backtest_kandidaten.py", "repro"],
                     ["auswertung_eo4_k3.py", "vermerke"], ["auswertung_eo4_k3.py", "eo4"],
                     ["-c", ZUG % str(w / "phasenschalter")]):
            r = lauf_py(w, argv, env, cwd=w / "v26_entwicklung")
            if r.returncode != 0:
                fehler.append(f"Phase {nr}, {argv[0]} {argv[1][:20]}: {(r.stdout + r.stderr)[-700:]}")
                break
    return fehler


def s18(w, argv, env=None, pythonpath=None):
    return lauf_py(w, [str(w / "phasenschalter" / "schritt2_18.py")] + argv, env, isoliert=True, pythonpath=pythonpath)


# ---------------------------------------------------------------- Pruefungen

def zellen(pfad):
    with open(pfad, newline="", encoding="utf-8") as f:
        z = list(csv.reader(f))
    return z[0], z[1:]


def teil_s1_s2(w, t2):
    A, B = w / "output_t1_batterie", w / "output_t1_rechnung"
    for nr in (1, 2):
        e = t2.vergleich_phase(A / f"phase{nr}", B / f"phase{nr}")
        anders = {k: v for k, v in e["entscheidend"].items() if not v.get("gleich")}
        ok(e["gleich"] and len(e["entscheidend"]) == 7, f"S1 Phase {nr}: neuer Rechenweg gleich der V2.6-Batterie in allen "
           f"sieben entscheidenden Pruefungen" + ("" if not anders else f" (anders: {json.dumps(anders)[:400]})"))
        z = e["information"]["zwischenstaende"]
        ok(z["bytegleich"] >= 10 and not z["anders"] and not z["fehlt"],
           f"S1 Phase {nr}: Zwischenspeicher, Vermerke und Hedges ohne Vermerke bytegleich ({z})")
    # S2: Mutationen in einer Kopie der Phase 1
    M = w / "output_t1_mutation"
    shutil.copytree(B / "phase1", M)

    def aendere(datei, spalte):
        kopf, zeilen = zellen(datei)
        i = kopf.index(spalte)
        for z in zeilen:
            if z[i] not in ("", "0", "1"):
                z[i] = repr(float(z[i]) + 1e-12)
                break
        with open(datei, "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows([kopf] + zeilen)

    proben = [("zugehoerigkeiten.csv", "m_ec", "zugehoerigkeiten.csv (ohne dominant_v25, gewechselt)"),
              ("indicators_18.csv", "EO4_R3B", "indicators_18.csv"),
              ("kandidaten/referenz.csv", "DI4_A4", "kandidaten/referenz.csv (zehn Kandidaten)")]
    for datei, spalte, schluessel in proben:
        orig = (M / datei).read_bytes()
        aendere(M / datei, spalte)
        e = t2.vergleich_phase(A / "phase1", M)
        ok(not e["gleich"] and not e["entscheidend"][schluessel]["gleich"],
           f"S2 Abweichung in {datei}, Spalte {spalte}, erkannt ({json.dumps(e['entscheidend'][schluessel])[:200]})")
        (M / datei).write_bytes(orig)
    orig = (M / "multiversum_varianten.csv").read_bytes()
    (M / "multiversum_varianten.csv").write_bytes(orig.replace(b"0", b"1", 1))
    e = t2.vergleich_phase(A / "phase1", M)
    ok(not e["gleich"] and not e["entscheidend"]["multiversum_varianten.csv"]["gleich"], "S2 geaendertes Byte im Multiversum erkannt")
    (M / "multiversum_varianten.csv").write_bytes(orig)
    ok(t2.vergleich_phase(A / "phase1", M)["gleich"], "S2 nach dem Zuruecksetzen wieder gleich")


KONSISTENZ = r'''
import json, sys
import numpy as np
import pandas as pd
sys.path.insert(0, "v26_entwicklung")
import entblinden as eb
P = sys.argv[1]
dims = pd.read_csv(P + "/dimension_scores.csv", index_col=0, float_precision="round_trip")
zt = pd.read_csv(P + "/zugehoerigkeiten.csv", index_col=0, float_precision="round_trip")
zd = dims.apply(eb.robust_z, axis=0)
X = zt[[c for c in zt.columns if c.startswith("wert_")]].copy()
X.columns = [c[5:] for c in X.columns]
zec = X[eb.EC].apply(eb.robust_z, axis=0)
w = pd.Series(1.0, index=X.columns)
kern = zd[eb.KERN].mean(axis=1)
m = pd.DataFrame({"m_ws": eb.sigmoid(kern, 1.0), "m_trend": eb.sigmoid(-kern + 0.5 * zd[eb.WP], 1.0),
                  "m_ec": eb.sigmoid((zec * w[eb.EC]).sum(axis=1) / w[eb.EC].sum(), 1.0),
                  "m_latent": eb.sigmoid(-zd[eb.KERN + [eb.WP]].mean(axis=1), 1.0)}, index=X.index)
erg = {c: bool(np.array_equal(m[c].to_numpy(), zt[c].to_numpy())) for c in eb.KONFIG}
erg["dims"] = list(dims.columns) == list(eb.DIMENSIONEN)
print(json.dumps(erg))
'''


def teil_s3(w):
    B = w / "output_t1_rechnung"
    for nr in (1, 2):
        P = B / f"phase{nr}"
        r = lauf_py(w, ["-c", KONSISTENZ, str(P)], {"V26_FELD": "s18", "V26_MODUS": "test", "V26_AUSGABE": "output_t1_hilf",
                                                     "V26_PHASE": str(nr)})
        try:
            k = json.loads(r.stdout.strip().splitlines()[-1])
        except (IndexError, json.JSONDecodeError):
            k = {"fehler": (r.stdout + r.stderr)[-400:]}
        ok(k.get("dims") and all(k.get(c) for c in ("m_ws", "m_trend", "m_ec", "m_latent")),
           f"S3 Phase {nr}: Zugehoerigkeiten aus dimension_scores.csv bitgleich mit der Grundfassung ({k})")
        ks, zs = zellen(P / "signal_memberships.csv")
        kz, zz = zellen(P / "zugehoerigkeiten.csv")
        gleich = ks == ["topic", "m_ws", "m_trend", "m_ec", "m_latent", "margin"] and all(
            [a[0]] + [a[kz.index(c)] for c in ks[1:]] == b for a, b in zip(zz, zs)) and len(zz) == len(zs)
        ok(gleich, f"S3 Phase {nr}: signal_memberships.csv wie die Spalten in zugehoerigkeiten.csv")
        k18, z18 = zellen(P / "indicators_18.csv")
        fass = k18[1:]
        platz = [f[:3] for f in fass]
        stimmt = True
        for a, b in zip(zz, z18):
            for f, p in zip(fass, platz):
                roh, wert, ersetzt = b[k18.index(f)], a[kz.index("wert_" + p)], a[kz.index("ersetzt_" + p)]
                stimmt = stimmt and ((ersetzt == "1" and roh == "") or (ersetzt == "0" and roh == wert))
        ok(stimmt and len(fass) == 18, f"S3 Phase {nr}: Rohwerte in indicators_18.csv wie die Werte in zugehoerigkeiten.csv, "
                                       "wo nichts ersetzt ist; leer, wo ersetzt")
        e = json.loads((P / "schritt2_18_ergebnis.json").read_text(encoding="utf-8"))
        import hashlib
        summen = {n: hashlib.sha256((P / n).read_bytes()).hexdigest()[:16] for n in e["dateien"]}
        ok(summen == e["dateien"] and e["topics"] == len(zz) and len(e["dateien"]) == 6,
           f"S3 Phase {nr}: Pruefsummen und Zahl der Topics im Ergebnis")
        aus, gueltig = e["ausgefallene_plaetze"], e["gueltige_fassungen"]
        plaetze = [f[:3] for f in fass]
        log = (P / "logs" / "rechnen.log").read_text(encoding="utf-8")
        leer = {p for p in aus if all(z[kz.index("ersetzt_" + p)] == "1" for z in zz)}
        ok(set(aus) == set(plaetze) - set(gueltig) and leer == {p for p, g in aus.items() if g == "ohne Werte"}
           and all(g == "ohne Werte" or g.startswith("streut zu wenig") for g in aus.values())
           and all(f"ACHTUNG Phase {nr}: {p} zaehlt nicht mit" in log for p in aus),
           f"S3 Phase {nr}: ausgefallene Plaetze genannt, mit Grund ({aus})")
        ok(e["schalter"]["regeln"] == "berichtet" and len(e["schalter"]["jahre_feld"]) == 4,
           f"S3 Phase {nr}: Ergebnis nennt Rechenregeln und Jahresgrenzen ({e['schalter']['jahre_feld']})")
        kopf = {d: zellen(P / d)[0][1:] for d in ("backtest/referenz.csv", "kandidaten/referenz.csv", "kandidaten/eo4/referenz.csv")}
        ok(len(kopf["backtest/referenz.csv"]) == 7 and len(kopf["kandidaten/referenz.csv"]) == 10
           and kopf["kandidaten/eo4/referenz.csv"] == ["EO4_A1B", "EO4_A2B"],
           f"S3 Phase {nr}: Zwischendateien nur mit den Spalten der 18 Fassungen ({ {k: len(v) for k, v in kopf.items()} })")


def teil_s4(w, s18_erster, s18_zweiter, nach_erstem):
    B = w / "output_t1_rechnung"
    ok(s18_erster.returncode == 0 and "noch offen" in s18_erster.stdout and nach_erstem == [True, False, False],
       f"S4 Nur Phase 1: gerechnet, Phase 2 nicht, Lauf bleibt offen ({nach_erstem}, {(s18_erster.stdout + s18_erster.stderr)[-200:]})")
    reg = json.loads((B / "lauf.json").read_text(encoding="utf-8")) if (B / "lauf.json").exists() else {}
    lauf = (reg.get("laeufe") or [{}])[-1]
    import hashlib
    erg_datei = B / "schritt2_18_lauf.json"
    ok(s18_zweiter.returncode == 0 and lauf.get("abgeschlossen_utc") and lauf.get("modus") == "rechnung"
       and erg_datei.exists() and lauf.get("ergebnis_datei", {}).get("sha256") == hashlib.sha256(erg_datei.read_bytes()).hexdigest(),
       "S4 Zweiter Aufruf: Phase 2 gerechnet, Lauf im Register abgeschlossen, Ergebnisdatei mit Pruefsumme")
    r = s18(w, ["alles", "--feld", "s18", "--lauf", LAUF, "--ausgabe", "output_t1_rechnung", "--satzwerte-eingefroren"])
    ok(r.returncode == 0 and "nichts zu tun" in r.stdout, "S4 Dritter Aufruf: Lauf abgeschlossen, nichts zu tun")
    r = s18(w, ["plan", "--feld", "s18", "--lauf", LAUF, "--ausgabe", "output_t1_rechnung", "--satzwerte-eingefroren"])
    ok(r.returncode == 0 and r.stdout.count("fertig") >= 8, "S4 plan zeigt alle Teile beider Phasen als fertig")
    prot = w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    eintraege = [json.loads(z) for z in prot.read_text(encoding="utf-8").splitlines() if z.strip()] if prot.exists() else []
    eig = [e for e in eintraege if e.get("lauf") == LAUF]
    erlaubt = {f"output_s18/s_p{n}.csv" for n in (1, 2)} | {f"output_s18/prior/output_phase{n}/model_results.pkl" for n in (1, 2)}
    erlaubt |= {f"output_s18_eingefroren/phase{n}/zertifiziertheit/{d}" for n in (1, 2)
                for d in ("werte.npy", "saetze_meta.npz", f"zertifiziertheit_phase{n}.json")}
    dateien = {e["datei"] for e in eig}
    ok(eig and dateien <= erlaubt and all(e.get("feld") == "s18" for e in eig)
       and {e["datei"] for e in eig if e.get("skript") == "phasenschalter/schritt2_18.py"} == {d for d in erlaubt if "eingefroren" in d},
       f"S4 Zugriffsprotokoll: {len(eig)} Eintraege, nur Eingaben der Phasen und uebernommene Satzwerte ({sorted(dateien - erlaubt)})")
    for name, argv, erwartet in (
            ("ohne --ausgabe", ["alles", "--feld", "s18", "--lauf", "R-20991231-X", "--satzwerte-eingefroren"], "V26_AUSGABE angeben"),
            ("Laufkennung in falscher Form", ["alles", "--feld", "s18", "--lauf", "r-1", "--ausgabe", "output_t1_x"], "--lauf"),
            ("Phase, die es nicht gibt", ["alles", "--feld", "s18", "--lauf", "R-20991231-Y", "--ausgabe", "output_t1_y",
                                          "--satzwerte-eingefroren", "--phase", "3"], "gibt es nicht")):
        r = s18(w, argv)
        ok(r.returncode != 0 and erwartet in (r.stdout + r.stderr), f"S4 Abbruch {name} ({(r.stdout + r.stderr)[-160:]})")


ERSATZ_TORCH = '''import contextlib
long = "long"
class _T:
    def __init__(self, data, dtype=None):
        self.data = data
def tensor(data, dtype=None):
    return _T(data, dtype)
def no_grad():
    return contextlib.nullcontext()
_n = [1]
def get_num_threads():
    return _n[0]
def set_num_threads(n):
    _n[0] = n
'''
ERSATZ_TRANSFORMERS = '''import numpy as np
class _Tok:
    pad_token_id = 0
    def encode(self, s, add_special_tokens=True, max_length=60, truncation=True):
        ids = [101] + [1000 + sum(map(ord, x)) % 5000 for x in s.split()] + [102]
        return ids[:max_length]
class AutoTokenizer:
    @staticmethod
    def from_pretrained(p):
        return _Tok()
class _Out:
    def __init__(self, a):
        self.a = a
    def cpu(self):
        return self
    def numpy(self):
        return self.a
class _Modell:
    def eval(self):
        return self
    def __call__(self, x):
        a = np.asarray(x.data, dtype=np.float64)
        return (_Out(((a.sum(axis=1) % 97) / 97 * 5 + 1).astype(np.float32).reshape(-1, 1)),)
class AutoModelForSequenceClassification:
    @staticmethod
    def from_pretrained(p, num_labels=1):
        import os
        if os.environ.get("ERSATZ_FEHLER"):
            raise RuntimeError("Ersatzmodell: absichtlicher Fehler")
        return _Modell()
'''


def ersatzmodell(w):
    """Umgebung, die das Ersatzmodell ausdruecklich zulaesst: die Pruefsumme seiner Datei."""
    return {"SATZMODELL_SHA16": hashlib.sha256((w.parent / "Modelle" / "sentence-level-certainty" / "pytorch_model.bin").read_bytes()).hexdigest()[:16]}


def teil_s5(w):
    import numpy as np
    ersatz = w.parent / "ersatz"
    for name, text in (("torch", ERSATZ_TORCH), ("transformers", ERSATZ_TRANSFORMERS)):
        (ersatz / name).mkdir(parents=True, exist_ok=True)
        (ersatz / name / "__init__.py").write_text(text, encoding="utf-8")
    modell = w.parent / "Modelle" / "sentence-level-certainty"
    modell.mkdir(parents=True, exist_ok=True)
    for f in ("config.json", "pytorch_model.bin", "special_tokens_map.json", "tokenizer_config.json", "vocab.txt"):
        (modell / f).write_text("ersatz " + f, encoding="utf-8")
    # ein fremdes Modell haelt an, bevor gerechnet wird; mit SATZMODELL_SHA16 ist es Absicht (Pruefbericht vom 21.12.2026, Nr. 42)
    r = s18(w, ["alles", "--feld", "s18", "--lauf", "R-20991231-H", "--ausgabe", "output_t1_fremdes_modell", "--phase", "1"], pythonpath=ersatz)
    H = w / "output_t1_fremdes_modell" / "phase1"
    fremd = ersatzmodell(w)
    ok(r.returncode != 0 and f"hat die Pruefsumme {fremd['SATZMODELL_SHA16']}, erwartet ist c8b62d7f768ca554; nichts gerechnet" in r.stdout + r.stderr
       and not list((H / "zertifiziertheit").glob("werte*")) and not (H / "zugehoerigkeiten.csv").exists(),
       "S5 fremde Modelldatei: Halt vor der Rechnung, keine Satzwerte")
    ok(all('HF_SHA16 = "c8b62d7f768ca554"' in (HIER.parent / "v26_entwicklung" / f).read_text(encoding="utf-8")
           for f in ("zertifiziertheit_mac.py", "auswertung_eo4_k3.py")),
       "S5 Pruefsumme des Modells wie in der Auswertung von V2.6")
    r = s18(w, ["alles", "--feld", "s18", "--lauf", "R-20991231-M", "--ausgabe", "output_t1_modell", "--phase", "1",
                "--satzprobe", "40"], fremd, pythonpath=ersatz)
    P = w / "output_t1_modell" / "phase1"
    probe = json.loads((P / "satzprobe" / "satzprobe.json").read_text(encoding="utf-8")) if (P / "satzprobe" / "satzprobe.json").exists() else {}
    g = probe.get("gegen_vorliegende_satzwerte", {})
    ok(r.returncode == 0 and (P / "zertifiziertheit" / "werte.npy").exists() and (P / "zugehoerigkeiten.csv").exists(),
       "S5 Modellweg: Satzwerte ueber zertifiziertheit_mac.py mit dem Ersatzmodell, danach alle Teile der Phase"
       + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-600:]})"))
    ok(probe.get("abstracts_probe") == 40 and probe.get("saetze_probe", 0) > 0 and probe.get("saetze_phase", 0) > probe.get("saetze_probe", 0)
       and probe.get("schaetzung_minuten_ganze_phase") is not None and g.get("satzteilung_gleich") is True
       and g.get("saetze_verglichen") == probe.get("saetze_probe") and g.get("quelle", "").startswith("output_s18_eingefroren")
       and (g.get("max_abweichung") or 0) > 0,
       f"S5 Satzprobe vor dem Modelllauf: 40 Abstracts, Schaetzung fuer die Phase, Satzteilung wie in den eingefrorenen "
       f"Satzwerten, Abweichung der Werte beziffert ({probe})"[:400])
    z5 = w.parent / "satzliste"                          # Zwischenstaende gelten nur fuer ihre Satzliste
    z5.mkdir()
    r = lauf_py(w, ["-c", SATZLISTE_PRUEFEN, str(z5)], {"V26_FELD": "s18", "V26_MODUS": "test", "V26_AUSGABE": "output_t1_hilf"})
    ok(r.returncode == 0 and r.stdout.split() == ["c8b62d7f768ca554", "True", "True", "True"]
       and (P / "zertifiziertheit" / "satzliste_sha256.txt").is_file(),
       "S5 Fortsetzen nur mit derselben Satzliste: umsortiert, gekuerzt und ohne Pruefsumme haelt an"
       + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-500:]})"))
    voll = np.load(P / "zertifiziertheit" / "werte.npy") if (P / "zertifiziertheit" / "werte.npy").exists() else None
    teil = np.load(P / "satzprobe" / "werte.npy") if (P / "satzprobe" / "werte.npy").exists() else None
    ok(voll is not None and teil is not None and np.array_equal(voll[:len(teil)], teil),
       "S5 Probe und voller Modelllauf mit demselben Modell: gleiche Werte fuer dieselben Saetze")
    prot = w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    eig = [json.loads(z) for z in prot.read_text(encoding="utf-8").splitlines() if '"R-20991231-M"' in z]
    ok({e["datei"] for e in eig if e["skript"] == "phasenschalter/schritt2_18.py"}
       == {"output_s18_eingefroren/phase1/zertifiziertheit/werte.npy", "output_s18_eingefroren/phase1/zertifiziertheit/saetze_meta.npz"},
       "S5 Abgleich der Probe mit eingefrorenen Satzwerten steht vorher im Zugriffsprotokoll")
    r = s18(w, ["alles", "--feld", "s18", "--lauf", "R-20991231-F", "--ausgabe", "output_t1_fehlprobe", "--phase", "1",
                "--satzprobe", "20", "--satzwerte-eingefroren"], {"ERSATZ_FEHLER": "1", **fremd}, pythonpath=ersatz)
    st = json.loads((w / "output_t1_fehlprobe" / "phase1" / "schritte.json").read_text(encoding="utf-8")) \
        if (w / "output_t1_fehlprobe" / "phase1" / "schritte.json").exists() else {}
    ok(r.returncode == 0 and st.get("satzprobe", {}).get("fehler") and "rechnen" in st
       and (w / "output_t1_fehlprobe" / "phase1" / "zugehoerigkeiten.csv").exists(),
       f"S5 Fehler in der Satzprobe haelt die uebrigen Teile nicht auf ({st.get('satzprobe')})")
    r = s18(w, ["satzprobe", "--feld", "s18", "--lauf", "R-20991231-P", "--ausgabe", "output_t1_probe", "--abstracts", "25"],
            fremd, pythonpath=ersatz)
    reg = json.loads((w / "output_t1_probe" / "lauf.json").read_text(encoding="utf-8")) if (w / "output_t1_probe" / "lauf.json").exists() else {}
    ok(r.returncode == 0 and (w / "output_t1_probe" / "satzprobe_lauf.json").exists()
       and (reg.get("laeufe") or [{}])[-1].get("abgeschlossen_utc") and not (w / "output_t1_probe" / "phase1" / "zertifiziertheit").exists(),
       "S5 Eigener Probelauf: beide Phasen, Lauf abgeschlossen, keine Satzwerte der ganzen Phase"
       + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-500:]})"))


def teil_s6(w):
    r = s18(w, ["alles", "--feld", "s18a5", "--lauf", "R-20991231-A", "--ausgabe", "output_t1_a5", "--phase", "1",
                "--satzwerte-eingefroren"])
    if r.returncode != 0:
        ok(False, f"S6 Lauf mit alpha5: {(r.stdout + r.stderr)[-500:]}")
        return
    k1, z1 = zellen(w / "output_t1_rechnung" / "phase1" / "indicators_18.csv")
    k5, z5 = zellen(w / "output_t1_a5" / "phase1" / "indicators_18.csv")
    i = k1.index("DS3_BEST")
    andere = [k for j, k in enumerate(k1) if j > 0 and j != i and [z[j] for z in z1] != [z[j] for z in z5]]
    ok(k1 == k5 and [z[i] for z in z1] != [z[i] for z in z5] and not andere,
       f"S6 DS3 nach der Variante: alpha5 rechnet andere DS3-Werte, alle uebrigen Fassungen gleich ({andere})")


S7_DATEIEN = {"sensitivity_parameter_alpha.csv", "sensitivity_fields.csv", "sensitivity_latency.csv",
              "sensitivity_growth_rightedge.csv", "growth_rate_comparison.csv", "wp1_membership_stability.csv",
              "sensitivity_report.md"}


def uebernahme_ergebnis(quelle, ziel):
    """ergebnis18.uebernimm_sensitivitaet aus dem Pipelineordner, als eigener Prozess."""
    prog = ("import sys\nsys.path.insert(0, %r)\nimport ergebnis18 as e\nsys.exit(e.uebernimm_sensitivitaet(%r, %r))\n"
            % (str(V26_ECHT), str(quelle), str(ziel)))
    return subprocess.run([sys.executable, "-I", "-B", "-c", prog], cwd=V26_ECHT, capture_output=True, text=True)


def teil_s7(w):
    """Lauf A rechnet mit den eingefrorenen Satzwerten, Lauf B uebernimmt sie von A und rechnet die Sensitivitaet mit.
    Eigene Basis (Kopie der Eingaben), damit die Ausgaben je Lauf unter <Basis>/prior/v26/<Lauf> liegen."""
    import hashlib
    basis = w / "output_s7_basis"
    for ph in FELD_JSON["phasen"]:
        (basis / "prior" / ph["ausgabe"]).mkdir(parents=True, exist_ok=True)
        shutil.copy2(w / "output_s18" / ph["daten_roh"], basis / ph["daten_roh"])
        for f in ("model_results.pkl", "indicators_16.csv", "signal_memberships.csv"):
            shutil.copy2(w / "output_s18" / "prior" / ph["ausgabe"] / f, basis / "prior" / ph["ausgabe"] / f)
    A, B = "R-20991231-S7A", "R-20991231-S7B"
    g = ["--feld", "s18", "--basis", "output_s7_basis"]
    nur = "alpha,felder,latenz,rechtsrand"
    r = s18(w, ["alles", "--lauf", A, "--satzwerte-eingefroren"] + g)
    if not ok(r.returncode == 0, "S7 Lauf A mit eigener Basis und Ordner je Lauf durchgelaufen"
              + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-600:]})")):
        return
    r = s18(w, ["alles", "--lauf", B, "--satzwerte-von", A, "--sensitivitaet", "--sens-nur", nur] + g)
    if not ok(r.returncode == 0, "S7 Lauf B mit den Satzwerten von A und der Sensitivitaet durchgelaufen"
              + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-900:]})")):
        return
    WA, WB = basis / "prior" / "v26" / A, basis / "prior" / "v26" / B
    for ph in FELD_JSON["phasen"]:
        nr = ph["nr"]
        pa, pb = WA / f"phase{nr}", WB / f"phase{nr}"
        gleich = [f for f in ("indicators_18.csv", "signal_memberships.csv", "zugehoerigkeiten.csv",
                              "multiversum_varianten.csv") if (pa / f).read_bytes() == (pb / f).read_bytes()]
        satz = all((pa / "zertifiziertheit" / d).read_bytes() == (pb / "zertifiziertheit" / d).read_bytes()
                   for d in ("werte.npy", "saetze_meta.npz"))
        ueb = json.loads((pb / "zertifiziertheit" / "uebernommen.json").read_text(encoding="utf-8"))
        ok(len(gleich) == 4 and satz and ueb.get("lauf") == A,
           f"S7 Phase {nr}: Lauf B uebernimmt die Satzwerte von A ({ueb.get('lauf')}) und rechnet dieselben Ausgaben "
           f"(bytegleich: {len(gleich)} von 4)")
        out = pb / "sensitivitaet"
        dateien = {p.name for p in out.iterdir()} if out.is_dir() else set()
        f_ber = out / "sensitivitaet_ergebnis.json"
        ber = json.loads(f_ber.read_text(encoding="utf-8")) if f_ber.exists() else {}
        summen = all(hashlib.sha256((out / n).read_bytes()).hexdigest()[:16] == s for n, s in (ber.get("dateien") or {}).items())
        ok(dateien == S7_DATEIEN | {"sensitivitaet_ergebnis.json"} and set(ber.get("dateien") or {}) == S7_DATEIEN and summen
           and ber.get("analysen") == ["fields", "growth_rightedge", "latency", "parameter_alpha"]
           and ber.get("auswahl") == nur.split(",") and ber.get("raster") == "voll" and ber.get("lauf") == B,
           f"S7 Phase {nr}: Sensitivitaet mit den gewaehlten Analysen; Bericht mit Auswahl, Raster und Pruefsummen "
           f"({sorted(dateien ^ (S7_DATEIEN | {'sensitivitaet_ergebnis.json'}))})")
        st, fr = ber.get("selbsttest") or {}, ber.get("frueherer_lauf") or {}
        ok(st.get("bestanden") and st.get("indikatoren_bitgleich") and st.get("zugehoerigkeiten_bitgleich")
           and fr.get("lauf") == A and all((fr.get(n) or {}).get("bytegleich")
                                           for n in ("indicators_18.csv", "signal_memberships.csv")),
           f"S7 Phase {nr}: Selbsttest des Rechners bitgleich, Vergleich mit Lauf A bytegleich")
        kf, zf = zellen(out / "sensitivity_fields.csv")
        zeile = {z[kf.index("indicator")]: dict(zip(kf, z)) for z in zf}
        kl, zl = zellen(out / "sensitivity_latency.csv")
        ok("Research Areas" in zeile.get("EO2", {}).get("note", "") and zeile.get("IP3", {}).get("spearman_rho", "") != ""
           and zeile.get("IP3", {}).get("n_topics") == "6" and zl[0][kl.index("affected_indicators")] == "DI4, IP2",
           f"S7 Phase {nr}: Datenfelder (EO2 ohne Research Areas mit Vermerk, IP3 gerechnet), Latenz mit DI4 und IP2")
        ziel = w / "output_s7_ergebnis" / f"output_phase{nr}"
        r = uebernahme_ergebnis(out, ziel)
        kopiert = {p.name for p in ziel.iterdir()} if ziel.is_dir() else set()
        ok(r.returncode == 0 and kopiert == S7_DATEIEN | {"sensitivitaet_ergebnis.json"}
           and all((ziel / n).read_bytes() == (out / n).read_bytes() for n in kopiert),
           f"S7 Phase {nr}: Uebernahme in den Ergebnisordner mit ergebnis18 ({(r.stdout + r.stderr).strip()[-200:]})")
    # Eine veraenderte Datei faellt bei der Uebernahme auf
    kaputt = w / "output_s7_kaputt"
    shutil.copytree(WB / "phase1" / "sensitivitaet", kaputt)
    with open(kaputt / "sensitivity_latency.csv", "a", encoding="utf-8") as f:
        f.write("\n")
    r = uebernahme_ergebnis(kaputt, w / "output_s7_ergebnis_kaputt")
    ok(r.returncode != 0 and "Pruefsumme weicht" in (r.stdout + r.stderr),
       f"S7 Uebernahme erkennt eine veraenderte Datei ({(r.stdout + r.stderr).strip()[-160:]})")
    r = s18(w, ["plan", "--lauf", B, "--satzwerte-von", A, "--sensitivitaet", "--sens-nur", nur] + g)
    ok(r.returncode == 0 and sum(1 for z in r.stdout.splitlines() if z.split()[:2] == ["fertig", "sensitivitaet"]) == 2,
       "S7 plan zeigt den Teil sensitivitaet in beiden Phasen als fertig")
    r = s18(w, ["alles", "--lauf", "R-20991231-S7E", "--satzwerte-eingefroren", "--phase", "1"] + g)
    offen = r.returncode == 0 and "bleibt offen" in r.stdout
    for name, argv, wort in (
            ("unbekannter Lauf", ["alles", "--lauf", "R-20991231-S7C", "--satzwerte-von", "R-20991231-NIX"] + g, "nicht gefunden"),
            ("offener Lauf", ["alles", "--lauf", "R-20991231-S7F", "--satzwerte-von", "R-20991231-S7E"] + g,
             "nicht abgeschlossen"),
            ("Raster, das es nicht gibt", ["alles", "--lauf", "R-20991231-S7D", "--satzwerte-von", A, "--sensitivitaet",
                                           "--sens-raster", "gross"] + g, "--sens-raster")):
        r = s18(w, argv)
        ok(r.returncode != 0 and wort in (r.stdout + r.stderr) and (offen or name != "offener Lauf"),
           f"S7 Abbruch: {name} ({(r.stdout + r.stderr).strip()[-140:]})")


def teil_s8(w):
    """Neue Rechenregeln, mit dem Ersatzmodell aus S5; zum Vergleich der Lauf R-20991231-M (Feld s18, Phase 1)."""
    import ast
    import numpy as np
    import pandas as pd
    from scipy.stats import kendalltau, norm
    ersatz, fremd = w.parent / "ersatz", ersatzmodell(w)
    r = s18(w, ["alles", "--feld", "s18n", "--lauf", "R-20991231-N", "--ausgabe", "output_t1_neu", "--sensitivitaet", "--sens-nur",
                "latenz"], fremd, pythonpath=ersatz)
    if not ok(r.returncode == 0, "S8 Lauf nach den neuen Rechenregeln durchgelaufen"
              + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-900:]})")):
        return
    r = s18(w, ["alles", "--feld", "s18w", "--lauf", "R-20991231-W", "--ausgabe", "output_t1_weit", "--phase", "1"],
            fremd, pythonpath=ersatz)
    if not ok(r.returncode == 0, "S8 weites Feld nach den Regeln des berichteten Laufs durchgelaufen"
              + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-900:]})")):
        return
    N, M, W = (w / o / "phase1" for o in ("output_t1_neu", "output_t1_modell", "output_t1_weit"))
    lies = lambda p, d: pd.read_csv(p / d, index_col=0, float_precision="round_trip")
    ergebnis = lambda p: json.loads((p / "schritt2_18_ergebnis.json").read_text(encoding="utf-8"))
    a, b = lies(N, "indicators_18.csv"), lies(M, "indicators_18.csv")
    df = pd.read_csv(w / "output_s18" / "s_p1.csv")
    with open(w / "output_s18" / "prior" / "output_phase1" / "model_results.pkl", "rb") as f:
        lab = np.asarray(pickle.load(f)["labels"])
    mitte = pd.Series(df["Publication Year"].to_numpy(float)[lab >= 0]).groupby(lab[lab >= 0]).mean()
    andere = [c for c in a.columns if c != "DS1_BEST" and not a[c].equals(b[c])]
    ok(not andere and np.allclose(a["DS1_BEST"], (mitte - 2000) / 7, atol=1e-12) and np.allclose(b["DS1_BEST"], (mitte - 2000) / 15, atol=1e-12),
       f"S8 DS1 an der Spanne der Phase (2000 bis 2007) statt des Feldes, die uebrigen 17 Fassungen unveraendert ({andere})")
    ma, mb = lies(N, "signal_memberships.csv"), lies(M, "signal_memberships.csv")
    ok("DS1" not in ergebnis(M)["ausgefallene_plaetze"] and np.abs(ma.to_numpy() - mb.to_numpy()).max() < 1e-9,
       f"S8 wo DS1 schon zaehlte, bleiben die Zugehoerigkeiten gleich (groesste Abweichung {np.abs(ma.to_numpy() - mb.to_numpy()).max():.1e})")
    mw, aus = lies(W, "signal_memberships.csv"), ergebnis(W)["ausgefallene_plaetze"]
    ok(aus.get("DS1", "").startswith("streut zu wenig") and "DS1" in ergebnis(N)["gueltige_fassungen"]
       and np.abs(ma.to_numpy() - mw.to_numpy()).max() > 1e-3,
       f"S8 Feld ab 1000: nach den alten Regeln faellt DS1 aus und die Zugehoerigkeiten verschieben sich ({aus.get('DS1')})")
    baum = ast.parse((HIER / "phasen.py").read_text(encoding="utf-8"))
    regeln = next(ast.literal_eval(k.value) for k in baum.body
                  if isinstance(k, ast.Assign) and getattr(k.targets[0], "id", None) == "NEUE_RECHENREGELN")
    ok(ergebnis(N)["schalter"].get("rechenregeln") == regeln and "rechenregeln" not in ergebnis(W)["schalter"],
       "S8 das Ergebnis nennt die Werte der neuen Rechenregeln; nach den alten steht dort nichts")
    # Zitationsindikatoren ohne das laufende Jahr
    out = w / "output_t1_neu" / "phase1" / "sensitivitaet"
    ok({p.name for p in out.iterdir()} == {"sensitivity_latency.csv", "sensitivity_report.md", "sensitivitaet_ergebnis.json"}
       and "nichts nachzurechnen" in pd.read_csv(out / "sensitivity_latency.csv").loc[0, "note"],
       "S8 Phase 1 endet vor dem laufenden Jahr: nur die Zaehlung")
    P = w / "output_t1_neu" / "phase2"
    df = pd.read_csv(w / "output_s18" / "s_p2.csv")
    with open(w / "output_s18" / "prior" / "output_phase2" / "model_results.pkl", "rb") as f:
        df["topic"] = np.asarray(pickle.load(f)["labels"])
    df = df.rename(columns={"Publication Year": "jahr", "Times Cited, WoS Core": "tc"})
    je = pd.read_csv(P / "sensitivitaet" / "sensitivity_latency_topics.csv", index_col="topic", float_precision="round_trip")

    def eigene(d):
        d = d.assign(rang=d.groupby("jahr")["tc"].rank(pct=True), norm_=d["tc"] / d.groupby("jahr")["tc"].transform("mean"))
        zeilen = {t: (2 * norm.cdf(np.log1p(g["norm_"]).std(ddof=1) / 2 ** 0.5) - 1, kendalltau(g["jahr"], g["rang"])[0])
                  for t, g in d[d["topic"] >= 0].groupby("topic")}
        return pd.DataFrame(zeilen, index=["DI4", "IP2"]).T
    voll, ohne = eigene(df), eigene(df[df["jahr"] < 2015])
    ok(list(je.index) == list(voll.index) and np.allclose(je[["DI4", "IP2"]], voll, atol=1e-9)
       and np.allclose(je[["DI4_without", "IP2_without"]], ohne, atol=1e-9) and not np.allclose(voll, ohne, atol=1e-3),
       "S8 Phase 2: DI4 und IP2 mit und ohne 2015 gleich der eigenen Rechnung mit pandas")
    z = pd.read_csv(P / "sensitivitaet" / "sensitivity_latency_indicators.csv")
    zt = lies(P, "zugehoerigkeiten.csv")
    ok(z["indicators"].tolist() == ["DI4", "IP2", "DI4, IP2"] and int(z.loc[0, "n_excluded"]) == int((df["jahr"] == 2015).sum())
       and int(z.loc[2, "n_configuration_changed"]) == int(je["changed"].sum()) and (je["argmax_baseline"] == zt["dominant"]).all()
       and np.allclose(je["margin"], zt["margin"], atol=1e-9),
       f"S8 Phase 2: drei Zeilen, ausgelassene Publikationen, Wechsel der Konfiguration ({z['n_configuration_changed'].tolist()}); "
       "Ausgangslage wie in zugehoerigkeiten.csv")
    ber = json.loads((P / "sensitivitaet" / "sensitivitaet_ergebnis.json").read_text(encoding="utf-8"))
    ok({"sensitivity_latency_indicators.csv", "sensitivity_latency_topics.csv"} <= set(ber["dateien"]) and ber["selbsttest"]["bestanden"]
       and ber["schalter"]["rechenregeln"] == regeln, "S8 Bericht der Sensitivitaet: neue Tabellen mit Pruefsumme, Werte der Rechenregeln")


ERSATZ_SBERT = '''class SentenceTransformer:
    def __init__(self, *a, **k):
        raise RuntimeError("Platzhalter: in diesem Test wird kein Modell geladen")
'''


BEGRIFFE_SCHRITT1 = r'''
import pickle, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, ".")
import step01_topic_modeling as s1
datei, pkl, j0, j1, ziel = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5]
s1.PHASE_YEAR_MIN, s1.PHASE_YEAR_MAX = j0, j1
df = s1.load_and_clean(Path(datei))
with open(pkl, "rb") as f:
    labels = np.asarray(pickle.load(f)["labels"])
begriffe, _ = s1.compute_topic_keywords(df, labels)
pd.DataFrame([{"topic": t, "keyword": k, "score": w} for t, kws in begriffe.items() for k, w in kws]).to_csv(ziel, index=False)
'''


def begriffe_schritt1(w, ersatz, datei, pkl, jahre, ziel):
    """topic_keywords.csv, wie Schritt 1 sie aus einer Phasendatei bildet (load_and_clean, compute_topic_keywords), in
    einem eigenen Prozess im Pipelineordner. Rueckgabe: Begriffe je Topic in der Folge der Datei."""
    import pandas as pd
    r = lauf_py(w, ["-c", BEGRIFFE_SCHRITT1, str(datei), str(pkl), str(jahre[0]), str(jahre[1]), str(ziel)], pythonpath=ersatz)
    if r.returncode != 0:
        raise SystemExit("Begriffe wie in Schritt 1 nicht gebildet: " + (r.stdout + r.stderr)[-800:])
    t = pd.read_csv(ziel, dtype={"keyword": str}, keep_default_na=False)
    return {int(k): g["keyword"].tolist() for k, g in t.groupby("topic", sort=True) if int(k) != -1}


def bereinigte_dateien(w, basis, ersatz):
    """Bereinigte Phasendateien fuer S9, deren Text sich von den rohen unterscheidet: ohne die Verlagssaetze und ohne
    einen Begriff, der in der rohen Fassung zu den Begriffen eines Topics gehoert. Dazu topic_keywords.csv je Phase, wie
    Schritt 1 sie aus der bereinigten Datei bildet. Rueckgabe je Phase: Begriffe aus der bereinigten und aus der rohen
    Fassung, der entfernte Begriff."""
    import re
    import pandas as pd
    aus = {}
    for ph in FELD_JSON["phasen"]:
        nr = ph["nr"]
        roh = pd.read_csv(basis / ph["daten_roh"])
        ref = basis / "prior" / ph["ausgabe"]
        kanon = pd.DataFrame({"Title": roh["Title"], "Abstract": roh["Abstract"], "Year": roh["Publication Year"]})
        kanon.to_csv(basis / f"s9_roh_p{nr}.csv", index=False)
        aus_roh = begriffe_schritt1(w, ersatz, basis / f"s9_roh_p{nr}.csv", ref / "model_results.pkl", ph["jahre"], basis / f"s9_begriffe_roh_p{nr}.csv")
        wort = aus_roh[3][0]
        rein = kanon.copy()
        for spalte in ("Title", "Abstract"):
            rein[spalte] = (rein[spalte].fillna("").str.replace(r"\(c\) \d{4} Elsevier Ltd\. All rights reserved\.", "", regex=True)
                            .str.replace("Published by AIP Publishing.", "", regex=False)
                            .str.replace(rf"(?i)\b{re.escape(wort)}\b", "", regex=True).str.replace(r"\s+", " ", regex=True).str.strip())
        rein.loc[roh["Abstract"].isna(), "Abstract"] = None
        rein.to_csv(basis / ph["daten_bereinigt"], index=False)
        aus[nr] = {"bereinigt": begriffe_schritt1(w, ersatz, basis / ph["daten_bereinigt"], ref / "model_results.pkl", ph["jahre"], ref / "topic_keywords.csv"),
                   "roh": aus_roh, "wort": wort, "roh_datei": basis / f"s9_begriffe_roh_p{nr}.csv"}
    return aus


def phrasen_eigen(text):
    """Zweite Umsetzung von backtest_kandidaten.phrasen: Uni- und Bigramme in Laeufen aus Inhaltswoertern."""
    import re
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS
    aus = set()
    for seg in re.split(r"[.,;:!?()\[\]{}\"/]+", text.lower()):
        lauf = []
        for roh in seg.split() + [None]:
            w = roh.strip("-'") if roh is not None else ""
            if roh is not None and len(w) >= 2 and w not in ENGLISH_STOP_WORDS and re.fullmatch(r"[a-z][a-z0-9]*(?:-[a-z0-9]+)*", w):
                lauf.append(w)
                continue
            aus.update(lauf)
            aus.update(a + " " + b for a, b in zip(lauf, lauf[1:]))
            lauf = []
    return aus


def teil_s9(w):
    """Analysen auf Wunsch im Lauf R-20991231-S9 (Basis und Satzwerte aus S7, kleines Raster)."""
    import numpy as np
    import pandas as pd
    from scipy.stats import spearmanr
    ersatz = w.parent / "ersatz"
    (ersatz / "sentence_transformers").mkdir(parents=True, exist_ok=True)
    (ersatz / "sentence_transformers" / "__init__.py").write_text(ERSATZ_SBERT, encoding="utf-8")
    basis, A, L = w / "output_s7_basis", "R-20991231-S7A", "R-20991231-S9"
    kw = bereinigte_dateien(w, basis, ersatz)
    ok(all(k["wort"] in k["roh"][3] and k["wort"] not in k["bereinigt"][3] and k["roh"] != k["bereinigt"] for k in kw.values()),
       f"S9 Vorbereitung: Die Begriffe aus der rohen und aus der bereinigten Phasendatei unterscheiden sich ({[k['wort'] for k in kw.values()]})")
    r = s18(w, ["alles", "--feld", "s18", "--basis", "output_s7_basis", "--lauf", L, "--satzwerte-von", A, "--sensitivitaet", "--sens-nur",
                "alpha,halbierung,ds2_feld,uebergaenge", "--sens-raster", "klein"], pythonpath=ersatz)
    if not ok(r.returncode == 0, "S9 Lauf mit den Analysen auf Wunsch durchgelaufen" + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-1200:]})")):
        return
    W = basis / "prior" / "v26" / L
    P1, P2 = W / "phase1" / "sensitivitaet", W / "phase2" / "sensitivitaet"
    namen = {p.name for p in P2.iterdir()}
    ok(namen == {"sensitivity_parameter_alpha.csv", "sensitivity_splithalf.csv", "sensitivity_splithalf_runs.csv", "sensitivity_ds2_field.csv",
                 "sensitivity_ds2_field_topics.csv", "sensitivity_transition_clusterings.csv", "sensitivity_report.md", "sensitivitaet_ergebnis.json",
                 "uebergaenge", "clusterungen"} and {p.name for p in P1.iterdir()} == namen - {"sensitivity_ds2_field_topics.csv"},
       f"S9 Dateien der vier Analysen; in der ersten Phase keine Tabelle je Topic zu DS2 ({sorted(namen)})")
    # Halbierung: Selbsttest bestanden (sonst waere der Lauf abgebrochen), Tabellen in der richtigen Form
    sh = pd.read_csv(P2 / "sensitivity_splithalf.csv", keep_default_na=False, na_values=[""])
    lf = pd.read_csv(P2 / "sensitivity_splithalf_runs.csv")
    ok(sh["indicator"].tolist() == ["IP1", "PE1"] and (sh["n_topics"] == 6).all() and len(lf) == 6 and (lf["n_topics"] == 6).all()
       and sh["note"].str.contains("not computable").all() and lf["rho"].isna().all(),
       "S9 Halbierung: Selbsttest des Rechners bestanden, drei Teilungen, bei sechs Topics keine Rangkorrelation (erst ueber zehn)")
    # DS2 mit dem ersten Jahr aus dem ganzen Feld, gegen eine eigene Rechnung
    z1 = pd.read_csv(P1 / "sensitivity_ds2_field.csv", keep_default_na=False).iloc[0]
    z2 = pd.read_csv(P2 / "sensitivity_ds2_field.csv", keep_default_na=False, na_values=[""]).iloc[0]
    je = pd.read_csv(P2 / "sensitivity_ds2_field_topics.csv", index_col="topic", float_precision="round_trip")
    ok("first phase" in z1["note"], "S9 DS2 ueber das Feld: in der ersten Phase nichts zu rechnen")
    d1, d2 = pd.read_csv(basis / "s_p1.csv"), pd.read_csv(basis / "s_p2.csv")
    with open(basis / "prior" / "output_phase2" / "model_results.pkl", "rb") as f:
        lab = np.asarray(pickle.load(f)["labels"])
    text = lambda d: (d["Title"].fillna("") + ". " + d["Abstract"].fillna("")).tolist()
    ph2, ph1 = [phrasen_eigen(x) for x in text(d2)], [phrasen_eigen(x) for x in text(d1)]
    j2, j1 = d2["Publication Year"].to_numpy(int), d1["Publication Year"].to_numpy(int)
    zahl = {}
    for menge in ph2:
        for q in menge:
            zahl[q] = zahl.get(q, 0) + 1
    vok = {q for q, c in zahl.items() if 2 <= c <= 0.25 * len(ph2)}
    erst2, erst1 = {}, {}
    for menge, jahr in zip(ph2, j2):
        for q in menge & vok:
            erst2[q] = min(erst2.get(q, 10 ** 6), int(jahr))
    for menge, jahr in zip(ph1, j1):
        for q in menge & vok:
            erst1[q] = min(erst1.get(q, 10 ** 6), int(jahr))

    def ds2(erst):
        anteil = np.array([np.mean([erst[q] >= jahr - 2 for q in menge & vok]) if menge & vok else np.nan for menge, jahr in zip(ph2, j2)])
        norm = np.full(len(anteil), np.nan)
        for jahr in np.unique(j2):
            m = (j2 == jahr) & ~np.isnan(anteil)
            norm[m] = anteil[m] - anteil[m].mean()
        return pd.Series({t_: float(np.nanmean(norm[(lab == t_) & (j2 >= 2011) & ~np.isnan(norm)])) for t_ in sorted(set(lab[lab >= 0].tolist()))})
    feld_erst = {q: min(erst2[q], erst1.get(q, 10 ** 6)) for q in erst2}
    eigen_phase, eigen_feld = ds2(erst2), ds2(feld_erst)
    lauf = pd.read_csv(W / "phase2" / "indicators_18.csv", index_col=0, float_precision="round_trip")["DS2_A3"]
    ok(list(je.index) == list(lauf.index) and np.allclose(je["ds2_phase"], lauf, atol=1e-12) and np.allclose(je["ds2_phase"], eigen_phase, atol=1e-9),
       "S9 DS2 mit dem ersten Jahr aus der Phase: wie der Lauf und wie die eigene Rechnung")
    zaehlt = [(q, jahr) for menge, jahr, t_ in zip(ph2, j2, lab) if jahr >= 2011 and t_ >= 0 for q in menge & vok]
    neu = sum(1 for q, jahr in zaehlt if erst2[q] >= jahr - 2)
    aelter = sum(1 for q, jahr in zaehlt if erst2[q] >= jahr - 2 and feld_erst[q] < jahr - 2)
    ok(np.allclose(je["ds2_field"], eigen_feld, atol=1e-9) and not np.allclose(eigen_feld, eigen_phase, atol=1e-3)
       and abs(z2["spearman_rho"] - spearmanr(eigen_phase, eigen_feld)[0]) < 1e-9 and int(z2["new_phrase_occurrences"]) == neu
       and int(z2["of_these_older_in_field"]) == aelter > 0 and abs(z2["share_older_in_field"] - aelter / neu) < 1e-12
       and int(z2["phrases_in_vocabulary"]) == len(vok) and int(z2["phrases_with_earlier_first_year"]) == sum(1 for q in erst2 if erst1.get(q, 10 ** 6) < erst2[q])
       and str(z2["earlier_phases"]) == "1" and int(z2["earlier_documents"]) == len(d1) and int(z2["n_topics"]) == 6,
       f"S9 DS2 mit dem ersten Jahr aus dem ganzen Feld: Werte je Topic, Rangkorrelation und Anteil aelterer Phrasen wie die eigene Rechnung "
       f"({aelter} von {neu} Eintraegen aelter)")
    zt = pd.read_csv(W / "phase2" / "zugehoerigkeiten.csv", index_col=0)
    ok((je["configuration"] == zt["dominant"]).all() and int(z2["n_changed_configuration"]) == int((je["configuration"] != je["configuration_field"]).sum())
       and np.allclose(je["margin"], zt["margin"], atol=1e-9), "S9 DS2 ueber das Feld: Ausgangslage wie in zugehoerigkeiten.csv, Wechsel der Konfiguration gezaehlt")
    eig = [json.loads(x) for x in (w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ds = [(e["datei"], e["phase"], e["skript"]) for e in eig if e.get("lauf") == L and "DS2 mit dem ersten Jahr" in e.get("zweck", "")]
    ok(sorted(ds) == [("output_s7_basis/s_p1.csv", 2, "phasenschalter/schritt2_18.py"), ("output_s7_basis/s_p2.csv", 2, "schritt2_18.py")],
       f"S9 Zugriffsprotokoll: die Phasendatei der frueheren Phase und die eigene, beide in Phase 2 gelesen ({ds})")
    # Kennwerte fuer die Uebergaenge
    tab_ = pd.read_csv(P2 / "sensitivity_transition_clusterings.csv")
    with np.load(P2 / "uebergaenge" / "clusterung_lauf.npz", allow_pickle=False) as f:
        c = {k: f[k] for k in f.files}
    with open(basis / "prior" / "output_phase2" / "model_results.pkl", "rb") as f:
        emb = np.asarray(pickle.load(f)["embeddings_sbert"])
    tids = sorted(set(lab[lab >= 0].tolist()))
    woerter = [set(re_.findall(r"[a-z0-9]+", " ".join(x for x, t_ in zip(text(d2), lab) if t_ == u).lower())) for u in tids for re_ in [__import__("re")]]
    ok({p.name for p in (P2 / "uebergaenge").iterdir()} == {"clusterung_lauf.npz", "clusterung_101.npz", "clusterung_102.npz"}
       and tab_["clustering"].astype(str).tolist() == ["lauf", "101", "102"] and c["topics"].tolist() == tids and c["art"].tolist() == zt["dominant"].tolist()
       and np.allclose(c["zentroide"], np.vstack([emb[lab == u].mean(axis=0) for u in tids])) and c["n"].tolist() == [int((lab == u).sum()) for u in tids],
       "S9 Kennwerte fuer die Uebergaenge: Lauf und zwei Startwerte; Konfiguration wie im Lauf, Zentroide wie eine eigene Rechnung")
    ist = {u: [x for x in c["begriffe"][i].tolist() if x] for i, u in enumerate(tids)}
    ok(c["begriffe"].shape == (6, 15) and ist == kw[2]["bereinigt"] and ist != kw[2]["roh"],
       "S9 Begriffe je Topic wie in Schritt 1: aus der bereinigten Phasendatei, nicht aus der rohen")
    with np.load(P2 / "uebergaenge" / "clusterung_101.npz", allow_pickle=False) as f:
        c101 = {k: f[k] for k in f.files}
    ok(kw[2]["wort"] not in set(c101["begriffe"].ravel().tolist()) and kw[1]["wort"] not in set(
        np.load(P1 / "uebergaenge" / "clusterung_101.npz", allow_pickle=False)["begriffe"].ravel().tolist()),
       "S9 auch fuer einen anderen Startwert kommen die Begriffe aus der bereinigten Datei")
    rein = [(e["datei"], e["phase"], e["skript"]) for e in eig if e.get("lauf") == L and "bereinigte Phasendatei fuer die Begriffe" in e.get("zweck", "")]
    ok(sorted(rein) == [("output_s7_basis/s_p1_clean.csv", 1, "phasenschalter/schritt2_18.py"), ("output_s7_basis/s_p2_clean.csv", 2, "phasenschalter/schritt2_18.py")]
       and "Selbsttest: Begriffe des Laufs wiedergegeben, 6 Topics" in r.stdout,
       f"S9 Zugriffsprotokoll: bereinigte Phasendatei je Phase einmal gelesen; der Selbsttest steht in der Ausgabe ({rein})")
    # Begriffe des Laufs nicht wiedergegeben (hier: topic_keywords.csv aus der rohen Fassung), andere Dokumente in der bereinigten Datei
    ref2 = basis / "prior" / "output_phase2"
    gut = (ref2 / "topic_keywords.csv").read_bytes()
    shutil.copy2(kw[2]["roh_datei"], ref2 / "topic_keywords.csv")
    g = ["alles", "--feld", "s18", "--basis", "output_s7_basis", "--satzwerte-von", A, "--sensitivitaet", "--sens-nur", "uebergaenge", "--sens-raster", "klein",
         "--phase", "2"]
    r2 = s18(w, g + ["--lauf", "R-20991231-S9b"], pythonpath=ersatz)
    text2 = r2.stdout + r2.stderr
    m2 = re.search(r"geben topic_keywords\.csv des Laufs nicht wieder \((\d) von 6 Topics weichen ab, zuerst \[([0-9, ]+)\]\); nichts gerechnet", text2)
    ok(r2.returncode != 0 and m2 is not None and int(m2.group(1)) >= 1 and "3" in m2.group(2).split(", ")
       and not (basis / "prior" / "v26" / "R-20991231-S9b" / "phase2" / "sensitivitaet" / "uebergaenge").exists(),
       f"S9 Begriffe des Laufs nicht wiedergegeben: Abbruch vor der ersten Clusterung ({m2.group(0)[-70:] if m2 else text2[-300:]})")
    (ref2 / "topic_keywords.csv").write_bytes(gut)
    rein2 = basis / "s_p2_clean.csv"
    ganz = rein2.read_bytes()
    pd.read_csv(rein2).iloc[1:].to_csv(rein2, index=False)
    r3 = s18(w, g + ["--lauf", "R-20991231-S9c"], pythonpath=ersatz)
    ok(r3.returncode != 0 and "behaelt nicht dieselben Dokumente in derselben Folge" in (r3.stdout + r3.stderr),
       "S9 bereinigte Phasendatei mit anderen Dokumenten: Abbruch")
    rein2.write_bytes(ganz)
    # Prior mit Angabe, ob DS3 zaehlt; Uebernahme
    al = pd.read_csv(P2 / "sensitivity_parameter_alpha.csv", keep_default_na=False, na_values=[""])
    erg2 = json.loads((W / "phase2" / "schritt2_18_ergebnis.json").read_text(encoding="utf-8"))
    ok("indicator_valid" in al.columns and (al["indicator_valid"] == ("yes" if "DS3" in erg2["gueltige_fassungen"] else "no")).all()
       and "Gültige Plätze der Phase" in (P2 / "sensitivity_report.md").read_text(encoding="utf-8"), "S9 Prior: die Tabelle nennt, ob DS3 in der Phase zaehlt; der Bericht beginnt mit den gueltigen Plaetzen")
    alt = w / "output_s9_alt" / "phase2"
    shutil.copytree(W / "phase2", alt)
    e_alt = json.loads((alt / "schritt2_18_ergebnis.json").read_text(encoding="utf-8"))
    e_alt["gueltige_fassungen"] = [p for p in e_alt["gueltige_fassungen"] if p != "DS3"]
    (alt / "schritt2_18_ergebnis.json").write_text(json.dumps(e_alt), encoding="utf-8")
    r_neu = uebernahme_ergebnis(alt / "sensitivitaet", w / "output_s9_ziel_a")
    tabelle = alt / "sensitivitaet" / "sensitivity_parameter_alpha.csv"
    ohne = pd.read_csv(tabelle).drop(columns=["indicator_valid", "sd_with_this_alpha", "note"])
    ohne.to_csv(tabelle, index=False)
    ber = json.loads((alt / "sensitivitaet" / "sensitivitaet_ergebnis.json").read_text(encoding="utf-8"))
    import hashlib
    ber["dateien"]["sensitivity_parameter_alpha.csv"] = hashlib.sha256(tabelle.read_bytes()).hexdigest()[:16]
    (alt / "sensitivitaet" / "sensitivitaet_ergebnis.json").write_text(json.dumps(ber), encoding="utf-8")
    r_alt = uebernahme_ergebnis(alt / "sensitivitaet", w / "output_s9_ziel_b")
    (alt / "schritt2_18_ergebnis.json").write_text(json.dumps(erg2), encoding="utf-8")
    r_gilt = uebernahme_ergebnis(alt / "sensitivitaet", w / "output_s9_ziel_c")
    ok(r_neu.returncode == 0 and r_alt.returncode != 0 and "DS3 zaehlt in dieser Phase nicht" in (r_alt.stdout + r_alt.stderr)
       and not (w / "output_s9_ziel_b").exists() and r_gilt.returncode == 0,
       "S9 Uebernahme: Tabelle ohne die Angabe wird verweigert, wenn DS3 nicht zaehlt; mit der Angabe oder mit gueltigem DS3 uebernommen")


def hand28(X, gueltig):
    """Memberships of rule 2.8 from the 18 values alone: numpy, no module of the pipeline."""
    import numpy as np

    def z1(v):
        sd = v.std()
        return (v - v.mean()) / (sd if sd > 0 else 1.0)

    def z2(v):
        q = np.percentile(v, [25, 50, 75])
        return (v - q[1]) / max((q[2] - q[0]) / 2, 1e-9)

    def dim(ps):
        ps = [p for p in ps if p in gueltig]
        return np.mean([z1(X[p].to_numpy(float)) for p in ps], axis=0) if ps else np.zeros(len(X))
    d = {"PE": dim(["PE1", "PE2", "PE3"]), "DS": dim(["DS1", "DS2", "DS3"]), "DI": dim(["DI1", "DI2", "DI3", "DI4"]), "IP": dim(["IP1", "IP2"])}
    q, ip = np.mean([z2(d[k]) for k in ("PE", "DS", "DI")], axis=0), z2(d["IP"])
    ec = np.mean([z2(X[p].to_numpy(float)) for p in ("DS1", "IP1", "IP2")], axis=0)
    s = lambda x: 1 / (1 + np.exp(-x))
    return np.column_stack([s(q), s(-q + 0.5 * ip), s(ec), s(-(3 * q + ip) / 4)]), d


def teil_s10(w):
    """Label rule 2.8 on the same corpus (basis, sentence values and clusterings of S7 and S9)."""
    import numpy as np
    import pandas as pd
    ersatz, basis, A = w.parent / "ersatz", w / "output_s7_basis", "R-20991231-S7A"
    lies = lambda p: pd.read_csv(p, index_col="topic", float_precision="round_trip")
    K = ["m_ws", "m_trend", "m_ec", "m_latent"]
    g = ["alles", "--feld", "s18", "--basis", "output_s7_basis", "--satzwerte-von", A, "--sensitivitaet", "--sens-raster", "klein"]
    # the analyses together and one by one, still under rule 2.7
    laeufe = {"R-20991231-S10a": "wiederkehr,uebergaenge", "R-20991231-S10b": "wiederkehr", "R-20991231-S10c": "uebergaenge"}
    r = [s18(w, g + ["--lauf", lauf, "--sens-nur", nur], pythonpath=ersatz) for lauf, nur in laeufe.items()]
    if not ok(all(x.returncode == 0 for x in r), "S10 wiederkehr and uebergaenge, together and one by one" + "".join(f" ({(x.stdout + x.stderr)[-700:]})" for x in r if x.returncode)):
        return
    O = [basis / "prior" / "v26" / lauf for lauf in laeufe]
    for nr in (1, 2):
        a, b, c = (o / f"phase{nr}" / "sensitivitaet" for o in O)
        gleich = [(a / n).read_bytes() == (b / n).read_bytes() for n in ("sensitivity_topic_recurrence.csv", "sensitivity_topic_recurrence_runs.csv")]
        gleich += [(a / n).read_bytes() == (c / n).read_bytes() for n in ("sensitivity_transition_clusterings.csv",)]
        for n in ("lauf", "101", "102"):
            with np.load(a / "uebergaenge" / f"clusterung_{n}.npz", allow_pickle=False) as x, np.load(c / "uebergaenge" / f"clusterung_{n}.npz", allow_pickle=False) as y:
                gleich.append(set(x.files) == set(y.files) and all(np.array_equal(x[k], y[k]) for k in x.files))
            gleich += [(a / "clusterungen" / f"werte_{n}.csv").read_bytes() == (z / "clusterungen" / f"werte_{n}.csv").read_bytes() for z in (b, c)]
        ok(all(gleich), f"S10 phase {nr}: computed together they give the same files as one by one ({sum(gleich)} of {len(gleich)})")
        P = a.parent
        wl, zt = lies(a / "clusterungen" / "werte_lauf.csv"), lies(P / "zugehoerigkeiten.csv")
        ok(list(wl.columns) == ["n"] + [x for x in zt.columns if x.startswith("wert_")] + K + ["margin", "dominant"] and wl.equals(zt[list(wl.columns)]),
           f"S10 phase {nr}: werte_lauf.csv like zugehoerigkeiten.csv")
        je = []
        for n in ("101", "102"):
            t_ = lies(a / "clusterungen" / f"werte_{n}.csv")
            lab = np.load(a / "clusterungen" / f"zuordnung_{n}.npz")["topic"]
            with np.load(a / "uebergaenge" / f"clusterung_{n}.npz", allow_pickle=False) as x:
                je.append(t_.index.tolist() == x["topics"].tolist() == sorted(set(lab[lab >= 0].tolist())) and t_["dominant"].tolist() == x["art"].tolist()
                          and t_["n"].tolist() == [int((lab == u).sum()) for u in t_.index] and np.array_equal(t_["margin"], x["margin"]))
        ok(all(je), f"S10 phase {nr}: values per clustering, assignment of the publications and the digest name the same topics, sizes and labels")
    # rule 2.8
    regel(w, "2.8")
    r = s18(w, g + ["--lauf", "R-20991231-S10d", "--sens-nur", "wiederkehr,uebergaenge"], pythonpath=ersatz)
    if not ok(r.returncode == 0, "S10 run under rule 2.8" + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-900:]})")):
        return
    D = basis / "prior" / "v26" / "R-20991231-S10d"
    for nr in (1, 2):
        alt, neu = O[0] / f"phase{nr}", D / f"phase{nr}"
        ok((alt / "indicators_18.csv").read_bytes() == (neu / "indicators_18.csv").read_bytes(), f"S10 phase {nr}: the 18 values are bytewise those of rule 2.7")
        z0, z1, e_ = lies(alt / "zugehoerigkeiten.csv"), lies(neu / "zugehoerigkeiten.csv"), json.loads((neu / "schritt2_18_ergebnis.json").read_text(encoding="utf-8"))
        X = z1[[x for x in z1.columns if x.startswith("wert_")]].copy()
        X.columns = [x[5:] for x in X.columns]
        h, d = hand28(X, e_["gueltige_fassungen"])
        ds = lies(neu / "dimension_scores.csv")
        ok(np.abs(h - z1[K].to_numpy()).max() < 1e-12 and [K[i] for i in h.argmax(axis=1)] == z1["dominant"].tolist()
           and np.abs(ds["Wirkungspotenzial"].to_numpy() - d["IP"]).max() < 1e-12 and ds.shape[1] == 5, f"S10 phase {nr}: memberships and impact potential recalculated by hand")
        mv, mv0 = lies(neu / "multiversum_dominant.csv"), lies(alt / "multiversum_dominant.csv")
        ok(mv.shape[1] == 20 and mv0.shape[1] == 30 and mv["Regel V2.7"].tolist() == z0["dominant"].tolist() and e_["multiversum"]["varianten"] == 20,
           f"S10 phase {nr}: 20 variants, one of them the label of rule 2.7")
        ok(e_["etikett"] == {"regel": "2.8", "kern": ["Wahrnehmbarkeit", "Entwicklungsphase", "Diffusion"], "wirkung": ["IP1", "IP2"], "emergent": ["DS1", "IP1", "IP2"],
                             "indikatoren": ["PE1", "PE2", "PE3", "DS1", "DS2", "DS3", "DI1", "DI2", "DI3", "DI4", "IP1", "IP2"], "ohne_dimension": ["IP3"]}
           and json.loads((alt / "schritt2_18_ergebnis.json").read_text(encoding="utf-8"))["etikett"]["regel"] == "2.7", f"S10 phase {nr}: the result names the rule")
        for n in ("101", "102"):
            a, b = (x / "sensitivitaet" / "clusterungen" / f"werte_{n}.csv" for x in (alt, neu))
            a, b = lies(a), lies(b)
            werte = [x for x in a.columns if x == "n" or x.startswith("wert_")]
            Xn = b[[x for x in werte if x != "n"]].copy()
            Xn.columns = [x[5:] for x in Xn.columns]
            hn, _ = hand28(Xn, [p_ for p_ in Xn.columns if Xn[p_].std() > 0.01])
            ok(a[werte].equals(b[werte]) and np.abs(hn - b[K].to_numpy()).max() < 1e-12, f"S10 phase {nr}, seed {n}: same clustering and values, memberships of rule 2.8")
    regel(w, "2.7")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skripte", default=str(HIER.parent / "v26_entwicklung"), help="Ordner mit den V2.6-Skripten (v26_entwicklung, phase.py wird ersetzt)")
    ap.add_argument("--protokoll", default=None)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="t1_schritt2_18_") as tmp:
        w = Path(tmp) / "baum"
        baue_baum(w, a.skripte)
        fehler = batterie(w)
        ok(not fehler, "Batterie im Modus test durchgelaufen" + ("" if not fehler else f" ({fehler[0]})"))
        erster = s18(w, ["alles", "--feld", "s18", "--lauf", LAUF, "--ausgabe", "output_t1_rechnung", "--satzwerte-eingefroren",
                         "--phase", "1"])
        B = w / "output_t1_rechnung"
        reg = json.loads((B / "lauf.json").read_text(encoding="utf-8")) if (B / "lauf.json").exists() else {}
        nach_erstem = [(B / "phase1" / "zugehoerigkeiten.csv").exists(), (B / "phase2").exists(),
                       bool((reg.get("laeufe") or [{}])[-1].get("abgeschlossen_utc"))]
        zweiter = s18(w, ["alles", "--feld", "s18", "--lauf", LAUF, "--ausgabe", "output_t1_rechnung", "--satzwerte-eingefroren"])
        ok(zweiter.returncode == 0, "schritt2_18.py alles durchgelaufen" + (
            "" if zweiter.returncode == 0 else f" ({(zweiter.stdout + zweiter.stderr)[-900:]})"))
        if not fehler and zweiter.returncode == 0:
            sys.path.insert(0, str(w / "phasenschalter"))
            import t2_schritt2 as t2
            teil_s1_s2(w, t2)
            teil_s3(w)
            teil_s4(w, erster, zweiter, nach_erstem)
            teil_s5(w)
            teil_s6(w)
            teil_s7(w)
            teil_s8(w)
            teil_s9(w)
            teil_s10(w)
    fehler = [t for b, t in ERGEBNIS if not b]
    zeilen = [f"T1 Schritt 2 mit 18 Fassungen: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler"]
    zeilen += [("ok     " if b else "FEHLER ") + t for b, t in ERGEBNIS]
    text = "\n".join(zeilen) + "\n"
    if a.protokoll:
        Path(a.protokoll).write_text(text, encoding="utf-8")
    print(text, end="")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
