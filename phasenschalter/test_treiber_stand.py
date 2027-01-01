#!/usr/bin/env python3
"""T1 zum Stand der Schritte in felder_lauf.py (Pruefbericht zum Scan vom 21.12.2026, Nr. 1, 9, 10, 11, 12, 13, 18, 19, 34,
41): synthetisch, liest keine Daten des Projekts und schreibt nur in einen temporaeren Ordner. Die Skripte der Pipeline
sind durch Platzhalter ersetzt, die ihre Eingaben lesen, kleine Dateien daraus schreiben und jeden Aufruf zaehlen. So laeuft die
ganze Kette in Sekunden, und jede Entscheidung des Treibers (rechnen, ueberspringen, anhalten) ist an den Zaehlern sichtbar.

  K1  erster Lauf: jeder Schritt einmal, Stand, Laufkennung und Codestand in der Herkunft, Lesezugriffe im Protokoll
  K2  zweiter Aufruf: nichts wird neu gerechnet, keine Lesezugriffe der Stufen daten und einheiten
  K3  neue Referenzliste: E.3 und was daran haengt rechnet neu, sonst nichts
  K4  neue Phasen, andere Lieferung: Abbruch vor dem Rechnen, auch bei einem Aufruf nur der Auswertung
  K5  andere Angaben fuer Schritt 2: derselbe Lauf haelt an, die Auswertung auch, eine neue Laufkennung rechnet neu
  K6  gescheiterte und abgebrochene Wiederholungen gelten nicht als erledigt
  K7  --erneut mit --schritte, Verweigerungen, Hinweis auf veraltete Schritte
  K8  geaenderter Code: Hinweis unter derselben, neue Auswertung unter neuer Laufkennung; commit_lesen
  K9  Herkunft ohne Stand (Laeufe vor dieser Pruefung): nichts wird neu gerechnet, der Treiber sagt es
  K10 Nachlauf der Sensitivitaet unter eigener Laufkennung kommt im Ergebnisordner an
  K11 Vergleich: nicht bestanden ohne verglichene Datei oder mit gescheitertem Schritt, verweigert ohne Gegenstueck
  K12 neue Rechenregeln: Publikationen je Phase, Jahre, Beleg der Uebernahme, rohe gegen bereinigte Datei, Folge der Kennungen
  K13 Phasentabelle: Regeln, wurzel, neu_ab, Angaben fuer die Uebernahme; Ziel nur in output_-Ordnern
  K14 Gleichlauf: Dateinamen, Indikatordatei und Einstellungen von Treiber, phasen.py, config.py, ergebnis18.py und
      prepare_kati_data.py passen zusammen
  K15 Hinweise am Ende: Luecken der Lieferung, Referenzliste, ausgefallene Indikatoren, abweichende Wiederholung der
      Einheitenbildung; auch wenn nichts neu rechnet
  K16 Rechenregeln vom 22.12.2026: Phasen ohne Faktorenanalyse, Regeln im Stand der Schritte, Sensitivitaet nach anderen Regeln
  K17 Monte-Carlo-Baender (R.5): nur mit den neuen Rechenregeln; ein Lauf ohne diesen Schritt rechnet nur ihn nach
  K18 Rechenregeln vom 23.12.2026 (p-Werte der Nullmodelle, Urteil der externen Validierung, Zufallsvergleich der
      Uebergaenge): Jede steht nur im Stand ihrer Schritte; ein Lauf aus der Zeit davor rechnet unter derselben
      Laufkennung nur diese Schritte nach
  K19 Label rule and sentence values (since V2.8): the rule stands in the state of step 2; results of step 2 after another
      rule, or from the time before rules were named (rule 2.7), stop the evaluation; --satzwerte-von goes to step 2 and is
      refused without the stage schritt2, with the run id itself or in the wrong form

Aufruf (im Pipelineordner):  python3 -I -B phasenschalter/test_treiber_stand.py [--protokoll D]
"""
import argparse
import ast
import csv
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from collections import Counter
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26_ECHT = HIER.parent
ERGEBNIS = []


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))


HILFE = r'''
import hashlib, os, sys
from pathlib import Path


def zaehle(name):
    """Zaehlt den Aufruf und bricht ab, wenn die Umgebung diesen Schritt scheitern laesst."""
    with open(Path(__file__).with_name("aufrufe.txt"), "a", encoding="utf-8") as f:
        f.write(name + "\n")
    if name in os.environ.get("STUB_FEHLER", "").split(","):
        raise SystemExit(3)


def summe(*dateien):
    h = hashlib.sha256()
    for d in dateien:
        h.update(Path(d).read_bytes() if Path(d).is_file() else b"fehlt")
    return h.hexdigest()[:12]


def schreibe(pfad, text):
    Path(pfad).parent.mkdir(parents=True, exist_ok=True)
    Path(pfad).write_text(text, encoding="utf-8")


def wert(argv, name):
    return argv[argv.index(name) + 1]
'''

PLATZHALTER = {
    "prepare_kati_data.py": r'''
import csv
import _hilfe as h
def prepare_phase(phase_dir, tag, dst_path, label, streng=None):
    h.zaehle("D.1")
    zeilen = list(csv.DictReader(open(phase_dir / f"QC_{tag}_01.csv", encoding="utf-8")))
    with open(dst_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["Title", "Year", "Abstract", "UID"])
        w.writeheader()
        w.writerows({"Title": z["title"], "Year": z["year"], "Abstract": z["abstract"], "UID": z["UID"]} for z in zeilen)
    print("streng", streng)
    if h.os.environ.get("STUB_DECKUNG"):
        h.schreibe(dst_path.with_name(dst_path.stem + "_deckung.json"), h.os.environ["STUB_DECKUNG"])
''',
    "clean_pipeline_data.py": r'''
import csv
import _hilfe as h
def clean_phase(src_path, dst_path, label):
    h.zaehle("D.2")
    zeilen = list(csv.DictReader(open(src_path, encoding="utf-8")))
    with open(dst_path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, ["Title", "Year", "Abstract", "UID"])
        w.writeheader()
        w.writerows(dict(z, Abstract="") if "LEERT" in z["Abstract"] else z for z in zeilen)
''',
    "run_phase.py": r'''
import csv, sys
from pathlib import Path
import _hilfe as h
BASE_DIR, PARENT_DIR, PHASES = Path("x"), Path("x"), {}
def main():
    nr = sys.argv[1]
    h.zaehle("E.1." + nr)
    p = PHASES[nr]
    aus = BASE_DIR / p["output_dir"]
    zeilen = [z for z in csv.DictReader(open(PARENT_DIR / p["data_csv"], encoding="utf-8")) if len(z["Abstract"].split()) >= 9]
    s = h.summe(PARENT_DIR / p["data_csv"])
    h.schreibe(aus / "topic_assignments.csv", "UID,topic\n" + "".join(f"{z['UID']},{i % 3}\n" for i, z in enumerate(zeilen)))
    h.schreibe(aus / "topic_keywords.csv", f"topic,keyword,score\n0,wort{s},1.0\n")
    h.schreibe(aus / "model_results.pkl", "kein Pickle " + s)
    for n in ("tem_metrics.csv", "topic_proportions_yearly.csv"):
        h.schreibe(aus / n, "topic,v\n0,1\n")
''',
    "step01b_cross_phase_matching.py": r'''
import sys
from pathlib import Path
import _hilfe as h
def main():
    h.zaehle("E.2")
    a, b, o = (Path(h.wert(sys.argv, n)) for n in ("--phase1-dir", "--phase2-dir", "--out-dir"))
    s = h.summe(a / "topic_keywords.csv", b / "topic_keywords.csv")
    for n in ("topic_matches_mutual.csv", "topic_matches_best_p1_to_p2.csv", "topic_matches_full.csv", "match_diagnostics.txt"):
        h.schreibe(o / n, f"a\n{s}\n")
''',
    "step02b_run_with_kati.py": r'''
import sys
import _hilfe as h
def main():
    h.zaehle("E.3." + h.wert(sys.argv, "--phase"))
    h.schreibe(h.wert(sys.argv, "--out"), "topic,ratio_vs_global\n0," + h.summe(h.wert(sys.argv, "--kati-refs")) + "\n")
    if h.os.environ.get("STUB_ABDECKUNG"):
        h.schreibe(h.wert(sys.argv, "--out").replace(".csv", "_abdeckung.json"), h.os.environ["STUB_ABDECKUNG"])
''',
    "step03c_topic_quality.py": r'''
import _hilfe as h
ROOT, PHASE_CONFIG = None, {}
def main():
    h.zaehle("E.4")
    for p in PHASE_CONFIG.values():
        h.schreibe(p["output_dir"] / "topic_quality_per_topic.csv", "topic,c\n0," + h.summe(p["model_pkl"]) + "\n")
        h.schreibe(p["output_dir"] / "topic_quality_summary.json", "{}")
''',
    "pruefe_reproduzierbarkeit.py": r'''
import sys
import _hilfe as h
BASE_DIR = None
def main():
    h.zaehle("E.5." + h.wert(sys.argv, "--phase"))
    h.schreibe(h.wert(sys.argv, "--out"), h.os.environ.get("STUB_WIEDERHOLUNG_" + h.wert(sys.argv, "--phase"), "{}"))
''',
    "ergebnis18.py": r'''
import json, shutil
from pathlib import Path
import _hilfe as h
def uebernimm(quelle, ziel):
    h.zaehle("2e." + Path(ziel).name[-1])
    for f in sorted(Path(quelle).iterdir()):
        if f.is_file():
            Path(ziel).mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, Path(ziel) / f.name)
    return 0
def uebernimm_sensitivitaet(quelle, ziel):
    h.zaehle("5." + Path(ziel).name[-1])
    f = Path(quelle) / "sensitivitaet_ergebnis.json"
    if not f.is_file():
        raise SystemExit("Sensitivitaet fehlt")
    shutil.copy2(f, Path(ziel) / f.name)
    return 0
''',
}
# Auswertung: je Skript die Kennung und eine Ausgabe, deren Inhalt an den Eingaben haengt
AUSWERTUNG = {"run_phase_efa": ("3", "efa_summary.json"), "run_phase_validation": ("3b", "external_validation_summary.json"),
              "run_phase_viz": ("4", "radar_profiles.png"), "step06_cross_phase_transitions": ("6", "cross_phase_transitions.csv"),
              "step04b_cross_phase_viz": ("4b", "bild_4b.png"), "perturbation_experiment": ("R.1", "perturbation_topics.csv"),
              "nullmodel_experiment": ("R.2", "nullmodel_replicates.csv"), "nullmodel_class_shares": ("R.3", "klassenanteile_null.csv"),
              "standardisation_variants": ("R.4", "standardisation_variants.csv"), "monte_carlo_baender": ("R.5", "monte_carlo_zusammenfassung.csv"),
              "step05c_cross_phase_sensitivity": ("5c", "hybrid.csv"),
              "paper_figures_rp": ("A.2", "Fig4.png"), "build_supplement": ("S", "topic_memberships.csv")}
STUB_AUSWERTUNG = r'''
import sys
from pathlib import Path
import _hilfe as h
BASE_DIR = PARENT_DIR = P1_DIR = P2_DIR = CROSS_DIR = Path("x")
PHASES, PHASE_YEARS = {1: {}, 2: {}}, {}
def main():
    a = sys.argv[1:]
    if len(a) == 1:                                   # je Phase
        ziel, marke = BASE_DIR / PHASES[a[0]]["output_dir"], "%(kid)s." + a[0]
    elif "--root" in a:                               # je Feld, Ausgaben je Phase und im Ordner der Variante
        ziel, marke = Path(h.wert(a, "--root")), "%(kid)s"
        if "%(datei)s" in ("perturbation_topics.csv", "nullmodel_replicates.csv"):
            for d in sorted(ziel.glob("output_phase*")):
                h.schreibe(d / "%(datei)s", "topic,v\n0," + h.summe(d / "signal_memberships.csv") + "\n")
    else:
        ziel = next((Path(h.wert(a, n)) for n in ("--cross-dir", "--out-dir", "--out") if n in a), CROSS_DIR)
        marke = "%(kid)s"
    h.zaehle(marke)
    s = h.summe(*sorted(ziel.glob("signal_memberships.csv")))
    if "%(datei)s" == "efa_summary.json":
        import json
        h.schreibe(ziel / "%(datei)s", json.dumps({"v": s, **json.loads(h.os.environ.get("STUB_EFA", "{}"))}))
    else:
        h.schreibe(ziel / "%(datei)s", "v\n" + s + "\n")
run = main
'''
STUB_S18 = r'''
import hashlib, json, os, sys
from pathlib import Path
V26 = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(V26))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import _hilfe as h
import phasen
a = sys.argv[1:]
F = phasen.lade().feld(h.wert(a, "--feld"))
lauf, basis = h.wert(a, "--lauf"), Path(h.wert(a, "--basis"))
h.zaehle("2:" + lauf)
sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()[:16] if Path(p).is_file() else None
regel = next(z.split('"')[1] for z in (V26 / "config.py").read_text(encoding="utf-8").splitlines() if z.startswith("LABEL_RULE = "))
for ph in F.phasen:
    aus = basis / F.variante / "v26" / lauf / ph.p
    kern = f"topic,v\n0,{ph.neu_ab}-{sha(basis / F.variante / ph.ausgabe / 'model_results.pkl')}\n"
    for n in ("indicators_18.csv", "dimension_scores.csv", "signal_memberships.csv", "zugehoerigkeiten.csv",
              "multiversum_dominant.csv", "multiversum_varianten.csv"):
        h.schreibe(aus / n, kern)
    h.schreibe(aus / "schritt2_18_ergebnis.json", json.dumps(
        {**json.loads(os.environ.get("STUB_PLAETZE", "{}")), "lauf": lauf, "etikett": {"regel": regel}, "quellen": {"daten_sha16": sha(basis / ph.daten_roh),
                                   "model_results_sha16": sha(basis / F.variante / ph.ausgabe / "model_results.pkl")},
         "schalter": {"fenster": [ph.jahr_min, ph.jahr_max], "neu_ab": ph.neu_ab, "kohorte_ab": ph.kohorte_ab,
                      "ds3_prior": "phase_share", "regeln": F.regeln,
                      **({"rechenregeln": F.rechenregeln()} if F.rechenregeln() else {}),
                      "jahre_feld": [F.y_min, F.y_max, F.y_cutoff, F.current_year]}}))
    if "--sensitivitaet" in a:
        raster = h.wert(a, "--sens-raster") if "--sens-raster" in a else "voll"
        h.schreibe(aus / "sensitivitaet" / "sensitivitaet_ergebnis.json", json.dumps(
            {"lauf": lauf, "raster": raster, "schalter": {"regeln": F.regeln, "rechenregeln": F.rechenregeln()}}))
sys.exit(0)
'''
TEXT = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda"


def feld(regeln=None, **mehr):
    """Eintrag der Phasentabelle fuer das erfundene Feld: zwei Phasen, 2001 bis 2005 und 2006 bis 2010."""
    f = {"beschreibung": "erfunden", "synthetisch": True, "wurzel": "output_k", "variante": "prior",
         "jahre_feld": {"y_min": 2001, "y_max": 2010, "y_cutoff": 2010, "current_year": 2010},
         "kati": {"art": "je_feld", "ordner": "k", "tag": "k", "refs": "QC_k References.csv"},
         "phasen": [{"nr": i + 1, "jahre": j, "daten_roh": f"k_phase{i + 1}.csv", "daten_bereinigt": f"k_phase{i + 1}_clean.csv",
                     "ausgabe": f"output_phase{i + 1}", "v26": {"neu_ab": j[0] + 3, "kohorte_ab": j[1] - 4}}
                    for i, j in enumerate([[2001, 2005], [2006, 2010]])],
         "paare": [{"von": 1, "nach": 2, "ausgabe": "output_cross_phase"}]}
    if regeln:
        f["regeln"] = regeln
    f.update(mehr)
    return f


def basisdatei(k, jahre=range(2001, 2011), je_jahr=4, sonder=None):
    """KATI-Basisdatei mit erfundenen Datensaetzen; sonder: Abstracts fuer einzelne Kennungen."""
    k.mkdir(parents=True, exist_ok=True)
    with open(k / "QC_k_01.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["title", "UID", "year", "abstract"])
        for j in jahre:
            for i in range(je_jahr):
                uid = f"X:{j}-{i}"
                w.writerow(["titel", uid, j, (sonder or {}).get(uid, TEXT)])


class Baum:
    """Pipelineordner mit Platzhaltern, KATI-Ordner daneben."""

    def __init__(self, tmp, name, eintrag=None):
        self.w, self.kati = tmp / name / "v27", tmp / name / "kati"
        (self.w / "phasenschalter").mkdir(parents=True)
        for f in ("phasen.py", "felder_lauf.py"):
            shutil.copy2(HIER / f, self.w / "phasenschalter" / f)
        shutil.copy2(V26_ECHT / "config.py", self.w / "config.py")
        (self.w / "_hilfe.py").write_text(HILFE, encoding="utf-8")
        for datei, text in PLATZHALTER.items():
            (self.w / datei).write_text(text, encoding="utf-8")
        for modul, (kid, datei) in AUSWERTUNG.items():
            (self.w / f"{modul}.py").write_text(STUB_AUSWERTUNG % {"kid": kid, "datei": datei}, encoding="utf-8")
        (self.w / "phasenschalter" / "schritt2_18.py").write_text(STUB_S18, encoding="utf-8")
        basisdatei(self.kati / "k")
        (self.kati / "k" / "QC_k References.csv").write_text("UID,UID_ref\nX:2001-0,R:1\n", encoding="utf-8")
        self.tab = self.w / "phasenschalter" / "phasen.json"
        self.tabelle(eintrag or feld())

    def tabelle(self, eintrag, name="k"):
        self.eintrag = eintrag
        self.tab.write_text(json.dumps({"version": 1, "felder": {name: eintrag}}, ensure_ascii=False, indent=1), encoding="utf-8")

    def lauf(self, *argv, lauf="R-20991231", env=None, kati=True):
        umg = {k: v for k, v in os.environ.items() if not k.startswith(("V26_", "STUB_"))}
        umg.update({"PYTHONDONTWRITEBYTECODE": "1", **(env or {})})
        r = subprocess.run([sys.executable, "-I", "-B", "phasenschalter/felder_lauf.py", "--feld", "k", "--lauf", lauf]
                           + (["--kati", str(self.kati)] if kati else []) + list(argv), cwd=self.w, env=umg,
                           capture_output=True, text=True)
        r.alles = r.stdout + r.stderr
        return r

    def zaehler(self):
        """Aufrufe seit dem letzten Mal."""
        f = self.w / "aufrufe.txt"
        zeilen = f.read_text(encoding="utf-8").split() if f.exists() else []
        neu = zeilen[getattr(self, "gelesen", 0):]
        self.gelesen = len(zeilen)
        return Counter(neu)

    @property
    def ziel(self):
        return self.w / self.eintrag["wurzel"]

    def herkunft(self):
        return json.loads((self.ziel / "felder_lauf_herkunft.json").read_text(encoding="utf-8"))

    def schreibe_herkunft(self, h):
        (self.ziel / "felder_lauf_herkunft.json").write_text(json.dumps(h), encoding="utf-8")

    def protokoll(self):
        f = self.w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
        return [json.loads(z) for z in f.read_text(encoding="utf-8").splitlines()] if f.exists() else []


VORNE = {"D.1": 1, "D.2": 2, "E.1.1": 1, "E.1.2": 1, "E.2": 1, "E.3.1": 1, "E.3.2": 1, "E.4": 1, "E.5.1": 1, "E.5.2": 1}
HINTEN = {"2e.1": 1, "2e.2": 1, "3.1": 1, "3.2": 1, "3b.1": 1, "3b.2": 1, "4.1": 1, "4.2": 1, "6": 1, "4b": 1, "R.1": 1, "R.2": 1,
          "R.3": 1, "R.4": 1, "5.1": 1, "5.2": 1, "5c": 1, "A.2": 1, "S": 1}


def teil_k1_k3(tmp):
    b = Baum(tmp, "k1")
    r = b.lauf()
    z = b.zaehler()
    ok(r.returncode == 0 and r.stdout.rstrip().endswith("FERTIG") and z == Counter({**VORNE, "2:R-20991231": 1, **HINTEN}),
       f"K1 erster Lauf: jeder Schritt genau einmal, FERTIG ({dict(z)}; {r.alles[-300:] if r.returncode else ''})")
    h = b.herkunft()
    e = {x["schritt"]: x for x in h["schritte"]}
    ok(all(x["rueckgabe"] == 0 and x["lauf"] == "R-20991231" and x["code"] == h["aufrufe"][-1]["code"] and x["stand"]
           and x["beginn"] and x["ende"] for x in h["schritte"]) and "D.1t" in e,
       "K1 Herkunft: jeder Schritt mit Stand, Laufkennung, Codestand, Beginn und Ende; die Teilung ist ein eigener Schritt")
    s = e["E.3.1"]["stand"]
    ok(s["argumente"][3] == "<KATI>/QC_k References.csv" and set(s["eingaben"]) == {
        "<KATI>/QC_k References.csv", "<Ziel>/einheiten/output_phase1/topic_assignments.csv"}
       and all(len(x) == 16 for x in s["eingaben"].values()),
       "K1 Stand von E.3: Argumente ohne Pfade dieses Rechners, Pruefsummen von Referenzliste und Topic-Zuordnung")
    c = h["codestaende"][h["aufrufe"][-1]["code"]]
    ok({"config.py", "phasenschalter/felder_lauf.py", "phasenschalter/schritt2_18.py", "run_phase.py"} <= set(c["dateien"])
       and h["aufrufe"][-1]["tabelle"] == "<Pipeline>/phasenschalter/phasen.json" and h["aufrufe"][-1]["lauf"] == "R-20991231",
       "K1 Codestand mit Pruefsummen der Skripte, Pfad der Phasentabelle und Laufkennung je Aufruf")
    p1 = b.protokoll()
    refs = [x for x in p1 if x["datei"].endswith("References.csv")]
    ok(len(refs) == 2 and all(x["zweck"].startswith("Referenzliste") for x in refs)
       and sum(x["datei"].endswith("QC_k_01.csv") for x in p1) == 1,
       f"K1 Protokoll: Basis einmal bei der Aufbereitung, Referenzliste je Phase erst bei E.3 ({len(p1)} Eintraege)")
    # ---- K2
    r = b.lauf()
    z = b.zaehler()
    neu = b.protokoll()[len(p1):]
    ok(r.returncode == 0 and not z and r.stdout.count("schon erledigt") == 32 and "Hinweis" not in r.stdout,
       f"K2 zweiter Aufruf: kein Schritt neu gerechnet, kein Hinweis ({dict(z)}, {r.stdout.count('schon erledigt')} erledigt)")
    ok(len(neu) == 2 and all("Folge der Kennungen" in x["zweck"] for x in neu),
       "K2 im Protokoll nur die zwei Lesezugriffe der Stufe saat (Folge der Kennungen)")
    # ---- K3
    (b.kati / "k" / "QC_k References.csv").write_text("UID,UID_ref\nX:2001-0,R:1\nX:2002-0,R:1\n", encoding="utf-8")
    r = b.lauf()
    z = b.zaehler()
    ok(r.returncode == 0 and z == Counter({"E.3.1": 1, "E.3.2": 1, "4b": 1, "A.2": 1})
       and "rechnet neu: seit dem letzten Mal anders: Eingabe <KATI>/QC_k References.csv geaendert" in r.stdout
       and "Eingabe prior/output_phase1/reference_overlap_p1.csv geaendert" in r.stdout,
       f"K3 neue Referenzliste: Ueberlappung je Phase, Abbildungen ueber das Paar und Manuskript, sonst nichts ({dict(z)})")
    alt = b.ziel / "prior" / "output_phase1" / "reference_overlap_p1.csv"
    ok(hashlib.sha256((b.kati / "k" / "QC_k References.csv").read_bytes()).hexdigest()[:12] in alt.read_text(encoding="utf-8"),
       "K3 die neuen Werte stehen im Ergebnisordner")
    ok(not b.lauf().returncode and not b.zaehler(), "K3 danach wieder alles erledigt")
    # neue Uebernahme in einen anderen KATI-Ordner: gleiche Basis, neue Referenzen
    shutil.copytree(b.kati / "k", b.kati / "k_neu")
    (b.kati / "k_neu" / "QC_k References.csv").write_text("UID,UID_ref\nX:2004-0,R:3\n", encoding="utf-8")
    eintrag = json.loads(json.dumps(b.eintrag))
    eintrag["kati"]["ordner"] = "k_neu"
    b.tabelle(eintrag)
    r = b.lauf()
    z = b.zaehler()
    ok(r.returncode == 0 and z == Counter({"E.3.1": 1, "E.3.2": 1, "4b": 1, "A.2": 1}),
       f"K3 anderer KATI-Ordner mit derselben Basis und neuer Referenzliste: rechnet dasselbe neu, haelt nicht an ({dict(z)}; "
       f"{r.alles[-200:] if r.returncode else ''})")
    eintrag["kati"]["ordner"] = "k"
    b.tabelle(eintrag)
    b.lauf()
    b.zaehler()
    return b


def teil_k4(b):
    vorher = {f.name: f.read_bytes() for f in b.ziel.glob("*.csv")}
    h0 = b.herkunft()
    eintrag = json.loads(json.dumps(b.eintrag))
    neu = json.loads(json.dumps(eintrag))
    neu["phasen"][0]["jahre"], neu["phasen"][1]["jahre"] = [2001, 2004], [2005, 2010]
    neu["phasen"][1]["v26"]["neu_ab"] = 2008
    b.tabelle(neu)
    for argv, was in (((), "voller Aufruf"), (("--nur", "abbildungen,manuskript"), "nur die Auswertung"),
                      (("--nur", "schritt2"), "nur Schritt 2")):
        r = b.lauf(*argv, lauf="R-20991230")
        ok(r.returncode != 0 and "eine neue wurzel" in r.alles and "in diesem Ordner schon mit anderen Angaben" in r.alles
           and "FERTIG" not in r.stdout and not b.zaehler(), f"K4 neue Phasen: Abbruch ({was}): {r.alles.strip()[-160:]}")
    ok({f.name: f.read_bytes() for f in b.ziel.glob("*.csv")} == vorher and b.herkunft() == h0,
       "K4 Phasendateien und Herkunft bleiben, wie sie waren; die Herkunft nennt weiter die alte Tabelle")
    neu = json.loads(json.dumps(eintrag))
    for ph in neu["phasen"]:
        ph["label"] = f"Fenster {ph['nr']}"
    b.tabelle(neu)
    r = b.lauf()
    z = b.zaehler()
    ok(r.returncode == 0 and not {k for k in z if k[0] in "DE2"} and set(z) == {"3.1", "3.2", "3b.1", "3b.2", "4.1", "4.2"},
       f"K4 nur neue Bezeichnungen der Phasen: Daten und Einheiten gelten weiter, die Auswertung je Phase rechnet neu ({dict(z)})")
    b.tabelle(eintrag)
    b.lauf()
    b.zaehler()
    alt = (b.kati / "k" / "QC_k_01.csv").read_bytes()
    basisdatei(b.kati / "k", je_jahr=5)
    r = b.lauf(lauf="R-20991230")
    ok(r.returncode != 0 and "Eingabe <KATI>/QC_k_01.csv geaendert" in r.alles and not b.zaehler(),
       "K4 andere Lieferung: Abbruch bei der Aufbereitung")
    (b.kati / "k" / "QC_k_01.csv").write_bytes(alt)
    # Phasendatei nachtraeglich veraendert
    f = b.ziel / "k_phase1.csv"
    alt = f.read_bytes()
    f.write_bytes(alt + b"titel,2001,zusatz,X:neu\n")
    r = b.lauf()
    ok(r.returncode != 0 and "Phasendatei k_phase1.csv geaendert" in r.alles and not b.zaehler(),
       "K4 veraenderte Phasendatei: Abbruch statt neuer Teilung")
    f.write_bytes(alt)
    r = b.lauf()
    ok(r.returncode == 0 and not b.zaehler(), "K4 zurueck auf den alten Stand: alles erledigt")


def teil_k5(b):
    eintrag = json.loads(json.dumps(b.eintrag))
    neu = json.loads(json.dumps(eintrag))
    neu["phasen"][0]["v26"]["neu_ab"] = 2005
    b.tabelle(neu)
    r = b.lauf()
    ok(r.returncode != 0 and "Angaben der Phasentabelle" in r.alles and "eine neue Laufkennung nehmen" in r.alles and not b.zaehler(),
       "K5 neu_ab geaendert: Schritt 2 haelt unter derselben Laufkennung an")
    r = b.lauf("--nur", "efa,manuskript")
    ok(r.returncode != 0 and "Phase 1: neu_ab 2004, jetzt 2005" in r.alles and not b.zaehler(),
       "K5 die Auswertung allein haelt an und nennt den alten und den neuen Wert")
    r = b.lauf(lauf="R-20991229")
    z = b.zaehler()
    ok(r.returncode == 0 and z["2:R-20991229"] == 1 and not {k for k in z if k[0] in "DE"} and z["2e.1"] == 1 and z["2e.2"] == 1
       and {"3.1", "4.1", "6", "4b", "R.1", "R.2", "R.3", "R.4", "A.2", "S"} <= set(z)
       and "2005-" in (b.ziel / "prior" / "output_phase1" / "signal_memberships.csv").read_text(encoding="utf-8"),
       f"K5 neue Laufkennung: Schritt 2 und die Auswertung rechnen neu, Daten und Einheiten nicht ({dict(z)})")
    ok("3.2" not in z and "3b.2" not in z, "K5 fuer Phase 2 sind die Werte gleich geblieben, EFA und Validierung gelten weiter")
    r = b.lauf("--nur", "supplement", lauf="R-20991226")
    ok(r.returncode == 0 and "beruht auf Schritt 2 aus dem Lauf R-20991229, nicht aus R-20991226" in r.stdout and not b.zaehler(),
       "K5 Auswertung unter anderer Laufkennung: Hinweis, aus welchem Lauf Schritt 2 stammt")
    # Einheiten im Ergebnisordner gehoeren nicht zu Schritt 2
    f = b.ziel / "prior" / "output_phase2" / "model_results.pkl"
    alt = f.read_bytes()
    f.write_bytes(b"andere Einheiten")
    r = b.lauf("--nur", "supplement", lauf="R-20991229")
    ok(r.returncode != 0 and "Phase 2: andere Einheiten" in r.alles and not b.zaehler(),
       "K5 andere Einheiten im Ergebnisordner als in Schritt 2: Die Auswertung haelt an")
    r = b.lauf("--nur", "ergebnis", lauf="R-20991229")
    ok(r.returncode != 0 and "Phase 2: andere Einheiten" in r.alles, "K5 auch die Uebernahme von Schritt 2 haelt an")
    f.write_bytes(alt)
    b.tabelle(eintrag)
    ok(b.lauf().returncode == 0, "K5 zurueck zur ersten Laufkennung")
    r = b.lauf()
    ok(r.returncode == 0 and "2004-" in (b.ziel / "prior" / "output_phase1" / "signal_memberships.csv").read_text(encoding="utf-8"),
       "K5 der Ergebnisordner traegt wieder die Werte des ersten Laufs")
    b.zaehler()


def teil_k6(b):
    r = b.lauf("--nur", "abbildungen", "--erneut", env={"STUB_FEHLER": "4.1"})
    ok(r.returncode == 1 and "GESCHEITERT [prior] 4.1" in r.stdout and "FERTIG MIT GESCHEITERTEN SCHRITTEN: [prior] 4.1" in r.stdout,
       "K6 --erneut scheitert in Phase 1: Rueckgabe 1")
    b.zaehler()
    r = b.lauf()
    z = b.zaehler()
    ok(r.returncode == 0 and z == Counter({"4.1": 1}) and "rechnet neu: zuletzt gescheitert" in r.stdout,
       f"K6 der naechste Aufruf rechnet den gescheiterten Schritt neu, der alte Erfolg zaehlt nicht ({dict(z)})")
    h = b.herkunft()
    h["schritte"].append(dict([x for x in h["schritte"] if x["schritt"] == "[prior] R.2"][-1], rueckgabe=None, ende=None))
    b.schreibe_herkunft(h)
    r = b.lauf()
    z = b.zaehler()
    ok(r.returncode == 0 and z == Counter({"R.2": 1}) and "rechnet neu: zuletzt abgebrochen" in r.stdout,
       f"K6 ein abgebrochener Schritt rechnet neu ({dict(z)})")


def teil_k7(b):
    r = b.lauf("--nur", "einheiten,saat", "--erneut", "--schritte", "E.3")
    z = b.zaehler()
    ok(r.returncode == 0 and z == Counter({"E.3.1": 1, "E.3.2": 1}) and "rechnet neu: --erneut" in r.stdout,
       f"K7 --schritte E.3 wiederholt nur die Referenzueberlappung ({dict(z)})")
    r = b.lauf("--nur", "robustheit", "--erneut", "--schritte", "R.2")
    ok(r.returncode == 0 and b.zaehler() == Counter({"R.2": 1}), "K7 --schritte R.2 wiederholt nur die Nullmodelle")
    r = b.lauf("--nur", "abbildungen,kreuz", "--erneut", "--schritte", "4.2,4b")
    ok(r.returncode == 0 and b.zaehler() == Counter({"4.2": 1, "4b": 1}), "K7 --schritte nimmt mehrere Kennungen")
    for argv, was in ((("--nur", "einheiten", "--erneut"), "einheiten ohne --schritte"),
                      (("--nur", "einheiten", "--erneut", "--schritte", "E.1"), "E.1"),
                      (("--nur", "einheiten", "--erneut", "--schritte", "E.3,E.1"), "E.3 zusammen mit E.1"),
                      (("--nur", "daten", "--erneut", "--schritte", "E.3"), "die Stufe daten"),
                      (("--nur", "schritt2", "--erneut"), "Schritt 2"), (("--nur", "saat", "--erneut"), "saat allein"),
                      (("--erneut",), "ohne --nur"), (("--nur", "efa", "--schritte", "3.1"), "--schritte ohne --erneut")):
        r = b.lauf(*argv)
        ok(r.returncode != 0 and "--erneut" in r.alles and not b.zaehler(), f"K7 verweigert: {was}")
    # neue Referenzen, aber nur einheiten und saat aufgerufen: Hinweis auf die veralteten Schritte
    (b.kati / "k" / "QC_k References.csv").write_text("UID,UID_ref\nX:2003-0,R:7\n", encoding="utf-8")
    r = b.lauf("--nur", "einheiten,saat")
    ok(r.returncode == 0 and b.zaehler() == Counter({"E.3.1": 1, "E.3.2": 1})
       and "Hinweis: Mit frueheren Eingaben gerechnet und jetzt veraltet: [prior] 4b.12, [prior] A.2.12. Ein Aufruf mit --nur "
           "kreuz,manuskript rechnet sie neu" in r.stdout, "K7 Hinweis: 4b und A.2 sind veraltet, mit dem passenden Aufruf")
    r = b.lauf("--nur", "kreuz,manuskript", kati=False)
    ok(r.returncode == 0 and b.zaehler() == Counter({"4b": 1, "A.2": 1}) and "Hinweis" not in r.stdout,
       "K7 der genannte Aufruf rechnet genau diese Schritte, ohne --kati")


def teil_k8(b, tmp):
    f = b.w / "run_phase_viz.py"
    f.write_text(f.read_text(encoding="utf-8") + "\n# geaendert\n", encoding="utf-8")
    r = b.lauf()
    hinweis = [z for z in r.stdout.splitlines() if "frueheren Codestand" in z]
    ok(r.returncode == 0 and not b.zaehler() and len(hinweis) == 1 and "seither geaendert: run_phase_viz.py" in hinweis[0],
       f"K8 geaenderter Code: nichts rechnet neu, der Hinweis nennt das Skript ({(hinweis or [''])[0][:160]})")
    r = b.lauf(lauf="R-20991228")
    z = b.zaehler()
    ok(r.returncode == 0 and z["2:R-20991228"] == 1 and not {k for k in z if k[0] in "DE"} and set(HINTEN) <= set(z)
       and "rechnet neu: neue Laufkennung und anderer Codestand" in r.stdout,
       "K8 neue Laufkennung und anderer Code: Die ganze Auswertung rechnet neu, auch bei gleichen Eingaben")
    test = b.w / "test_neu.py"
    test.write_text("# Test\n", encoding="utf-8")
    c = b.herkunft()["aufrufe"][-1]["code"]
    b.lauf("--nur", "supplement", lauf="R-20991228")
    ok(b.herkunft()["aufrufe"][-1]["code"] == c, "K8 Testskripte gehoeren nicht zum Codestand")
    sys.path.insert(0, str(HIER))
    import felder_lauf as fl
    g = tmp / "repo_a"
    (g / ".git" / "refs" / "heads").mkdir(parents=True)
    (g / ".git" / "HEAD").write_text("ref: refs/heads/v2.7\n", encoding="utf-8")
    ok(fl.commit_lesen(g) is None, "K8 Repository ohne Commit: kein Commit genannt")
    (g / ".git" / "packed-refs").write_text("# pack-refs\n" + "b" * 40 + " refs/heads/v2.7\n", encoding="utf-8")
    ok(fl.commit_lesen(g) == "b" * 40, "K8 Commit aus packed-refs")
    (g / ".git" / "refs" / "heads" / "v2.7").write_text("a" * 40 + "\n", encoding="utf-8")
    ok(fl.commit_lesen(g) == "a" * 40, "K8 Commit aus der Datei des Zweigs")
    (g / ".git" / "HEAD").write_text("c" * 40 + "\n", encoding="utf-8")
    ok(fl.commit_lesen(g) == "c" * 40 and fl.commit_lesen(tmp / "ohne") is None, "K8 abgeloester HEAD, Ordner ohne Repository")
    w2 = tmp / "arbeitsbaum"
    w2.mkdir()
    ablage = g / ".git" / "worktrees" / "w2"
    ablage.mkdir(parents=True)
    (ablage / "HEAD").write_text("ref: refs/heads/v2.7\n", encoding="utf-8")
    (ablage / "commondir").write_text("../..\n", encoding="utf-8")
    (w2 / ".git").write_text(f"gitdir: {ablage}\n", encoding="utf-8")
    ok(fl.commit_lesen(w2) == "a" * 40, "K8 zweiter Arbeitsbaum: Commit ueber den gemeinsamen Ordner")


def teil_k9(tmp):
    b = Baum(tmp, "k9")
    b.lauf()
    h = b.herkunft()
    h["schritte"] = [{k: x[k] for k in ("schritt", "titel", "modul", "argv", "ende", "sekunden", "rueckgabe")}
                     for x in h["schritte"] if x["schritt"] != "D.1t"]
    for k in ("codestaende", "aufrufe"):
        h.pop(k)
    b.schreibe_herkunft(h)
    b.zaehler()
    r = b.lauf()
    ok(r.returncode == 0 and not b.zaehler() and r.stdout.count("ohne vermerkten Stand, nicht pruefbar") == 32
       and "31 Schritte haben keinen vermerkten Stand" in r.stdout,
       f"K9 Herkunft eines frueheren Laufs: nichts rechnet neu, der Treiber nennt es ({r.stdout.count('nicht pruefbar')})")
    r = b.lauf("--nur", "schritt2", lauf="R-20991227")
    ok(r.returncode == 0 and b.zaehler() == Counter({"2:R-20991227": 1}),
       "K9 neue Laufkennung: Schritt 2 rechnet, auch wenn der fruehere Eintrag die Kennung nur in den Argumenten nennt")


def teil_k10(tmp):
    b = Baum(tmp, "k10")
    r = b.lauf("--sens-raster", "klein")
    raster = lambda: {k: v for k, v in json.loads((b.ziel / "prior" / "output_phase1" / "sensitivitaet_ergebnis.json").read_text(
        encoding="utf-8")).items() if k != "schalter"}
    ok(r.returncode == 0 and raster() == {"lauf": "R-20991231", "raster": "klein"}, "K10 Hauptlauf mit kleinem Raster")
    b.zaehler()
    r = b.lauf("--nur", "sensitivitaet", "--sens-lauf", "R-20991231-s")
    z = b.zaehler()
    ok(r.returncode == 0 and z == Counter({"2:R-20991231-s": 1, "5.1": 1, "5.2": 1}) and raster() == {"lauf": "R-20991231-s", "raster": "voll"},
       f"K10 Nachlauf mit vollem Raster: Seine Ausgaben liegen im Ergebnisordner ({dict(z)}, {raster()})")
    ids = [x["schritt"] for x in b.herkunft()["schritte"]][-3:]
    ok(ids == ["[prior] 5 (R-20991231-s)", "[prior] 5.1 (R-20991231-s)", "[prior] 5.2 (R-20991231-s)"],
       f"K10 die Laufkennung steht in den Kennungen ({ids})")
    r = b.lauf()
    ok(r.returncode == 0 and not b.zaehler() and raster()["raster"] == "voll", "K10 ein normaler Aufruf danach laesst sie liegen")
    r = b.lauf("--nur", "sensitivitaet", "--sens-lauf", "R-20991231-s", "--sens-raster", "klein")
    ok(r.returncode == 1 and "unter dieser Laufkennung schon mit anderen Angaben" in r.stdout and raster()["raster"] == "voll"
       and not b.zaehler(), "K10 derselbe Nachlauf mit anderem Raster: verweigert")


def teil_k11(tmp):
    b = Baum(tmp, "k11")
    b.lauf()
    for argv, text, was in ((("--vergleich",), "hat keinen berichteten Lauf", "ohne --gegen"),
                            (("--vergleich", "--gegen", "output_k"), "--gegen muss", "gegen sich selbst")):
        r = b.lauf(*argv)
        ok(r.returncode != 0 and text in r.alles, f"K11 Vergleich verweigert: {was}")
    shutil.copytree(b.ziel, b.w / "output_zweit")
    r = b.lauf("--vergleich", "--gegen", "output_zweit")
    n = re.search(r"VERGLEICH BESTANDEN \((\d+) Dateien verglichen\)", r.stdout)
    ok(r.returncode == 0 and n and int(n.group(1)) > 40, f"K11 gleiche Ordner: bestanden, mit Zahl der Dateien ({n and n.group(1)})")
    h = json.loads((b.w / "output_zweit" / "felder_lauf_herkunft.json").read_text(encoding="utf-8"))
    h["schritte"].append(dict(h["schritte"][-1], rueckgabe=1))
    (b.w / "output_zweit" / "felder_lauf_herkunft.json").write_text(json.dumps(h), encoding="utf-8")
    r = b.lauf("--vergleich", "--gegen", "output_zweit")
    ok(r.returncode == 1 and "VERGLEICH NICHT BESTANDEN" in r.stdout and "zuletzt gescheitert oder abgebrochen in output_zweit: [prior] S" in r.stdout,
       "K11 gescheiterter Schritt in einem der Laeufe: nicht bestanden")
    (b.w / "output_leer1").mkdir()
    (b.w / "output_leer2").mkdir()
    r = b.lauf("--ziel", "output_leer1", "--vergleich", "--gegen", "output_leer2")
    ok(r.returncode == 1 and "NICHT BESTANDEN (0 Dateien verglichen)" in r.stdout and "keine Datei verglichen" in r.stdout,
       "K11 null Dateien: nicht bestanden")


def teil_k12(tmp):
    def neu(name, eintrag, sonder=None, jahre=range(2001, 2011)):
        b = Baum(tmp, name, eintrag)
        basisdatei(b.kati / "k", jahre=jahre, sonder=sonder)
        return b

    b = neu("k12a", feld("2026-12"))
    r = b.lauf("--nur", "daten,einheiten,saat")
    e = [x for x in b.herkunft()["schritte"] if x["schritt"] == "D.2.1"][-1]
    ok(r.returncode == 0 and "Rechenregeln: 2026-12 (REF_BASISPAARE 200000" in r.stdout and "streng ['citation_topics']" in r.stdout
       and e["dokumente"] == {"roh": 20, "bereinigt": 20, "gleiche_folge": True} and "keinen Beleg der Uebernahme" in r.stdout
       and b.herkunft()["teilung"]["jahre_der_dokumente"] == [2001, 2010],
       f"K12 neue Regeln: strenge Aufbereitung, Dokumente und Jahre geprueft, Hinweis auf den fehlenden Beleg ({r.alles[-200:] if r.returncode else ''})")
    cfg = {x["schritt"]: x["stand"].get("config") for x in b.herkunft()["schritte"]}
    ok(set(cfg["E.3.1"]) == {"REF_BASISPAARE", "REF_TOPICPAARE"} and set(cfg["E.4"]) == {"TOPIC_GUETE_STOPPWOERTER"}
       and set(cfg["E.1.1"]) == {"BEGRIFFE_GLEICHSTAND"} and set(cfg["E.2.12"]) == {"BEGRIFFE_WOERTLICH"} and cfg["E.5.1"] == {},
       "K12 der Stand nennt je Schritt nur die Regeln, die ihn betreffen")
    e = feld("2026-12")
    e["phasen"][0]["publikationen"], e["phasen"][1]["publikationen"] = 20, 21
    b = neu("k12b", e)
    r = b.lauf("--nur", "daten")
    ok(r.returncode != 0 and "Phase 2 hat 20 Publikationen mit Abstract, die Tabelle erwartet 21" in r.alles and "D.2" not in b.zaehler(),
       "K12 andere Zahl von Publikationen als in der Tabelle: Abbruch vor der Bereinigung")
    e["phasen"][1]["publikationen"] = 20
    b.tabelle(e)
    r = b.lauf("--nur", "daten")
    ok(r.returncode == 0 and b.zaehler() == Counter({"D.2": 2}), "K12 berichtigte Tabelle: Die Teilung laeuft neu, die Aufbereitung nicht")
    e = feld("2026-12")
    e["jahre_feld"].update(y_min=1976)
    b = neu("k12c", e)
    r = b.lauf("--nur", "daten")
    ok(r.returncode != 0 and "jahre_feld nennt 1976 bis 2010, die Dokumente der Phasen reichen von 2001 bis 2010" in r.alles,
       "K12 jahre_feld beginnt vor den Daten: Abbruch")
    e["jahre_feld"]["grund"] = "Feld beginnt 1976, Abstracts erst 2001"
    b.tabelle(e)
    r = b.lauf("--nur", "daten")
    ok(r.returncode == 0 and "Grund laut Tabelle: Feld beginnt 1976" in r.stdout, "K12 mit Grund in der Tabelle: Hinweis statt Abbruch")
    b = neu("k12i", feld("2026-12"), jahre=range(1999, 2011))
    r = b.lauf()
    text = "8 Publikationen mit Abstract liegen ausserhalb der Phasen und gehen in keine Rechnung ein (1999: 4, 2000: 4)"
    ok(r.returncode == 0 and text in r.stdout and b.herkunft()["teilung"]["ausserhalb_je_jahr"] == {"1999": 4, "2000": 4},
       "K12 Publikationen vor der ersten Phase: Hinweis mit der Zahl je Jahr")
    ok(text in b.lauf().stdout, "K12 derselbe Hinweis, wenn alles schon erledigt ist")
    f = b.ziel / "prior" / "output_phase2" / "schritt2_18_ergebnis.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["schalter"]["rechenregeln"].pop("DS1_SPANNE")
    f.write_text(json.dumps(d), encoding="utf-8")
    r = b.lauf("--nur", "efa")
    ok(r.returncode != 0 and "Phase 2: Rechenregel DS1_SPANNE nicht genannt, jetzt phase" in r.alles and "Phase 1: Rechenregel" not in r.alles,
       "K12 Ergebnisse von Schritt 2 nach anderen Rechenregeln: Abbruch vor der Auswertung")
    d["schalter"].pop("regeln")
    f.write_text(json.dumps(d), encoding="utf-8")
    ok(b.lauf("--nur", "efa").returncode == 0, "K12 Ergebnisse aus der Zeit vor den Rechenregeln: kein Urteil")
    # zu kurzes Abstract zaehlt nicht als erstes Jahr
    b = neu("k12d", feld("2026-12"), sonder={f"X:2001-{i}": "zu kurz" for i in range(4)})
    r = b.lauf("--nur", "daten")
    ok(r.returncode != 0 and "reichen von 2002 bis 2010" in r.alles, "K12 Dokumente unter zehn Woertern zaehlen nicht als erstes Jahr")
    # rohe und bereinigte Datei behalten verschiedene Dokumente
    b = neu("k12e", feld("2026-12"), sonder={"X:2003-1": TEXT + " LEERT"})
    r = b.lauf("--nur", "daten")
    f = b.ziel / "logs" / "dokumente_verschieden_phase1.csv"
    ok(r.returncode != 0 and "behalten nicht dieselben Dokumente (20 und 19; 1 nur roh, 0 nur bereinigt" in r.alles
       and f.read_text(encoding="utf-8") == "UID,nur_in\nX:2003-1,roh\n" and "X:2003" not in r.alles,
       "K12 rohe und bereinigte Datei verschieden: Abbruch vor der Einheitenbildung, Kennungen nur in der Datei")
    r = b.lauf("--nur", "daten")
    ok(r.returncode != 0 and "behalten nicht dieselben" in r.alles, "K12 der naechste Aufruf prueft wieder")
    b = neu("k12f", feld(), sonder={"X:2003-1": TEXT + " LEERT"})
    ok(b.lauf("--nur", "daten").returncode == 0, "K12 nach den Regeln des berichteten Laufs keine dieser Pruefungen")
    r = b.lauf("--nur", "einheiten,saat")
    ok(r.returncode != 0 and "Phase 1: Die Dokumente der rohen Phasendatei (20) und der Topic-Zuordnung (19)" in r.alles
       and "erste Abweichung in Zeile 10" in r.alles, "K12 Folge der Kennungen: vor Schritt 2 geprueft, fuer alle Felder")
    # Beleg der Uebernahme
    e = feld("2026-12")
    e["kati"]["beleg"] = "k/beleg.json"
    b = neu("k12g", e)
    r = b.lauf("--nur", "daten")
    ok(r.returncode != 0 and "Beleg der Uebernahme fehlt" in r.alles and not b.zaehler(), "K12 Beleg genannt, aber nicht da: Abbruch")
    sha = lambda n: hashlib.sha256((b.kati / "k" / n).read_bytes()).hexdigest()
    beleg = {"lauf": "B-20991231", "tag": "k", "regeln": {"klasse": "zeitschrift", "jahr_bis": 2026},
             "dateien": [{"ziel": n, "ziel_sha256": sha(n)} for n in ("QC_k_01.csv", "QC_k References.csv")]}
    (b.kati / "k" / "beleg.json").write_text(json.dumps(beleg), encoding="utf-8")
    r = b.lauf("--nur", "daten")
    ok(r.returncode == 0 and b.herkunft()["uebernahme"]["regeln"]["klasse"] == "zeitschrift" and b.herkunft()["uebernahme"]["dateien"] == 2,
       "K12 Dateien wie im Beleg: Regeln der Uebernahme in der Herkunft")
    (b.kati / "k" / "QC_k References.csv").write_text("UID,UID_ref\nX:2009-0,R:9\n", encoding="utf-8")
    r = b.lauf("--nur", "daten")
    ok(r.returncode != 0 and "QC_k References.csv geaendert" in r.alles, "K12 Datei anders als im Beleg: Abbruch")
    beleg["tag"] = "anders"
    beleg["dateien"][1]["ziel_sha256"] = sha("QC_k References.csv")
    (b.kati / "k" / "beleg.json").write_text(json.dumps(beleg), encoding="utf-8")
    r = b.lauf("--nur", "daten")
    ok(r.returncode != 0 and "gehoert zum Tag 'anders'" in r.alles, "K12 Beleg eines anderen Feldes: Abbruch")
    # eine Phase: Hinweis zur Stufe manuskript
    e = feld(jahre_feld={"y_min": 2001, "y_max": 2010, "y_cutoff": 2010, "current_year": 2010}, paare=[])
    e["phasen"] = [dict(e["phasen"][0], jahre=[2001, 2010], v26={"neu_ab": 2004, "kohorte_ab": 2006})]
    b = neu("k12h", e)
    r = b.lauf()
    ok(r.returncode == 0 and "k hat nur eine Phase: Die Stufe manuskript" in r.stdout and r.stdout.count("k hat nur eine Phase") == 1
       and r.stdout.rstrip().endswith("FERTIG"), "K12 Feld mit einer Phase: Der Treiber sagt, dass manuskript nichts gerechnet hat")
    ok("paper_figures_felder.py (--gruppe k:1 --satz alle)" in " ".join(r.stdout.split()) and "gibt es noch nicht" not in r.stdout,
       "K12 Feld mit einer Phase: Der Hinweis nennt den Aufruf, der die Abbildungen fuer ein einzelnes Fenster zeichnet")


def teil_k13(tmp):
    sys.path.insert(0, str(HIER))
    import phasen
    f = tmp / "tabelle.json"

    def lade(eintrag):
        f.write_text(json.dumps({"version": 1, "felder": {"k": eintrag}}), encoding="utf-8")
        try:
            return phasen.lade(f).feld("k"), ""
        except SystemExit as ex:
            return None, str(ex)

    echt = lambda **m: feld(synthetisch=False, **m)
    F, _ = lade(echt())
    ok(F and F.regeln == "2026-12" and F.rechenregeln() == phasen.NEUE_RECHENREGELN and F.kati_luecken == ["citation_topics"],
       "K13 echtes Feld ohne Angabe: neue Rechenregeln, nur Citation Topics duerfen fehlen")
    F, _ = lade(feld())
    ok(F and F.regeln == "berichtet" and F.rechenregeln() == {}, "K13 synthetisches Feld ohne Angabe: Regeln des berichteten Laufs")
    Q = phasen.lade(HIER / "phasen.json").feld("quantum_bisher")
    ok(Q.regeln == "berichtet" and Q.rechenregeln() == {}, "K13 quantum_bisher: Regeln des berichteten Laufs")
    e = echt()
    e["phasen"][0]["v26"]["eingefroren"] = {"zugehoerigkeiten": "output_x/z.csv"}
    ok(lade(dict(e, regeln="berichtet"))[0] is not None and "eingefrorenen Ausgaben rechnet" in lade(dict(e, regeln="2026-12"))[1],
       "K13 Feld mit eingefrorenen Ausgaben: neue Regeln verweigert")
    ok("regeln muss" in lade(echt(regeln="2027"))[1], "K13 unbekannte Regeln verweigert")
    ok("wurzel muss mit output_ beginnen" in lade(echt(wurzel="ergebnisse/x"))[1], "K13 wurzel ohne output_ verweigert")
    e = echt()
    e["phasen"][1]["v26"]["neu_ab"] = 2006
    ok("Phase 2: v26.neu_ab 2006 statt 2009" in lade(e)[1], "K13 neu_ab auf dem ersten Jahr der Phase verweigert")
    e["phasen"][1]["v26"]["grund"] = "Probe"
    ok(lade(e)[0] is not None, "K13 neu_ab mit Grund angenommen")
    e = echt()
    e["phasen"][1]["v26"]["kohorte_ab"] = 2008
    F, _ = lade(e)
    ok(F and len(F.hinweise) == 1 and "kohorte_ab 2008 statt 2006" in F.hinweise[0], "K13 andere Kohorte: Hinweis")
    e = echt()
    e["phasen"] = [dict(e["phasen"][0], jahre=[2001, 2007], v26={"neu_ab": 2004, "kohorte_ab": 2003}),
                   dict(e["phasen"][1], jahre=[2008, 2010], v26={"neu_ab": 2010, "kohorte_ab": 2008})]
    ok("kuerzer als vier Jahre" in lade(e)[1], "K13 Phase unter vier Jahren: Meldung nennt DS2")
    e = echt()
    e["kati"]["erlaubte_luecken"] = ["laender", "unbekannt"]
    ok("erlaubte_luecken" in lade(e)[1], "K13 unbekannte Zusatzdatei in erlaubte_luecken verweigert")
    b = Baum(tmp, "k13")
    r = b.lauf("--ziel", "ablage/x", "--trocken")
    ok(r.returncode != 0 and "output_ beginnt" in r.alles, "K13 Ziel ohne output_ im Namen verweigert")


def konstante(datei, name):
    """Wert einer Konstanten auf Modulebene, ohne das Skript zu importieren."""
    for k in ast.parse((V26_ECHT / datei).read_text(encoding="utf-8")).body:
        if isinstance(k, ast.Assign) and getattr(k.targets[0], "id", None) == name:
            return ast.literal_eval(k.value)
    return None


def teil_k14():
    sys.path.insert(0, str(HIER))
    import felder_lauf as fl
    import phasen
    ok(konstante("config.py", "INDICATOR_FILE") == fl.INDIKATOR_DATEI
       and sorted(konstante("ergebnis18.py", "KOPIEN") + ["indicators_18.csv"]) == sorted(fl.ERGEBNIS_DATEIEN),
       "K14 Indikatordatei wie in config.py, Ergebnisdateien von Schritt 2 wie in ergebnis18.py")
    cfg = {k: konstante("config.py", k) for k in phasen.NEUE_RECHENREGELN}
    quelle = (V26_ECHT / "config.py").read_text(encoding="utf-8")
    ok(all(re.search(rf"^{k}\s*= ", quelle, re.M) for k in cfg) and all(cfg[k] != w for k, w in phasen.NEUE_RECHENREGELN.items())
       and set(fl.REGEL_NUR) == set(phasen.NEUE_RECHENREGELN),
       f"K14 jede neue Regel hat eine andere Voreinstellung in config.py und einen Schritt im Treiber ({cfg})")
    text = (V26_ECHT / "prepare_kati_data.py").read_text(encoding="utf-8")
    ok(all(f'f"{m}"' in text for m in [phasen.KATI_BASIS, *phasen.ZUSATZDATEIEN.values()])
       and konstante("prepare_kati_data.py", "ZUSATZDATEIEN") == phasen.ZUSATZDATEIEN,
       "K14 Dateinamen der Lieferung in phasen.py wie in prepare_kati_data.py")


def teil_k15(tmp):
    b = Baum(tmp, "k15", feld("2026-12"))
    umg = {"STUB_DECKUNG": json.dumps({"fehlende_dateien": ["citation_topics"], "proceedings_oder_buch": 12, "uids_mit_mehreren_jahren": 3}),
           "STUB_ABDECKUNG": json.dumps({"anteil": 0.41, "auffaellige_jahre": [2008, 2009], "topics": 5, "topics_mit_wert": 3}),
           "STUB_PLAETZE": json.dumps({"topics": 20, "ausgefallene_plaetze": {"DS1": "streut zu wenig, Standardabweichung 0.0080"},
                                       "ersetzt_durch_median": {"EO1": 1, "EO5": 4}})}
    r = b.lauf(env=umg)
    soll = ["Feld k, Aufbereitung: ohne QC_<Tag> Citation Topics.csv (erlaubt); 12 Publikationen mit Proceedings- oder Buchtyp in der "
            "Basis; 3 Kennungen mit mehreren Jahren",
            "Phase 1, Referenzliste: nur 41 Prozent der Dokumente haben Referenzen; wenig Referenzen in den Jahren 2008, 2009; 2 von 5 "
            "Topics ohne Wert",
            "Phase 2, Indikatoren: DS1 zaehlt nicht mit (streut zu wenig, Standardabweichung 0.0080); EO5 bei 4 von 20 Topics durch "
            "den Median ersetzt"]
    ok(r.returncode == 0 and all("Hinweis: " + s in r.stdout for s in soll) and "EO1" not in r.stdout.split("Hinweis: ", 1)[1]
       and r.stdout.rstrip().endswith("FERTIG"), f"K15 Hinweise vor FERTIG ({[z for z in r.stdout.splitlines() if z.startswith('Hinweis')]})"[:700])
    b.zaehler()
    r = b.lauf()
    ok(r.returncode == 0 and not b.zaehler() and all("Hinweis: " + s in r.stdout for s in soll), "K15 dieselben Hinweise, wenn alles schon erledigt ist")
    b = Baum(tmp, "k15b")
    r = b.lauf(env=umg)
    ok(r.returncode == 0 and "Referenzliste" not in r.stdout and "Phase 2, Indikatoren: DS1" in r.stdout,
       "K15 nach den Regeln des berichteten Laufs kein Urteil ueber die Referenzliste")
    b = Baum(tmp, "k15c")                                 # Phase 1 kommt wieder (nur die UMAP-Werte weichen ab), Phase 2 nicht
    c = lambda gleich, n, ari: json.dumps({"A": {"identisch": True}, "B": {"identisch": False}, "urteil": "UMAP ist der Ort der Abweichung.",
                                           "C": {"identisch": gleich, "topics_a": 29, "topics_b": n, "adjusted_rand": ari}})
    umg = {"STUB_WIEDERHOLUNG_1": c(True, 29, 1.0), "STUB_WIEDERHOLUNG_2": c(False, 31, 0.81234)}
    soll = ("Hinweis: Phase 2, Wiederholung der Einheitenbildung: In dieser Umgebung entstehen nicht genau dieselben Topics (31 statt 29, "
            "ARI 0.812). UMAP ist der Ort der Abweichung. Einzelheiten: einheiten/reproduzierbarkeit_phase2.json")
    r = b.lauf(env=umg)
    r2 = b.lauf()
    ok(all(x.returncode == 0 and soll in x.stdout and x.stdout.count("Wiederholung der Einheitenbildung") == 1
           and x.stdout.rstrip().endswith("FERTIG") for x in (r, r2)),
       f"K15 abweichende Wiederholung von Schritt 1 steht in der Schlussmeldung ({[z for z in r.stdout.splitlines() if z.startswith('Hinweis')]})"[:600])


def teil_k16(tmp):
    """Rechenregeln vom 22.12.2026: Hinweis auf Phasen ohne Faktorenanalyse, Regeln je Schritt, Sensitivitaet nach anderen Regeln."""
    b = Baum(tmp, "k16", feld("2026-12"))
    r = b.lauf(env={"STUB_EFA": json.dumps({"loadings_reported": False, "reason": "KMO 0.253 unter 0.6"})})
    ok(r.returncode == 0 and "Hinweis: Keine Faktorenanalyse fuer Phase 1 (KMO 0.253 unter 0.6), Phase 2 (KMO 0.253 unter 0.6). "
       "Der KMO jeder Phase steht in supplement_rp/factor_analysis_suitability.csv" in r.stdout, "K16 Phasen ohne Faktorenanalyse: Hinweis")
    cfg = {x["schritt"]: set(x["stand"].get("config") or {}) for x in b.herkunft()["schritte"]}
    regeln = {"DS1_SPANNE", "ZITATIONEN_OHNE_LAUFENDES_JAHR", "EFA_KMO_MIN", "SENSITIVITY_MIN_TOPIC_SIZE_GRID", "SENSITIVITAET_WIEDERFINDEN"}
    je = {s: cfg[f"[prior] {s}"] & regeln for s in ("3.1", "4.1", "5.1", "5c.12", "A.2.12", "S")}
    ok(je == {"3.1": {"EFA_KMO_MIN"}, "4.1": set(), "5c.12": set(), "A.2.12": set(), "S": {"EFA_KMO_MIN"},
              "5.1": {"ZITATIONEN_OHNE_LAUFENDES_JAHR", "SENSITIVITY_MIN_TOPIC_SIZE_GRID", "SENSITIVITAET_WIEDERFINDEN"}},
       f"K16 der Stand nennt je Schritt nur die Regeln, die ihn betreffen ({je})"[:400])
    st = next(x["stand"] for x in b.herkunft()["schritte"] if x["schritt"] == "[prior] 2")
    ok(st["tabelle"]["regeln"] == {"DI3_OHNE_LAENDER": "leer", "DS1_SPANNE": "phase"}, "K16 Schritt 2: nur DI3 und DS1 gehoeren zum Stand")
    b.zaehler()
    f = b.ziel / "prior" / "v26" / "R-20991231" / "phase2" / "sensitivitaet" / "sensitivitaet_ergebnis.json"
    d = json.loads(f.read_text(encoding="utf-8"))
    d["schalter"]["rechenregeln"]["SENSITIVITY_MIN_TOPIC_SIZE_GRID"] = [5, 10, 15, 20]
    f.write_text(json.dumps(d), encoding="utf-8")
    r = b.lauf("--nur", "sensitivitaet")
    ok(r.returncode == 1 and "GESCHEITERT [prior] 5.2: Die Sensitivitaet von Phase 2 im Lauf R-20991231 ist nach anderen Rechenregeln "
       "gerechnet (SENSITIVITY_MIN_TOPIC_SIZE_GRID [5, 10, 15, 20], jetzt [30, 40, 50]); mit --sens-lauf" in r.stdout
       and "5.2" not in b.zaehler(), "K16 Sensitivitaet nach anderen Rechenregeln: nicht uebernommen, mit Hinweis auf --sens-lauf")
    r = b.lauf("--nur", "sensitivitaet", "--sens-lauf", "R-20991231-s")
    z = b.zaehler()
    ok(r.returncode == 0 and z["2:R-20991231-s"] == 1 and z["5.1"] == 1 and z["5.2"] == 1, f"K16 mit --sens-lauf nachgerechnet und uebernommen ({dict(z)})")


def teil_k17(tmp):
    """Monte-Carlo-Baender (R.5): nur fuer Felder mit den neuen Rechenregeln; fehlt der Schritt in einem Lauf, rechnet der
    Treiber unter derselben Laufkennung nur ihn nach."""
    b = Baum(tmp, "k17a", feld())
    r = b.lauf()
    z = b.zaehler()
    ok(r.returncode == 0 and z.get("R.4") == 1 and "R.5" not in z and "R.5" not in r.stdout
       and not (b.ziel / "prior" / "monte_carlo_zusammenfassung.csv").exists(), f"K17 Regeln des berichteten Laufs: keine Monte-Carlo-Baender ({dict(z)})"[:300])
    b = Baum(tmp, "k17b", feld("2026-12"))
    r = b.lauf()
    z = b.zaehler()
    datei = b.ziel / "prior" / "monte_carlo_zusammenfassung.csv"
    ok(r.returncode == 0 and z.get("R.4") == 1 and z.get("R.5") == 1 and datei.is_file()
       and "monte_carlo_baender --root" in r.stdout and "--phasen 1,2" in r.stdout, "K17 neue Rechenregeln: R.5 einmal je Feld ueber alle Phasen")
    r = b.lauf("--nur", "robustheit")
    ok(r.returncode == 0 and not b.zaehler() and "schon erledigt: [prior] R.5" in r.stdout, "K17 zweiter Aufruf: schon erledigt")
    h = b.herkunft()
    vorher = len(h["schritte"])
    h["schritte"] = [x for x in h["schritte"] if x["schritt"] != "[prior] R.5"]         # ein Lauf aus der Zeit vor R.5
    b.schreibe_herkunft(h)
    datei.unlink()
    r = b.lauf("--nur", "robustheit")
    z = b.zaehler()
    ok(vorher - len(h["schritte"]) == 1 and r.returncode == 0 and dict(z) == {"R.5": 1} and datei.is_file()
       and all(f"schon erledigt: [prior] R.{i}" in r.stdout for i in (1, 2, 3, 4)), f"K17 Lauf ohne R.5: nur R.5 wird nachgerechnet ({dict(z)})")
    aus = sorted(p for p in (b.ziel / "prior").glob("output_phase*") if p.is_dir())[0]
    for datei in ("external_validation_corr_bootstrap.csv", "schritt2_18_ergebnis.json"):      # Eingaben des Supplements nach den neuen Regeln
        alt_ = (aus / datei).read_text(encoding="utf-8") if (aus / datei).is_file() else ""
        (aus / datei).write_text(alt_ + "\n", encoding="utf-8")
        r = b.lauf("--nur", "supplement")
        z = b.zaehler()
        ok(r.returncode == 0 and dict(z) == {"S": 1}, f"K17 {datei} geaendert: nur die Datendateien des Supplements entstehen neu ({dict(z)})")
    r = b.lauf("--nur", "supplement")
    ok(r.returncode == 0 and not b.zaehler(), "K17 danach rechnet nichts neu")


def teil_k18(tmp):
    """Rechenregeln vom 23.12.2026: NULLMODELL_P nur fuer R.2 und R.3, EXTVAL_MIN_TOPICS nur fuer 3b, UEBERGAENGE_ZUFALL nur fuer
    step06. Ein Lauf, der vorher fertig war, rechnet unter derselben Laufkennung genau diese Schritte nach."""
    sys.path.insert(0, str(HIER))
    import felder_lauf as fl
    import phasen
    neu = {"NULLMODELL_P", "EXTVAL_MIN_TOPICS", "UEBERGAENGE_ZUFALL"}
    b = Baum(tmp, "k18", feld("2026-12"))
    r = b.lauf()
    cfg = {x["schritt"].replace("[prior] ", ""): set(x["stand"].get("config") or {}) & neu for x in b.herkunft()["schritte"]}
    soll = {"3b.1": {"EXTVAL_MIN_TOPICS"}, "3b.2": {"EXTVAL_MIN_TOPICS"}, "6.12": {"UEBERGAENGE_ZUFALL"}, "R.2": {"NULLMODELL_P"},
            "R.3": {"NULLMODELL_P"}}
    ok(r.returncode == 0 and len(cfg) > 30 and all(cfg[k] == soll.get(k, set()) for k in cfg) and set(soll) <= set(cfg),
       f"K18 jede der drei Regeln steht nur im Stand ihrer Schritte ({ {k: sorted(v) for k, v in cfg.items() if v} })"[:400])
    werte = next(x["stand"]["config"] for x in b.herkunft()["schritte"] if x["schritt"] == "[prior] R.2")
    ok(werte["NULLMODELL_P"] == "mit_beobachtung" and phasen.NEUE_RECHENREGELN["EXTVAL_MIN_TOPICS"] == 80
       and phasen.NEUE_RECHENREGELN["UEBERGAENGE_ZUFALL"] is True, "K18 Werte der drei Regeln wie in phasen.py")
    b.zaehler()
    h = b.herkunft()                                   # ein Lauf aus der Zeit vor den drei Regeln
    for x in h["schritte"]:
        for k in neu:
            (x.get("stand", {}).get("config") or {}).pop(k, None)
    b.schreibe_herkunft(h)
    r = b.lauf("--nur", "efa,validierung,abbildungen,kreuz,robustheit,manuskript,supplement")
    z = b.zaehler()
    ok(r.returncode == 0 and dict(z) == {"3b.1": 1, "3b.2": 1, "6": 1, "R.2": 1, "R.3": 1}
       and all(f"rechnet neu: seit dem letzten Mal anders: Einstellung {k}" in r.stdout for k in neu)
       and all(f"schon erledigt: [prior] {k}" in r.stdout for k in ("3.1", "4.1", "4b.12", "R.1", "R.4", "R.5", "A.2.12", "S")),
       f"K18 Lauf aus der Zeit davor: unter derselben Laufkennung rechnen nur 3b, 6, R.2 und R.3 nach ({dict(z)})")
    r = b.lauf()
    ok(r.returncode == 0 and not b.zaehler(), "K18 danach rechnet nichts mehr neu")
    ok(fl.betrifft("NULLMODELL_P", "R", "R.2") and not fl.betrifft("NULLMODELL_P", "R", "R.1") and not fl.betrifft("NULLMODELL_P", "R")
       and fl.betrifft("EXTVAL_MIN_TOPICS", "3b", "3b.4") and not fl.betrifft("EXTVAL_MIN_TOPICS", "3", "3.4")
       and fl.betrifft("UEBERGAENGE_ZUFALL", "6", "6.34") and not fl.betrifft("UEBERGAENGE_ZUFALL", "4b", "4b.34")
       and fl.betrifft("Y_MIN", "R", "R.1") and fl.regeln_fuer({"NULLMODELL_P": 1, "DS1_SPANNE": 2, "Y_MAX": 3}, "2") == {"DS1_SPANNE": 2, "Y_MAX": 3},
       "K18 betrifft: Gruppe oder Kennung; nicht genannte Einstellungen betreffen jeden Schritt")


def teil_k19(tmp):
    b = Baum(tmp, "k19")
    r = b.lauf()
    s2 = [x for x in b.herkunft()["schritte"] if x["schritt"] == "[prior] 2"][-1]
    ok(r.returncode == 0 and s2["stand"]["config"] == {"LABEL_RULE": "2.8"} and "Regel des Etiketts 2.8" in r.stdout,
       f"K19 the state of step 2 and the log name the label rule ({s2['stand'].get('config')})")
    b.zaehler()
    f = b.w / "config.py"
    neu = f.read_text(encoding="utf-8")
    f.write_text(neu.replace('LABEL_RULE = "2.8"', 'LABEL_RULE = "2.7"'), encoding="utf-8")
    r = b.lauf("--nur", "efa")
    ok(r.returncode != 0 and "Phase 1: labels after rule 2.8, now 2.7" in r.alles and "Phase 2: labels after rule 2.8, now 2.7" in r.alles and not b.zaehler(),
       f"K19 another rule in config.py: the evaluation stops before it computes ({r.alles[-160:]})")
    r = b.lauf("--nur", "schritt2")
    ok(r.returncode != 0 and "Einstellung LABEL_RULE" in r.alles and not b.zaehler(), "K19 the same run id after another rule is refused")
    r = b.lauf("--nur", "schritt2,ergebnis,efa", lauf="R-20991230")
    ok(r.returncode == 0 and b.zaehler() == Counter({"2:R-20991230": 1, "2e.1": 1, "2e.2": 1, "3.1": 1, "3.2": 1}), "K19 a new run id computes step 2 and the evaluation after the rule in force")
    for nr in (1, 2):                            # results from the time before V2.8 name no rule: they count as rule 2.7
        g = b.ziel / "prior" / f"output_phase{nr}" / "schritt2_18_ergebnis.json"
        d = json.loads(g.read_text(encoding="utf-8"))
        d.pop("etikett")
        g.write_text(json.dumps(d), encoding="utf-8")
    ok(b.lauf("--nur", "efa", lauf="R-20991230").returncode == 0, "K19 results without a rule count as rule 2.7")
    f.write_text(neu, encoding="utf-8")
    r = b.lauf("--nur", "efa", lauf="R-20991230")
    ok(r.returncode != 0 and "labels after rule 2.7, now 2.8" in r.alles, "K19 and stop the evaluation under rule 2.8")
    b.zaehler()
    r = b.lauf("--nur", "schritt2,ergebnis", "--satzwerte-von", "R-20991231", lauf="R-20991229")
    s2 = [x for x in b.herkunft()["schritte"] if x["schritt"] == "[prior] 2"][-1]
    av = s2["argv"]
    ok(r.returncode == 0 and av[av.index("--satzwerte-von") + 1] == "R-20991231" and "--satzwerte-von" not in s2["stand"]["argumente"],
       f"K19 --satzwerte-von goes to step 2 and is not part of its state ({av[-2:]})")
    ok(b.lauf("--nur", "schritt2", lauf="R-20991229").returncode == 0 and b.zaehler()["2:R-20991229"] == 1, "K19 the same run without the option counts as done")
    for argv, lauf in ((["--nur", "efa", "--satzwerte-von", "R-20991231"], "R-20991229"), (["--nur", "schritt2", "--satzwerte-von", "R-20991228"], "R-20991228"),
                       (["--nur", "schritt2", "--satzwerte-von", "irgendwas"], "R-20991228")):
        r = b.lauf(*argv, lauf=lauf)
        ok(r.returncode != 0 and "--satzwerte-von names another, finished run" in r.alles and not b.zaehler(), f"K19 refused: {' '.join(argv[1:])} in run {lauf}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protokoll", default=None)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="t1_stand_") as t:
        tmp = Path(t).resolve()
        b = teil_k1_k3(tmp)
        teil_k4(b)
        teil_k5(b)
        teil_k6(b)
        teil_k7(b)
        teil_k8(b, tmp)
        teil_k9(tmp)
        teil_k10(tmp)
        teil_k11(tmp)
        teil_k12(tmp)
        teil_k13(tmp)
        teil_k15(tmp)
        teil_k16(tmp)
        teil_k17(tmp)
        teil_k18(tmp)
        teil_k19(tmp)
    teil_k14()
    fehler = [t for b, t in ERGEBNIS if not b]
    text = "\n".join([f"T1 Stand der Schritte im Treiber: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler"]
                     + [("ok     " if b else "FEHLER ") + t for b, t in ERGEBNIS]) + "\n"
    if a.protokoll:
        Path(a.protokoll).write_text(text, encoding="utf-8")
    print(text, end="")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
