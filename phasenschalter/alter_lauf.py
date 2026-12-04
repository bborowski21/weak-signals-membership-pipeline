#!/usr/bin/env python3
"""Alter Treiber am selben Tag (Fahrplan Rang 8, T2; Bauplan vom 4.12.2026, Abschnitt "Wie ich pruefe").

Rechnet Schritt 1 bis 2 fuer quantum_bisher mit dem unveraenderten Treiber des berichteten Laufs
(berichteter_lauf/neulauf_voll.py) in einen neuen Ordner. felder_lauf.py rechnet dasselbe mit dem neuen Code in einen
zweiten Ordner. Der Vergleich beider Ordner (felder_lauf.py --vergleich --gegen) trennt eine Abweichung durch den Schalter
von einer Abweichung durch geaenderte Bibliotheken.

Der alte Treiber laeuft in drei Aufrufen, die er selbst vorsieht (--nur):
  daten      --nur daten                       Aufbereitung, Bereinigung, Abgleich mit den Phasendateien in F3_Prototyp
  einheiten  --nur einheiten                   Schritt 1, Abgleich der Phasen (1b), Referenzueberlappung (2b),
                                               Topic-Qualitaet (3c)
  schritt2   --nur saat,pipeline --variante prior --bis-schritt 2.2
                                               Uebernahme und Schritt 2 je Phase, Kontrolle DS3
Alle drei mit --ohne-schwer (ohne Reproduzierbarkeitspruefung, wie felder_lauf.py --ohne-schwer).

Der alte Treiber wird aus seiner unveraenderten Datei geladen und ueber main() aufgerufen, wie beim Start als Skript.
Ersetzt wird zur Laufzeit nur zuordnung_berichtet_neu: Sie ordnet am Ende der Einheiten die neuen Topics den Topics des
Laufs v2.5 zu und liest dafuer output_phase<N>/model_results.pkl im Pipelineordner. Diese Ordner gab es im Pipelineordner
vom September; im Pipelineordner V2.6 gibt es sie nicht. Die Zuordnung schreibt nur eine Aufzeichnung des alten Treibers
(einheiten/topic_zuordnung_phase<N>.csv), die der Vergleich ohnehin auslaesst. Die Herkunft des alten Treibers vermerkt
das Auslassen.

Vor jedem Aufruf stehen die Eingaben, die der alte Treiber in diesem Aufruf liest, mit Laufkennung und Feld im
Zugriffsprotokoll der explorativen Auswertungen (Format wie zugriff.lies). Nach jedem Aufruf prueft der Wrapper die
Meldung des Waechters im alten Treiber (herkunft.json im Ziel): ausserhalb des Ziels darf sich nur das Zugriffsprotokoll
geaendert haben, durch die Eintraege dieses Wrappers. Vor dem ersten Aufruf prueft er, dass Phasendateien und
Referenzlisten im alten Treiber dieselben sind wie in der Phasentabelle.

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/alter_lauf.py --lauf W-20261204 --kati "../../Data Kati" --ziel output_alt_W-20261204
          [--nur daten,einheiten,schritt2] [--trocken]
"""
import argparse
import ast
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26 = HIER.parent
sys.path.insert(0, str(HIER))
import phasen  # noqa: E402
import felder_lauf as fl  # noqa: E402

ALT = V26 / "berichteter_lauf" / "neulauf_voll.py"
FELD = "quantum_bisher"
STUFEN = ("daten", "einheiten", "schritt2")
ARGUMENTE = {"daten": ["--nur", "daten"],
             "einheiten": ["--nur", "einheiten"],
             "schritt2": ["--nur", "saat,pipeline", "--bis-schritt", "2.2"]}
ERLAUBT = "repo/output_v26_explorativ/zugriffsprotokoll.jsonl"
GRUND = ("Einheiten des Laufs v2.5 (output_phase<N>/model_results.pkl) liegen nicht im Pipelineordner V2.6; die Zuordnung "
         "schreibt nur topic_zuordnung_phase<N>.csv, eine Aufzeichnung des alten Treibers")
# Laedt den alten Treiber aus seiner Datei, ersetzt zuordnung_berichtet_neu und ruft main() wie beim Start als Skript.
BOOT_ALT = r'''
import importlib.util, json, sys
spec_in = json.loads(sys.argv[1])
pfad = spec_in["treiber"]
sys.path[0] = spec_in["ordner"]
s = importlib.util.spec_from_file_location("neulauf_voll", pfad)
m = importlib.util.module_from_spec(s)
sys.modules["neulauf_voll"] = m
s.loader.exec_module(m)
def _ohne_zuordnung(ctx):
    ctx.log("")
    ctx.log("Zuordnung zum Lauf v2.5 ausgelassen (alter_lauf.py): " + spec_in["grund"])
    ctx.herkunft["zuordnung_berichtet_neu"] = {"ausgelassen": True, "grund": spec_in["grund"]}
    ctx.speichern()
m.zuordnung_berichtet_neu = _ohne_zuordnung
sys.argv = [pfad] + spec_in["argv"]
sys.exit(m.main())
'''
PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"


def konstanten_alt():
    """DATEN und KATI_REFS des alten Treibers, ohne ihn auszufuehren (Syntaxbaum)."""
    werte = {}
    for knoten in ast.parse(ALT.read_text(encoding="utf-8")).body:
        if isinstance(knoten, ast.Assign) and len(knoten.targets) == 1 and isinstance(knoten.targets[0], ast.Name):
            if knoten.targets[0].id in ("DATEN", "KATI_REFS"):
                werte[knoten.targets[0].id] = ast.literal_eval(knoten.value)
    return werte


def pruefe_gleichlauf(F):
    k = konstanten_alt()
    soll_daten = {ph.nr: (ph.daten_roh, ph.daten_bereinigt) for ph in F.phasen}
    soll_refs = {ph.nr: (ph.kati_ordner, ph.kati_refs) for ph in F.phasen}
    if k.get("DATEN") != soll_daten or k.get("KATI_REFS") != soll_refs:
        raise fl.Abbruch(f"Phasendateien oder Referenzlisten im alten Treiber weichen von der Tabelle ab: {k}")


def eingaben(stufe, F, kati, ziel):
    """Die Dateien, die der alte Treiber in dieser Stufe liest, die er nicht selbst in diesem Lauf geschrieben hat,
    dazu die Phasendateien im Ziel, die die Schritte als Eingabe lesen."""
    aus = []
    for ph in F.phasen:
        if stufe == "daten":
            ordner = kati / ph.kati_ordner
            for f in sorted(x for x in ordner.iterdir() if x.is_file() and not x.name.startswith(".")):
                aus.append((f, "KATI-Export der Phase (Aufbereitung im alten Treiber)", ph.nr))
            for name in (ph.daten_roh, ph.daten_bereinigt):
                aus.append((V26.parent / name, "Phasendatei in F3_Prototyp (Abgleich im alten Treiber)", ph.nr))
        elif stufe == "einheiten":
            aus.append((ziel / ph.daten_bereinigt, "Bereinigte Phasendatei (Schritt 1 und 3c im alten Treiber)", ph.nr))
            aus.append((kati / ph.kati_ordner / ph.kati_refs, "KATI-Referenzliste (step02b im alten Treiber)", ph.nr))
        else:
            aus.append((ziel / ph.daten_roh, "Phasendatei (Schritt 2 und Kontrolle DS3 im alten Treiber)", ph.nr))
    return aus


def protokolliere(pfad, zweck, phase, lauf):
    p = Path(pfad).resolve()
    e = {"zeit_utc": fl.jetzt(), "datei": os.path.relpath(p, V26.resolve()), "groesse": p.stat().st_size,
         "sha256": fl.sha256(p), "zweck": zweck, "skript": "phasenschalter/alter_lauf.py", "phase": phase,
         "lauf": lauf, "feld": FELD}
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with open(PROTOKOLL, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def waechter(ziel):
    f = ziel / "herkunft.json"
    return json.loads(f.read_text(encoding="utf-8")).get("waechter", []) if f.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lauf", default=None)
    ap.add_argument("--kati", required=True)
    ap.add_argument("--ziel", required=True)
    ap.add_argument("--nur", default=None)
    ap.add_argument("--trocken", action="store_true")
    a = ap.parse_args()
    lauf = (a.lauf or "").strip()
    if not a.trocken and not re.fullmatch(r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?", lauf):
        raise fl.Abbruch("--lauf <Laufkennung> angeben (wie im V2.6-Protokoll, etwa W-20261204)")
    nur = [s.strip() for s in a.nur.split(",")] if a.nur else list(STUFEN)
    for s in nur:
        if s not in STUFEN:
            raise fl.Abbruch(f"Unbekannte Stufe {s}; moeglich: {', '.join(STUFEN)}")
    F = phasen.lade().feld(FELD)
    kati = Path(a.kati).expanduser().resolve()
    ziel = Path(a.ziel).expanduser().resolve()
    if V26.resolve() not in ziel.parents:
        raise fl.Abbruch(f"Ziel muss im Pipelineordner liegen: {ziel}")
    for name in fl.GESCHUETZT:
        d = (V26 / name).resolve()
        if ziel == d or d in ziel.parents or ziel in d.parents:
            raise fl.Abbruch(f"Ziel darf nicht auf {name} zeigen oder darin liegen")
    if not a.nur and ziel.exists() and any(ziel.iterdir()):
        raise fl.Abbruch(f"Ziel ist nicht leer: {ziel}; einzelne Stufen mit --nur")
    pruefe_gleichlauf(F)
    basis = ["--ziel", str(ziel), "--kati", str(kati), "--variante", "prior", "--ohne-schwer"]
    herkunft_f = ziel / "alter_lauf_herkunft.json"
    herkunft = (json.loads(herkunft_f.read_text(encoding="utf-8")) if herkunft_f.exists()
                else {"lauf": lauf, "feld": FELD, "treiber": str(ALT.relative_to(V26)), "treiber_sha256": fl.sha256(ALT),
                      "tabelle_sha256": phasen.lade().sha256, "stufen": []})
    print(f"Alter Treiber {ALT.relative_to(V26)} ({fl.sha256(ALT)[:16]}), Feld {FELD}, Ziel {ziel}, Stufen {', '.join(nur)}"
          + (" (trocken)" if a.trocken else ""), flush=True)
    for s in STUFEN:
        if s not in nur:
            continue
        argv = basis + ARGUMENTE[s]
        befehl = [sys.executable, "-B", "-s", "-c", BOOT_ALT,
                  json.dumps({"treiber": str(ALT), "ordner": str(ALT.parent), "argv": argv, "grund": GRUND})]
        liste = eingaben(s, F, kati, ziel)
        print(f"\n== {s}: {len(liste)} Eingaben vorher ins Zugriffsprotokoll", flush=True)
        for p, zweck, nr in liste:
            print(f"   Phase {nr}: {os.path.relpath(Path(p).resolve(), V26.resolve())}", flush=True)
        print("   berichteter_lauf/neulauf_voll.py " + " ".join(argv), flush=True)
        if a.trocken:
            continue
        for p, zweck, nr in liste:
            if not Path(p).is_file():
                raise fl.Abbruch(f"Eingabe fehlt: {p}")
        for p, zweck, nr in liste:
            protokolliere(p, zweck, nr, lauf)
        vorher = len(waechter(ziel))
        t0 = time.time()
        env = dict(os.environ)
        env.update(PYTHONDONTWRITEBYTECODE="1")
        rc = subprocess.run(befehl, cwd=V26, env=env).returncode
        w = waechter(ziel)
        neu = w[vorher:]
        fremd = sorted({x for e in neu for x in e.get("geaendert", []) if x != ERLAUBT}
                       | {x for e in neu for x in e.get("entfernt", []) + e.get("neu", [])})
        herkunft["stufen"].append({"stufe": s, "argumente": argv, "rueckgabe": rc, "ende": fl.jetzt(),
                                   "sekunden": round(time.time() - t0, 1), "eingaben_protokolliert": len(liste),
                                   "waechter_meldungen": len(neu), "ausserhalb_geaendert": fremd})
        ziel.mkdir(parents=True, exist_ok=True)
        herkunft_f.write_text(json.dumps(herkunft, ensure_ascii=False, indent=1), encoding="utf-8")
        if rc != 0:
            raise fl.Abbruch(f"Der alte Treiber brach in der Stufe {s} ab (Rueckgabewert {rc})")
        if not neu:
            raise fl.Abbruch(f"Keine Meldung des Waechters nach der Stufe {s}")
        if fremd:
            raise fl.Abbruch(f"Ausserhalb des Ziels geaendert nach der Stufe {s}: {', '.join(fremd[:20])}")
        print(f"   OK {s}: Waechter meldet ausserhalb des Ziels nur das Zugriffsprotokoll", flush=True)
    print("\nFERTIG" if not a.trocken else "\nPlan gezeigt, nichts gerechnet", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
