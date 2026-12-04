#!/usr/bin/env python3
"""T1 zum Phasenschalter (Fahrplan Rang 8): synthetisch, liest keine Daten des Projekts und schreibt nur in einen
temporaeren Ordner.

  A  Gleichlauf: ohne V26_FELD verhaelt sich der neue Schalter v26_entwicklung/phase.py in allen bisherigen Modi wie der
     alte (Attribute, ordner(), geschuetzt(), beschreibung(), Register, Abbrueche).
  B  Wiedergabe: Feld quantum_bisher der Tabelle des Repos liefert je Phase dieselben Eingaben, Fenster und Einstellungen
     wie der alte Schalter im urspruenglichen Modus der Phase (Phase 1 Entwicklung, Phase 2 Bestaetigung); config bekommt
     die Jahresgrenzen; geschrieben wird nur unter output_v26_wiedergabe/<Lauf>/.
  C  Drei Phasen (synthetisches Feld, Modus test): Fenster, Paare, Lesezugriffe mit Protokoll, Verweigerungen.
  D  Selbstpruefung der Tabelle: fehlerhafte Tabellen werden abgewiesen.

Aufruf (im Pipelineordner):  python3 -I -B phasenschalter/test_phasenschalter.py --original <alte phase.py> [--protokoll D]
"""
import argparse
import copy
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26_ECHT = HIER.parent

ERGEBNIS = []


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    return bed


# ---------------------------------------------------------------- Baum fuer die Tests

def baue_baum(wurzel, original):
    """Kleiner Pipelineordner: neuer und alter Schalter, Tabelle und Lader, config.py; keine Daten."""
    (wurzel / "v26_entwicklung").mkdir(parents=True)
    (wurzel / "v26_alt").mkdir()
    (wurzel / "phasenschalter").mkdir()
    shutil.copy2(V26_ECHT / "v26_entwicklung" / "phase.py", wurzel / "v26_entwicklung" / "phase.py")
    shutil.copy2(original, wurzel / "v26_alt" / "phase.py")
    for f in ("phasen.py", "phasen.json"):
        shutil.copy2(HIER / f, wurzel / "phasenschalter" / f)
    shutil.copy2(V26_ECHT / "config.py", wurzel / "config.py")
    # Eingaben der Phasen als kleine Platzhalter (nur fuer lies() und Pruefsummen)
    for rel in ("output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv", "output_neulauf_v2.5/wos_qc_phase2_2016_2025.csv",
                "output_neulauf_v2.5/prior/output_phase1/model_results.pkl",
                "output_neulauf_v2.5/prior/output_phase2/model_results.pkl",
                "output_neulauf_v2.5/prior/output_cross_phase/topic_matches_mutual.csv"):
        p = wurzel / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("platzhalter " + rel + "\n", encoding="utf-8")


SONDE = r'''
import json, os, sys
from pathlib import Path
ordner_name, aufgaben = sys.argv[1], json.loads(sys.argv[2])
sys.path.insert(0, str(Path.cwd() / ordner_name))
erg = {}
try:
    import phase as phs
except SystemExit as e:
    print(json.dumps({"abbruch": str(e)}))
    sys.exit(0)
V = phs.V26
def rel(x):
    if x is None:
        return None
    x = Path(x)
    try:
        return str(x.resolve().relative_to(V.resolve()))
    except ValueError:
        return "ausserhalb:" + x.name
for k in ("PHASE", "P", "JAHR_MIN", "JAHR_MAX", "NEU_AB", "KOHORTE_AB", "ENTWICKLUNG", "RARE_N", "K7", "PRUEFBLATT"):
    erg[k] = getattr(phs, k)
for k in ("LAUF", "REF", "KREUZ", "DATA", "WURZEL", "REGISTER"):
    erg[k] = rel(getattr(phs, k))
erg["ordner"] = [rel(phs.ordner(a, n)) for a, n in aufgaben.get("ordner", [])]
erg["geschuetzt"] = [phs.geschuetzt(V / p) for p in aufgaben.get("geschuetzt", [])]
erg["beschreibung"] = phs.beschreibung()
erg["register_datei"] = rel(phs._register_datei()) if phs.REGISTER is not None else None
try:
    import config
    erg["config"] = [config.Y_MIN, config.Y_MAX, config.Y_CUTOFF, config.CURRENT_YEAR]
except ImportError:
    erg["config"] = None
for schritt in aufgaben.get("ablauf", []):
    try:
        if schritt[0] == "start":
            erg.setdefault("ablauf", []).append(["start", phs.starte_lauf(schritt[1] if len(schritt) > 1 else None)["lauf_id"]])
        elif schritt[0] == "lies":
            phs.lies(V / schritt[1], "Test")
            erg.setdefault("ablauf", []).append(["lies", schritt[1], "ok"])
        elif schritt[0] == "schliesse":
            phs.schliesse_lauf({"test": True})
            erg.setdefault("ablauf", []).append(["schliesse", "ok"])
        elif schritt[0] == "zugriffe":
            erg.setdefault("ablauf", []).append(["zugriffe", [(z["datei"], z.get("phase"), z.get("lauf")) for z in phs.zugriffe()]])
    except SystemExit as e:
        erg.setdefault("ablauf", []).append([schritt[0], "abbruch", str(e)[:160]])
print(json.dumps(erg, ensure_ascii=False, default=str))
'''


def sonde(wurzel, ordner_name, env, aufgaben):
    umg = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    umg.update({k: str(v) for k, v in env.items()})
    umg["PYTHONDONTWRITEBYTECODE"] = "1"
    r = subprocess.run([sys.executable, "-I", "-B", "-c", SONDE, ordner_name, json.dumps(aufgaben)], cwd=wurzel,
                       env=umg, capture_output=True, text=True)
    if r.returncode != 0:
        return {"fehler": r.stderr[-800:]}
    return json.loads(r.stdout.strip().splitlines()[-1])


# ---------------------------------------------------------------- A: Gleichlauf ohne V26_FELD

AUFGABEN_A = {
    "ordner": [["output_v26_entwicklung/backtest_phase1", "backtest"], ["output_v26_entblinden/phase1", "entblinden"],
               ["output_v26_zertifiziertheit/phase1", "zertifiziertheit"]],
    "geschuetzt": ["output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv", "output_neulauf_v2.5/wos_qc_phase2_2016_2025.csv",
                   "output_neulauf_v2.5/prior/output_phase1/model_results.pkl",
                   "output_neulauf_v2.5/prior/output_phase2/model_results.pkl",
                   "output_neulauf_v2.5/prior/output_cross_phase/topic_matches_mutual.csv", "config.py"],
}


def teil_a(wurzel):
    faelle = [("Phase 1, Entwicklung", {}), ("Phase 2, Bestaetigung", {"V26_PHASE": "2"}),
              ("Phase 1, Trockenlauf", {"V26_AUSGABE": "output_t1_trocken"}),
              ("Phase 2 mit eigener Wurzel", {"V26_PHASE": "2", "V26_AUSGABE": "output_t1_zwei"}),
              ("Phase 3 (Abbruch)", {"V26_PHASE": "3"}),
              ("Wurzel in der Entwicklung (Abbruch)", {"V26_AUSGABE": "output_v26_entwicklung/x"}),
              ("Wurzel im berichteten Lauf (Abbruch)", {"V26_PHASE": "2", "V26_AUSGABE": "output_neulauf_v2.5/y"}),
              ("Wurzel ausserhalb (Abbruch)", {"V26_AUSGABE": "/tmp"})]
    for name, env in faelle:
        alt = sonde(wurzel, "v26_alt", env, AUFGABEN_A)
        neu = sonde(wurzel, "v26_entwicklung", env, AUFGABEN_A)
        ok(alt == neu and "fehler" not in alt, f"A {name}: neuer Schalter gleich dem alten"
           + ("" if alt == neu else f" (alt {json.dumps(alt)[:200]} / neu {json.dumps(neu)[:200]})"))
    # Register im Trockenlauf: Start, Lesen mit Protokoll, Schluss; danach vergleichbare Eintraege
    for ordner_name, w in (("v26_alt", "output_t1_reg_alt"), ("v26_entwicklung", "output_t1_reg_neu")):
        env = {"V26_AUSGABE": w}
        r = sonde(wurzel, ordner_name, env, {"ablauf": [["start"], ["lies", "output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv"],
                                                        ["lies", "output_neulauf_v2.5/prior/output_cross_phase/topic_matches_mutual.csv"],
                                                        ["zugriffe"], ["schliesse"], ["lies", "config.py"]]})
        teil_a.__dict__.setdefault("reg", {})[ordner_name] = r.get("ablauf")
    a, n = teil_a.reg["v26_alt"], teil_a.reg["v26_entwicklung"]
    gleich = (len(a) == len(n) and all(x[0] == y[0] for x, y in zip(a, n))
              and [x[1:] for x in a[1:]] == [y[1:] for y in n[1:]])
    ok(gleich, "A Register im Trockenlauf: Start, Lesen, Paare verweigert, Protokoll und Schluss wie beim alten Schalter"
       + ("" if gleich else f" (alt {a} / neu {n})"))


# ---------------------------------------------------------------- B: Wiedergabe quantum_bisher

def teil_b(wurzel):
    alt1 = sonde(wurzel, "v26_alt", {}, AUFGABEN_A)
    alt2 = sonde(wurzel, "v26_alt", {"V26_PHASE": "2"}, AUFGABEN_A)
    rechnend = ("PHASE", "P", "JAHR_MIN", "JAHR_MAX", "NEU_AB", "KOHORTE_AB", "ENTWICKLUNG", "RARE_N", "K7", "PRUEFBLATT",
                "LAUF", "REF", "KREUZ", "DATA")
    for nr, alt in ((1, alt1), (2, alt2)):
        env = {"V26_FELD": "quantum_bisher", "V26_MODUS": "wiedergabe", "V26_PHASE": str(nr), "V26_LAUF": "W-20261205"}
        neu = sonde(wurzel, "v26_entwicklung", env, AUFGABEN_A)
        abw = {k: (alt.get(k), neu.get(k)) for k in rechnend if alt.get(k) != neu.get(k)}
        ok(not abw and "fehler" not in neu, f"B Phase {nr}: Eingaben, Fenster und Einstellungen wie im urspruenglichen Modus"
           + ("" if not abw else f" (abweichend {abw}, {neu.get('fehler', '')[:200]})"))
        ok(neu.get("config") == [2000, 2025, 2025, 2026], f"B Phase {nr}: config bekommt die Jahresgrenzen 2000, 2025, 2025, 2026")
        ok(all(o.startswith(f"output_v26_wiedergabe/W-20261205/quantum_bisher/phase{nr}/") for o in neu.get("ordner", [""])),
           f"B Phase {nr}: alle Ausgaben unter output_v26_wiedergabe/W-20261205/quantum_bisher/phase{nr}/")
        ok(neu.get("geschuetzt") == ["phase" if nr == 1 else None, "phase" if nr == 2 else None,
                                     "phase" if nr == 1 else None, "phase" if nr == 2 else None, "kreuz", None],
           f"B Phase {nr}: Eingaben der Phase und Paare sind geschuetzt, fremde Phase und config nicht")
    # Ablauf einer Wiedergabe mit Register und explorativem Protokoll
    env = {"V26_FELD": "quantum_bisher", "V26_MODUS": "wiedergabe", "V26_PHASE": "2", "V26_LAUF": "W-20261205"}
    r = sonde(wurzel, "v26_entwicklung", env, {"ablauf": [
        ["lies", "output_neulauf_v2.5/wos_qc_phase2_2016_2025.csv"], ["start"],
        ["lies", "output_neulauf_v2.5/wos_qc_phase2_2016_2025.csv"],
        ["lies", "output_neulauf_v2.5/prior/output_cross_phase/topic_matches_mutual.csv"], ["zugriffe"], ["start"]]})
    ab = r.get("ablauf", [])
    ok(len(ab) == 6 and ab[0][1] == "abbruch" and ab[1] == ["start", "W-20261205"] and ab[2][-1] == "ok" and ab[3][-1] == "ok"
       and len(ab[4][1]) == 2 and all(z[2] == "W-20261205" and z[1] == 2 for z in ab[4][1]) and ab[5][1] == "abbruch",
       f"B Ablauf: ohne Start kein Lesen, nach dem Start Lesen mit Eintrag (Lauf, Phase), zweiter Start verweigert ({ab})")
    prot = wurzel / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    eintraege = [json.loads(z) for z in prot.read_text(encoding="utf-8").splitlines()] if prot.exists() else []
    ok(len(eintraege) == 2 and all(e["feld"] == "quantum_bisher" and e["modus"] == "wiedergabe" for e in eintraege)
       and not (wurzel / "output_v26_bestaetigung").exists(),
       "B Protokoll: zwei Eintraege im explorativen Zugriffsprotokoll, kein Register der Bestaetigung angelegt")
    reg = wurzel / "output_v26_wiedergabe" / "W-20261205" / "lauf.json"
    ok(reg.exists() and json.loads(reg.read_text(encoding="utf-8"))["feld"] == "quantum_bisher",
       "B Register der Wiedergabe in output_v26_wiedergabe/W-20261205/lauf.json")
    for name, env, erwartet in (
            ("ohne Laufkennung", {"V26_FELD": "quantum_bisher", "V26_MODUS": "wiedergabe"}, "V26_LAUF"),
            ("ohne Modus", {"V26_FELD": "quantum_bisher"}, "V26_MODUS"),
            ("Modus test fuer echtes Feld", {"V26_FELD": "quantum_bisher", "V26_MODUS": "test", "V26_AUSGABE": "x"},
             "synthetisch"),
            ("mit V26_AUSGABE", {"V26_FELD": "quantum_bisher", "V26_MODUS": "wiedergabe", "V26_LAUF": "W-20261205",
                                 "V26_AUSGABE": "x"}, "feste Wurzel"),
            ("Phase 3", {"V26_FELD": "quantum_bisher", "V26_MODUS": "wiedergabe", "V26_LAUF": "W-20261205",
                         "V26_PHASE": "3"}, "gibt es nicht"),
            ("unbekanntes Feld", {"V26_FELD": "pic", "V26_MODUS": "wiedergabe", "V26_LAUF": "W-20261205"}, "gibt es nicht")):
        r = sonde(wurzel, "v26_entwicklung", env, {})
        ok(erwartet in r.get("abbruch", ""), f"B Abbruch {name} ({r.get('abbruch', r)})"[:220])


# ---------------------------------------------------------------- C: drei Phasen, synthetisch

def synthetische_tabelle(wurzel):
    t = json.loads((HIER / "phasen.json").read_text(encoding="utf-8"))
    t["felder"] = {"beispiel": {
        "beschreibung": "synthetisch, drei Phasen", "synthetisch": True, "wurzel": "output_beispiel", "variante": "prior",
        "jahre_feld": {"y_min": 1990, "y_max": 2026, "y_cutoff": 2026, "current_year": 2026},
        "kati": {"art": "je_feld", "ordner": "Beispiel", "tag": "B_1990-2026", "refs": "B_1990-2026 References.csv"},
        "phasen": [
            {"nr": 1, "jahre": [1990, 2004], "daten_roh": "b_p1.csv", "daten_bereinigt": "b_p1_clean.csv",
             "ausgabe": "output_phase1", "v26": {"neu_ab": 1993, "kohorte_ab": 2000}},
            {"nr": 2, "jahre": [2005, 2014], "daten_roh": "b_p2.csv", "daten_bereinigt": "b_p2_clean.csv",
             "ausgabe": "output_phase2", "v26": {"neu_ab": 2008, "kohorte_ab": 2010, "modus_original": "entwicklung"}},
            {"nr": 3, "jahre": [2015, 2026], "daten_roh": "b_p3.csv", "daten_bereinigt": "b_p3_clean.csv",
             "ausgabe": "output_phase3", "v26": {"neu_ab": 2018, "kohorte_ab": 2022}}],
        "paare": [{"von": 1, "nach": 2, "ausgabe": "output_paar_1_2"}, {"von": 2, "nach": 3, "ausgabe": "output_paar_2_3"}]}}
    p = wurzel / "beispiel_tabelle.json"
    p.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    for rel in ("output_beispiel/b_p1.csv", "output_beispiel/b_p2.csv", "output_beispiel/b_p3.csv",
                "output_beispiel/prior/output_phase3/model_results.pkl",
                "output_beispiel/prior/output_paar_1_2/topic_matches_mutual.csv",
                "output_beispiel/prior/output_paar_2_3/topic_matches_mutual.csv"):
        q = wurzel / rel
        q.parent.mkdir(parents=True, exist_ok=True)
        q.write_text("platzhalter\n", encoding="utf-8")
    return p


def teil_c(wurzel):
    tab = synthetische_tabelle(wurzel)
    basis = {"V26_FELD": "beispiel", "V26_MODUS": "test", "V26_PHASENTABELLE": str(tab), "V26_AUSGABE": "output_t1_beispiel"}
    erw = {1: (1990, 2004, 1993, 2000, "output_beispiel/prior/output_paar_1_2", False),
           2: (2005, 2014, 2008, 2010, "output_beispiel/prior/output_paar_1_2", True),
           3: (2015, 2026, 2018, 2022, "output_beispiel/prior/output_paar_2_3", False)}
    for nr, (j0, j1, neu_ab, koh, kreuz, entw) in erw.items():
        r = sonde(wurzel, "v26_entwicklung", {**basis, "V26_PHASE": str(nr)}, {"ordner": [["x", "batterie"]]})
        ist = (r.get("JAHR_MIN"), r.get("JAHR_MAX"), r.get("NEU_AB"), r.get("KOHORTE_AB"), r.get("KREUZ"), r.get("ENTWICKLUNG"))
        ok(ist == (j0, j1, neu_ab, koh, kreuz, entw) and r.get("DATA") == f"output_beispiel/b_p{nr}.csv"
           and r.get("REF") == f"output_beispiel/prior/output_phase{nr}" and r.get("config") == [1990, 2026, 2026, 2026]
           and r.get("ordner") == [f"output_t1_beispiel/phase{nr}/batterie"],
           f"C Phase {nr}: Fenster, DS2 A3, IP2 A5, Paar, Eingaben, Ausgaben und config ({ist})")
    r = sonde(wurzel, "v26_entwicklung", {**basis, "V26_PHASE": "3"}, {"ablauf": [
        ["start"], ["lies", "output_beispiel/b_p3.csv"], ["lies", "output_beispiel/prior/output_paar_2_3/topic_matches_mutual.csv"],
        ["lies", "output_beispiel/prior/output_paar_1_2/topic_matches_mutual.csv"], ["lies", "output_beispiel/b_p1.csv"],
        ["zugriffe"]]})
    ab = r.get("ablauf", [])
    ok(len(ab) == 6 and ab[1][-1] == "ok" and ab[2][-1] == "ok" and ab[3][1] == "abbruch" and ab[4][-1] == "ok"
       and len(ab[5][1]) == 2, f"C Phase 3: eigenes Paar (2, 3) lesbar, Paar (1, 2) verweigert; fremde Phase ungeschuetzt ({ab})")
    r = sonde(wurzel, "v26_entwicklung", {**basis, "V26_PHASE": "1", "V26_AUSGABE": "output_t1_b1"}, {"ablauf": [
        ["start"], ["lies", "output_beispiel/prior/output_paar_1_2/topic_matches_mutual.csv"]]})
    ab = r.get("ablauf", [])
    ok(len(ab) == 2 and ab[1][1] == "abbruch", "C Phase 1: kein Paar lesbar")
    for name, env, erwartet in (("Wurzel im Feld", {**basis, "V26_AUSGABE": "output_beispiel/x"}, "darf nicht"),
                                ("Wurzel in der Bestaetigung", {**basis, "V26_AUSGABE": "output_v26_bestaetigung/x"}, "darf nicht"),
                                ("Wiedergabe mit fremder Tabelle", {**basis, "V26_MODUS": "wiedergabe", "V26_LAUF": "W-20261205"},
                                 "synthetisch")):
        r = sonde(wurzel, "v26_entwicklung", env, {})
        ok(erwartet in r.get("abbruch", ""), f"C Abbruch {name} ({r.get('abbruch', r)})"[:200])
    # Reihenfolge: step02_indicators vor dem Schalter geladen
    probe = ("import sys, types; sys.modules['step02_indicators'] = types.ModuleType('step02_indicators'); "
             "sys.path.insert(0, 'v26_entwicklung')\ntry:\n    import phase\n    print('geladen')\nexcept SystemExit as e:\n    print(e)")
    umg = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    umg.update({**basis, "V26_PHASE": "2"})
    r = subprocess.run([sys.executable, "-I", "-B", "-c", probe], cwd=wurzel, env=umg, capture_output=True, text=True)
    ok("vor dem Phasenschalter" in r.stdout, "C Abbruch, wenn step02_indicators vor dem Schalter geladen wurde")


# ---------------------------------------------------------------- D: Selbstpruefung der Tabelle

def teil_d(wurzel):
    sys.path.insert(0, str(wurzel / "phasenschalter"))
    import phasen
    t0 = json.loads((wurzel / "beispiel_tabelle.json").read_text(encoding="utf-8"))
    t = phasen.lade(wurzel / "phasenschalter" / "phasen.json")
    f = t.feld("quantum_bisher")
    ok([q.als_dict() for q in f.paare] == [{"von": 1, "nach": 2, "einheiten": "output_neulauf_v2.5/einheiten/output_cross_phase",
                                            "ref": "output_neulauf_v2.5/prior/output_cross_phase"}]
       and [ph.einheiten_pfad for ph in f.phasen] == ["output_neulauf_v2.5/einheiten/output_phase1",
                                                     "output_neulauf_v2.5/einheiten/output_phase2"],
       "D quantum_bisher: Einheiten und Paare wie im Neulauf (einheiten/, prior/)")

    def falsch(name, aendern, erwartet):
        d = copy.deepcopy(t0)
        aendern(d["felder"]["beispiel"])
        p = wurzel / "falsch.json"
        p.write_text(json.dumps(d), encoding="utf-8")
        try:
            phasen.lade(p)
            ok(False, f"D {name}: nicht abgewiesen")
        except SystemExit as e:
            ok(erwartet in str(e), f"D {name}: abgewiesen ({e})"[:200])

    falsch("Luecke zwischen Phasen", lambda F: F["phasen"][1].update(jahre=[2006, 2014]), "Luecke")
    falsch("Ueberschneidung", lambda F: F["phasen"][1].update(jahre=[2004, 2014]), "ueberschneiden")
    falsch("Nummern mit Luecke", lambda F: F["phasen"][2].update(nr=4), "ohne Luecke")
    falsch("Jahre ausserhalb des Feldes", lambda F: F["phasen"][0].update(jahre=[1985, 2004]), "Jahresgrenzen")
    falsch("doppelter Ausgabeordner", lambda F: F["paare"][0].update(ausgabe="output_phase2"), "doppelt")
    falsch("doppelte Datei", lambda F: F["phasen"][2].update(daten_roh="b_p1.csv"), "doppelt")
    falsch("Paar nicht benachbart", lambda F: F["paare"][1].update(von=1, nach=3), "benachbarten")
    falsch("fehlendes Paar", lambda F: F["paare"].pop(), "benachbarten")
    falsch("neu_ab ausserhalb des Fensters", lambda F: F["phasen"][0]["v26"].update(neu_ab=2005), "nicht im Fenster")
    falsch("v26 fehlt", lambda F: F["phasen"][0].pop("v26"), "v26 fehlt")
    falsch("Pfad mit ..", lambda F: F.update(wurzel="../anderswo"), "innerhalb")
    falsch("absoluter Pfad", lambda F: F["phasen"][0].update(ausgabe="/tmp/x"), "innerhalb")
    falsch("falscher Modus", lambda F: F["phasen"][0]["v26"].update(modus_original="irgendwie"), "modus_original")
    falsch("Jahr als Text", lambda F: F["phasen"][0].update(jahre=["1990", 2004]), "ganze Zahl")
    try:
        t.feld("pic")
        ok(False, "D unbekanntes Feld nicht abgewiesen")
    except SystemExit as e:
        ok("gibt es nicht" in str(e), "D unbekanntes Feld abgewiesen")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", required=True, help="alte v26_entwicklung/phase.py (Sicherung)")
    ap.add_argument("--protokoll", default=None, help="Pruefprotokoll schreiben")
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="t1_phasenschalter_") as tmp:
        w = Path(tmp)
        baue_baum(w, Path(a.original))
        teil_a(w)
        teil_b(w)
        teil_c(w)
        teil_d(w)
    fehler = [t for b, t in ERGEBNIS if not b]
    zeilen = [f"T1 Phasenschalter: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler"]
    zeilen += [("ok     " if b else "FEHLER ") + t for b, t in ERGEBNIS]
    text = "\n".join(zeilen) + "\n"
    if a.protokoll:
        Path(a.protokoll).write_text(text, encoding="utf-8")
    print(text, end="")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
