#!/usr/bin/env python3
"""T1 zum Treiber felder_lauf.py (Fahrplan Rang 8, Stufe 1): synthetisch, liest keine Daten des Projekts und schreibt nur
in einen temporaeren Ordner.

  G1  Gleichlauf: fuer quantum_bisher liefert die Tabelle genau die Phasen, Dateien, Jahre und Referenzlisten, die in
      run_phase.py, run_phase_indicators.py, prepare_kati_data.py, clean_pipeline_data.py, step03c_topic_quality.py,
      step02b_run_with_kati.py und neulauf_voll.py fest stehen; die Uebernahmelisten sind die von neulauf_voll.py.
  G2  Plan fuer ein synthetisches Feld mit drei Phasen (Export je Feld): Schritte, Paare, gesetzte Phasen.
  G3  Verweigerungen: Feld mit eingefrorenen Ausgaben ohne --ziel, Ziel im berichteten Lauf oder ausserhalb, unbekannte Stufe,
      echter Lauf ohne Laufkennung oder mit Laufkennung in falscher Form.
  G4  Teilung nach Jahren: Zeilen je Phase, Zeilen ausserhalb, Text unveraendert.
  G5  Einspeisung: ein Platzhalter-Skript sieht im eigenen Prozess Phasen, Pfade, Jahresgrenzen und Variante wie gesetzt.
  G6  Argumente: step02b_run_with_kati.py und pruefe_reproduzierbarkeit.py nehmen Phase 3 nur mit ausdruecklichen Pfaden.
  G7  Zugriffsprotokoll: ein Lesezugriff steht vorher mit Laufkennung, Feld, Phase und Pruefsumme im Protokoll.
  G8  Vergleich mit --gegen: bytegleich, Abweichungen mit Kennzahlen (Ordnernamen, groesste Abweichung, Zeilen,
      JSON-Pfade), Dateien nur in einem Lauf, Aufzeichnungen der Treiber, Urteil, Lesezugriffe im Protokoll.
  G9  Herkunft: ein Lauf vermerkt Python, Betriebssystem und Paketversionen.
  G10 Stufe schritt2: ruft schritt2_18.py alles fuer das Feld mit Laufkennung und Ziel als Basis auf (Platzhalter), ohne
      weitere V26-Variablen; Herkunft, Wiederaufnahme ohne zweiten Aufruf, Abbruch bei Fehler; der Schritt 2 von v2.5.2
      (run_phase_indicators) kommt im Plan nicht mehr vor.
  G11 Stufe sensitivitaet: Plan (Schalter an Schritt 2, Uebernahme je Phase, Gewicht im Abgleich je Paar), --ohne-schwer,
      Nachrechnen in einem neuen Lauf mit --sens-lauf, Haken der Gegenprobe, Verweigerungen; mit Platzhaltern fuer
      schritt2_18.py und step05c: Uebernahme mit Pruefsumme, fehlende oder veraenderte Ausgaben, gescheiterter Lauf.
  H   alter_lauf.py mit einem Platzhalter fuer den alten Treiber: Plan, Verweigerungen, drei Aufrufe in fester Folge,
      Eingaben vor jedem Aufruf im Zugriffsprotokoll, Meldung des Waechters, Abbruch des alten Treibers, Gleichlauf
      der Phasendateien mit der Tabelle.

Aufruf (im Pipelineordner):  python3 -I -B phasenschalter/test_felder_lauf.py [--protokoll D]
"""
import argparse
import ast
import importlib.util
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


def lade_modul(name, pfad):
    spec = importlib.util.spec_from_file_location(name, pfad)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def konstanten_step03c(pfad):
    """PHASE_CONFIG aus step03c_topic_quality.py ohne Import (gensim): Dateinamen und Jahre je Phase."""
    baum = ast.parse(Path(pfad).read_text(encoding="utf-8"))
    for knoten in baum.body:
        if isinstance(knoten, ast.Assign) and getattr(knoten.targets[0], "id", None) == "PHASE_CONFIG":
            erg = {}
            for k, v in zip(knoten.value.keys, knoten.value.values):
                d = {}
                for kk, vv in zip(v.keys, v.values):
                    texte = [n.value for n in ast.walk(vv) if isinstance(n, ast.Constant)]
                    d[kk.value] = sorted(texte, key=str)
                erg[k.value] = d
            return erg
    return None


def teil_g1():
    sys.path.insert(0, str(HIER))
    sys.path.insert(0, str(V26_ECHT))
    import phasen
    import felder_lauf as fl
    F = phasen.lade(HIER / "phasen.json").feld("quantum_bisher")
    rp = lade_modul("rp_alt", V26_ECHT / "run_phase.py")
    ri = lade_modul("ri_alt", V26_ECHT / "run_phase_indicators.py")
    ok(fl.phasen_dict(F, "daten_bereinigt") == rp.PHASES, "G1 PHASES von run_phase.py gleich der Tabelle (bereinigte Dateien)")
    ok(fl.phasen_dict(F, "daten_roh") == ri.PHASES, "G1 PHASES von run_phase_indicators.py gleich der Tabelle (rohe Dateien)")
    pk = lade_modul("pk_alt", V26_ECHT / "prepare_kati_data.py")
    ok(pk.PHASES == [{"subdir": ph.kati_ordner, "tag": ph.kati_tag, "dst": ph.daten_roh, "label": ph.label} for ph in F.phasen],
       "G1 PHASES von prepare_kati_data.py gleich der Tabelle (Unterordner, Kennung, Datei, Bezeichnung)")
    cp = lade_modul("cp_alt", V26_ECHT / "clean_pipeline_data.py")
    ok([{k: x[k] for k in ("src", "dst")} for x in cp.PHASES] == [{"src": ph.daten_roh, "dst": ph.daten_bereinigt} for ph in F.phasen],
       "G1 PHASES von clean_pipeline_data.py gleich der Tabelle (Quelle und Ziel)")
    s3 = konstanten_step03c(V26_ECHT / "step03c_topic_quality.py")
    soll = {ph.p: {"input_csv": [ph.daten_bereinigt], "model_pkl": sorted([ph.ausgabe, "model_results.pkl"]),
                   "output_dir": [ph.ausgabe], "year_min": [ph.jahr_min], "year_max": [ph.jahr_max]} for ph in F.phasen}
    ok(s3 == soll, f"G1 PHASE_CONFIG von step03c_topic_quality.py gleich der Tabelle ({s3})"[:240])
    sk = lade_modul("sk_alt", V26_ECHT / "step02b_run_with_kati.py")
    ok(all(sk.DEFAULT_PATHS[ph.nr]["kati_refs"].parts[-2:] == (ph.kati_ordner, ph.kati_refs)
           and sk.DEFAULT_PATHS[ph.nr]["out"].name == f"reference_overlap_p{ph.nr}.csv" for ph in F.phasen),
       "G1 Referenzlisten und Ausgaben von step02b_run_with_kati.py gleich der Tabelle")
    nv = lade_modul("nv_alt", V26_ECHT / "berichteter_lauf" / "neulauf_voll.py")
    ok(nv.DATEN == {ph.nr: (ph.daten_roh, ph.daten_bereinigt) for ph in F.phasen}
       and nv.JAHRE == {ph.nr: (ph.jahr_min, ph.jahr_max) for ph in F.phasen}
       and nv.KATI_REFS == {ph.nr: (ph.kati_ordner, ph.kati_refs) for ph in F.phasen},
       "G1 DATEN, JAHRE und KATI_REFS von neulauf_voll.py gleich der Tabelle")
    ok([f.replace("{nr}", "{ph}") for f in fl.SAAT_PHASE] == nv.SAAT_PHASE and fl.SAAT_KREUZ == nv.SAAT_KREUZ
       and fl.VARIANTEN == nv.VARIANTEN, "G1 Uebernahmelisten und Varianten wie in neulauf_voll.py")
    cfg = lade_modul("cfg_alt", V26_ECHT / "config.py")
    ok((cfg.Y_MIN, cfg.Y_MAX, cfg.Y_CUTOFF, cfg.CURRENT_YEAR) == (F.y_min, F.y_max, F.y_cutoff, F.current_year),
       "G1 Jahresgrenzen von config.py gleich der Tabelle")
    ok((F.paare[0].ausgabe, F.phasen[0].einheiten_pfad, F.phasen[0].ref_pfad)
       == ("output_cross_phase", "output_neulauf_v2.5/einheiten/output_phase1", "output_neulauf_v2.5/prior/output_phase1"),
       "G1 Ordner wie im Neulauf (einheiten/ und prior/)")


def baum(w):
    for d in ("phasenschalter", "berichteter_lauf", "output_neulauf_v2.5"):
        (w / d).mkdir(parents=True, exist_ok=True)
    for f in ("phasen.py", "phasen.json", "felder_lauf.py"):
        shutil.copy2(HIER / f, w / "phasenschalter" / f)
    shutil.copy2(V26_ECHT / "config.py", w / "config.py")
    for f in ("step02b_run_with_kati.py", "pruefe_reproduzierbarkeit.py"):
        shutil.copy2(V26_ECHT / f, w / f)
    (w / "step02b_reference_overlap.py").write_text("def jaccard(a, b):\n    return 0.0\n\ndef mean_pairwise_jaccard(*a, **k):\n    return 0.0\n",
                                                   encoding="utf-8")
    t = json.loads((HIER / "phasen.json").read_text(encoding="utf-8"))
    t["felder"]["beispiel"] = {
        "beschreibung": "synthetisch", "synthetisch": True, "wurzel": "output_beispiel", "variante": "prior",
        "jahre_feld": {"y_min": 1990, "y_max": 2026, "y_cutoff": 2026, "current_year": 2026},
        "kati": {"art": "je_feld", "ordner": "Beispiel", "tag": "B_1990-2026", "refs": "B References.csv"},
        "phasen": [{"nr": i + 1, "jahre": j, "label": f"Phase {i + 1}", "daten_roh": f"b{i + 1}.csv",
                    "daten_bereinigt": f"b{i + 1}_clean.csv", "ausgabe": f"output_phase{i + 1}",
                    "v26": {"neu_ab": j[0] + 1, "kohorte_ab": j[1] - 1}}
                   for i, j in enumerate([[1990, 2004], [2005, 2014], [2015, 2026]])],
        "paare": [{"von": 1, "nach": 2, "ausgabe": "output_paar_1_2"}, {"von": 2, "nach": 3, "ausgabe": "output_paar_2_3"}]}
    tab = w / "beispiel_tabelle.json"
    tab.write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")
    return tab


def lauf(w, tab, argv):
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    env.update({"V26_PHASENTABELLE": str(tab), "PYTHONDONTWRITEBYTECODE": "1"})
    return subprocess.run([sys.executable, "-I", "-B", "phasenschalter/felder_lauf.py"] + argv, cwd=w, env=env,
                          capture_output=True, text=True)


def teil_g2_g3(w, tab):
    r = lauf(w, tab, ["--feld", "beispiel", "--kati", "/daten/kati", "--ziel", "output_t1_ziel", "--trocken"])
    ids = [z.strip().split()[0] for z in r.stdout.splitlines() if z.startswith("  ") and z.strip()[:2] in ("D.", "E.", "[p")]
    soll = ["D.1", "D.2.1", "D.2.2", "D.2.3", "E.1.1", "E.1.2", "E.1.3", "E.2.12", "E.2.23", "E.3.1", "E.3.2", "E.3.3", "E.4",
            "E.5.1", "E.5.2", "E.5.3"] + ["[prior]"] * 29
    ok(r.returncode == 0 and ids == soll, f"G2 Plan fuer drei Phasen in fester Folge ({ids})"[:260])
    # Pipeline V2.7: Schritt 2 und die Auswertung ab Schritt 3 mit den 18 Plaetzen, je Phase und je Paar
    ids2 = [z.strip().split()[1] for z in r.stdout.splitlines() if z.startswith("  [prior] ")]
    ok(ids2 == ["2", "2e.1", "2e.2", "2e.3", "3.1", "3.2", "3.3", "3b.1", "3b.2", "3b.3", "4.1", "4.2", "4.3",
                "6.12", "4b.12", "6.23", "4b.23", "R.1", "R.2", "R.3", "R.4", "5.1", "5.2", "5.3", "5c.12", "5c.23",
                "A.2.12", "A.2.23", "S"],
       f"G2 Auswertung ab Schritt 3 je Phase und Paar, Robustheit und Sensitivitaet je Feld ({ids2})"[:260])
    ok("m.PHASES = {1: R / 'output_phase1', 2: R / 'output_phase2', 3: R / 'output_phase3'}" in r.stdout
       and "3: '2015-2026'}" in r.stdout, "G2 Supplement einmal je Feld ueber alle drei Phasen")
    # Fenster nach Feld und Jahren: Nur mit einem Kurznamen in der Phasentabelle reicht der Treiber ihn an die Abbildungen weiter
    ok("m.PHASES[1].update(dir=m.P1_DIR, years=(" in r.stdout and "feld=" not in r.stdout,
       "G2 ohne Kurznamen des Felds: Abbildungen des Manuskripts mit den Nummern der Phasen")
    t2 = json.loads(Path(tab).read_text(encoding="utf-8"))
    t2["felder"]["beispiel"]["kurz"] = "BSP"
    tab2 = Path(tab).with_name("phasen_mit_kurznamen.json")
    tab2.write_text(json.dumps(t2), encoding="utf-8")
    rk = lauf(w, tab2, ["--feld", "beispiel", "--kati", "/daten/kati", "--ziel", "output_t1_ziel", "--trocken"])
    ok(rk.returncode == 0 and rk.stdout.count(", feld='BSP')") == 4 and rk.stdout.count("nr=2, feld='BSP')") == 2,
       "G2 mit Kurznamen: der Treiber reicht ihn fuer beide Fenster jedes Paars an die Abbildungen weiter")
    rl = lauf(w, tab2, ["--feld", "beispiel", "--kati", "/daten/kati", "--ziel", "output_t1_ziel", "--trocken", "--lauf", "T-20991231"])
    ok(rl.returncode == 0 and rl.stdout.count("m.LAUF = 'T-20991231'") == 2 and "m.LAUF" not in rk.stdout and "m.LAUF" not in r.stdout,
       "G2 mit Kurznamen und Laufkennung: der Treiber nennt den Abbildungen den Lauf fuer ihr Manifest, sonst nicht (Pruefbericht Nr. 32)")
    ok(r.stdout.count("--phasen 1,2,3") == 4 and "klassenanteile_null.csv --phasen 1,2,3" in r.stdout,
       "G2 Robustheit ueber alle drei Phasen des Feldes")
    ok("--phase1-dir" in r.stdout and "output_phase2 --phase2-dir" in r.stdout and "output_paar_2_3" in r.stdout,
       "G2 Abgleich nur benachbarter Phasen (1 mit 2, 2 mit 3)")
    vor, _, nach = r.stdout.partition("  [prior] 2e.1")
    ok(vor.count("'3': {'data_csv': 'b3_clean.csv'") == 3 and "'year_min': 2015, 'year_max': 2026" in vor
       and "alles --feld beispiel --lauf <Laufkennung> --basis " + str((w / "output_t1_ziel").resolve()) in vor
       and "run_phase_indicators" not in r.stdout and "'3': {'data_csv': 'b3.csv'" not in vor,
       "G2 Schritt 1 mit bereinigten Dateien, Jahre der dritten Phase gesetzt; Schritt 2 ueber schritt2_18.py mit dem Ziel "
       "als Basis, ohne run_phase_indicators")
    ok(nach.count("'3': {'data_csv': 'b3.csv'") == 9 and "b3_clean.csv" not in nach
       and "output_phase2 --phase2-dir" in nach and nach.count("m.P1_NR, m.P2_NR = ") == 2
       and "m.P1_NR, m.P2_NR = 2, 3" in nach and "m.P1_JAHRE, m.P2_JAHRE = (2005, 2014), (2015, 2026)" in nach
       and nach.count("_kompat_sklearn():") == 3,
       "G2 Schritte 3, 3b und 4 mit den rohen Phasendateien der Tabelle (wie in v2.5.2), Schritte 6 und 4b je Paar mit "
       "Nummern und Jahren, EFA mit dem Aufsatz des berichteten Laufs")
    gp = w / "gegenprobe_test.json"
    gp.write_text(json.dumps({"config": {"INDICATOR_FILE": "x.csv"},
                              "vorher": {"step04b_cross_phase_viz": "m.ANNOT_P2 = {7: 'T7'}\n"}}), encoding="utf-8")
    r2 = lauf(w, tab, ["--feld", "beispiel", "--kati", "/daten/kati", "--ziel", "output_t1_ziel", "--trocken",
                       "--nur", "kreuz", "--gegenprobe", str(gp)])
    ok(r2.returncode == 0 and r2.stdout.count("m.ANNOT_P2 = {7: 'T7'}") == 2 and "m.ANNOT_P2" not in r.stdout,
       "G2 --gegenprobe ergaenzt je Modul Zeilen vor dem Aufruf, ohne --gegenprobe nichts")
    ok("'phase3': {'input_csv': D / 'b3_clean.csv'" in r.stdout and "--phase 3 --kati-refs /daten/kati/Beispiel/B References.csv" in r.stdout,
       "G2 Topic-Qualitaet und Referenzueberlappung fuer alle drei Phasen")
    ok(not (w / "output_t1_ziel").exists(), "G2 trocken schreibt nichts")
    for name, argv, erwartet in (
            ("eingefrorenes Feld ohne Ziel", ["--feld", "quantum_bisher", "--trocken"], "--ziel"),
            ("Ziel im berichteten Lauf", ["--feld", "quantum_bisher", "--ziel", "output_neulauf_v2.5/neu", "--trocken"], "darf nicht"),
            ("Ziel ausserhalb", ["--feld", "beispiel", "--ziel", "/tmp/anderswo", "--trocken"], "im Pipelineordner"),
            ("Ziel im Repo-Ordner phasenschalter", ["--feld", "beispiel", "--ziel", "phasenschalter/x", "--trocken"], "darf nicht"),
            ("unbekannte Stufe", ["--feld", "beispiel", "--ziel", "output_t1_x", "--nur", "gibtesnicht", "--trocken"], "Unbekannte Stufe"),
            ("Daten ohne KATI-Ordner", ["--feld", "beispiel", "--ziel", "output_t1_x", "--nur", "daten", "--trocken"], "--kati"),
            ("echter Lauf ohne Laufkennung", ["--feld", "beispiel", "--kati", "/daten/kati", "--ziel", "output_t1_x"], "--lauf"),
            ("Laufkennung in falscher Form", ["--feld", "beispiel", "--kati", "/daten/kati", "--ziel", "output_t1_x",
                                              "--lauf", "lauf eins"], "--lauf")):
        r = lauf(w, tab, argv)
        ok(r.returncode != 0 and erwartet in (r.stdout + r.stderr), f"G3 verweigert: {name}")


def teil_g4(w):
    import pandas as pd
    sys.path.insert(0, str(HIER))
    import felder_lauf as fl
    import phasen
    F = phasen.lade(w / "beispiel_tabelle.json").feld("beispiel")
    zeilen = [{"Title": f'Titel "{i}", mit Komma', "Year": y, "Abstract": "a\nb" if i % 7 == 0 else "x"}
              for i, y in enumerate(["1989.0", "1990.0", "2004", "2005.0", "2014.0", "2015", "2026.0", "2027.0", "", "2010"])]
    src = w / "feld.csv"
    pd.DataFrame(zeilen).to_csv(src, index=False)
    erg = fl.teile_nach_jahr(src, F, w)
    ok(erg["je_phase"] == {"phase1": 2, "phase2": 3, "phase3": 2} and erg["ausserhalb_der_phasen"] == 3,
       f"G4 Zeilen je Phase und ausserhalb ({erg})")
    alle = pd.concat([pd.read_csv(w / f"b{i}.csv", dtype=str, keep_default_na=False) for i in (1, 2, 3)])
    orig = pd.read_csv(src, dtype=str, keep_default_na=False)
    behalten = orig[pd.to_numeric(orig["Year"], errors="coerce").between(1990, 2026)]
    ok(sorted(map(tuple, alle.values.tolist())) == sorted(map(tuple, behalten.values.tolist())),
       "G4 Text der Zeilen unveraendert (Anfuehrungszeichen, Kommas, Zeilenumbrueche)")


STUB = r'''
import json, sys
from pathlib import Path
BASE_DIR = Path("leer")
PARENT_DIR = Path("leer")
PHASES = {"1": {}, "2": {}}
def main():
    import config
    key = sys.argv[1]
    Path(PARENT_DIR / "stub.json").write_text(json.dumps({
        "argv": sys.argv, "base": str(BASE_DIR), "parent": str(PARENT_DIR), "phase": PHASES[key],
        "anzahl": len(PHASES), "config": [config.Y_MIN, config.Y_MAX, config.Y_CUTOFF, config.CURRENT_YEAR,
                                          config.REVIEW_ABSENCE_PRIOR]}))
    return 0
'''


def teil_g5(w, tab):
    (w / "t1_stub.py").write_text(STUB, encoding="utf-8")
    prog = ("import sys, json, os\nsys.path.insert(0, 'phasenschalter')\nimport felder_lauf as fl\n"
            "class A: feld='beispiel'; kati='/daten/kati'; ziel='output_t1_g5'; nur='saat'; ohne_schwer=False; trocken=False; lauf='W-20991231'\n"
            "ctx = fl.Ctx(A())\nctx.ziel.mkdir(parents=True, exist_ok=True)\n"
            "sp = fl.spec(ctx, 't1_stub', [3], vorher=f\"m.BASE_DIR = R\\nm.PARENT_DIR = D\\nm.PHASES = {fl.phasen_dict(ctx.F, 'daten_roh')!r}\\n\")\n"
            "fl.schritt(ctx, 'G5', 'Platzhalter', sp)\nprint(open(ctx.D / 'stub.json').read())\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    env.update({"V26_PHASENTABELLE": str(tab), "PYTHONDONTWRITEBYTECODE": "1"})
    r = subprocess.run([sys.executable, "-I", "-B", "-c", prog], cwd=w, env=env, capture_output=True, text=True)
    try:
        s = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        ok(False, "G5 Platzhalter lief nicht: " + (r.stdout + r.stderr)[-500:])
        return
    ok(s["argv"] == ["t1_stub.py", "3"] and s["anzahl"] == 3 and s["phase"] == {"data_csv": "b3.csv", "output_dir": "output_phase3",
       "label": "Phase 3", "year_min": 2015, "year_max": 2026}, f"G5 Phasen und Argumente im Skript wie gesetzt ({s})"[:240])
    ok(s["base"].endswith("output_t1_g5/prior") and s["parent"].endswith("output_t1_g5"), "G5 Pfade im Skript wie gesetzt")
    ok(s["config"] == [1990, 2026, 2026, 2026, "phase_share"], "G5 Jahresgrenzen des Feldes und Variante in config")
    herk = json.loads((w / "output_t1_g5" / "felder_lauf_herkunft.json").read_text(encoding="utf-8"))
    ok(herk["schritte"][-1]["schritt"] == "G5" and herk["schritte"][-1]["rueckgabe"] == 0, "G5 Schritt in der Herkunft vermerkt")


STUB_S18 = r'''
import json, os, sys
from pathlib import Path
a = sys.argv[1:]
basis = Path(a[a.index("--basis") + 1])
basis.mkdir(parents=True, exist_ok=True)
f = basis / "stub_s18.json"
alt = json.loads(f.read_text()) if f.exists() else {"aufrufe": 0}
f.write_text(json.dumps({"aufrufe": alt["aufrufe"] + 1, "argv": a, "cwd": os.getcwd(),
                         "v26": sorted(k for k in os.environ if k.startswith("V26_")), "isoliert": sys.flags.isolated}))
print("Platzhalter fuer schritt2_18.py")
sys.exit(int(os.environ.get("STUB_RC", "0")))
'''


def teil_g10(w, tab):
    (w / "phasenschalter" / "schritt2_18.py").write_text(STUB_S18, encoding="utf-8")

    def fl_lauf(ziel, extra_env=None):
        env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
        env.update({"V26_PHASENTABELLE": str(tab), "PYTHONDONTWRITEBYTECODE": "1", "V26_FREMD": "x", **(extra_env or {})})
        return subprocess.run([sys.executable, "-I", "-B", "phasenschalter/felder_lauf.py", "--feld", "beispiel", "--lauf",
                               "R-20991231", "--ziel", ziel, "--nur", "schritt2"], cwd=w, env=env, capture_output=True, text=True)

    r = fl_lauf("output_t1_g10")
    z = (w / "output_t1_g10").resolve()
    s = json.loads((z / "stub_s18.json").read_text()) if (z / "stub_s18.json").exists() else {}
    ok(r.returncode == 0 and s.get("argv") == ["alles", "--feld", "beispiel", "--lauf", "R-20991231", "--basis", str(z)]
       and s.get("v26") == ["V26_PHASENTABELLE"] and s.get("isoliert") == 1 and Path(s.get("cwd", "")) == w.resolve(),
       f"G10 schritt2_18.py alles mit Feld, Laufkennung und Ziel als Basis, isoliert, ohne fremde V26-Variablen ({s})"[:300])
    herk = json.loads((z / "felder_lauf_herkunft.json").read_text(encoding="utf-8")) if (z / "felder_lauf_herkunft.json").exists() else {}
    sch = (herk.get("schritte") or [{}])[-1]
    ok(sch.get("schritt") == "[prior] 2" and sch.get("rueckgabe") == 0 and sch.get("modul") == "phasenschalter/schritt2_18.py",
       "G10 Schritt in der Herkunft vermerkt")
    r = fl_lauf("output_t1_g10")
    s = json.loads((z / "stub_s18.json").read_text()) if (z / "stub_s18.json").exists() else {}
    ok(r.returncode == 0 and "schon erledigt" in r.stdout and s.get("aufrufe") == 1, "G10 Wiederaufnahme ohne zweiten Aufruf")
    r = fl_lauf("output_t1_g10b", {"STUB_RC": "3"})
    ok(r.returncode != 0 and "fehlgeschlagen" in (r.stdout + r.stderr), "G10 Abbruch, wenn schritt2_18.py scheitert")
    shutil.copy2(HIER / "schritt2_18.py", w / "phasenschalter" / "schritt2_18.py")


STUB_S18_SENS = r'''
import hashlib, json, os, sys
from pathlib import Path
a = sys.argv[1:]
basis = Path(a[a.index("--basis") + 1])
lauf = a[a.index("--lauf") + 1]
basis.mkdir(parents=True, exist_ok=True)
f = basis / "stub_s18.json"
alt = json.loads(f.read_text()) if f.exists() else {"aufrufe": []}
alt["aufrufe"].append(a)
f.write_text(json.dumps(alt))
rc = int(os.environ.get("STUB_RC", "0"))
if "--sensitivitaet" in a and rc == 0:
    for nr in (1, 2, 3):
        out = basis / "prior" / "v26" / lauf / f"phase{nr}" / "sensitivitaet"
        out.mkdir(parents=True, exist_ok=True)
        inhalt = {"sensitivity_parameter_alpha.csv": f"param,value\nreview_absence_alpha,{nr}\n",
                  "sensitivity_report.md": f"# Bericht Phase {nr}, Lauf {lauf}\n"}
        summen = {}
        for name, text in inhalt.items():
            (out / name).write_text(text, encoding="utf-8")
            summen[name] = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
        if os.environ.get("STUB_SENS_KAPUTT") == str(nr):
            (out / "sensitivity_parameter_alpha.csv").write_text("veraendert\n", encoding="utf-8")
        (out / "sensitivitaet_ergebnis.json").write_text(json.dumps(
            {"lauf": lauf, "phase": nr, "raster": "klein", "analysen": ["parameter_alpha"], "dateien": summen}))
print("Platzhalter fuer schritt2_18.py")
sys.exit(rc)
'''

STUB_S5C = r'''
import json, sys
from pathlib import Path
def main():
    a = sys.argv[1:]
    out = Path(a[a.index("--out-dir") + 1])
    out.mkdir(parents=True, exist_ok=True)
    (out / "sensitivity_hybrid_alpha.csv").write_text("alpha_hybrid\n0.6\n", encoding="utf-8")
    (out / "stub_s5c.json").write_text(json.dumps(a))
    return 0
'''


def teil_g11(w, tab):
    import hashlib
    b = ["--feld", "beispiel", "--kati", "/daten/kati", "--ziel", "output_t1_ziel", "--trocken"]
    wz = str((w / "output_t1_ziel").resolve())
    # Plan: Schalter an Schritt 2, Uebernahme aus demselben Lauf, Gewicht im Abgleich je Paar
    r = lauf(w, tab, b)
    ok(r.returncode == 0 and f"alles --feld beispiel --lauf <Laufkennung> --basis {wz} --sensitivitaet\n" in r.stdout,
       "G11 Plan: Steht die Stufe sensitivitaet an, ruft Schritt 2 den Schalter --sensitivitaet mit")
    ok(all(f"aufruf: m.uebernimm_sensitivitaet(R / 'v26' / '<Laufkennung>' / 'phase{n}' / 'sensitivitaet', "
           f"R / 'output_phase{n}')" in r.stdout for n in (1, 2, 3)),
       "G11 Plan: Uebernahme je Phase aus dem Lauf von Schritt 2 in den Ergebnisordner")
    ok(r.stdout.count("step05c_cross_phase_sensitivity --phase1-dir") == 2
       and f"--phase2-dir {wz}/prior/output_phase3 --out-dir {wz}/prior/output_paar_2_3" in r.stdout,
       "G11 Plan: Gewicht im Abgleich je Paar benachbarter Phasen (step05c)")
    r = lauf(w, tab, b + ["--nur", "schritt2,sensitivitaet", "--ohne-schwer"])
    ok(r.returncode == 0 and "--sensitivitaet" not in r.stdout and "ausgelassen (--ohne-schwer)" in r.stdout
       and "uebernimm_sensitivitaet" not in r.stdout and r.stdout.count("5c.") == 2,
       "G11 --ohne-schwer: Schritt 2 ohne den Schalter, keine Uebernahme je Phase, das Gewicht im Abgleich bleibt")
    r = lauf(w, tab, b + ["--nur", "ergebnis,efa"])
    ok(r.returncode == 0 and "sensitivitaet" not in r.stdout, "G11 ohne die Stufe im Aufruf kommt sie im Plan nicht vor")
    r = lauf(w, tab, b + ["--nur", "schritt2"])
    ok(r.returncode == 0 and "--sensitivitaet" not in r.stdout, "G11 Schritt 2 allein laeuft ohne den Schalter")
    # Nachrechnen in einem neuen Lauf
    r = lauf(w, tab, b + ["--nur", "sensitivitaet", "--lauf", "T-20991231", "--sens-lauf", "T-20991231-s",
                          "--sens-raster", "klein", "--sens-nur", "alpha,latenz"])
    ok(r.returncode == 0 and f"alles --feld beispiel --lauf T-20991231-s --basis {wz} --satzwerte-von T-20991231 "
       "--sensitivitaet --sens-raster klein --sens-nur alpha,latenz\n" in r.stdout
       and "m.uebernimm_sensitivitaet(R / 'v26' / 'T-20991231-s' / 'phase2' / 'sensitivitaet'" in r.stdout
       and "'T-20991231' / 'phase" not in r.stdout,
       "G11 --sens-lauf: neuer Lauf von Schritt 2 mit den Satzwerten des Laufs von --lauf, Raster und Auswahl gehen "
       "weiter, Uebernahme aus dem neuen Lauf")
    # Haken der Gegenprobe
    gp = w / "gegenprobe_sens.json"
    gp.write_text(json.dumps({"sensitivitaet": {"rechner": "_r.Rechner(R / {ausgabe}, D / {daten}, {jahr_min}, {jahr_max}, {nr})"},
                              "vorher": {"step05_sensitivity": "import _r\n"}}), encoding="utf-8")
    r = lauf(w, tab, b + ["--nur", "schritt2,sensitivitaet", "--gegenprobe", str(gp)])
    ok(r.returncode == 0 and "--sensitivitaet" not in r.stdout and "uebernimm_sensitivitaet" not in r.stdout
       and "aufruf: m.analysen(_r.Rechner(R / 'output_phase3', D / 'b3.csv', 2015, 2026, 3), R / 'output_phase3')" in r.stdout
       and r.stdout.count("vorher: import _r") == 3 and r.stdout.count("5c.") == 2,
       "G11 Gegenprobe: dieselben Analysen mit dem Rechner der Gegenprobe, ohne Schritt 2 und ohne Uebernahme")
    for auswahl, phasen_soll, paare_soll in (({"phasen": [2], "paare": False}, ["5.2"], 0),
                                             ({"phasen": [], "paare": True}, [], 2)):
        gp.write_text(json.dumps({"sensitivitaet": {"rechner": "_r.Rechner()", **auswahl}}), encoding="utf-8")
        r = lauf(w, tab, b + ["--nur", "sensitivitaet", "--gegenprobe", str(gp)])
        ist = [z.strip().split()[1] for z in r.stdout.splitlines() if z.startswith("  [prior] 5.")]
        ok(r.returncode == 0 and ist == phasen_soll and r.stdout.count("  [prior] 5c.") == paare_soll,
           f"G11 Gegenprobe verteilt Phasen und Paare auf getrennte Aufrufe ({auswahl}: {ist})")
    for name, argv, erwartet in (
            ("--sens-lauf zusammen mit der Stufe schritt2", ["--sens-lauf", "T-20991231-s"], "nicht zusammen"),
            ("--sens-lauf gleich --lauf", ["--nur", "sensitivitaet", "--lauf", "T-20991231", "--sens-lauf", "T-20991231"],
             "eigene Laufkennung"),
            ("--sens-lauf in falscher Form", ["--nur", "sensitivitaet", "--sens-lauf", "lauf zwei"], "eigene Laufkennung"),
            ("--sens-raster ohne die Stufe", ["--nur", "kreuz", "--sens-raster", "klein"], "nur zusammen mit der Stufe"),
            ("unbekanntes Raster", ["--nur", "sensitivitaet", "--sens-raster", "mittel"], "voll oder klein")):
        r = lauf(w, tab, b + argv)
        ok(r.returncode != 0 and erwartet in (r.stdout + r.stderr), f"G11 verweigert: {name}")

    # Laeufe mit Platzhaltern fuer schritt2_18.py und step05c
    (w / "phasenschalter" / "schritt2_18.py").write_text(STUB_S18_SENS, encoding="utf-8")
    (w / "step05c_cross_phase_sensitivity.py").write_text(STUB_S5C, encoding="utf-8")
    for f in ("ergebnis18.py", "indikatoren.py"):
        shutil.copy2(V26_ECHT / f, w / f)

    def fl_lauf(ziel, nur, extra=None, env=None):
        umg = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
        umg.update({"V26_PHASENTABELLE": str(tab), "PYTHONDONTWRITEBYTECODE": "1", **(env or {})})
        return subprocess.run([sys.executable, "-I", "-B", "phasenschalter/felder_lauf.py", "--feld", "beispiel", "--lauf",
                               "R-20991231", "--ziel", ziel, "--nur", nur] + (extra or []), cwd=w, env=umg,
                              capture_output=True, text=True)

    def summe(p):
        return hashlib.sha256(p.read_bytes()).hexdigest()

    r = fl_lauf("output_t1_g11", "schritt2,sensitivitaet")
    z = (w / "output_t1_g11").resolve()
    st = json.loads((z / "stub_s18.json").read_text()) if (z / "stub_s18.json").exists() else {"aufrufe": []}
    ok(r.returncode == 0 and st["aufrufe"] == [["alles", "--feld", "beispiel", "--lauf", "R-20991231", "--basis", str(z),
                                                "--sensitivitaet"]] and r.stdout.rstrip().endswith("FERTIG"),
       f"G11 Lauf: ein Aufruf von Schritt 2 mit dem Schalter ({st['aufrufe']})"[:260])
    gleich = all((z / "prior" / f"output_phase{n}" / name).is_file()
                 and summe(z / "prior" / f"output_phase{n}" / name)
                 == summe(z / "prior" / "v26" / "R-20991231" / f"phase{n}" / "sensitivitaet" / name)
                 for n in (1, 2, 3) for name in ("sensitivity_parameter_alpha.csv", "sensitivity_report.md",
                                                 "sensitivitaet_ergebnis.json"))
    ok(gleich and "3 Phasen" in r.stdout and r.stdout.count("2 Dateien der Sensitivitaet uebernommen") == 3,
       "G11 Lauf: Ausgaben der Sensitivitaet je Phase mit gleicher Pruefsumme im Ergebnisordner, dazu der Bericht des Teils")
    s5 = [json.loads((z / "prior" / o / "stub_s5c.json").read_text()) if (z / "prior" / o / "stub_s5c.json").exists() else None
          for o in ("output_paar_1_2", "output_paar_2_3")]
    ok(s5[0] == ["--phase1-dir", str(z / "prior" / "output_phase1"), "--phase2-dir", str(z / "prior" / "output_phase2"),
                 "--out-dir", str(z / "prior" / "output_paar_1_2")]
       and s5[1] is not None and s5[1][1].endswith("output_phase2") and s5[1][3].endswith("output_phase3"),
       "G11 Lauf: step05c je Paar mit den Ergebnisordnern beider Phasen und dem Ordner des Paars")
    herk = json.loads((z / "felder_lauf_herkunft.json").read_text(encoding="utf-8"))
    ok([x["schritt"] for x in herk["schritte"] if x["rueckgabe"] == 0]
       == ["[prior] 2", "[prior] 5.1", "[prior] 5.2", "[prior] 5.3", "[prior] 5c.12", "[prior] 5c.23"],
       "G11 Lauf: Schritte in der Herkunft vermerkt")
    # veraenderte Ausgabe einer Phase: nur diese Uebernahme scheitert
    r = fl_lauf("output_t1_g11b", "schritt2,sensitivitaet", env={"STUB_SENS_KAPUTT": "2"})
    zb = (w / "output_t1_g11b").resolve()
    ok(r.returncode == 1 and "GESCHEITERT [prior] 5.2" in r.stdout and "Pruefsumme weicht vom Bericht des Teils ab" in r.stdout
       and "FERTIG MIT GESCHEITERTEN SCHRITTEN: [prior] 5.2" in r.stdout
       and (zb / "prior" / "output_phase3" / "sensitivity_report.md").is_file()
       and not (zb / "prior" / "output_phase2" / "sensitivity_parameter_alpha.csv").exists(),
       "G11 veraenderte Ausgabe: die Uebernahme dieser Phase scheitert an der Pruefsumme, die uebrigen laufen weiter")
    # Schritt 2 lief ohne die Sensitivitaet: Hinweis auf das Nachrechnen
    r = fl_lauf("output_t1_g11c", "schritt2")
    r = fl_lauf("output_t1_g11c", "sensitivitaet")
    zc = (w / "output_t1_g11c").resolve()
    st = json.loads((zc / "stub_s18.json").read_text())
    ok(r.returncode == 1 and len(st["aufrufe"]) == 1 and "--sensitivitaet" not in st["aufrufe"][0]
       and r.stdout.count("--sens-lauf <neue Laufkennung>") == 3 and r.stdout.count("GESCHEITERT [prior] 5.") == 3,
       "G11 Schritt 2 ohne Sensitivitaet abgeschlossen: Uebernahme scheitert mit dem Hinweis auf --sens-lauf, kein "
       "zweiter Aufruf von Schritt 2")
    # ... und das Nachrechnen in einem neuen Lauf
    r = fl_lauf("output_t1_g11c", "sensitivitaet", ["--sens-lauf", "R-20991231-s", "--sens-raster", "klein", "--erneut"])
    st = json.loads((zc / "stub_s18.json").read_text())
    ok(r.returncode == 0 and st["aufrufe"][-1] == ["alles", "--feld", "beispiel", "--lauf", "R-20991231-s", "--basis", str(zc),
                                                   "--satzwerte-von", "R-20991231", "--sensitivitaet", "--sens-raster", "klein"]
       and (zc / "prior" / "output_phase1" / "sensitivity_report.md").read_text(encoding="utf-8").endswith("Lauf R-20991231-s\n"),
       f"G11 --sens-lauf: neuer Lauf mit --satzwerte-von, Uebernahme aus dem neuen Lauf ({st['aufrufe'][-1]})"[:300])
    r = fl_lauf("output_t1_g11c", "sensitivitaet", ["--sens-lauf", "R-20991231-s", "--sens-raster", "klein", "--erneut"])
    ok(r.returncode == 0 and len(json.loads((zc / "stub_s18.json").read_text())["aufrufe"]) == 2
       and "schon erledigt: [prior] 5 (R-20991231-s)" in r.stdout, "G11 --sens-lauf: der neue Lauf wird nicht ein zweites Mal aufgerufen")
    # der neue Lauf scheitert
    r = fl_lauf("output_t1_g11d", "sensitivitaet", ["--sens-lauf", "R-20991231-s"], env={"STUB_RC": "3"})
    zd = (w / "output_t1_g11d").resolve()
    ok(r.returncode == 1 and "GESCHEITERT [prior] 5 (R-20991231-s):" in r.stdout and "die Uebernahme je Phase entfaellt" in r.stdout
       and "uebernimm_sensitivitaet" not in r.stdout and (zd / "prior" / "output_paar_2_3" / "stub_s5c.json").is_file(),
       "G11 gescheiterter neuer Lauf: keine Uebernahme, das Gewicht im Abgleich laeuft trotzdem, Rueckgabe 1")
    shutil.copy2(HIER / "schritt2_18.py", w / "phasenschalter" / "schritt2_18.py")


def teil_g7(w, tab):
    (w / "eingabe.csv").write_text("a,b\n1,2\n", encoding="utf-8")
    prog = ("import sys, json\nsys.path.insert(0, 'phasenschalter')\nimport felder_lauf as fl\n"
            "class A: feld='beispiel'; kati=None; ziel='output_t1_g7'; nur='saat'; ohne_schwer=False; trocken=False; lauf='W-20991231'\n"
            "ctx = fl.Ctx(A())\nfl.protokolliere(ctx, 'eingabe.csv', 'Test', 2)\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    env.update({"V26_PHASENTABELLE": str(tab), "PYTHONDONTWRITEBYTECODE": "1"})
    r = subprocess.run([sys.executable, "-I", "-B", "-c", prog], cwd=w, env=env, capture_output=True, text=True)
    prot = w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    e = json.loads(prot.read_text(encoding="utf-8").splitlines()[-1]) if prot.exists() else {}
    ok(r.returncode == 0 and e.get("datei") == "eingabe.csv" and e.get("lauf") == "W-20991231" and e.get("feld") == "beispiel"
       and e.get("phase") == 2 and len(e.get("sha256", "")) == 64 and e.get("skript") == "phasenschalter/felder_lauf.py",
       f"G7 Lesezugriff im Zugriffsprotokoll mit Laufkennung, Feld, Phase und Pruefsumme ({e or r.stderr[-300:]})"[:240])


def teil_g8(w, tab):
    z, g = w / "output_t1_g8", w / "output_t1_g8_alt"
    dateien_z = {"a.csv": "x,y\n1,2.5\n", "einheiten/b.json": json.dumps({"pfad": str(z.resolve()) + "/einheiten/x.csv", "n": 3}),
                 "prior/output_phase1/c.csv": "topic,v\n0,0.5\n1,0.25\n", "prior/d.txt": "a\nb\nc\n",
                 "e.json": json.dumps({"k": {"x": 1, "y": [1, 2]}}), "nur_neu.csv": "a\n1\n",
                 "felder_lauf_herkunft.json": "{}", "logs/x.txt": "log\n"}
    dateien_g = {"a.csv": "x,y\n1,2.5\n", "einheiten/b.json": json.dumps({"pfad": str(g.resolve()) + "/einheiten/x.csv", "n": 3}),
                 "prior/output_phase1/c.csv": "topic,v\n0,0.5\n1,0.2500001\n", "prior/d.txt": "a\nB\nc\n",
                 "e.json": json.dumps({"k": {"x": 1, "y": [1, 3]}}), "nur_alt.csv": "a\n1\n", "herkunft.json": "{}",
                 "alter_lauf_herkunft.json": "{}", "einheiten/topic_zuordnung_phase1.csv": "a\n1\n", "logs/y.txt": "log\n"}
    for wurzel, dateien in ((z, dateien_z), (g, dateien_g)):
        for rel, inhalt in dateien.items():
            (wurzel / rel).parent.mkdir(parents=True, exist_ok=True)
            (wurzel / rel).write_text(inhalt, encoding="utf-8")
    argv = ["--feld", "beispiel", "--lauf", "W-20991231", "--ziel", "output_t1_g8", "--vergleich", "--gegen", "output_t1_g8_alt"]
    r = lauf(w, tab, argv)
    r = lauf(w, tab, argv)                     # zweimal: die Ergebnisdateien des ersten Vergleichs zaehlen nicht mit
    try:
        e = json.loads((z / "vergleich_gegen_output_t1_g8_alt.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        ok(False, "G8 kein Ergebnis: " + (r.stdout + r.stderr)[-400:])
        return
    ab = e["abweichend"]
    ok(r.returncode == 1 and "VERGLEICH NICHT BESTANDEN" in r.stdout and e["bestanden"] is False and e["bytegleich"] == 1
       and sorted(ab) == ["e.json", "einheiten/b.json", "prior/d.txt", "prior/output_phase1/c.csv"],
       f"G8 eine Datei bytegleich, vier abweichend, Urteil: nicht bestanden ({sorted(ab)}, rc {r.returncode})")
    ok(ab.get("einheiten/b.json", {}).get("gleich_bis_auf_ordnernamen") is True
       and ab.get("e.json", {}).get("gleich_bis_auf_ordnernamen") is False, "G8 Abweichung nur im Ordnernamen erkannt")
    c = ab.get("prior/output_phase1/c.csv", {})
    ok(abs(c.get("max_abweichung", 0) - 1e-7) < 1e-12 and c.get("textspalten_anders") == [] and c.get("spalten_gleich") is True,
       f"G8 CSV: groesste Abweichung beziffert ({c})")
    ok(ab.get("prior/d.txt", {}).get("zeilen_anders") == 1 and ab.get("e.json", {}).get("json_pfade_anders") == ["/k/y[1]"],
       "G8 TXT: eine Zeile verschieden; JSON: Pfad /k/y[1] ohne Werte")
    ok(e["ohne_gegenstueck"] == ["nur_neu.csv"] and e["nur_im_vergleichsordner"] == ["nur_alt.csv"]
       and e["aufzeichnungen_der_treiber"] == ["alter_lauf_herkunft.json", "einheiten/topic_zuordnung_phase1.csv",
                                               "felder_lauf_herkunft.json", "herkunft.json"],
       f"G8 Dateien nur in einem Lauf und Aufzeichnungen der Treiber getrennt ({e['ohne_gegenstueck']}, {e['nur_im_vergleichsordner']})")
    prot = w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    ein = [json.loads(x) for x in prot.read_text(encoding="utf-8").splitlines()] if prot.exists() else []
    ein = [x for x in ein if "dem Lauf in output_t1_g8_alt" in x.get("zweck", "")]
    ok(len(ein) == 10 and {x["datei"] for x in ein} == {"output_t1_g8_alt/" + r for r in
                                                       ("a.csv", "einheiten/b.json", "prior/output_phase1/c.csv", "prior/d.txt", "e.json")}
       and all(x["lauf"] == "W-20991231" and x["feld"] == "beispiel" for x in ein),
       f"G8 jede verglichene Datei des alten Laufs vorher im Zugriffsprotokoll ({len(ein)} Eintraege in zwei Laeufen)")
    z2, g2 = w / "output_t1_g8b", w / "output_t1_g8b_alt"
    for wurzel, extra in ((z2, "felder_lauf_herkunft.json"), (g2, "herkunft.json")):
        (wurzel / "prior").mkdir(parents=True, exist_ok=True)
        (wurzel / "prior" / "a.csv").write_text("x\n1\n", encoding="utf-8")
        (wurzel / extra).write_text("{}", encoding="utf-8")
    r = lauf(w, tab, ["--feld", "beispiel", "--lauf", "W-20991231", "--ziel", "output_t1_g8b", "--vergleich", "--gegen", "output_t1_g8b_alt"])
    ok(r.returncode == 0 and "VERGLEICH BESTANDEN" in r.stdout, "G8 gleiche Datenausgaben: bestanden, Aufzeichnungen der Treiber zaehlen nicht")
    r = lauf(w, tab, ["--feld", "beispiel", "--lauf", "W-20991231", "--ziel", "output_t1_g8b", "--vergleich", "--gegen", "output_fehlt"])
    ok(r.returncode != 0 and "--gegen muss" in (r.stdout + r.stderr), "G8 --gegen auf einen fehlenden Ordner verweigert")



def teil_g9(w, tab):
    r = lauf(w, tab, ["--feld", "beispiel", "--lauf", "W-20991231", "--kati", str(w / "kati_fehlt"), "--ziel", "output_t1_g9",
                      "--nur", "saat"])
    f = w / "output_t1_g9" / "felder_lauf_herkunft.json"
    u = json.loads(f.read_text(encoding="utf-8")).get("umgebung", [{}])[-1] if f.exists() else {}
    import platform
    ok(u.get("python") == platform.python_version() and u.get("system") == platform.platform()
       and set(u.get("pakete", {})) >= {"numpy", "pandas", "umap-learn", "hdbscan", "sentence-transformers", "torch"},
       f"G9 Herkunft mit Python, Betriebssystem und Paketversionen, auch wenn die Stufe danach scheitert (rc {r.returncode})")


STUB_ALT = r"""
import argparse, json, os, sys
from pathlib import Path


class Ctx:
    def __init__(self, z):
        self.z = z
        h = z / "herkunft.json"
        self.herkunft = json.loads(h.read_text(encoding="utf-8")) if h.exists() else {}

    def log(self, text=""):
        print(text)

    def speichern(self):
        (self.z / "herkunft.json").write_text(json.dumps(self.herkunft), encoding="utf-8")


def zuordnung_berichtet_neu(ctx):
    raise FileNotFoundError("output_phase1/model_results.pkl")


def main():
    ap = argparse.ArgumentParser()
    for k in ("--ziel", "--kati", "--nur", "--variante", "--bis-schritt"):
        ap.add_argument(k)
    ap.add_argument("--ohne-schwer", action="store_true")
    a = ap.parse_args()
    repo = Path(__file__).resolve().parent.parent
    prot = repo / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    with open(repo / "stub_aufrufe.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"argv": sys.argv[1:], "protokoll_zeilen": len(prot.read_text(encoding="utf-8").splitlines()),
                            "bytecode": os.environ.get("PYTHONDONTWRITEBYTECODE"), "cwd": os.getcwd(),
                            "pfad0": sys.path[0]}) + "\n")
    z = Path(a.ziel)
    z.mkdir(parents=True, exist_ok=True)
    ctx = Ctx(z)
    if a.nur == "daten":
        for roh, clean in DATEN.values():
            (z / roh).write_text("Title,Year\nA,2001\n", encoding="utf-8")
            (z / clean).write_text("Title,Year\nA,2001\n", encoding="utf-8")
    if a.nur == "einheiten":
        zuordnung_berichtet_neu(ctx)
    fremd = [x for x in os.environ.get("STUB_GEAENDERT", "").split(",") if x]
    ctx.herkunft.setdefault("waechter", []).append({"wann": a.nur, "entfernt": [], "neu": [],
                                                    "geaendert": ["repo/output_v26_explorativ/zugriffsprotokoll.jsonl"] + fremd})
    ctx.speichern()
    return int(os.environ.get("STUB_RC", "0"))


if __name__ == "__main__":
    sys.exit(main())
"""


def baum_alt(tmp):
    """Pipelineordner unter tmp/f3/v26 mit Phasendateien in tmp/f3, KATI-Ordnern in tmp/kati und einem Platzhalter fuer
    den alten Treiber, der DATEN und KATI_REFS aus dem echten neulauf_voll.py uebernimmt."""
    v = tmp / "f3" / "v26"
    for d in ("phasenschalter", "berichteter_lauf", "output_v26_explorativ", "output_phase1", "output_phase2"):
        (v / d).mkdir(parents=True, exist_ok=True)
    for f in ("phasen.py", "phasen.json", "felder_lauf.py", "alter_lauf.py"):
        shutil.copy2(HIER / f, v / "phasenschalter" / f)
    quelle = (V26_ECHT / "berichteter_lauf" / "neulauf_voll.py").read_text(encoding="utf-8")
    teile = [ast.get_source_segment(quelle, k) for k in ast.parse(quelle).body
             if isinstance(k, ast.Assign) and getattr(k.targets[0], "id", None) in ("DATEN", "KATI_REFS")]
    (v / "berichteter_lauf" / "neulauf_voll.py").write_text("\n".join(teile) + "\n" + STUB_ALT, encoding="utf-8")
    sys.path.insert(0, str(HIER))
    import phasen
    F = phasen.lade(HIER / "phasen.json").feld("quantum_bisher")
    for ph in F.phasen:
        k = tmp / "kati" / ph.kati_ordner
        k.mkdir(parents=True, exist_ok=True)
        for name in (ph.kati_refs, "Datensaetze.csv", ".DS_Store"):
            (k / name).write_text("x\n1\n", encoding="utf-8")
        for name in (ph.daten_roh, ph.daten_bereinigt):
            (tmp / "f3" / name).write_text("Title,Year\nA,2001\n", encoding="utf-8")
        (v / ph.ausgabe / "model_results.pkl").write_bytes(b"kein Pickle, wird nur gehasht")
    (v / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").write_text('{"alt": 1}\n{"alt": 2}\n', encoding="utf-8")
    return v, F


def lauf_alt(v, argv, extra=None):
    env = {k: val for k, val in os.environ.items() if not k.startswith(("V26_", "STUB_"))}
    env.update({"PYTHONDONTWRITEBYTECODE": "1", **(extra or {})})
    return subprocess.run([sys.executable, "-I", "-B", "phasenschalter/alter_lauf.py"] + argv, cwd=v, env=env,
                          capture_output=True, text=True)


def teil_h(tmp):
    v, F = baum_alt(tmp)
    kati = str(tmp / "kati")
    aufrufe = v / "stub_aufrufe.jsonl"
    prot = v / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    r = lauf_alt(v, ["--kati", kati, "--ziel", "output_t1_alt", "--trocken"])
    ok(r.returncode == 0 and "== daten: 8 Eingaben" in r.stdout and "== einheiten: 4 Eingaben" in r.stdout
       and "== schritt2: 2 Eingaben" in r.stdout and "--variante prior --ohne-schwer --nur saat,pipeline --bis-schritt 2.2" in r.stdout
       and not aufrufe.exists() and len(prot.read_text(encoding="utf-8").splitlines()) == 2,
       "H Plan: 8, 4 und 2 Eingaben, drei Aufrufe, nichts gerechnet und nichts protokolliert"
       + ("" if r.returncode == 0 else (r.stdout + r.stderr)[-400:]))
    for name, argv, text in (
            ("ohne Laufkennung", ["--kati", kati, "--ziel", "output_t1_alt"], "--lauf"),
            ("Ziel im berichteten Lauf", ["--lauf", "W-20991231", "--kati", kati, "--ziel", "output_neulauf_v2.5/x"], "Ziel darf nicht"),
            ("Ziel ausserhalb", ["--lauf", "W-20991231", "--kati", kati, "--ziel", str(tmp)], "Ziel muss im Pipelineordner"),
            ("unbekannte Stufe", ["--lauf", "W-20991231", "--kati", kati, "--ziel", "output_t1_alt", "--nur", "pipeline"], "Unbekannte Stufe")):
        r = lauf_alt(v, argv)
        ok(r.returncode != 0 and text in (r.stdout + r.stderr), f"H verweigert: {name}")
    r = lauf_alt(v, ["--lauf", "W-20991231", "--kati", kati, "--ziel", "output_t1_alt"])
    st = [json.loads(x) for x in aufrufe.read_text(encoding="utf-8").splitlines()] if aufrufe.exists() else []
    z = str((v / "output_t1_alt").resolve())
    basis = ["--ziel", z, "--kati", str(Path(kati).resolve()), "--variante", "prior", "--ohne-schwer"]
    ok(r.returncode == 0 and [x["argv"] for x in st] == [basis + ["--nur", "daten"], basis + ["--nur", "einheiten"],
                                                         basis + ["--nur", "saat,pipeline", "--bis-schritt", "2.2"]]
       and all(x["bytecode"] == "1" and Path(x["cwd"]).resolve() == v.resolve()
               and Path(x["pfad0"]).resolve() == (v / "berichteter_lauf").resolve() for x in st),
       "H drei Aufrufe des alten Treibers in fester Folge, im Pipelineordner, Suchpfad wie beim Start als Skript, ohne Bytecode"
       + ("" if r.returncode == 0 else (r.stdout + r.stderr)[-500:]))
    ok([x["protokoll_zeilen"] for x in st] == [10, 14, 16], f"H Eingaben vor jedem Aufruf im Zugriffsprotokoll ({[x['protokoll_zeilen'] for x in st]})")
    ein = [json.loads(x) for x in prot.read_text(encoding="utf-8").splitlines()[2:]]
    soll = set()
    for ph in F.phasen:
        soll |= {os.path.relpath(tmp / "kati" / ph.kati_ordner / n, v) for n in (ph.kati_refs, "Datensaetze.csv")}
        soll |= {"../" + ph.daten_roh, "../" + ph.daten_bereinigt,
                 "output_t1_alt/" + ph.daten_bereinigt, "output_t1_alt/" + ph.daten_roh}
    ok(len(ein) == 14 and {x["datei"] for x in ein} == soll and not any(".DS_Store" in x["datei"] for x in ein)
       and all(x["lauf"] == "W-20991231" and x["feld"] == "quantum_bisher" and x["skript"] == "phasenschalter/alter_lauf.py"
               and len(x["sha256"]) == 64 and x["phase"] in (1, 2) for x in ein),
       f"H 14 Eingaben mit Laufkennung, Feld, Phase und Pruefsumme, versteckte Dateien ausgenommen ({len(ein)})")
    ha = json.loads((v / "output_t1_alt" / "herkunft.json").read_text(encoding="utf-8"))
    ok(ha.get("zuordnung_berichtet_neu", {}).get("ausgelassen") is True and "nicht im Pipelineordner V2.6" in
       ha["zuordnung_berichtet_neu"].get("grund", ""), "H Zuordnung zum Lauf v2.5 ausgelassen und in der Herkunft des alten Treibers vermerkt")
    hk = json.loads((v / "output_t1_alt" / "alter_lauf_herkunft.json").read_text(encoding="utf-8"))
    ok([s["stufe"] for s in hk["stufen"]] == ["daten", "einheiten", "schritt2"]
       and all(s["rueckgabe"] == 0 and s["ausserhalb_geaendert"] == [] for s in hk["stufen"]) and len(hk["treiber_sha256"]) == 64,
       "H Herkunft: drei Stufen, Waechter meldet ausserhalb nur das Zugriffsprotokoll")
    r = lauf_alt(v, ["--lauf", "W-20991231", "--kati", kati, "--ziel", "output_t1_alt"])
    ok(r.returncode != 0 and "nicht leer" in (r.stdout + r.stderr), "H zweiter Lauf in dasselbe Ziel ohne --nur verweigert")
    n0 = len(aufrufe.read_text(encoding="utf-8").splitlines())
    r = lauf_alt(v, ["--lauf", "W-20991231", "--kati", kati, "--ziel", "output_t1_alt2"],
                 {"STUB_GEAENDERT": "repo/output_neulauf_v2.5/prior/output_phase1/indicators_16.csv"})
    ok(r.returncode != 0 and "Ausserhalb des Ziels geaendert nach der Stufe daten: repo/output_neulauf_v2.5" in (r.stdout + r.stderr)
       and len(aufrufe.read_text(encoding="utf-8").splitlines()) == n0 + 1, "H Waechter meldet eine fremde Datei: Abbruch nach der Stufe")
    r = lauf_alt(v, ["--lauf", "W-20991231", "--kati", kati, "--ziel", "output_t1_alt3"], {"STUB_RC": "1"})
    ok(r.returncode != 0 and "brach in der Stufe daten ab" in (r.stdout + r.stderr), "H Abbruch des alten Treibers wird weitergegeben")
    alt = (v / "berichteter_lauf" / "neulauf_voll.py").read_text(encoding="utf-8")
    (v / "berichteter_lauf" / "neulauf_voll.py").write_text(alt.replace("_clean.csv", "_bereinigt.csv", 1), encoding="utf-8")
    r = lauf_alt(v, ["--kati", kati, "--ziel", "output_t1_alt4", "--trocken"])
    ok(r.returncode != 0 and "weichen von der Tabelle ab" in (r.stdout + r.stderr), "H andere Phasendatei im alten Treiber: verweigert")


def teil_g6(w):
    def probe(skript, argv):
        env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
        # ohne -I wie im Treiber: die Pipeline-Skripte laden Nachbarmodule aus ihrem Ordner
        return subprocess.run([sys.executable, "-B", "-s", skript] + argv, cwd=w, env=env, capture_output=True, text=True)
    r = probe("step02b_run_with_kati.py", ["--phase", "3"])
    ok(r.returncode == 2 and "Pflicht" in r.stderr, "G6 step02b: Phase 3 ohne Pfade verweigert")
    r = probe("step02b_run_with_kati.py", ["--phase", "3", "--kati-refs", "x.csv", "--topics", "y.csv", "--out", "z.csv"])
    ok(r.returncode != 2 and "x.csv" in r.stderr + r.stdout, "G6 step02b: Phase 3 mit Pfaden angenommen (scheitert erst beim Lesen)")
    r = probe("step02b_run_with_kati.py", ["--phase", "0"])
    ok(r.returncode == 2, "G6 step02b: Phase 0 verweigert")
    r = probe("pruefe_reproduzierbarkeit.py", ["--phase", "3"])
    ok(r.returncode == 2 and "--dir und --out" in r.stderr, "G6 pruefe_reproduzierbarkeit: Phase 3 ohne Pfade verweigert")
    r = probe("pruefe_reproduzierbarkeit.py", ["--phase", "3", "--dir", "d", "--out", "o.json"])
    ok(r.returncode != 2, "G6 pruefe_reproduzierbarkeit: Phase 3 mit Pfaden angenommen (scheitert erst danach)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protokoll", default=None)
    a = ap.parse_args()
    teil_g1()
    with tempfile.TemporaryDirectory(prefix="t1_felder_") as tmp:
        w = Path(tmp)
        tab = baum(w)
        teil_g2_g3(w, tab)
        teil_g4(w)
        teil_g5(w, tab)
        teil_g6(w)
        teil_g7(w, tab)
        teil_g8(w, tab)
        teil_g9(w, tab)
        teil_g10(w, tab)
        teil_g11(w, tab)
    with tempfile.TemporaryDirectory(prefix="t1_alt_") as tmp:
        teil_h(Path(tmp))
    fehler = [t for b, t in ERGEBNIS if not b]
    text = "\n".join([f"T1 Treiber je Feld und Phase: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler"]
                     + [("ok     " if b else "FEHLER ") + t for b, t in ERGEBNIS]) + "\n"
    if a.protokoll:
        Path(a.protokoll).write_text(text, encoding="utf-8")
    print(text, end="")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
