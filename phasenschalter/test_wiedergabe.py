#!/usr/bin/env python3
"""T1 zur Wiedergabe (Fahrplan Rang 8): synthetisch, liest keine Daten des Projekts, schreibt nur in einen temporaeren Ordner.

  E  Der kurze Weg zu den Zugehoerigkeiten (wiedergabe.zugehoerigkeiten_schreiben) ergibt dieselben drei Dateien wie
     entblinden.rechnen (bytegleich), an synthetischen Topicwerten mit fehlenden Werten; im Modus test verweigert.
  F  Ablauf: plan (K7 nur in der Phase mit urspruenglichem Modus Entwicklung), start (fehlende eingefrorene Dateien,
     zweiter Start), Uebernahme der Satzwerte, vergleich (bytegleich bestanden, Abweichung erkannt und beziffert, Lauf
     danach geschlossen); jede gelesene eingefrorene Datei steht vorher mit Laufkennung, Feld und Phase im
     Zugriffsprotokoll der explorativen Auswertungen.

Aufruf (im Pipelineordner, braucht numpy, pandas, scipy, scikit-learn):
  python3 -I -B phasenschalter/test_wiedergabe.py [--skripte <Ordner mit den V2.6-Skripten>] [--protokoll D]
"""
import argparse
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


def baue_baum(w, skripte):
    (w / "v26_entwicklung").mkdir(parents=True)
    for f in Path(skripte).glob("*.py"):
        if f.name != "phase.py":
            shutil.copy2(f, w / "v26_entwicklung" / f.name)
    shutil.copy2(V26_ECHT / "v26_entwicklung" / "phase.py", w / "v26_entwicklung" / "phase.py")
    (w / "phasenschalter").mkdir()
    for f in ("phasen.py", "phasen.json", "wiedergabe.py"):
        shutil.copy2(HIER / f, w / "phasenschalter" / f)
    for f in ("config.py", "step02_indicators.py"):
        shutil.copy2(V26_ECHT / f, w / f)
    t = json.loads((HIER / "phasen.json").read_text(encoding="utf-8"))
    t["felder"]["beispiel"] = {
        "beschreibung": "synthetisch", "synthetisch": True, "wurzel": "output_beispiel", "variante": "prior",
        "jahre_feld": {"y_min": 1990, "y_max": 2026, "y_cutoff": 2026, "current_year": 2026},
        "kati": {"art": "je_feld", "ordner": "Beispiel", "tag": "B", "refs": "B References.csv"},
        "phasen": [{"nr": 1, "jahre": [1990, 2004], "daten_roh": "b1.csv", "daten_bereinigt": "b1c.csv",
                    "ausgabe": "output_phase1", "v26": {"neu_ab": 1993, "kohorte_ab": 2000}},
                   {"nr": 2, "jahre": [2005, 2026], "daten_roh": "b2.csv", "daten_bereinigt": "b2c.csv",
                    "ausgabe": "output_phase2", "v26": {"neu_ab": 2008, "kohorte_ab": 2022, "modus_original": "entwicklung"}}],
        "paare": [{"von": 1, "nach": 2, "ausgabe": "output_paar"}]}
    (w / "beispiel_tabelle.json").write_text(json.dumps(t, ensure_ascii=False, indent=1), encoding="utf-8")


PROBE_E = r'''
import json, os, shutil, sys
sys.path.insert(0, "v26_entwicklung"); sys.path.insert(0, "phasenschalter")
import numpy as np, pandas as pd
import optimismus_phase1 as opt, entblinden as eb, wiedergabe as wg
phs = opt.phs
phs.starte_lauf()
rng = np.random.default_rng(5)
tids = list(range(60))
n = pd.Series(rng.integers(25, 400, len(tids)), index=tids)
spalten = sorted(set(eb.FASSUNG.values()))
ref = pd.DataFrame(rng.normal(size=(len(tids), len(spalten))), index=tids, columns=spalten)
ref.iloc[3, 2] = np.nan
ref.iloc[7, 5] = np.nan
ref[eb.FASSUNG["PE2"]] = ref[eb.FASSUNG["PE2"]] * 0.001          # eine Fassung ohne Streuung ueber 0,01
D = {"tids": tids, "n": n, "ref": ref, "quellen": {}}
v25 = pd.DataFrame(rng.uniform(size=(len(tids), 4)), index=pd.Index(tids, name="topic"), columns=eb.KONFIG)
f = phs.REF / "signal_memberships.csv"
f.parent.mkdir(parents=True, exist_ok=True)
v25.to_csv(f)
opt.lade_daten = lambda: D
eb.ses_offenheit = lambda D: pd.DataFrame({"EO_SES_MITTEL": np.nan}, index=pd.Index(tids))
eb.mc_baender = lambda X, g, b: (pd.DataFrame(index=X.index), {})
eb.efa_bericht = lambda X: {"kmo": 0, "n_kaiser": 0, "n_parallel": 0, "n_parallel_p95": 0}
eb.rechnen(0.0)
a = eb.OUT.parent / "entblinden_rechnen"
shutil.move(str(eb.OUT), str(a))
wg.zugehoerigkeiten_schreiben(D, opt, eb, phs)
erg = {}
for name in wg.VERGLEICH_ENTBLINDEN:
    erg[name] = (a / name).read_bytes() == (eb.OUT / name).read_bytes()
z = pd.read_csv(eb.OUT / "zugehoerigkeiten.csv", index_col=0)
erg["zeilen"] = int(len(z)); erg["ersetzt"] = int(z.filter(like="ersetzt_").values.sum())
erg["spalten"] = list(z.columns)[:3] + list(z.columns)[-4:]
try:
    wg.teil_zugehoerigkeit()
    erg["test_verweigert"] = False
except SystemExit as e:
    erg["test_verweigert"] = "nur im Modus wiedergabe" in str(e)
print(json.dumps(erg))
'''


def lauf(w, env, argv, code=None):
    umg = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    umg.update(env)
    umg["PYTHONDONTWRITEBYTECODE"] = "1"
    # Die Probe E laedt die V2.6-Kette (pandas, scipy, scikit-learn): ohne -I, damit auch Pakete im Benutzerverzeichnis
    # der Linux-Umgebung sichtbar sind; PYTHON*-Variablen der aufrufenden Umgebung werden vorher entfernt.
    for k in [k for k in umg if k.startswith("PYTHON") and k != "PYTHONDONTWRITEBYTECODE"]:
        umg.pop(k)
    cmd = [sys.executable, "-B"] + (["-c", code] if code else argv)
    return subprocess.run(cmd, cwd=w, env=umg, capture_output=True, text=True)


def teil_e(w):
    env = {"V26_FELD": "beispiel", "V26_MODUS": "test", "V26_PHASENTABELLE": str(w / "beispiel_tabelle.json"),
           "V26_AUSGABE": "output_t1_e", "V26_PHASE": "2"}
    r = lauf(w, env, None, PROBE_E)
    try:
        erg = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        ok(False, "E Probe lief nicht: " + (r.stdout + r.stderr)[-600:])
        return
    for name in ("zugehoerigkeiten.csv", "multiversum_dominant.csv", "multiversum_varianten.csv"):
        ok(erg.get(name) is True, f"E {name}: kurzer Weg bytegleich mit entblinden.rechnen")
    ok(erg.get("zeilen") == 60 and erg.get("ersetzt") == 2, f"E 60 Topics, zwei fehlende Werte durch den Median ersetzt ({erg})")
    ok(erg.get("spalten") == ["n", "wert_EO1", "wert_EO2", "dominant", "dominant_v25", "gewechselt", "stabil_im_multiversum"],
       f"E Spalten wie in entblinden ({erg.get('spalten')})")
    ok(erg.get("test_verweigert") is True, "E _zugehoerigkeit im Modus test verweigert")


def teil_f(w):
    env = {}
    r = lauf(w, env, ["phasenschalter/wiedergabe.py", "plan", "--lauf", "W-20261204"])
    ok(r.returncode == 0 and r.stdout.count("bk_k7") == 1 and "Phase 1 (2000-2015), urspruenglicher Modus entwicklung" in r.stdout
       and '"feld": "quantum_bisher"' in r.stdout, "F plan: K7 nur in Phase 1, Beschreibung mit Feld quantum_bisher"
       + ("" if r.returncode == 0 else (r.stdout + r.stderr)[-400:]))
    r = lauf(w, env, ["phasenschalter/wiedergabe.py", "start", "--lauf", "W-20261204"])
    ok(r.returncode != 0 and "Eingefrorene Datei fehlt" in (r.stdout + r.stderr), "F start ohne eingefrorene Dateien verweigert")
    sys.path.insert(0, str(w / "phasenschalter"))
    import phasen
    F = phasen.lade(w / "phasenschalter" / "phasen.json").feld("quantum_bisher")
    for ph in F.phasen:
        z = w / ph.eingefroren["zugehoerigkeiten"]
        z.parent.mkdir(parents=True, exist_ok=True)
        z.write_text("topic,n,m_ws\n0,30,0.5\n1,40,0.25\n", encoding="utf-8")
        for name in ("multiversum_dominant.csv", "multiversum_varianten.csv"):
            (z.parent / name).write_text("topic,a\n0,1\n", encoding="utf-8")
        zd = w / ph.eingefroren["zertifiziertheit"]
        zd.mkdir(parents=True, exist_ok=True)
        for name in ("werte.npy", "saetze_meta.npz", f"zertifiziertheit_{ph.p}.json"):
            (zd / name).write_text("x", encoding="utf-8")
    r = lauf(w, env, ["phasenschalter/wiedergabe.py", "start", "--lauf", "W-20261204"])
    ok(r.returncode == 0 and (w / "output_v26_wiedergabe/W-20261204/lauf.json").exists(), "F start legt das Register an"
       + ("" if r.returncode == 0 else (r.stdout + r.stderr)[-400:]))
    r = lauf(w, env, ["phasenschalter/wiedergabe.py", "start", "--lauf", "W-20261204"])
    ok(r.returncode != 0 and "schon vergeben" in (r.stdout + r.stderr), "F zweiter start mit derselben Laufkennung verweigert")
    code = ("import sys\nsys.path.insert(0, 'phasenschalter')\nimport wiedergabe as wg, phasen\n"
            "F = phasen.lade().feld('quantum_bisher')\nfor ph in F.phasen:\n    wg.zert_kopie(F, ph, 'W-20261204')\n")
    r = lauf(w, env, None, code)
    kopiert = all((w / "output_v26_wiedergabe/W-20261204/quantum_bisher" / ph.p / "zertifiziertheit" / d.format(p=ph.p)).exists()
                  for ph in F.phasen for d in ("werte.npy", "saetze_meta.npz", "zertifiziertheit_{p}.json"))
    ok(r.returncode == 0 and kopiert, "F Satzwerte beider Phasen in die Wiedergabe uebernommen"
       + ("" if r.returncode == 0 else (r.stdout + r.stderr)[-400:]))
    # Ausgaben wie nach den Schritten: Phase 1 bytegleich, Phase 2 mit einer Abweichung
    import importlib.util
    spec = importlib.util.spec_from_file_location("wg", w / "phasenschalter" / "wiedergabe.py")
    for ph in F.phasen:
        d = w / "output_v26_wiedergabe/W-20261204/quantum_bisher" / ph.p
        (d / "entblinden").mkdir(parents=True, exist_ok=True)
        quelle = (w / ph.eingefroren["zugehoerigkeiten"]).parent
        for name in ("zugehoerigkeiten.csv", "multiversum_dominant.csv", "multiversum_varianten.csv"):
            shutil.copy2(quelle / name, d / "entblinden" / name)
        if ph.nr == 2:
            (d / "entblinden" / "zugehoerigkeiten.csv").write_text("topic,n,m_ws\n0,30,0.5\n1,40,0.2500001\n", encoding="utf-8")
        namen = ["bt_repro", "bk_cache", "bk_repro"] + (["bk_k7"] if ph.modus_original == "entwicklung" else []) + \
                ["zert_kopie", "ak_vermerke", "ak_eo4", "zugehoerigkeit"]
        (d / "schritte.json").write_text(json.dumps({x: {"fertig_utc": "t", "sekunden": 1.0} for x in namen}), encoding="utf-8")
    r = lauf(w, env, ["phasenschalter/wiedergabe.py", "vergleich", "--lauf", "W-20261204"])
    try:
        erg = json.loads((w / "output_v26_wiedergabe/W-20261204/wiedergabe_ergebnis.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        ok(False, "F vergleich schrieb kein Ergebnis: " + (r.stdout + r.stderr)[-500:])
        return
    p2 = erg["phasen"]["phase2"]["dateien"]["zugehoerigkeiten.csv"]
    ok(r.returncode == 1 and erg["phasen"]["phase1"]["bestanden"] and not erg["phasen"]["phase2"]["bestanden"]
       and not erg["bestanden"], "F vergleich: Phase 1 bestanden, Phase 2 nicht, Gesamtergebnis nicht bestanden")
    ok(abs(p2.get("abweichung", {}).get("max_abweichung", 0) - 1e-7) < 1e-12,
       f"F vergleich beziffert die Abweichung ({p2.get('abweichung')})")
    reg = json.loads((w / "output_v26_wiedergabe/W-20261204/lauf.json").read_text(encoding="utf-8"))
    ok(bool(reg["laeufe"][-1].get("abgeschlossen_utc")) and reg["laeufe"][-1]["ergebnis"]["bestanden"] is False,
       "F Lauf nach dem Vergleich geschlossen, Ergebnis im Register")
    prot = w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    ein = [json.loads(z) for z in prot.read_text(encoding="utf-8").splitlines()] if prot.exists() else []
    ein = [e for e in ein if e.get("skript") == "phasenschalter/wiedergabe.py"]
    for art, zweck, namen, wurzel in (
            ("Satzwerte", "Satzwerte", ("werte.npy", "saetze_meta.npz", "zertifiziertheit_{p}.json"), "zertifiziertheit"),
            ("Vergleich", "Vergleich", ("zugehoerigkeiten.csv", "multiversum_dominant.csv", "multiversum_varianten.csv"), None)):
        ist = [e for e in ein if e.get("zweck", "").startswith(zweck)]
        soll = sorted(os.path.relpath((w / (ph.eingefroren["zertifiziertheit"] if wurzel else
                                             str(Path(ph.eingefroren["zugehoerigkeiten"]).parent))).resolve() / n.format(p=ph.p),
                                      w.resolve()) for ph in F.phasen for n in namen)
        ok(sorted(e["datei"] for e in ist) == soll
           and all(e.get("lauf") == "W-20261204" and e.get("feld") == "quantum_bisher" and len(e.get("sha256", "")) == 64
                   for e in ist) and sorted({e.get("phase") for e in ist}) == [1, 2],
           f"F {art}: jede eingefrorene Datei vorher im Zugriffsprotokoll mit Laufkennung, Feld und Phase ({len(ist)} Eintraege)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skripte", default=str(HIER.parent / "v26_entwicklung"), help="Ordner mit den V2.6-Skripten (ohne phase.py wird die neue genommen)")
    ap.add_argument("--protokoll", default=None)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="t1_wiedergabe_") as tmp:
        w = Path(tmp)
        baue_baum(w, a.skripte)
        teil_e(w)
        teil_f(w)
    fehler = [t for b, t in ERGEBNIS if not b]
    text = "\n".join([f"T1 Wiedergabe: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler"]
                     + [("ok     " if b else "FEHLER ") + t for b, t in ERGEBNIS]) + "\n"
    if a.protokoll:
        Path(a.protokoll).write_text(text, encoding="utf-8")
    print(text, end="")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
