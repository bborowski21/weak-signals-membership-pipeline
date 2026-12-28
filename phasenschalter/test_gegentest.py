#!/usr/bin/env python3
"""T1 zum Gegentest (gegentest.py): synthetisch, liest keine Daten des Projekts, schreibt nur in einen temporaeren Ordner.

  K1  Schattenkopie: urspruengliches phase.py, uebrige Skripte der Batterie, v26_zweitumsetzung, config.py und
      step02_indicators.py; output_neulauf_v2.5 als Verweis; Satzwerte als Kopien an den Orten des alten Schalters, jede
      Kopie vorher im Zugriffsprotokoll; zweiter Bau verweigert.
  K2  Skripte der Kopie gegen das Register der Bestaetigung: gleich erkannt, Abweichung benannt.
  K3  Alter Schalter in der Kopie: Phase 1 im Entwicklungsmodus mit Ausgaben in der Kopie und Eingaben ueber den Verweis;
      Phase 2 mit eigenem Lauf im Register der Kopie, das Register des Pipelineordners bleibt unveraendert.
  K4  Eingaben der Wiedergabe aus dem Zugriffsprotokoll: nur diese Laufkennung, nur die Skripte der Batterie, ohne
      Doppel.
  K5  Stand der eingefrorenen Ordner: eine geaenderte Datei wird erkannt.
  K6  Vergleich: entscheidende Dateien bytegleich, Abweichung beziffert, uebrige Dateien und Dateien nur einer Seite.
  K7  Zugehoerigkeiten mit dem alten Schalter (entblinden.rechnen) bytegleich mit dem kurzen Weg der Wiedergabe, an
      synthetischen Topicwerten im Entwicklungsmodus der Kopie.
  K8  Aufruf: Laufkennung in falscher Form, falsches phase.py und vergebene Laufkennung verweigert.

Aufruf (im Pipelineordner, braucht numpy, pandas, scipy, scikit-learn):
  python3 -I -B phasenschalter/test_gegentest.py [--skripte <V2.6-Skripte>] [--original <phase.py von V2.6>] [--protokoll D]
"""
import argparse
import hashlib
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
LAUF = "W-20991231-G"


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def baue_baum(w, skripte, original):
    (w / "v26_entwicklung").mkdir(parents=True)
    for f in Path(skripte).glob("*.py"):
        if f.name != "phase.py":
            shutil.copy2(f, w / "v26_entwicklung" / f.name)
    shutil.copy2(V26_ECHT / "v26_entwicklung" / "phase.py", w / "v26_entwicklung" / "phase.py")
    (w / "v26_zweitumsetzung").mkdir()
    (w / "v26_zweitumsetzung" / "zweit.py").write_text("X = 1\n", encoding="utf-8")
    (w / "phasenschalter").mkdir()
    for f in ("phasen.py", "phasen.json", "wiedergabe.py", "felder_lauf.py", "gegentest.py"):
        shutil.copy2(HIER / f, w / "phasenschalter" / f)
    for f in ("config.py", "step02_indicators.py"):
        shutil.copy2(V26_ECHT / f, w / f)
    for nr, roh in ((1, "wos_qc_phase1_2000_2015.csv"), (2, "wos_qc_phase2_2016_2025.csv")):
        d = w / "output_neulauf_v2.5" / "prior" / f"output_phase{nr}"
        d.mkdir(parents=True)
        (d / "model_results.pkl").write_bytes(b"keine Einheiten, nur fuer die Pruefsumme %d" % nr)
        (w / "output_neulauf_v2.5" / roh).write_text("Title,Year\nA,2001\n", encoding="utf-8")
    for rel, p in (("output_v26_zertifiziertheit/phase1", "phase1"), ("output_v26_bestaetigung/phase2/zertifiziertheit", "phase2")):
        (w / rel).mkdir(parents=True)
        for name in ("werte.npy", "saetze_meta.npz", f"zertifiziertheit_{p}.json"):
            (w / rel / name).write_text(f"{p} {name}", encoding="utf-8")
    (w / "output_v26_entwicklung" / "backtest_phase1").mkdir(parents=True)
    (w / "output_v26_entwicklung" / "backtest_phase1" / "referenz.csv").write_text("t,a\n0,1\n", encoding="utf-8")
    summen = {f"v26_entwicklung/{f.name}": sha(f) for f in sorted((w / "v26_entwicklung").glob("*.py")) if f.name != "phase.py"}
    summen["v26_entwicklung/phase.py"] = sha(original)
    summen["v26_zweitumsetzung/zweit.py"] = sha(w / "v26_zweitumsetzung" / "zweit.py")
    (w / "output_v26_bestaetigung" / "lauf.json").write_text(json.dumps({"phase": 2, "laeufe": [{"skripte_sha256": summen}]}),
                                                           encoding="utf-8")
    (w / "output_v26_explorativ").mkdir()
    ein = [{"lauf": LAUF, "skript": "backtest_phase1.py", "phase": 1, "datei": "output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv"},
           {"lauf": LAUF, "skript": "backtest_kandidaten.py", "phase": 1, "datei": "output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv"},
           {"lauf": LAUF, "skript": "wiedergabe.py", "phase": 2, "datei": "output_neulauf_v2.5/prior/output_phase2/model_results.pkl"},
           {"lauf": LAUF, "skript": "phasenschalter/wiedergabe.py", "phase": 2, "datei": "output_v26_bestaetigung/phase2/zertifiziertheit/werte.npy"},
           {"lauf": "W-20991231", "skript": "backtest_phase1.py", "phase": 1, "datei": "output_neulauf_v2.5/prior/output_phase1/model_results.pkl"}]
    (w / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ein), encoding="utf-8")


def lauf(w, code, env=None, ohne_isolierung=False, cwd=None):
    umg = {k: v for k, v in os.environ.items() if not k.startswith(("V26_", "PYTHON"))}
    umg.update({"PYTHONDONTWRITEBYTECODE": "1", **(env or {})})
    cmd = [sys.executable, "-B"] + ([] if ohne_isolierung else ["-I"]) + ["-c", code]
    return subprocess.run(cmd, cwd=cwd or w, env=umg, capture_output=True, text=True)


KOPF = "import json, sys\nsys.path.insert(0, 'phasenschalter')\nimport gegentest as gt, phasen\nfrom pathlib import Path\n"


def teil_k1_k2(w, original):
    code = KOPF + (f"F = phasen.lade().feld('quantum_bisher')\nZ = gt.V26 / 'output_gegentest_{LAUF}' / 'baum'\n"
                   f"s = gt.baue_schatten(Z, Path({str(original)!r}), F, {LAUF!r})\n"
                   f"print(json.dumps(gt.skripte_wie_bestaetigung(s, {LAUF!r})))\n")
    r = lauf(w, code)
    Z = w / f"output_gegentest_{LAUF}" / "baum"
    try:
        wie = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        ok(False, "K1 Schattenkopie nicht gebaut: " + (r.stdout + r.stderr)[-500:])
        return
    uebrige = all(sha(Z / "v26_entwicklung" / f.name) == sha(f) for f in (w / "v26_entwicklung").glob("*.py") if f.name != "phase.py")
    ok(sha(Z / "v26_entwicklung" / "phase.py") == sha(original) and uebrige and (Z / "v26_zweitumsetzung" / "zweit.py").exists()
       and (Z / "config.py").exists() and (Z / "step02_indicators.py").exists(),
       "K1 Kopie mit urspruenglichem phase.py, uebrigen Skripten, v26_zweitumsetzung, config.py und step02_indicators.py")
    ok((Z / "output_neulauf_v2.5").is_symlink() and (Z / "output_neulauf_v2.5").resolve() == (w / "output_neulauf_v2.5").resolve(),
       "K1 output_neulauf_v2.5 als Verweis auf den berichteten Lauf")
    kopien = [Z / "output_v26_zertifiziertheit/phase1/werte.npy", Z / "output_v26_zertifiziertheit/phase1/zertifiziertheit_phase1.json",
              Z / "output_v26_bestaetigung/phase2/zertifiziertheit/saetze_meta.npz",
              Z / "output_v26_bestaetigung/phase2/zertifiziertheit/zertifiziertheit_phase2.json"]
    prot = [json.loads(x) for x in (w / "output_v26_explorativ/zugriffsprotokoll.jsonl").read_text(encoding="utf-8").splitlines()]
    gt_ein = [e for e in prot if e.get("skript") == "phasenschalter/gegentest.py"]
    ok(all(k.is_file() and not k.is_symlink() for k in kopien)
       and len([e for e in gt_ein if "Satzwerte" in e["zweck"]]) == 6 and all(e["lauf"] == LAUF for e in gt_ein),
       f"K1 Satzwerte als Kopien an den Orten des alten Schalters, sechs Lesezugriffe vorher im Protokoll ({len(gt_ein)})")
    r2 = lauf(w, code)
    ok(r2.returncode != 0 and "besteht schon" in (r2.stdout + r2.stderr), "K1 zweiter Bau in dieselbe Kopie verweigert")
    ok(wie == {"gleich": True, "abweichend": []}, f"K2 Skripte der Kopie gleich denen im Register der Bestaetigung ({wie})")
    reg = json.loads((w / "output_v26_bestaetigung/lauf.json").read_text(encoding="utf-8"))
    reg["laeufe"][0]["skripte_sha256"]["v26_entwicklung/phase.py"] = "0" * 64
    (w / "output_v26_bestaetigung/lauf.json").write_text(json.dumps(reg), encoding="utf-8")
    r = lauf(w, KOPF + f"print(json.dumps(gt.skripte_wie_bestaetigung(gt.skriptsummen(gt.V26 / 'output_gegentest_{LAUF}' / 'baum'), {LAUF!r})))\n")
    wie = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else {}
    ok(wie == {"gleich": False, "abweichend": ["v26_entwicklung/phase.py"]}, f"K2 abweichendes Skript benannt ({wie})")


def teil_k3(w):
    Z = w / f"output_gegentest_{LAUF}" / "baum"
    reg_vorher = sha(w / "output_v26_bestaetigung/lauf.json")
    code1 = ("import json, sys\nsys.path.insert(0, 'v26_entwicklung')\nimport phase as phs\n"
             "print(json.dumps([str(phs.V26), phs.ENTWICKLUNG, str(phs.DATA.resolve()), str(phs.ordner('output_v26_entwicklung/backtest_phase1', 'backtest')), phs.K7, phs.RARE_N]))\n")
    env1 = {"V26_PHASE": "1", "V26_GETAGGT": "v2.6-frozen"}
    r = lauf(w, code1, env1, cwd=Z)
    try:
        v26, entw, data, aus, k7, rare = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError, ValueError):
        ok(False, "K3 alter Schalter Phase 1: " + (r.stdout + r.stderr)[-400:])
        return
    ok(Path(v26) == Z and entw is True and k7 is True and rare == 30
       and Path(data) == (w / "output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv").resolve()
       and Path(aus) == Z / "output_v26_entwicklung/backtest_phase1",
       "K3 Phase 1 im Entwicklungsmodus der Kopie: Ausgaben in der Kopie, Eingaben ueber den Verweis, K7 und Rarefaktion wie im Oktober")
    code2 = KOPF + (f"Z = gt.V26 / 'output_gegentest_{LAUF}' / 'baum'\n"
                    "print(gt.phs_alt(Z, 2, \"print(json.dumps(phs.starte_lauf('Gegentest T1')))\").strip().splitlines()[-1])\n"
                    "print(gt.phs_alt(Z, 2, \"print(json.dumps([str(phs.REGISTER), str(phs.ordner('x', 'backtest'))]))\").strip().splitlines()[-1])\n")
    r = lauf(w, code2)
    try:
        reg, aus2 = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError, ValueError):
        ok(False, "K3 alter Schalter Phase 2: " + (r.stdout + r.stderr)[-400:])
        return
    ok(Path(reg) == Z / "output_v26_bestaetigung" and Path(aus2) == Z / "output_v26_bestaetigung/phase2/backtest"
       and (Z / "output_v26_bestaetigung/lauf.json").exists() and sha(w / "output_v26_bestaetigung/lauf.json") == reg_vorher,
       "K3 Phase 2 mit eigenem Lauf im Register der Kopie; Register des Pipelineordners unveraendert")


def teil_k4_k5(w):
    r = lauf(w, KOPF + f"print(json.dumps(gt.eingaben_neu({LAUF!r})))\n")
    e = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else None
    ok(e == [["output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv", 1], ["output_neulauf_v2.5/prior/output_phase2/model_results.pkl", 2]],
       f"K4 Eingaben der Wiedergabe: nur diese Laufkennung, nur Skripte der Batterie, ohne Doppel ({e})")
    code = KOPF + ("a = gt.stand()\nf = gt.V26 / 'output_v26_entwicklung/backtest_phase1/referenz.csv'\n"
                   "f.write_text('t,a\\n0,2\\n', encoding='utf-8')\nb = gt.stand()\n"
                   "print(json.dumps([len(a), sorted(k for k in a if a[k] != b.get(k))]))\n")
    r = lauf(w, code)
    n, anders = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else (0, None)
    ok(n >= 10 and anders == ["output_v26_entwicklung/backtest_phase1/referenz.csv"], f"K5 geaenderte Datei erkannt ({n}, {anders})")


def teil_k6(w):
    W = w / "k6_neu" / "quantum_bisher"
    Z = w / "k6_alt"
    dateien = {"backtest/referenz.csv": "t,a\n0,1\n", "kandidaten/referenz.csv": "t,b\n0,2\n", "kandidaten/eo4/referenz.csv": "t,c\n0,3\n",
               "entblinden/zugehoerigkeiten.csv": "topic,m\n0,0.5\n", "entblinden/multiversum_dominant.csv": "topic,d\n0,1\n",
               "entblinden/multiversum_varianten.csv": "v,a\n1,2\n", "kandidaten/_cache/meta.json": "{}"}
    alt_ort = {"backtest": "output_v26_entwicklung/backtest_phase1", "kandidaten": "output_v26_entwicklung/kandidaten_phase1",
               "entblinden": "output_v26_entblinden/phase1"}
    for p in ("phase1", "phase2"):
        for rel, inhalt in dateien.items():
            teil, rest = rel.split("/", 1)
            for ziel in (W / p / rel, (Z / alt_ort[teil] / rest) if p == "phase1" else (Z / "output_v26_bestaetigung" / p / rel)):
                ziel.parent.mkdir(parents=True, exist_ok=True)
                ziel.write_text(inhalt, encoding="utf-8")
    (Z / "output_v26_entblinden/phase1/bericht.json").write_text("{}", encoding="utf-8")
    code = KOPF + (f"F = phasen.lade().feld('quantum_bisher')\n"
                   f"e, b = gt.vergleich(Path({str(W)!r}), Path({str(Z)!r}), F)\nprint(json.dumps([e, b]))\n")
    r = lauf(w, code)
    e, b = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else ({}, None)
    ok(b is True and all(z["bytegleich"] for p in e.values() for z in p["entscheidend"].values()) and len(e.get("phase1", {}).get("entscheidend", {})) == 6
       and e["phase1"]["uebrige"]["nur_alt"] == ["entblinden/bericht.json"] and e["phase2"]["uebrige"]["bytegleich"] == 1,
       "K6 sechs entscheidende Dateien je Phase bytegleich, Zusatzdatei des alten Wegs nur zur Information" + ("" if b is not None else r.stderr[-300:]))
    (Z / "output_v26_bestaetigung/phase2/entblinden/zugehoerigkeiten.csv").write_text("topic,m\n0,0.5000001\n", encoding="utf-8")
    (Z / "output_v26_bestaetigung/phase2/kandidaten/_cache/meta.json").write_text('{"x": 1}', encoding="utf-8")
    r = lauf(w, code, ohne_isolierung=True)
    e, b = json.loads(r.stdout.strip().splitlines()[-1]) if r.returncode == 0 else ({}, None)
    z = e.get("phase2", {}).get("entscheidend", {}).get("entblinden/zugehoerigkeiten.csv", {})
    ok(b is False and z.get("bytegleich") is False and abs(z.get("abweichung", {}).get("max_abweichung", 0) - 1e-7) < 1e-12
       and e["phase2"]["uebrige"]["abweichend"] == ["kandidaten/_cache/meta.json"],
       f"K6 Abweichung erkannt und beziffert, uebrige abweichende Datei benannt ({z.get('abweichung')})")


PROBE_K7 = r'''
import importlib.util, json, shutil, sys
sys.path.insert(0, ".")
import numpy as np, pandas as pd
import optimismus_phase1 as opt, entblinden as eb
s = importlib.util.spec_from_file_location("gegentest", GT)
gt = importlib.util.module_from_spec(s)
s.loader.exec_module(gt)
phs = opt.phs
rng = np.random.default_rng(5)
tids = list(range(60))
labels = np.concatenate([np.repeat(tids, rng.integers(25, 400, len(tids))), -np.ones(50, dtype=int)])
spalten = sorted(set(eb.FASSUNG.values()))
ref = pd.DataFrame(rng.normal(size=(len(tids), len(spalten))), index=tids, columns=spalten)
ref.iloc[3, 2] = np.nan
ref[eb.FASSUNG["PE2"]] = ref[eb.FASSUNG["PE2"]] * 0.001
opt.bk.lade_labels = lambda: labels
opt.tabelle = lambda name: ref
v25 = pd.DataFrame(rng.uniform(size=(len(tids), 4)), index=pd.Index(tids, name="topic"), columns=eb.KONFIG)
v25.to_csv(opt.bt.REF / "signal_memberships.csv")
out = gt.zugehoerigkeit_alt(opt, eb, phs)
a = out.parent / "alter_weg"
shutil.move(str(out), str(a))
D = {"tids": tids, "n": pd.Series(labels[labels >= 0]).value_counts().reindex(tids), "ref": ref}
gt.wg.zugehoerigkeiten_schreiben(D, opt, eb, phs)
erg = {n: (a / n).read_bytes() == (eb.OUT / n).read_bytes() for n in gt.wg.VERGLEICH_ENTBLINDEN}
erg["ort"] = str(out)
print(json.dumps(erg))
'''


def teil_k7(w):
    Z = w / f"output_gegentest_{LAUF}" / "baum"
    code = "GT = %r\n" % str(w / "phasenschalter" / "gegentest.py") + PROBE_K7
    r = lauf(w, code, {"V26_PHASE": "1", "V26_GETAGGT": "v2.6-frozen", "PYTHONHASHSEED": "0"}, ohne_isolierung=True,
             cwd=Z / "v26_entwicklung")
    try:
        erg = json.loads(r.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError):
        ok(False, "K7 Probe lief nicht: " + (r.stdout + r.stderr)[-600:])
        return
    for name in ("zugehoerigkeiten.csv", "multiversum_dominant.csv", "multiversum_varianten.csv"):
        ok(erg.get(name) is True, f"K7 {name}: alter Schalter mit entblinden.rechnen bytegleich mit dem kurzen Weg")
    ok(Path(erg.get("ort", "")) == Z / "output_v26_entblinden/phase1", "K7 Ausgabe des alten Schalters in der Kopie")


def teil_k8(w, original):
    falsch = w / "falsch_phase.py"
    falsch.write_text("# anders\n", encoding="utf-8")
    for name, argv, text in (("Laufkennung in falscher Form", ["--lauf", "G-1", "--original", str(original)], "--lauf"),
                             ("falsches phase.py", ["--lauf", "W-20991231-X", "--original", str(falsch)], "urspruengliche"),
                             ("vergebene Laufkennung", ["--lauf", LAUF, "--original", str(original)], "schon vergeben")):
        r = subprocess.run([sys.executable, "-I", "-B", "phasenschalter/gegentest.py"] + argv, cwd=w, capture_output=True,
                           text=True, env={k: v for k, v in os.environ.items() if not k.startswith(("V26_", "PYTHON"))})
        ok(r.returncode != 0 and text in (r.stdout + r.stderr), f"K8 verweigert: {name}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skripte", default=str(HIER.parent / "v26_entwicklung"))
    ap.add_argument("--original", default=str(HIER / "pruefung" / "phase_v26.py"))
    ap.add_argument("--protokoll", default=None)
    a = ap.parse_args()
    original = Path(a.original).resolve()
    with tempfile.TemporaryDirectory(prefix="t1_gegentest_") as tmp:
        w = Path(tmp).resolve()  # wie phase.py (V26 aufgeloest); auf dem Mac liegt der Temp-Ordner hinter /var -> /private/var
        baue_baum(w, a.skripte, original)
        teil_k1_k2(w, original)
        teil_k3(w)
        teil_k4_k5(w)
        teil_k6(w)
        teil_k7(w)
        teil_k8(w, original)
    fehler = [t for b, t in ERGEBNIS if not b]
    text = "\n".join([f"T1 Gegentest: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler"]
                     + [("ok     " if b else "FEHLER ") + t for b, t in ERGEBNIS]) + "\n"
    if a.protokoll:
        Path(a.protokoll).write_text(text, encoding="utf-8")
    print(text, end="")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
