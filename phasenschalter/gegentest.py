#!/usr/bin/env python3
"""Gegentest der V2.6-Batterie: alter gegen neuen Schalter am selben Tag (Fahrplan Rang 8, vor dem Commit von Stufe 1).

Die Wiedergabe (wiedergabe.py) rechnet die V2.6-Batterie ueber den neuen Schalter (Phasentabelle, Modus wiedergabe). Ihr
Vergleich mit den eingefrorenen Dateien vom Oktober scheitert seit dem Wechsel auf macOS 27.2.1 an Abweichungen auf Hoehe
der Rechengenauigkeit (V2.6-Protokoll, T2 vom 4.12.2026). Der Gegentest trennt Schalter und Umgebung: Er rechnet dieselben
Schritte am selben Tag auch mit dem alten Schalter (v26_entwicklung/phase.py vor dem Phasenschalter) in einer Schattenkopie
und vergleicht bytegenau.

Ablauf:
  1. Wiedergabe mit dem neuen Schalter: wiedergabe.py alles --lauf <Laufkennung>, Ausgaben in
     output_v26_wiedergabe/<Laufkennung>/ (ihr Vergleich mit Oktober ist hier nur Nebenergebnis).
  2. Schattenkopie output_gegentest_<Laufkennung>/baum/ als eigener Pipelineordner fuer den alten Schalter:
     v26_entwicklung/ mit dem urspruenglichen phase.py (Originale, 8e0e1d7d) und den uebrigen Skripten der Batterie,
     v26_zweitumsetzung/, config.py und step02_indicators.py; output_neulauf_v2.5 als Verweis auf den berichteten Lauf
     (nur gelesen); die Satzwerte des Modelllaufs als Kopien an den Orten, die der alte Schalter erwartet. Das Register
     der Phase 2 liegt in der Kopie (baum/output_v26_bestaetigung); das Register der Bestaetigung bleibt unberuehrt.
  3. Dieselben Schritte mit dem alten Schalter: Phase 1 im Entwicklungsmodus, Phase 2 mit eigenem Lauf in der Kopie
     (V26_GETAGGT=v2.6-frozen wie im Oktober): backtest_phase1.py repro, backtest_kandidaten.py cache, repro, k7 (nur
     Phase 1), auswertung_eo4_k3.py vermerke, eo4; dann entblinden.rechnen mit denselben Topicwerten wie die Wiedergabe.
     Ausgelassen werden dort nur Zusatz zur Offenheit, Monte-Carlo-Baender und EFA; sie gehen nicht in die drei
     Dateien der Zugehoerigkeiten ein (T1 zur Wiedergabe, Teil E).
  4. Entscheidend je Phase: backtest/referenz.csv, kandidaten/referenz.csv, kandidaten/eo4/referenz.csv,
     zugehoerigkeiten.csv, multiversum_dominant.csv und multiversum_varianten.csv bytegleich; dazu sind die eingefrorenen
     Ordner nach dem Lauf unveraendert (Groesse und Zeitstempel jeder Datei). Zur Information alle uebrigen Dateien der
     Schritte und ob die Skripte der Kopie denen der Bestaetigung vom Oktober gleichen (Register, nur gelesen).

Jede Eingabe steht vorher mit Laufkennung und Feld im Zugriffsprotokoll der explorativen Auswertungen: die der Wiedergabe
ueber phase.py, die des alten Schalters ueber diesen Gegentest (dieselben Dateien wie in der Wiedergabe).

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/gegentest.py --lauf W-20261204-G --original <Originale/v26_entwicklung/phase.py>
"""
import argparse
import hashlib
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
sys.path.insert(0, str(HIER))
import phasen  # noqa: E402
import wiedergabe as wg  # noqa: E402
import felder_lauf as fl  # noqa: E402

FELD = "quantum_bisher"
ORIGINAL_SHA = "8e0e1d7d80dda7cf"
PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
EINGEFROREN = ["output_neulauf_v2.5", "output_v26_entwicklung", "output_v26_bestaetigung", "output_v26_entblinden",
               "output_v26_zertifiziertheit", "output_v26_seeds"]
ENTSCHEIDEND = [("backtest", "referenz.csv"), ("kandidaten", "referenz.csv"), ("kandidaten", "eo4/referenz.csv"),
                ("entblinden", "zugehoerigkeiten.csv"), ("entblinden", "multiversum_dominant.csv"),
                ("entblinden", "multiversum_varianten.csv")]
TEILE = ("backtest", "kandidaten", "entblinden")
BATTERIE = ("backtest_phase1.py", "backtest_kandidaten.py", "auswertung_eo4_k3.py", "wiedergabe.py")
WURZEL_DATEIEN = ("config.py", "step02_indicators.py")
ZWECK_ALT = "Gegentest: Eingabe des alten Schalters in der Schattenkopie (dieselbe Datei wie in der Wiedergabe)"

# Laeuft im Ordner v26_entwicklung der Schattenkopie: Zugehoerigkeiten mit dem alten Schalter ueber entblinden.rechnen.
PROG_ALT = r'''
import importlib.util, json, sys
sys.path.insert(0, ".")
import optimismus_phase1 as opt
import entblinden as eb
s = importlib.util.spec_from_file_location("gegentest", %r)
gt = importlib.util.module_from_spec(s)
s.loader.exec_module(gt)
print(json.dumps({"out": str(gt.zugehoerigkeit_alt(opt, eb, opt.phs))}))
'''


class Abbruch(SystemExit):
    pass


def sha(p):
    return wg.sha(p)


def protokolliere(pfad, zweck, phase, lauf):
    """Vor dem Lesen: Eintrag ins Zugriffsprotokoll der explorativen Auswertungen (Format wie zugriff.lies)."""
    p = Path(pfad).resolve()
    e = {"zeit_utc": fl.jetzt(), "datei": os.path.relpath(p, V26.resolve()), "groesse": p.stat().st_size, "sha256": sha(p),
         "zweck": zweck, "skript": "phasenschalter/gegentest.py", "phase": phase, "lauf": lauf, "feld": FELD}
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with open(PROTOKOLL, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


def zugehoerigkeit_alt(opt, eb, phs):
    """Die drei Dateien der Zugehoerigkeiten mit dem urspruenglichen entblinden.rechnen und denselben Topicwerten wie
    die Wiedergabe (teil_zugehoerigkeit). Die Freigabe prueft wie im Oktober die Pruefsumme der Einheiten."""
    import numpy as np
    import pandas as pd
    labels = opt.bk.lade_labels()
    tids = sorted(set(labels[labels >= 0].tolist()))
    pkl = phs.lies(opt.bt.REF / "model_results.pkl", "Pruefsumme der Einheiten (Freigabe wie in entblinden.rechnen)")
    D = {"tids": tids, "n": pd.Series(labels[labels >= 0]).value_counts().reindex(tids), "ref": opt.tabelle("referenz"),
         "quellen": {"model_results.pkl": sha(pkl)[:16]}}
    opt.lade_daten = lambda: D
    eb.ses_offenheit = lambda D: pd.DataFrame({"EO_SES_MITTEL": np.nan}, index=pd.Index(D["tids"]))
    eb.mc_baender = lambda X, g, b: (pd.DataFrame(index=X.index), {})
    eb.efa_bericht = lambda X: {"kmo": 0, "n_kaiser": 0, "n_parallel": 0, "n_parallel_p95": 0}
    eb.rechnen(0.0)
    return eb.OUT


def ordner_alt(Z, ph, teil):
    """Ausgabeordner des alten Schalters: Phase im Entwicklungsmodus unter den Ordnern der Entwicklung, sonst unter der
    Wurzel der Bestaetigung in der Kopie (wie phase.ordner)."""
    if ph.modus_original == "entwicklung":
        return Z / {"backtest": f"output_v26_entwicklung/backtest_{ph.p}", "kandidaten": f"output_v26_entwicklung/kandidaten_{ph.p}",
                    "entblinden": f"output_v26_entblinden/{ph.p}"}[teil]
    return Z / "output_v26_bestaetigung" / ph.p / teil


def zert_ziel(Z, ph):
    return (Z / "output_v26_zertifiziertheit" / ph.p) if ph.modus_original == "entwicklung" else \
        (Z / "output_v26_bestaetigung" / ph.p / "zertifiziertheit")


def skriptsummen(wurzel):
    """Wie phase.skript_pruefsummen im alten Schalter: v26_entwicklung und v26_zweitumsetzung."""
    aus = {}
    for ordnername in ("v26_entwicklung", "v26_zweitumsetzung"):
        d = wurzel / ordnername
        if d.is_dir():
            for f in sorted(d.glob("*.py")):
                aus[f"{ordnername}/{f.name}"] = sha(f)
    return aus


def baue_schatten(Z, original, F, lauf):
    if Z.exists():
        raise Abbruch(f"Schattenkopie besteht schon: {Z}")
    (Z / "v26_entwicklung").mkdir(parents=True)
    for f in sorted((V26 / "v26_entwicklung").glob("*.py")):
        if f.name != "phase.py":
            shutil.copy2(f, Z / "v26_entwicklung" / f.name)
    shutil.copy2(original, Z / "v26_entwicklung" / "phase.py")
    if (V26 / "v26_zweitumsetzung").is_dir():
        (Z / "v26_zweitumsetzung").mkdir()
        for f in sorted((V26 / "v26_zweitumsetzung").glob("*.py")):
            shutil.copy2(f, Z / "v26_zweitumsetzung" / f.name)
    for name in WURZEL_DATEIEN:
        shutil.copy2(V26 / name, Z / name)
    os.symlink(V26 / "output_neulauf_v2.5", Z / "output_neulauf_v2.5")
    for ph in F.phasen:
        quelle, ziel = V26 / ph.eingefroren["zertifiziertheit"], zert_ziel(Z, ph)
        ziel.mkdir(parents=True, exist_ok=True)
        for d in wg.ZERT_DATEIEN:
            name = d.format(p=ph.p)
            protokolliere(quelle / name, "Gegentest: Satzwerte des Modelllaufs als Kopie in die Schattenkopie", ph.nr, lauf)
            shutil.copy2(quelle / name, ziel / name)
            if sha(quelle / name) != sha(ziel / name):
                raise Abbruch(f"Kopie weicht ab: {name}")
    return skriptsummen(Z)


def skripte_wie_bestaetigung(summen, lauf):
    """Gleichen die Skripte der Kopie denen beim Start der Bestaetigung vom Oktober? (Register nur gelesen)"""
    f = V26 / "output_v26_bestaetigung" / "lauf.json"
    if not f.exists():
        return {"register": None}
    protokolliere(f, "Gegentest: Pruefsummen der Skripte im Register der Bestaetigung (nur gelesen)", None, lauf)
    alt = json.loads(f.read_text(encoding="utf-8"))["laeufe"][0].get("skripte_sha256", {})
    anders = sorted(k for k in set(alt) | set(summen) if alt.get(k) != summen.get(k))
    return {"gleich": not anders, "abweichend": anders}


def eingaben_neu(lauf):
    """Die Eingaben, die die Batterie in der Wiedergabe dieses Laufs gelesen hat (Zugriffsprotokoll, je Datei und Phase)."""
    aus = {}
    for z in PROTOKOLL.read_text(encoding="utf-8").splitlines():
        e = json.loads(z)
        if e.get("lauf") == lauf and e.get("skript") in BATTERIE:
            aus.setdefault((e["datei"], e.get("phase")), e)
    return sorted(aus, key=lambda k: (k[1] or 0, k[0]))


def stand():
    """Groesse und Zeitstempel jeder Datei der eingefrorenen Ordner (ohne die Dateien zu lesen)."""
    res = {}
    for name in EINGEFROREN:
        d = V26 / name
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    st = p.stat()
                    res[str(p.relative_to(V26))] = [st.st_size, st.st_mtime_ns]
    return res


def umgebung_alt(nr):
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    env.update({"V26_PHASE": str(nr), "V26_GETAGGT": "v2.6-frozen", "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1",
                "MPLBACKEND": "Agg"})
    return env


def phs_alt(Z, nr, code):
    prog = "import json, sys\nsys.path.insert(0, 'v26_entwicklung')\nimport phase as phs\n" + code
    r = subprocess.run([sys.executable, "-I", "-B", "-c", prog], cwd=Z, env=umgebung_alt(nr), capture_output=True, text=True)
    if r.returncode != 0:
        raise Abbruch(f"Alter Schalter, Phase {nr}: {(r.stdout + r.stderr)[-800:]}")
    return r.stdout


def vergleich(W, Z, F):
    erg, bestanden = {}, True
    for ph in F.phasen:
        e = {"entscheidend": {}, "uebrige": {"bytegleich": 0, "abweichend": [], "nur_neu": [], "nur_alt": []}}
        for teil, rel in ENTSCHEIDEND:
            a, b = W / ph.p / teil / rel, ordner_alt(Z, ph, teil) / rel
            if not (a.is_file() and b.is_file()):
                e["entscheidend"][f"{teil}/{rel}"] = {"vorhanden": [a.is_file(), b.is_file()], "bytegleich": False}
            else:
                sa, sb = sha(a), sha(b)
                z = {"neu": sa[:16], "alt": sb[:16], "bytegleich": sa == sb}
                if sa != sb:
                    z["abweichung"] = wg._abweichung(a, b)
                e["entscheidend"][f"{teil}/{rel}"] = z
            bestanden = bestanden and e["entscheidend"][f"{teil}/{rel}"]["bytegleich"]
        for teil in TEILE:
            A, B = W / ph.p / teil, ordner_alt(Z, ph, teil)
            ra = {str(p.relative_to(A)) for p in A.rglob("*") if p.is_file()} if A.is_dir() else set()
            rb = {str(p.relative_to(B)) for p in B.rglob("*") if p.is_file()} if B.is_dir() else set()
            u = e["uebrige"]
            for rel in sorted(ra & rb):
                if (teil, rel) in ENTSCHEIDEND:
                    continue
                if sha(A / rel) == sha(B / rel):
                    u["bytegleich"] += 1
                else:
                    u["abweichend"].append(f"{teil}/{rel}")
            u["nur_neu"] += [f"{teil}/{r}" for r in sorted(ra - rb)]
            u["nur_alt"] += [f"{teil}/{r}" for r in sorted(rb - ra)]
        erg[ph.p] = e
    return erg, bestanden


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lauf", required=True)
    ap.add_argument("--original", required=True, help="v26_entwicklung/phase.py vor dem Phasenschalter (Originale)")
    a = ap.parse_args()
    lauf = a.lauf.strip()
    if not re.fullmatch(r"W-\d{8}(-[A-Za-z0-9]+)?", lauf):
        raise Abbruch("--lauf in der Form W-JJJJMMTT-<Zusatz> (Laufkennung aus dem V2.6-Protokoll)")
    original = Path(a.original).expanduser().resolve()
    if not original.is_file() or sha(original)[:16] != ORIGINAL_SHA:
        raise Abbruch(f"--original ist nicht das urspruengliche phase.py ({ORIGINAL_SHA})")
    F = phasen.lade().feld(FELD)
    G, W = V26 / f"output_gegentest_{lauf}", V26 / "output_v26_wiedergabe" / lauf
    if G.exists() or W.exists():
        raise Abbruch(f"Laufkennung {lauf} ist schon vergeben; eine neue waehlen und vorher im V2.6-Protokoll eintragen")
    Z = G / "baum"
    G.mkdir(parents=True)
    (G / "logs").mkdir()
    t0 = time.time()

    def log(text):
        print(text, flush=True)
        with open(G / "gegentest.log", "a", encoding="utf-8") as f:
            f.write(f"{fl.jetzt()} {text}\n")

    erg = {"lauf": lauf, "feld": FELD, "start_utc": fl.jetzt(), "umgebung": fl.umgebung_erfassen(),
           "original_phase_py": sha(original)[:16], "schritte": {}}
    vorher = stand()
    log(f"Gegentest {lauf}: {len(vorher)} Dateien in den eingefrorenen Ordnern erfasst (Groesse und Zeitstempel)")

    log("1. Wiedergabe mit dem neuen Schalter")
    r = subprocess.run([sys.executable, "-I", "-B", str(HIER / "wiedergabe.py"), "alles", "--lauf", lauf], cwd=V26,
                       capture_output=True, text=True)
    (G / "logs" / "wiedergabe.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    if not (W / "wiedergabe_ergebnis.json").exists():
        raise Abbruch("Die Wiedergabe lief nicht durch; Protokoll in " + str(G / "logs" / "wiedergabe.log"))
    erg["schritte"]["wiedergabe"] = {"rueckgabe": r.returncode, "sekunden": round(time.time() - t0, 1)}

    log("2. Schattenkopie mit dem alten Schalter")
    summen = baue_schatten(Z, original, F, lauf)
    erg["skripte_kopie"] = {k: v[:16] for k, v in summen.items()}
    erg["skripte_wie_bestaetigung"] = skripte_wie_bestaetigung(summen, lauf)

    log("3. Dieselben Schritte mit dem alten Schalter")
    eing = eingaben_neu(lauf)
    if not eing:
        raise Abbruch("Im Zugriffsprotokoll stehen keine Eingaben der Wiedergabe zu dieser Laufkennung")
    for datei, nr in eing:
        protokolliere(V26 / datei, ZWECK_ALT, nr, lauf)
    erg["eingaben_alter_schalter"] = len(eing)
    for ph in F.phasen:
        env = umgebung_alt(ph.nr)
        if ph.modus_original != "entwicklung":
            phs_alt(Z, ph.nr, f"print(json.dumps(phs.starte_lauf({('Gegentest ' + lauf)!r})))")
        for name, argv in wg.schritte(ph):
            if argv is None or name == "zugehoerigkeit":
                continue
            t1 = time.time()
            r = wg.py(env, argv, Z / "v26_entwicklung")
            (G / "logs" / f"{ph.p}_{name}.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
            erg["schritte"][f"{ph.p}_{name}"] = {"rueckgabe": r.returncode, "sekunden": round(time.time() - t1, 1)}
            if r.returncode != 0:
                raise Abbruch(f"Alter Schalter, Phase {ph.nr}, {name}: Rueckgabe {r.returncode}; Protokoll in {G / 'logs'}")
            log(f"   Phase {ph.nr}: {name} fertig")
        t1 = time.time()
        r = wg.py(env, ["-c", PROG_ALT % str(Path(__file__).resolve())], Z / "v26_entwicklung")
        (G / "logs" / f"{ph.p}_zugehoerigkeit.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
        erg["schritte"][f"{ph.p}_zugehoerigkeit"] = {"rueckgabe": r.returncode, "sekunden": round(time.time() - t1, 1)}
        if r.returncode != 0:
            raise Abbruch(f"Alter Schalter, Phase {ph.nr}, Zugehoerigkeiten: Rueckgabe {r.returncode}; Protokoll in {G / 'logs'}")
        if ph.modus_original != "entwicklung":
            phs_alt(Z, ph.nr, f"print(json.dumps(phs.schliesse_lauf({{'gegentest': {lauf!r}}})))")
        log(f"   Phase {ph.nr}: Zugehoerigkeiten fertig")

    log("4. Vergleich")
    nachher = stand()
    geaendert = sorted(k for k in set(vorher) | set(nachher) if vorher.get(k) != nachher.get(k))
    erg["eingefrorene_ordner"] = {"dateien": len(vorher), "unveraendert": not geaendert, "geaendert": geaendert[:50]}
    erg["phasen"], gleich = vergleich(W / FELD, Z, F)
    erg["bestanden"] = bool(gleich and not geaendert)
    erg["ende_utc"] = fl.jetzt()
    (G / "gegentest_ergebnis.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    for p, e in erg["phasen"].items():
        for k, z in e["entscheidend"].items():
            log(f"   {p} {k}: {'bytegleich' if z['bytegleich'] else 'ABWEICHEND ' + json.dumps(z.get('abweichung', z))}")
        u = e["uebrige"]
        log(f"   {p} uebrige Dateien: {u['bytegleich']} bytegleich, {len(u['abweichend'])} abweichend, "
            f"{len(u['nur_neu'])} nur neu, {len(u['nur_alt'])} nur alt")
    log(f"   eingefrorene Ordner {'unveraendert' if not geaendert else 'GEAENDERT: ' + ', '.join(geaendert[:5])}")
    log("GEGENTEST BESTANDEN" if erg["bestanden"] else "GEGENTEST NICHT BESTANDEN")
    return 0 if erg["bestanden"] else 1


if __name__ == "__main__":
    sys.exit(main())
