#!/usr/bin/env python3
"""T1 der ganzen Kette mit vier Phasen und mit einer Phase (Pruefbericht vom 21.12.2026, Nr. 35): erfundene Felder aus beispiel.py,
Platzhalter fuer die Sprachmodelle, sonst der echte Code vom Export bis zu den Datendateien des Supplements. Schreibt nur in einen
temporaeren Ordner und liest keine Daten des Projekts.

  C1  Beide Felder laufen ohne gescheiterten Schritt durch
  C2  Je Phase: Topics der Einheitenbildung, 18 Indikatoren, fuenf Dimensionen, vier Zugehoerigkeiten; Zugehoerigkeiten zwischen 0 und 1,
      Margin gleich der Differenz der zwei hoechsten; die Phasen teilen die Publikationen ohne Rest
  C3  Vier Phasen: drei Paare mit Abgleich und Uebergaengen; eine Phase: keines (mit --voll sagt es der Treiber)
  C4  Abbildungen je Phase, keine leere Datei; mit --voll je Paar der Satz fuer das Manuskript, kein Text ueber dem Rand
  C5  Supplement: alle Phasen, jede Zeile gehoert zu einem Topic ihrer Phase
  C6  Zweiter Aufruf: nichts rechnet neu
  C7  Zugriffsprotokoll: nur die erfundenen Dateien; der Pipelineordner selbst bleibt unveraendert
  C8  Nur mit --voll: Robustheit und Sensitivitaet, je Feld einmal

Aufruf (im Pipelineordner, braucht umap-learn, hdbscan, scikit-learn, factor_analyzer, matplotlib, seaborn, Pillow):
  python3 -I -B phasenschalter/test_kette.py [--voll]       ohne --voll rund vier Minuten, mit --voll rund eine Viertelstunde
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
V27 = HIER.parent
sys.path.insert(0, str(HIER))
import beispiel  # noqa: E402

VOLL = "--voll" in sys.argv
KURZ = "daten,einheiten,saat,schritt2,ergebnis,efa,validierung,abbildungen,kreuz,supplement"   # manuskript braucht robustheit
ERGEBNIS = []


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text, flush=True)
    return bool(bed)


def summen(ordner):
    return {str(f.relative_to(ordner)): hashlib.sha256(f.read_bytes()).hexdigest() for f in sorted(ordner.rglob("*"))
            if f.is_file() and "output_" not in str(f.relative_to(ordner)) and "__pycache__" not in f.parts}


def treiber(w, bsp, umg, feld, *mehr):
    env = {k: v for k, v in os.environ.items() if not k.startswith(("V26_", "PYTHON"))}
    env.update({**umg, "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg", "MPLCONFIGDIR": str(w / "mpl"), "NUMBA_CACHE_DIR": str(w / "numba")})
    t0 = time.time()
    r = subprocess.run([sys.executable, "-B", "phasenschalter/felder_lauf.py", "--feld", feld, "--lauf", "T-20991231", "--kati", str(bsp / "kati"),
                        *(["--sens-raster", "klein"] if VOLL else ["--nur", KURZ]), *mehr], cwd=w / "V27", env=env, capture_output=True, text=True)
    print(f"       {feld}: Rueckgabe {r.returncode}, {time.time() - t0:.0f} s", flush=True)
    return r


def pruefe_feld(w, bsp, feld, n_phasen, n_publ, r):
    import numpy as np
    import pandas as pd
    Z = w / "V27" / f"output_{feld}"
    R = Z / "prior"
    letzte = [z for z in r.stdout.splitlines() if z.startswith("FERTIG")]
    if not ok(r.returncode == 0 and letzte == ["FERTIG"], f"C1 {feld}: ohne gescheiterten Schritt" + ("" if r.returncode == 0 else f" ({(r.stdout + r.stderr)[-700:]})")):
        return
    tab = json.loads((bsp / "tabelle.json").read_text(encoding="utf-8"))["felder"][feld]
    MEMB = ["m_ws", "m_trend", "m_ec", "m_latent"]
    gut, topics, dokumente = True, {}, 0
    for ph in tab["phasen"]:
        o = R / ph["ausgabe"]
        m, d, i = (pd.read_csv(o / f, index_col=0) for f in ("signal_memberships.csv", "dimension_scores.csv", "indicators_18.csv"))
        zu = pd.read_csv(o / "topic_assignments.csv")
        einh = sorted(set(zu["topic"][zu["topic"] >= 0]))
        hoch = np.sort(m[MEMB].to_numpy(), axis=1)
        gut = (gut and sorted(m.index) == einh == sorted(d.index) == sorted(i.index) and len(einh) >= 4 and i.shape[1] == 18 and d.shape[1] == 5
               and bool(((m[MEMB] >= 0) & (m[MEMB] <= 1)).all().all()) and np.allclose(m["margin"], hoch[:, -1] - hoch[:, -2], atol=1e-9)
               and bool(zu["Year"].between(*ph["jahre"]).all() if "Year" in zu.columns else True))
        topics[ph["nr"]] = set(einh)
        dokumente += len(zu)
    ohne = sum(1 for z in pd.read_csv(bsp / "kati" / feld / f"QC_{feld}_01.csv")["abstract"].isna() if z)
    ok(gut and dokumente == n_publ - ohne, f"C2 {feld}: {', '.join(str(len(t)) for t in topics.values())} Topics, Kennwerte vollstaendig und in sich stimmig, "
       f"{dokumente} von {n_publ} Publikationen mit Abstract ohne Rest auf die Phasen verteilt")
    kreuz = [R / q["ausgabe"] for q in tab["paare"]]
    if n_phasen > 1:
        ab = [pd.read_csv(k / "topic_matches_mutual.csv") for k in kreuz]
        ok(len(kreuz) == n_phasen - 1 and all((k / "cross_phase_transitions.csv").is_file() for k in kreuz)
           and all(set(a["phase1_topic"]) <= topics[q["von"]] and set(a["phase2_topic"]) <= topics[q["nach"]] and a["phase1_topic"].is_unique
                   and a["phase2_topic"].is_unique for a, q in zip(ab, tab["paare"])) and sum(map(len, ab)) > 0,
           f"C3 {feld}: drei Paare benachbarter Phasen, je Topic hoechstens ein Partner ({', '.join(str(len(a)) for a in ab)} Paare)")
    else:
        ok(not list(R.glob("output_cross_phase*")) and ("hat nur eine Phase" in r.stdout or not VOLL),
           f"C3 {feld}: kein Paar" + (", der Treiber sagt es" if VOLL else ""))
    bilder = [f for f in R.rglob("*.png")]
    saetze = list(R.glob("figures_rp*"))
    rand = pd.concat([pd.read_csv(f / "manifest.csv")["rand_pt"] for f in saetze]).dropna() if saetze else pd.Series([0.0])
    ok(len(bilder) >= 6 * n_phasen and all(f.stat().st_size > 2000 for f in bilder) and len(saetze) == (n_phasen - 1 if VOLL else 0)
       and rand.min() >= -0.3, f"C4 {feld}: {len(bilder)} Abbildungen, keine leer"
       + (f", {len(saetze)} Saetze fuer das Manuskript, kleinster Abstand eines Texts vom Rand {rand.min():.1f} pt" if VOLL else ""))
    s = pd.read_csv(R / "supplement_rp" / "topic_memberships.csv")
    ok({p: set(g["topic"]) for p, g in s.groupby("phase")} == topics and len(s) == sum(map(len, topics.values()))
       and len(list((R / "supplement_rp").glob("indicator_correlations_phase*.csv"))) == n_phasen, f"C5 {feld}: Supplement mit allen {len(s)} Topics")
    p = subprocess.run([sys.executable, "-I", "-B", str(R / "supplement_rp" / "check_data_files.py")], capture_output=True, text=True)
    ok(p.returncode == 0 and f"{len(s)} topics checked, all values agree." in p.stdout and "keywords_top3" not in s.columns,
       f"C5 {feld}: Datendateien ohne Begriffe, ihr Pruefskript rechnet alle Werte nach")
    if VOLL:
        noetig = ["perturbation_topics.csv", "nullmodel_replicates.csv", "standardisation_variants.csv"]
        da = {f.name for f in R.rglob("*.csv")}
        ok(all(n in da for n in noetig) and len(list(R.glob("output_phase*/sensitivity_report.md"))) == n_phasen, f"C8 {feld}: Robustheit einmal, Sensitivitaet je Phase")
    zugriff = [json.loads(z) for z in (w / "V27" / "output_v26_explorativ" / "zugriffsprotokoll.jsonl").read_text(encoding="utf-8").splitlines()]
    fremd = [z["datei"] for z in zugriff if not ("bsp_" in z["datei"] or z["datei"].startswith("output_"))]
    ok(zugriff and not fremd, f"C7 {feld}: {len(zugriff)} Eintraege im Zugriffsprotokoll, alle zu erfundenen Dateien ({fremd[:2]})")


def main():
    with tempfile.TemporaryDirectory() as tmp:
        w = Path(tmp).resolve()
        shutil.copytree(V27, w / "V27", ignore=lambda o, n: [x for x in n if x.startswith("output_") or x in (".git", "__pycache__", "archiv_v25")])
        bsp = w / "beispiel"
        zahl, umg = beispiel.baue(bsp, ersatz=True)
        shutil.copytree(bsp / "ersatz" / "Modelle", w / "Modelle")
        davor = summen(w / "V27")
        for feld, n in (("bsp_eins", 1), ("bsp_vier", 4)):
            pruefe_feld(w, bsp, feld, n, zahl[feld], treiber(w, bsp, umg, feld))
        r = treiber(w, bsp, umg, "bsp_eins")
        f = w / "V27" / "output_bsp_eins" / "felder_lauf_herkunft.json"
        ids = [x["schritt"] for x in json.loads(f.read_text(encoding="utf-8"))["schritte"]] if f.is_file() else []
        ok(r.returncode == 0 and "schon erledigt" in r.stdout and ids and len(ids) == len(set(ids)), "C6 zweiter Aufruf: jeder Schritt nur einmal gerechnet")
        ok(summen(w / "V27") == davor, "C7 der Pipelineordner bleibt unveraendert, alles Neue liegt in output_-Ordnern")
    fehler = [t for b, t in ERGEBNIS if not b]
    print(f"T1 Kette{' (voll)' if VOLL else ''}: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
