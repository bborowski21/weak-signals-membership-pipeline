#!/usr/bin/env python3
"""Treiber der Pipeline je Feld und Phase (Fahrplan Rang 8, Stufe 1; Bauplan vom 4.12.2026). Muster:
berichteter_lauf/neulauf_voll.py, das den berichteten Lauf mit zwei festen Phasen gerechnet hat.

Jeder Schritt laeuft als eigener Prozess. Vor dem Aufruf setzt der Treiber im Skript Phasen, Pfade und Jahresgrenzen aus
der Phasentabelle (phasen.json), so wie neulauf_voll.py es fuer die zwei festen Phasen tat. Die Pipeline-Skripte bleiben
dabei unveraendert, bis auf zwei Argumentpruefungen, die Phasen ab 3 zulassen (step02b_run_with_kati.py,
pruefe_reproduzierbarkeit.py).

Stufen je Feld:
  daten      KATI-Export aufbereiten (prepare_kati_data.prepare_phase) und bereinigen (clean_pipeline_data.clean_phase);
             bei kati.art je_feld zuerst das ganze Feld, dann je Phase nach dem Publikationsjahr geteilt
  einheiten  Schritt 1 je Phase (run_phase), Abgleich benachbarter Phasen (step01b), Referenzueberlappung je Phase
             (step02b_run_with_kati), Topic-Qualitaet (step03c), Reproduzierbarkeit je Phase (pruefe_reproduzierbarkeit)
  saat       Uebernahme aus einheiten/ in <Ziel>/<variante>/ mit Pruefsumme (wie neulauf_voll.py)
  schritt2   Schritt 2 mit den 18 Fassungen von V2.6 fuer alle Phasen (schritt2_18.py im Modus rechnung des Phasenschalters:
             EO4-Modelllauf, 18 Fassungen, Zugehoerigkeiten; Bauplan 18 Indikatoren vom 4.12.2026). Eingaben aus dem Ziel,
             Ausgaben unter <Ziel>/<variante>/v26/<Laufkennung>/; Laufkennung wie --lauf; DS3 nach der Variante.
             Der bisherige Schritt 2 von v2.5.2 (run_phase_indicators, 16 Indikatoren) entfaellt.
Stufe 2 (nach dem 17.12.) ergaenzt die uebrigen Schritte, je mit Wiedergabe am alten Material.

Jeder Lesezugriff auf Eingaben (KATI-Exporte, Phasendateien; beim Vergleich die Dateien des berichteten Laufs) steht
vorher mit Laufkennung (--lauf) und Feld im Zugriffsprotokoll der explorativen Auswertungen
(output_v26_explorativ/zugriffsprotokoll.jsonl, Format wie zugriff.lies).

Ziel: <Ziel> (Standard: <wurzel> der Tabelle). Der Treiber schreibt nur dort hinein, nie in die Ordner des berichteten
Laufs, der Bestaetigung oder der Entwicklung. Fuer ein Feld mit eingefrorenen Ausgaben (quantum_bisher) ist --ziel Pflicht:
so rechnet die Wiedergabe in einen neuen Ordner; der Vergleich mit dem berichteten Lauf zeigt, ob alles gleich bleibt.

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/felder_lauf.py --feld <Feld> --lauf <Laufkennung> --kati <KATI-Ordner> [--ziel <Ordner>]
          [--nur daten,einheiten,saat,schritt2] [--ohne-schwer] [--trocken]
  python3 -I -B phasenschalter/felder_lauf.py --feld quantum_bisher --lauf <Laufkennung> --ziel <Ordner> --vergleich
          [--gegen <Ordner von alter_lauf.py>]
          Datenausgaben (CSV, JSON, TXT) des Ziels gegen den berichteten Lauf (output_neulauf_v2.5) und, mit --gegen,
          gegen den Lauf des alten Treibers am selben Tag (alter_lauf.py); bei Abweichung Kennzahlen ohne Inhalte
"""
import argparse
import datetime as dt
import hashlib
import json
import os
import platform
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

VARIANTEN = {"alpha5": "symmetric", "prior": "phase_share"}
STUFEN = ("daten", "einheiten", "saat", "schritt2")
SAAT_PHASE = ["model_results.pkl", "tem_metrics.csv", "topic_proportions_yearly.csv", "topic_keywords.csv",
              "topic_assignments.csv", "reference_overlap_p{nr}.csv", "topic_quality_per_topic.csv",
              "topic_quality_summary.json"]
SAAT_KREUZ = ["topic_matches_mutual.csv", "topic_matches_best_p1_to_p2.csv", "topic_matches_full.csv",
              "match_diagnostics.txt"]
GESCHUETZT = ["output_neulauf_v2.5", "output_v26_entwicklung", "output_v26_bestaetigung", "output_v26_entblinden",
              "output_v26_seeds", "output_v26_zertifiziertheit", "output_v26_explorativ", "output_v26_wiedergabe",
              "output_phase1", "output_phase2", "output_cross_phase", "berichteter_lauf", "v26_entwicklung",
              "phasenschalter"]

# Laeuft in jedem Schritt-Prozess: config zuerst (Variante, Jahresgrenzen), dann das Skript importieren, Phasen und Pfade
# setzen, Aufruf. Wie BOOT in neulauf_voll.py, ergaenzt um die Jahresgrenzen des Feldes.
BOOT = r'''
import importlib, json, sys
from pathlib import Path
spec = json.loads(sys.argv[1])
sys.argv = spec["argv"]
import config
for k, v in spec.get("config", {}).items():
    setattr(config, k, v)
ns = {"Path": Path, "config": config, "importlib": importlib, "sys": sys}
ns.update({k: Path(v) for k, v in spec.get("pfade", {}).items()})
m = importlib.import_module(spec["modul"])
ns["m"] = m
exec(spec.get("vorher", ""), ns)
rc = eval(spec.get("aufruf", "m.main()"), ns)
sys.exit(rc if isinstance(rc, int) else 0)
'''


class Abbruch(SystemExit):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


PAKETE = ["numpy", "pandas", "scipy", "scikit-learn", "umap-learn", "hdbscan", "factor_analyzer", "matplotlib", "seaborn",
          "sentence-transformers", "torch", "transformers", "gensim"]


def umgebung_erfassen():
    """Python, Betriebssystem und Paketversionen wie in der Herkunft von neulauf_voll.py. Das Betriebssystem gehoert dazu:
    Im ersten Durchgang von T2 (4.12.2026) rechnete Schritt 1 nach dem Wechsel von macOS 26.6.2 auf 27.2.1 bei gleichen
    Paketen andere Einheiten als im berichteten Lauf (V2.6-Protokoll)."""
    from importlib import metadata
    pakete = {}
    for name in PAKETE:
        try:
            pakete[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            pakete[name] = None
    return {"zeit": jetzt(), "python": platform.python_version(), "ausfuehrbar": sys.executable,
            "system": platform.platform(), "pakete": pakete}


def jetzt():
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Ctx:
    def __init__(self, a):
        self.tabelle = phasen.lade()
        self.F = self.tabelle.feld(a.feld)
        if any(ph.eingefroren for ph in self.F.phasen) and not a.ziel:
            raise Abbruch(f"{self.F.name} hat eingefrorene Ausgaben; --ziel <neuer Ordner> angeben")
        self.ziel = (Path(a.ziel).expanduser().resolve() if a.ziel else (V26 / self.F.wurzel).resolve())
        self.kati = Path(a.kati).expanduser().resolve() if a.kati else None
        self.trocken = a.trocken
        self.lauf = (a.lauf or "").strip()
        if not self.trocken and not re.fullmatch(r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?", self.lauf):
            raise Abbruch("--lauf <Laufkennung> angeben (wie im V2.6-Protokoll, etwa W-20261204)")
        self.ohne_schwer = a.ohne_schwer
        self.nur = [s.strip() for s in a.nur.split(",")] if a.nur else list(STUFEN)
        for s in self.nur:
            if s not in STUFEN:
                raise Abbruch(f"Unbekannte Stufe {s}; moeglich: {', '.join(STUFEN)}")
        if self.F.variante not in VARIANTEN:
            raise Abbruch(f"Variante {self.F.variante} unbekannt; moeglich: {', '.join(VARIANTEN)}")
        self.pruefe_ziel()
        self.D, self.E, self.R = self.ziel, self.ziel / "einheiten", self.ziel / self.F.variante
        self.logs = self.ziel / "logs"
        self.herkunft = {"schritte": []}
        f = self.ziel / "felder_lauf_herkunft.json"
        if f.exists():
            self.herkunft = json.loads(f.read_text(encoding="utf-8"))

    def pruefe_ziel(self):
        z, v = self.ziel, V26.resolve()
        if v not in z.parents:
            raise Abbruch(f"Ziel muss im Pipelineordner liegen: {z}")
        for name in GESCHUETZT:
            d = (V26 / name).resolve()
            if z == d or d in z.parents or z in d.parents:
                raise Abbruch(f"Ziel darf nicht auf {name} zeigen oder darin liegen")

    def config(self):
        F = self.F
        return {"REVIEW_ABSENCE_PRIOR": VARIANTEN[F.variante], "Y_MIN": F.y_min, "Y_MAX": F.y_max,
                "Y_CUTOFF": F.y_cutoff, "CURRENT_YEAR": F.current_year}

    def speichern(self):
        if self.trocken:
            return
        self.ziel.mkdir(parents=True, exist_ok=True)
        (self.ziel / "felder_lauf_herkunft.json").write_text(
            json.dumps(self.herkunft, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    def log(self, text):
        print(text, flush=True)
        if not self.trocken:
            self.logs.mkdir(parents=True, exist_ok=True)
            with open(self.logs / "felder_lauf.log", "a", encoding="utf-8") as f:
                f.write(text + "\n")


PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"


def protokolliere(ctx, pfad, zweck, phase=None):
    """Vor dem Lesen: Eintrag ins Zugriffsprotokoll der explorativen Auswertungen (Format wie zugriff.lies)."""
    p = Path(pfad).resolve()
    if ctx.trocken:
        return p
    e = {"zeit_utc": jetzt(), "datei": os.path.relpath(p, V26.resolve()), "groesse": p.stat().st_size,
         "sha256": sha256(p), "zweck": zweck, "skript": "phasenschalter/felder_lauf.py", "phase": phase,
         "lauf": ctx.lauf, "feld": ctx.F.name}
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with open(PROTOKOLL, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


def phasen_dict(F, datei, basis_ausgabe=True):
    """Wie PHASES in run_phase.py (datei=daten_bereinigt) und, fuer den Abgleich mit dem bisherigen Schritt 2,
    run_phase_indicators.py (datei=daten_roh)."""
    return {str(ph.nr): {"data_csv": getattr(ph, datei), "output_dir": ph.ausgabe, "label": ph.label,
                         "year_min": ph.jahr_min, "year_max": ph.jahr_max} for ph in F.phasen}


def spec(ctx, modul, argv, vorher="", aufruf="m.main()", config=True):
    return {"modul": modul, "argv": [modul + ".py"] + [str(x) for x in argv], "cwd": str(V26),
            "config": ctx.config() if config else {},
            "pfade": {"D": str(ctx.D), "E": str(ctx.E), "R": str(ctx.R), "K": str(ctx.kati or "")},
            "vorher": vorher, "aufruf": aufruf}


def schritt(ctx, sid, titel, sp):
    ctx.log(f"\n{'=' * 78}\n  {sid}  {titel}\n{'=' * 78}\n  {sp['modul']} {' '.join(sp['argv'][1:])}")
    if sp["vorher"].strip():
        ctx.log("  vorher: " + sp["vorher"].strip().replace("\n", "; ")[:600])
    if ctx.trocken:
        return
    if any(x["schritt"] == sid and x["rueckgabe"] == 0 for x in ctx.herkunft["schritte"]):
        ctx.log(f"  schon erledigt: {sid}")
        return
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-B", "-c", BOOT, json.dumps(sp)], cwd=sp["cwd"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for zeile in proc.stdout:
        ctx.log("    " + zeile.rstrip("\n"))
    rc = proc.wait()
    ctx.herkunft["schritte"].append({"schritt": sid, "titel": titel, "modul": sp["modul"], "argv": sp["argv"],
                                     "ende": jetzt(), "sekunden": round(time.time() - t0, 1), "rueckgabe": rc})
    ctx.speichern()
    if rc != 0:
        raise Abbruch(f"Schritt {sid} ist fehlgeschlagen (Rueckgabewert {rc})")
    ctx.log(f"  OK {sid}")


# ---------------------------------------------------------------- Stufen

def teile_nach_jahr(feld_csv, F, D):
    """Teilt die aufbereitete Datei des Feldes nach dem Publikationsjahr in die Phasendateien (Text unveraendert)."""
    import pandas as pd
    df = pd.read_csv(feld_csv, dtype=str, keep_default_na=False)
    jahr = pd.to_numeric(df["Year"], errors="coerce")
    zaehl = {}
    for ph in F.phasen:
        teil = df[(jahr >= ph.jahr_min) & (jahr <= ph.jahr_max)]
        teil.to_csv(D / ph.daten_roh, index=False)
        zaehl[ph.p] = int(len(teil))
    ausserhalb = int(len(df) - sum(zaehl.values()))
    return {"zeilen_feld": int(len(df)), "je_phase": zaehl, "ausserhalb_der_phasen": ausserhalb}


def stufe_daten(ctx):
    F = ctx.F
    if ctx.kati is None:
        raise Abbruch("Stufe daten braucht --kati <Ordner mit den KATI-Exporten>")
    if F.kati_art == "je_phase":
        for ph in F.phasen:
            for f in ([] if ctx.trocken else sorted(x for x in (ctx.kati / ph.kati_ordner).iterdir()
                                                    if x.is_file() and not x.name.startswith("."))):
                protokolliere(ctx, f, "KATI-Export der Phase (Aufbereitung, Referenzlisten fuer step02b)", ph.nr)
            schritt(ctx, f"D.1.{ph.nr}", f"Aufbereitung des KATI-Exports, {ph.label}",
                    spec(ctx, "prepare_kati_data", [], config=False,
                         aufruf=f"m.prepare_phase(phase_dir=K / {ph.kati_ordner!r}, tag={ph.kati_tag!r}, "
                                f"dst_path=D / {ph.daten_roh!r}, label={ph.label!r})"))
    else:
        feld_csv = f"feld_{F.name}_aufbereitet.csv"
        for f in ([] if ctx.trocken else sorted(x for x in (ctx.kati / F.kati_ordner).iterdir()
                                                if x.is_file() and not x.name.startswith("."))):
            protokolliere(ctx, f, "KATI-Export des Feldes (Aufbereitung, Referenzlisten fuer step02b)")
        schritt(ctx, "D.1", f"Aufbereitung des KATI-Exports, Feld {F.name}",
                spec(ctx, "prepare_kati_data", [], config=False,
                     aufruf=f"m.prepare_phase(phase_dir=K / {F.kati_ordner!r}, tag={F.kati_tag!r}, "
                            f"dst_path=D / {feld_csv!r}, label={F.name!r})"))
        if not ctx.trocken:
            erg = teile_nach_jahr(ctx.D / feld_csv, F, ctx.D)
            ctx.log(f"  Teilung nach Jahren: {erg}")
            ctx.herkunft["teilung"] = erg
            ctx.speichern()
    for ph in F.phasen:
        schritt(ctx, f"D.2.{ph.nr}", f"Bereinigung, {ph.label}",
                spec(ctx, "clean_pipeline_data", [], config=False,
                     aufruf=f"m.clean_phase(src_path=D / {ph.daten_roh!r}, dst_path=D / {ph.daten_bereinigt!r}, "
                            f"label={ph.label!r})"))
    if not ctx.trocken:
        ctx.herkunft["daten_sha256"] = {f: sha256(ctx.D / f) for ph in F.phasen
                                        for f in (ph.daten_roh, ph.daten_bereinigt)}
        ctx.speichern()


def stufe_einheiten(ctx):
    F = ctx.F
    if ctx.kati is None:
        raise Abbruch("Stufe einheiten braucht --kati (Referenzlisten fuer step02b)")
    for ph in F.phasen:
        protokolliere(ctx, ctx.D / ph.daten_bereinigt, "bereinigte Phasendatei (Schritt 1, Topic-Qualitaet)", ph.nr)
        protokolliere(ctx, ctx.kati / ph.kati_ordner / ph.kati_refs, "Referenzliste der Phase (step02b)", ph.nr)
    for ph in F.phasen:
        schritt(ctx, f"E.1.{ph.nr}", f"Einheitenbildung (SBERT, UMAP, HDBSCAN), {ph.label}",
                spec(ctx, "run_phase", [ph.nr],
                     vorher=f"m.BASE_DIR = E\nm.PARENT_DIR = D\nm.PHASES = {phasen_dict(F, 'daten_bereinigt')!r}\n"))
    for q in F.paare:
        a, b = F.phase(q.von), F.phase(q.nach)
        schritt(ctx, f"E.2.{q.von}{q.nach}", f"Topic-Matching zwischen Phase {q.von} und {q.nach} (step01b)",
                spec(ctx, "step01b_cross_phase_matching",
                     ["--phase1-dir", ctx.E / a.ausgabe, "--phase2-dir", ctx.E / b.ausgabe, "--out-dir", ctx.E / q.ausgabe,
                      "--with-sbert"]))
    for ph in F.phasen:
        schritt(ctx, f"E.3.{ph.nr}", f"Referenzueberlappung (step02b), {ph.label}",
                spec(ctx, "step02b_run_with_kati",
                     ["--phase", ph.nr, "--kati-refs", ctx.kati / ph.kati_ordner / ph.kati_refs,
                      "--topics", ctx.E / ph.ausgabe / "topic_assignments.csv",
                      "--out", ctx.E / ph.ausgabe / f"reference_overlap_p{ph.nr}.csv"]))
    pc = {ph.p: {"input_csv": f"D / {ph.daten_bereinigt!r}", "model_pkl": f"E / {ph.ausgabe!r} / 'model_results.pkl'",
                 "output_dir": f"E / {ph.ausgabe!r}", "year_min": ph.jahr_min, "year_max": ph.jahr_max} for ph in F.phasen}
    pc_code = "{" + ", ".join(f"{k!r}: {{" + ", ".join(f"{kk!r}: {vv}" for kk, vv in v.items()) + "}" for k, v in pc.items()) + "}"
    schritt(ctx, "E.4", "Topic-Qualitaet: Kohaerenz und Diversitaet (step03c)",
            spec(ctx, "step03c_topic_quality", [], vorher=f"m.ROOT = E\nm.PHASE_CONFIG = {pc_code}\n"))
    if not ctx.ohne_schwer:
        for ph in F.phasen:
            schritt(ctx, f"E.5.{ph.nr}", f"Reproduzierbarkeit der Einheiten in dieser Umgebung, {ph.label}",
                    spec(ctx, "pruefe_reproduzierbarkeit",
                         ["--phase", ph.nr, "--dir", ctx.E / ph.ausgabe, "--out", ctx.E / f"reproduzierbarkeit_phase{ph.nr}.json"],
                         vorher="m.BASE_DIR = E\n"))


def stufe_saat(ctx):
    F = ctx.F
    ctx.log(f"\n[{F.variante}] Uebernahme aus einheiten/ (Schritt 1, 1b, 2b, 3c)")
    if ctx.trocken:
        return
    paare = [(ctx.E / ph.ausgabe / f.format(nr=ph.nr), ctx.R / ph.ausgabe / f.format(nr=ph.nr))
             for ph in F.phasen for f in SAAT_PHASE]
    paare += [(ctx.E / q.ausgabe / f, ctx.R / q.ausgabe / f) for q in F.paare for f in SAAT_KREUZ]
    liste = {}
    for src, dst in paare:
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
        h1, h2 = sha256(src), sha256(dst)
        if h1 != h2:
            raise Abbruch(f"Kopie weicht ab: {src}")
        liste[str(dst.relative_to(ctx.ziel))] = {"quelle": str(src.relative_to(ctx.ziel)), "sha256": h1}
    ctx.log(f"  {len(liste)} Dateien uebernommen und per Pruefsumme bestaetigt")
    ctx.herkunft.setdefault("saat", {})[F.variante] = liste
    ctx.speichern()


def stufe_schritt2(ctx):
    """Schritt 2 mit den 18 Fassungen fuer alle Phasen: schritt2_18.py alles (eigener Lauf des Phasenschalters im Modus
    rechnung mit derselben Laufkennung; die Lesezugriffe protokolliert phase.py)."""
    F = ctx.F
    argv = [str(HIER / "schritt2_18.py"), "alles", "--feld", F.name, "--lauf", ctx.lauf or "<Laufkennung>",
            "--basis", str(ctx.ziel)]
    sid = f"[{F.variante}] 2"
    ctx.log(f"\n{'=' * 78}\n  {sid}  Schritt 2 mit den 18 Fassungen von V2.6, alle Phasen\n{'=' * 78}\n  "
            + " ".join(argv[1:]))
    if ctx.trocken:
        return
    if any(x["schritt"] == sid and x["rueckgabe"] == 0 for x in ctx.herkunft["schritte"]):
        ctx.log(f"  schon erledigt: {sid}")
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_") or k == "V26_PHASENTABELLE"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    t0 = time.time()
    proc = subprocess.Popen([sys.executable, "-I", "-B"] + argv, cwd=V26, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for zeile in proc.stdout:
        ctx.log("    " + zeile.rstrip("\n"))
    rc = proc.wait()
    ctx.herkunft["schritte"].append({"schritt": sid, "titel": "Schritt 2 mit den 18 Fassungen von V2.6",
                                     "modul": "phasenschalter/schritt2_18.py", "argv": argv[1:], "ende": jetzt(),
                                     "sekunden": round(time.time() - t0, 1), "rueckgabe": rc})
    ctx.speichern()
    if rc != 0:
        raise Abbruch(f"Schritt {sid} ist fehlgeschlagen (Rueckgabewert {rc})")
    ctx.log(f"  OK {sid}")


# ---------------------------------------------------------------- Vergleich mit dem berichteten Lauf

AUFZEICHNUNGEN = ("felder_lauf_herkunft.json", "herkunft.json", "alter_lauf_herkunft.json",
                  "einheiten/topic_zuordnung_phase1.csv", "einheiten/topic_zuordnung_phase2.csv")


def datenausgaben(ordner):
    """Datenausgaben (CSV, JSON, TXT) eines Laufordners, ohne Protokolle und Vergleichsergebnisse."""
    return sorted(str(p.relative_to(ordner)) for p in ordner.rglob("*")
                  if p.is_file() and p.suffix in (".csv", ".json", ".txt")
                  and p.relative_to(ordner).parts[0] != "logs" and not p.name.startswith("vergleich_"))


def _json_pfade(a, b, pfad=""):
    """Schluesselpfade, an denen zwei JSON-Werte verschieden sind (ohne die Werte selbst)."""
    if isinstance(a, dict) and isinstance(b, dict):
        aus = []
        for k in sorted(set(a) | set(b), key=str):
            if k not in a or k not in b:
                aus.append(f"{pfad}/{k}")
            else:
                aus += _json_pfade(a[k], b[k], f"{pfad}/{k}")
        return aus
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        return [x for i, (u, v) in enumerate(zip(a, b)) for x in _json_pfade(u, v, f"{pfad}[{i}]")]
    return [] if a == b else [pfad or "/"]


def diagnose(f, g, ordner_f, ordner_g):
    """Kennzahlen zu einer abweichenden Datei, ohne Inhalte: gleich bis auf Ordnernamen, bei CSV Form, Spalten und
    groesste Abweichung der Zahlen, bei JSON die Schluesselpfade, bei TXT die Zahl der verschiedenen Zeilen."""
    a, b = f.read_bytes(), g.read_bytes()
    a2 = a.replace(str(ordner_f).encode(), b"<ORDNER>").replace(ordner_f.name.encode(), b"<ORDNER>")
    b2 = b.replace(str(ordner_g).encode(), b"<ORDNER>").replace(ordner_g.name.encode(), b"<ORDNER>")
    d = {"gleich_bis_auf_ordnernamen": a2 == b2}
    try:
        if f.suffix == ".csv":
            import numpy as np
            import pandas as pd
            x, y = pd.read_csv(f, low_memory=False), pd.read_csv(g, low_memory=False)
            d["form"] = [list(x.shape), list(y.shape)]
            d["spalten_gleich"] = list(x.columns) == list(y.columns)
            if x.shape == y.shape and d["spalten_gleich"]:
                zahl = [c for c in x.columns if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c])]
                text = [c for c in x.columns if c not in zahl]
                d["max_abweichung"] = (float(np.nanmax(np.abs(x[zahl].to_numpy(float) - y[zahl].to_numpy(float))))
                                       if zahl and len(x) else 0.0)
                d["nan_gleich"] = bool((x[zahl].isna().values == y[zahl].isna().values).all())
                d["textspalten_anders"] = [c for c in text if not x[c].astype(str).equals(y[c].astype(str))][:20]
        elif f.suffix == ".json":
            pf = _json_pfade(json.loads(a2.decode("utf-8")), json.loads(b2.decode("utf-8")))
            d["json_pfade_anders"] = pf[:30]
            d["json_pfade_anders_zahl"] = len(pf)
        else:
            za, zb = a.decode("utf-8", "replace").splitlines(), b.decode("utf-8", "replace").splitlines()
            d["zeilen"] = [len(za), len(zb)]
            d["zeilen_anders"] = sum(1 for u, v in zip(za, zb) if u != v) + abs(len(za) - len(zb))
    except Exception as ex:  # Diagnose ist Zusatz; der Vergleich der Pruefsummen gilt
        d["diagnose_fehler"] = type(ex).__name__
    return d


def vergleiche(ctx, alt, name, art, datei):
    """Jede Datenausgabe des Ziels gegen ihr Gegenstueck in alt: Pruefsumme, bei Abweichung Kennzahlen."""
    eigene = datenausgaben(ctx.ziel)
    gleich, anders, fehlt = [], {}, []
    for rel in eigene:
        if rel in AUFZEICHNUNGEN:
            continue
        g = alt / rel
        if not g.is_file():
            fehlt.append(rel)
            continue
        protokolliere(ctx, g, f"Vergleich mit {name} (Pruefsumme, bei Abweichung Kennzahlen)")
        if sha256(ctx.ziel / rel) == sha256(g):
            gleich.append(rel)
        else:
            anders[rel] = diagnose(ctx.ziel / rel, g, ctx.ziel, alt)
    dort = datenausgaben(alt) if art == "gegen" and alt.is_dir() else []
    nur_dort = [r for r in dort if r not in eigene and r not in AUFZEICHNUNGEN] if art == "gegen" else None
    erg = {"ziel": str(ctx.ziel.relative_to(V26)), "gegen": str(alt.relative_to(V26)), "lauf": ctx.lauf,
           "bytegleich": len(gleich), "abweichend": anders, "ohne_gegenstueck": fehlt, "zeit": jetzt()}
    if art == "gegen":
        erg["nur_im_vergleichsordner"] = nur_dort
        erg["aufzeichnungen_der_treiber"] = sorted(r for r in set(eigene) | set(dort) if r in AUFZEICHNUNGEN)
        erg["bestanden"] = not anders and not fehlt and not nur_dort
    else:
        erg["bestanden"] = not anders
    (ctx.ziel / datei).write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    return erg


def vergleich(ctx, gegen=None):
    """Datenausgaben (CSV, JSON, TXT) des Ziels gegen den berichteten Lauf (output_neulauf_v2.5) und, mit --gegen,
    gegen einen zweiten Lauf, etwa den des alten Treibers vom selben Tag (alter_lauf.py); Ergebnis in
    vergleich_gegen_<Ordner>.json. Entscheidend ist mit --gegen der zweite Vergleich:
    bestanden, wenn jede Datenausgabe, die beide Laeufe schreiben, bytegleich ist und es ausser den Aufzeichnungen der
    Treiber keine Datei gibt, die nur ein Lauf schreibt. Der erste Vergleich zeigt, was sich seit dem berichteten Lauf
    durch die Umgebung geaendert hat."""
    erg = {"berichteter_lauf": vergleiche(ctx, (V26 / ctx.F.wurzel).resolve(), "dem berichteten Lauf", "berichteter_lauf",
                                          "vergleich_berichteter_lauf.json")}
    if gegen:
        g = Path(gegen).expanduser().resolve()
        if V26.resolve() not in g.parents or g == ctx.ziel or not g.is_dir():
            raise Abbruch(f"--gegen muss ein anderer vorhandener Ordner im Pipelineordner sein: {g}")
        erg["gegen " + g.name] = vergleiche(ctx, g, f"dem Lauf in {g.name}", "gegen", f"vergleich_gegen_{g.name}.json")
    for k, e in erg.items():
        print(f"{k}: {e['bytegleich']} bytegleich, {len(e['abweichend'])} abweichend, "
              f"{len(e['ohne_gegenstueck'])} ohne Gegenstueck"
              + (f", {len(e['nur_im_vergleichsordner'])} nur im Vergleichsordner" if "nur_im_vergleichsordner" in e else "")
              + f": {'bestanden' if e['bestanden'] else 'NICHT bestanden'}")
        for rel, d in e["abweichend"].items():
            print(f"  abweichend {rel}: {json.dumps(d, ensure_ascii=False)}")
        for rel in e["ohne_gegenstueck"] + (e.get("nur_im_vergleichsordner") or []):
            print(f"  nur in einem Lauf: {rel}")
    entscheidend = erg[("gegen " + Path(gegen).expanduser().resolve().name) if gegen else "berichteter_lauf"]
    print("VERGLEICH BESTANDEN" if entscheidend["bestanden"] else "VERGLEICH NICHT BESTANDEN")
    return 0 if entscheidend["bestanden"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feld", required=True)
    ap.add_argument("--kati", default=None)
    ap.add_argument("--lauf", default=None)
    ap.add_argument("--ziel", default=None)
    ap.add_argument("--nur", default=None)
    ap.add_argument("--ohne-schwer", action="store_true")
    ap.add_argument("--trocken", action="store_true")
    ap.add_argument("--vergleich", action="store_true")
    ap.add_argument("--gegen", default=None)
    a = ap.parse_args()
    ctx = Ctx(a)
    if a.vergleich:
        return vergleich(ctx, a.gegen)
    ctx.log(f"Feld {ctx.F.name}: {len(ctx.F.phasen)} Phasen "
            f"({', '.join(f'{ph.jahr_min}-{ph.jahr_max}' for ph in ctx.F.phasen)}), Ziel {ctx.ziel}, Stufen {', '.join(ctx.nur)}"
            + (" (trocken)" if ctx.trocken else ""))
    ctx.herkunft["tabelle_sha256"] = ctx.tabelle.sha256
    ctx.herkunft["feld"] = ctx.F.als_dict()
    if not ctx.trocken:
        ctx.herkunft.setdefault("umgebung", []).append(umgebung_erfassen())
        ctx.log(f"Python {ctx.herkunft['umgebung'][-1]['python']}, {ctx.herkunft['umgebung'][-1]['system']}")
        ctx.speichern()
    for s in STUFEN:
        if s in ctx.nur:
            {"daten": stufe_daten, "einheiten": stufe_einheiten, "saat": stufe_saat, "schritt2": stufe_schritt2}[s](ctx)
    ctx.speichern()
    ctx.log("FERTIG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
