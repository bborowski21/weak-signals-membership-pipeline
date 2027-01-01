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
             Der bisherige Schritt 2 von v2.5.2 (run_phase_indicators, 16 Indikatoren) entfaellt. With --satzwerte-von
             <run id> step 2 takes the sentence values of EO4 from a finished run of the same field in the same folder instead
             of running the language model again (since V2.8; they depend neither on the topics nor on the label rule)
Stufen der Auswertung (Pipeline V2.7, Umstellung der Schritte ab 3 auf die 18 Plaetze):
  ergebnis     Ergebnisse von Schritt 2 in den Ergebnisordner jeder Phase (ergebnis18.py): Indikatormatrix
               indicators_18.csv (Topics mal 18 Plaetze, Werte nach Ersetzung), Dimensionswerte, Zugehoerigkeiten
  efa          Schritt 3 je Phase: EFA/PCA (run_phase_efa)
  validierung  Schritt 3b je Phase: externe Validierung gegen RTW und CTW (run_phase_validation)
  abbildungen  Schritt 4 je Phase: Abbildungen (run_phase_viz)
  kreuz        je Paar benachbarter Phasen: Uebergaenge der dominanten Konfiguration (step06) und Abbildungen ueber das
               Paar (step04b)
  robustheit   einmal je Feld ueber alle Phasen: Perturbation (R.1), Nullmodelle (R.2), Klassenanteile unter den
               Nullmodellen (R.3), Standardisierungsvarianten (R.4); Zugehoerigkeiten mit schicht18.py. Fuer Felder
               mit den neuen Rechenregeln dazu die Monte-Carlo-Baender von V2.6 (R.5, monte_carlo_baender.py)
  sensitivitaet  je Phase: Ausgaben der Sensitivitaet mit den 18 Fassungen in den Ergebnisordner (ergebnis18.py). Gerechnet
               wird sie im Lauf von Schritt 2 (schritt2_18.py --sensitivitaet): Steht diese Stufe an, ruft die Stufe
               schritt2 den Schalter mit. Ist Schritt 2 schon ohne sie abgeschlossen, rechnet --sens-lauf <neue
               Laufkennung> sie in einem neuen Lauf nach, der die Satzwerte des Laufs von --lauf uebernimmt
               (--satzwerte-von). Dazu je Paar benachbarter Phasen das Gewicht im Abgleich (step05c). --ohne-schwer
               laesst den Teil je Phase aus. --sens-raster klein und --sens-nur <Analysen> gehen an Schritt 2 weiter
               (Proben)
  manuskript   je Paar benachbarter Phasen: Abbildungen des Manuskripts (paper_figures_rp.py) in figures_rp...;
               braucht die Stufen efa, kreuz und robustheit
  supplement   einmal je Feld ueber alle Phasen: Datendateien des Supplements (build_supplement.py) in supplement_rp
Scheitert in diesen Stufen ein Schritt (etwa die EFA einer Phase mit sehr wenigen Topics), laufen die uebrigen weiter;
am Ende nennt der Treiber die gescheiterten Schritte und endet mit Rueckgabe 1.
--gegenprobe <Datei.json> dient nur der Gegenprobe der Umstellung: Die Datei ersetzt Werte von config (den Indikatorsatz)
und ergaenzt je Modul Zeilen vor dem Aufruf. So rechnet der umgestellte Code noch einmal mit den 16 Indikatoren von
v2.5.2 auf den Eingaben des berichteten Laufs (Publikation/Analysen/Pipeline_V2.7/gegenprobe.py).
--erneut rechnet die mit --nur genannten Stufen der Auswertung noch einmal, auch wenn sie schon erledigt sind (etwa nach
einer Aenderung an den Abbildungen); die Dateien dieser Stufen werden ueberschrieben. --schritte beschraenkt das auf
einzelne Schritte (Anfang der Kennung ohne Variante, etwa R.2 oder 4b) und ist fuer die Stufe einheiten Pflicht: Dort
lassen sich nur E.2 bis E.5 wiederholen, etwa --nur einheiten,saat --erneut --schritte E.3.
Die uebrigen Schritte (Stabilitaet gegenueber der Phasengrenze, Tabellen des Manuskripts) folgen in weiteren Etappen.

Wann ein Schritt neu rechnet (Pruefbericht vom 21.12.2026): Zu jedem Schritt steht in der Herkunft sein Stand, also
Argumente, Einstellungen, die Angaben der Phasentabelle und die Pruefsummen seiner Eingaben, dazu Laufkennung und
Codestand. Ein spaeterer Aufruf vergleicht:
  gleicher Stand            schon erledigt
  D.*, E.1 anders           Abbruch: Daten und Einheiten entstehen in einem Ordner nur einmal; ein anderer Stand (neue Phasen,
                            andere Lieferung) braucht einen neuen Ordner (neue wurzel in der Tabelle oder --ziel)
  E.2 bis E.5 anders        neu gerechnet, etwa E.3 nach einer neuen Referenzliste
  Schritt 2 anders          Abbruch; ein neuer Lauf von Schritt 2 braucht eine neue Laufkennung
  Auswertung anders         neu gerechnet, etwa die Abbildungen nach neuen Referenzen
Es zaehlt nur der letzte Eintrag eines Schritts: Ist eine Wiederholung gescheitert oder abgebrochen, gilt ein frueherer Erfolg
nicht mehr. Aendert sich nur der Code, bleibt ein Schritt erledigt, und der Treiber nennt ihn am Ende; unter einer neuen
Laufkennung rechnet er die Auswertung dann neu. Eintraege aus der Zeit vor dieser Pruefung haben keinen Stand; der
Treiber sagt es und rechnet nicht neu.
Vor der Auswertung prueft der Treiber, ob die Ergebnisse von Schritt 2 im Ergebnisordner zu Einheiten, Daten und Tabelle
passen. Fuer Felder nach den neuen Rechenregeln (phasen.py) prueft die Stufe daten ausserdem die Zahl der Publikationen je
Phase, die Jahre der Dokumente gegen jahre_feld, den Beleg der Uebernahme und ob die rohe und die bereinigte Datei einer
Phase dieselben Dokumente behalten.

Jeder Lesezugriff auf Eingaben (KATI-Exporte, Phasendateien; beim Vergleich die Dateien des berichteten Laufs) steht
vorher mit Laufkennung (--lauf) und Feld im Zugriffsprotokoll der explorativen Auswertungen
(output_v26_explorativ/zugriffsprotokoll.jsonl, Format wie zugriff.lies). Protokolliert wird, was ein Schritt liest, wenn
er wirklich laeuft; die Pruefsummen fuer den Stand der Schritte allein gelten nicht als Lesezugriff.

Ziel: <Ziel> (Standard: <wurzel> der Tabelle). Der Treiber schreibt nur dort hinein, nie in die Ordner des berichteten
Laufs, der Bestaetigung oder der Entwicklung. Fuer ein Feld mit eingefrorenen Ausgaben (quantum_bisher) ist --ziel Pflicht:
so rechnet die Wiedergabe in einen neuen Ordner; der Vergleich mit dem berichteten Lauf zeigt, ob alles gleich bleibt.

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/felder_lauf.py --feld <Feld> --lauf <Laufkennung> --kati <KATI-Ordner> [--ziel <Ordner>]
          [--nur daten,einheiten,saat,schritt2] [--ohne-schwer] [--trocken] [--erneut [--schritte <Schritte>]]
          [--sens-lauf <neue Laufkennung>] [--sens-raster klein] [--sens-nur <Analysen>] [--satzwerte-von <Laufkennung>]
  python3 -I -B phasenschalter/felder_lauf.py --feld quantum_bisher --lauf <Laufkennung> --ziel <Ordner> --vergleich
          [--gegen <Ordner von alter_lauf.py>]
          Datenausgaben (CSV, JSON, TXT) des Ziels gegen den berichteten Lauf (output_neulauf_v2.5) und, mit --gegen,
          gegen den Lauf des alten Treibers am selben Tag (alter_lauf.py); bei Abweichung Kennzahlen ohne Inhalte.
          Ein Feld ohne berichteten Lauf braucht --gegen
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

def etikett_regel():
    """Label rule in force (config.LABEL_RULE of the pipeline folder), read without changing the module search path."""
    import types
    m = types.ModuleType("config_des_treibers")
    m.__file__ = str(V26 / "config.py")
    exec(compile((V26 / "config.py").read_text(encoding="utf-8"), m.__file__, "exec"), m.__dict__)
    return m.LABEL_RULE


VARIANTEN = {"alpha5": "symmetric", "prior": "phase_share"}
STUFEN = ("daten", "einheiten", "saat", "schritt2", "ergebnis", "efa", "validierung", "abbildungen", "kreuz",
          "robustheit", "sensitivitaet", "manuskript", "supplement")
LAUF_MUSTER = r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?"
SAAT_PHASE = ["model_results.pkl", "tem_metrics.csv", "topic_proportions_yearly.csv", "topic_keywords.csv",
              "topic_assignments.csv", "reference_overlap_p{nr}.csv", "topic_quality_per_topic.csv",
              "topic_quality_summary.json"]
SAAT_KREUZ = ["topic_matches_mutual.csv", "topic_matches_best_p1_to_p2.csv", "topic_matches_full.csv",
              "match_diagnostics.txt"]
INDIKATOR_DATEI = "indicators_18.csv"          # config.INDICATOR_FILE; die Gegenprobe setzt eine andere
ERGEBNIS_DATEIEN = ["indicators_18.csv", "dimension_scores.csv", "signal_memberships.csv", "zugehoerigkeiten.csv",
                    "multiversum_dominant.csv", "multiversum_varianten.csv", "schritt2_18_ergebnis.json"]
# Neue Rechenregeln und die Schritte, die sie betreffen: Aendert sich eine, bleiben die uebrigen Schritte gueltig. Genannt ist
# die Gruppe eines Schritts ("2", "5", "E.3") oder, wo nur einzelne Schritte einer Gruppe betroffen sind, seine Kennung ("R.2").
REGEL_NUR = {"REF_BASISPAARE": ("E.3",), "REF_TOPICPAARE": ("E.3",), "TOPIC_GUETE_STOPPWOERTER": ("E.4",),
             "DI3_OHNE_LAENDER": ("2",), "BEGRIFFE_GLEICHSTAND": ("E.1",), "BEGRIFFE_WOERTLICH": ("E.2", "5c"),
             "DS1_SPANNE": ("2",), "ZITATIONEN_OHNE_LAUFENDES_JAHR": ("5",), "EFA_KMO_MIN": ("3", "S"),
             "SENSITIVITY_MIN_TOPIC_SIZE_GRID": ("5",), "SENSITIVITAET_WIEDERFINDEN": ("5",),
             "NULLMODELL_P": ("R.2", "R.3"), "EXTVAL_MIN_TOPICS": ("3b",), "UEBERGAENGE_ZUFALL": ("6",)}
NICHT_FUER_EINHEITEN = ("REVIEW_ABSENCE_PRIOR", "Y_MIN", "Y_MAX", "Y_CUTOFF", "CURRENT_YEAR")
CODE_ORDNER = ("", "phasenschalter", "v26_entwicklung")   # Skripte des Laufs, ohne Tests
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


# Aus berichteter_lauf/neulauf_voll.py (woertlich), dort vor der EFA des berichteten Laufs gesetzt:
# factor_analyzer 0.5.1 (neueste Fassung) ruft check_array(force_all_finite=...). scikit-learn hat den
# Parameter in 1.6 in ensure_all_finite umbenannt und in 1.8 entfernt; die Pipeline-Umgebung hat 1.8.0.
# Der Aufsatz übersetzt nur das Schlüsselwort und greift nur, wenn der alte Name fehlt.
KOMPAT = r'''
def _kompat_sklearn():
    import inspect
    import sklearn.utils.validation as _v
    if "force_all_finite" in inspect.signature(_v.check_array).parameters:
        return False
    _orig = _v.check_array
    def check_array(*args, force_all_finite=None, **kwargs):
        if force_all_finite is not None and "ensure_all_finite" not in kwargs:
            kwargs["ensure_all_finite"] = force_all_finite
        return _orig(*args, **kwargs)
    import factor_analyzer.factor_analyzer as _fa
    import factor_analyzer.confirmatory_factor_analyzer as _cfa
    _fa.check_array = check_array
    _cfa.check_array = check_array
    return True
'''
KOMPAT_AN = ("print('Aufsatz scikit-learn/factor_analyzer:', "
             "'aktiv' if _kompat_sklearn() else 'nicht nötig', flush=True)\n")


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


def commit_lesen(basis):
    """Commit des Pipelineordners aus den Dateien unter .git, ohne git aufzurufen; None ohne Repository. Ob der
    Arbeitsstand davon abweicht, zeigt nur der Codestand."""
    g = Path(basis) / ".git"
    try:
        if g.is_file():                                   # Arbeitsbaum: Verweis auf den eigentlichen Ordner
            g = (Path(basis) / g.read_text(encoding="utf-8").split("gitdir:", 1)[1].strip()).resolve()
        kopf = (g / "HEAD").read_text(encoding="utf-8").strip()
        if not kopf.startswith("ref:"):
            return kopf
        ref = kopf[4:].strip()
        gemeinsam = g / "commondir"
        orte = [g] + ([(g / gemeinsam.read_text(encoding="utf-8").strip()).resolve()] if gemeinsam.is_file() else [])
        for o in orte:
            if (o / ref).is_file():
                return (o / ref).read_text(encoding="utf-8").strip()
            if (o / "packed-refs").is_file():
                for z in (o / "packed-refs").read_text(encoding="utf-8").splitlines():
                    if z.endswith(" " + ref):
                        return z.split()[0]
    except (OSError, IndexError, UnicodeDecodeError):
        pass
    return None


def codestand():
    """Pruefsummen der Skripte des Laufs (Pipelineordner, phasenschalter, v26_entwicklung; ohne Tests) und Commit."""
    dateien = {}
    for o in CODE_ORDNER:
        for f in sorted((V26 / o).glob("*.py")):
            if not f.name.startswith("test_"):
                dateien[str(f.relative_to(V26))] = sha256(f)[:16]
    gesamt = hashlib.sha256(json.dumps(dateien, sort_keys=True).encode("utf-8")).hexdigest()[:16]
    return {"code": gesamt, "commit": commit_lesen(V26), "dateien": dateien}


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
        if not self.trocken and not re.fullmatch(LAUF_MUSTER, self.lauf):
            raise Abbruch("--lauf <Laufkennung> angeben (wie im V2.6-Protokoll, etwa W-20261204)")
        self.ohne_schwer = a.ohne_schwer
        self.erneut = bool(getattr(a, "erneut", False))
        self.schritte = [s.strip() for s in (getattr(a, "schritte", None) or "").split(",") if s.strip()]
        self.gegenprobe = {}
        if getattr(a, "gegenprobe", None):
            self.gegenprobe = json.loads(Path(a.gegenprobe).expanduser().read_text(encoding="utf-8"))
        self.fehlgeschlagen = []
        self.nur = [s.strip() for s in a.nur.split(",")] if a.nur else list(STUFEN)
        for s in self.nur:
            if s not in STUFEN:
                raise Abbruch(f"Unbekannte Stufe {s}; moeglich: {', '.join(STUFEN)}")
        self.pruefe_erneut(a)
        if self.F.variante not in VARIANTEN:
            raise Abbruch(f"Variante {self.F.variante} unbekannt; moeglich: {', '.join(VARIANTEN)}")
        # Stufe sensitivitaet: eigener Lauf zum Nachrechnen, Raster und Auswahl fuer Proben
        self.sens_lauf = (getattr(a, "sens_lauf", None) or "").strip() or None
        self.sens_raster = getattr(a, "sens_raster", None) or None
        self.sens_nur = (getattr(a, "sens_nur", None) or "").strip() or None
        if (self.sens_lauf or self.sens_raster or self.sens_nur) and "sensitivitaet" not in self.nur:
            raise Abbruch("--sens-lauf, --sens-raster und --sens-nur gelten nur zusammen mit der Stufe sensitivitaet")
        if self.sens_lauf and (not re.fullmatch(LAUF_MUSTER, self.sens_lauf) or self.sens_lauf == self.lauf):
            raise Abbruch("--sens-lauf braucht eine eigene Laufkennung (wie --lauf, aber eine andere)")
        if self.sens_lauf and "schritt2" in self.nur:
            raise Abbruch("--sens-lauf rechnet die Sensitivitaet zu einem abgeschlossenen Schritt 2 nach; die Stufe "
                          "schritt2 dann nicht zusammen damit aufrufen")
        if self.sens_raster not in (None, "voll", "klein"):
            raise Abbruch("--sens-raster ist voll oder klein")
        # step 2 with the sentence values of a finished run
        self.satzwerte_von = (getattr(a, "satzwerte_von", None) or "").strip() or None
        if self.satzwerte_von and ("schritt2" not in self.nur or self.satzwerte_von == self.lauf
                                   or not re.fullmatch(LAUF_MUSTER, self.satzwerte_von)):
            raise Abbruch("--satzwerte-von names another, finished run (like --lauf) and holds for the stage schritt2 only")
        self.pruefe_ziel()
        self.D, self.E, self.R = self.ziel, self.ziel / "einheiten", self.ziel / self.F.variante
        self.logs = self.ziel / "logs"
        self.hinweise = []
        self.nur_pruefen = False      # vergleicht nur die Staende (veraltete_schritte), rechnet und schreibt nichts
        self._code = None
        self.herkunft = {"schritte": []}
        f = self.ziel / "felder_lauf_herkunft.json"
        if f.exists():
            self.herkunft = json.loads(f.read_text(encoding="utf-8"))

    def pruefe_erneut(self, a):
        """--erneut: Stufen der Auswertung, dazu einzelne Schritte E.2 bis E.5; nie Daten, Einheiten selbst oder Schritt 2."""
        if self.schritte and not self.erneut:
            raise Abbruch("--schritte gilt nur zusammen mit --erneut")
        if not self.erneut:
            return
        einzeln = [s for s in self.schritte if re.fullmatch(r"E\.[2-5](\.\d+)?", s)]
        falsch = [s for s in self.schritte if s[:2] in ("D.", "E.") and s not in einzeln]
        vorne = [s for s in self.nur if s in ("daten", "schritt2") or (s == "einheiten" and (not einzeln or falsch))
                 or (s == "saat" and "einheiten" not in self.nur)]
        if not a.nur or vorne or falsch:
            raise Abbruch("--erneut gilt nur zusammen mit --nur und nur fuer die Stufen der Auswertung ab ergebnis. In der "
                          "Stufe einheiten lassen sich die Schritte E.2 bis E.5 wiederholen, einzeln genannt: --nur "
                          "einheiten,saat --erneut --schritte E.3")

    @property
    def code(self):
        """Pruefsumme ueber alle Skripte des Laufs, je Aufruf einmal gerechnet."""
        if self._code is None:
            self._code = codestand()
        return self._code["code"]

    def pruefe_ziel(self):
        z, v = self.ziel, V26.resolve()
        if v not in z.parents:
            raise Abbruch(f"Ziel muss im Pipelineordner liegen: {z}")
        for name in GESCHUETZT:
            d = (V26 / name).resolve()
            if z == d or d in z.parents or z in d.parents:
                raise Abbruch(f"Ziel darf nicht auf {name} zeigen oder darin liegen")
        if not z.relative_to(v).parts[0].startswith("output_"):
            raise Abbruch(f"Ziel muss in einem Ordner liegen, dessen Name mit output_ beginnt ({z.name}); nur solche "
                          "Ordner schliesst .gitignore ganz aus")

    def config(self):
        F = self.F
        return {"REVIEW_ABSENCE_PRIOR": VARIANTEN[F.variante], "Y_MIN": F.y_min, "Y_MAX": F.y_max,
                "Y_CUTOFF": F.y_cutoff, "CURRENT_YEAR": F.current_year, **F.rechenregeln()}

    def speichern(self):
        if self.trocken:
            return
        self.ziel.mkdir(parents=True, exist_ok=True)
        (self.ziel / "felder_lauf_herkunft.json").write_text(
            json.dumps(self.herkunft, ensure_ascii=False, indent=1, default=str), encoding="utf-8")

    def log(self, text):
        if self.nur_pruefen:
            return
        print(text, flush=True)
        if not self.trocken:
            self.logs.mkdir(parents=True, exist_ok=True)
            with open(self.logs / "felder_lauf.log", "a", encoding="utf-8") as f:
                f.write(text + "\n")


PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
_SHA = {}


def sha_einmal(p):
    """SHA-256 einer Datei, je Aufruf des Treibers nur einmal gerechnet, solange Groesse und Aenderungszeit gleich sind."""
    p = Path(p).resolve()
    st = p.stat()
    schluessel = (str(p), st.st_size, st.st_mtime_ns)
    if schluessel not in _SHA:
        _SHA[schluessel] = sha256(p)
    return _SHA[schluessel]


def protokolliere(ctx, pfad, zweck, phase=None):
    """Vor dem Lesen: Eintrag ins Zugriffsprotokoll der explorativen Auswertungen (Format wie zugriff.lies)."""
    p = Path(pfad).resolve()
    if ctx.trocken:
        return p
    e = {"zeit_utc": jetzt(), "datei": os.path.relpath(p, V26.resolve()), "groesse": p.stat().st_size,
         "sha256": sha_einmal(p), "zweck": zweck, "skript": "phasenschalter/felder_lauf.py", "phase": phase,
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


def spec(ctx, modul, argv, vorher="", aufruf="m.main()", config=True, eingaben=(), liest=()):
    """Angaben fuer einen Schritt. eingaben: Dateien, die er liest und deren Pruefsummen zu seinem Stand gehoeren; liest:
    dasselbe fuer Eingaben mit Eintrag im Zugriffsprotokoll, je (Datei, Zweck, Phase)."""
    cfg = ctx.config() if config else {}
    if config:
        cfg.update(ctx.gegenprobe.get("config", {}))
    vorher = vorher + ctx.gegenprobe.get("vorher", {}).get(modul, "")
    argv = list(argv) + list(ctx.gegenprobe.get("argv", {}).get(modul, []))
    return {"modul": modul, "argv": [modul + ".py"] + [str(x) for x in argv], "cwd": str(V26),
            "config": cfg,
            "pfade": {"D": str(ctx.D), "E": str(ctx.E), "R": str(ctx.R), "K": str(ctx.kati or "")},
            "vorher": vorher, "aufruf": aufruf, "eingaben": [str(p) for p in eingaben],
            "liest": [(str(p), zweck, phase) for p, zweck, phase in liest]}


# ---------------------------------------------------------------- Stand eines Schritts

def kurzliste(werte, n=8):
    werte = [str(w) for w in werte]
    return ", ".join(werte[:n]) + (f" und {len(werte) - n} weitere" if len(werte) > n else "")


def kennung(sid):
    """Kennung ohne Variante und Laufkennung: '[prior] 5.2 (R-20270115-s)' gibt '5.2'."""
    return re.sub(r"^\[[^\]]*\]\s*|\s*\([^)]*\)$", "", sid)


def ist_auswertung(sid):
    k = kennung(sid)
    return not k.startswith(("D.", "E.")) and k != "2"


def ortsfrei(ctx, text):
    """Ordner dieses Rechners durch Namen ersetzt: Ein verschobener Pipelineordner ergibt keinen anderen Stand, ebenso ein
    anderer KATI-Ordner mit denselben Dateien (etwa nach einer neuen Uebernahme mit neuer Referenzliste)."""
    kati = [ctx.kati / ph.kati_ordner for ph in ctx.F.phasen] + [ctx.kati] if ctx.kati else []
    for ordner, name in [(ctx.ziel, "<Ziel>")] + [(k, "<KATI>") for k in kati] + [(V26.resolve(), "<Pipeline>")]:
        text = text.replace(str(ordner), name)
    return text


def eingaben_stand(ctx, dateien):
    """Pruefsummen von Eingaben, fehlende Dateien als None."""
    return {ortsfrei(ctx, str(p)): (sha_einmal(p)[:16] if Path(p).is_file() else None) for p in dateien}


def stand(ctx, sid, sp):
    """Stand eines Schritts, wie er in die Herkunft kommt: Modul, Argumente, Zeilen vor dem Aufruf, Aufruf, Werte in config
    und Pruefsummen der Eingaben. Was den Schritt nicht betrifft, bleibt aussen vor (Bezeichnungen der Phasen bei Daten
    und Einheiten, Jahresgrenzen bei den Einheiten, Regeln fuer andere Schritte)."""
    k = kennung(sid)
    vorn = k.startswith(("D.", "E."))
    gruppe = ".".join(k.split(".")[:2]) if vorn else k.split(".")[0]
    cfg = {n: w for n, w in sp["config"].items()
           if betrifft(n, gruppe, k) and not (vorn and n in NICHT_FUER_EINHEITEN)}
    vorher, aufruf = sp["vorher"], sp["aufruf"].split(", streng=")[0]
    if vorn:
        for ph in ctx.F.phasen:
            vorher, aufruf = (t.replace(repr(ph.label), "'<Bezeichnung>'") for t in (vorher, aufruf))
            aufruf = aufruf.replace(f"K / {ph.kati_ordner!r}", "K")
    s = {"modul": sp["modul"], "argumente": [ortsfrei(ctx, x) for x in sp["argv"][1:]], "vorher": ortsfrei(ctx, vorher),
         "aufruf": ortsfrei(ctx, aufruf), "config": cfg,
         "eingaben": eingaben_stand(ctx, sp["eingaben"] + [p for p, _, _ in sp["liest"]])}
    return json.loads(json.dumps(s, ensure_ascii=False))


def abweichung(alt, neu, fehlende_egal=False):
    """Worin sich zwei Staende unterscheiden, als Liste kurzer Texte ohne Inhalte; leer, wenn sie gleich sind."""
    aus = []
    for schluessel, name in (("modul", "Skript"), ("argumente", "Argumente"), ("vorher", "Phasen oder Ordner"),
                             ("aufruf", "Aufruf"), ("tabelle", "Angaben der Phasentabelle")):
        if alt.get(schluessel) != neu.get(schluessel):
            aus.append(name)
    a, b = alt.get("config") or {}, neu.get("config") or {}
    aus += [f"Einstellung {n}" for n in sorted(set(a) | set(b)) if a.get(n) != b.get(n) or (n in a) != (n in b)]
    a, b = alt.get("eingaben") or {}, neu.get("eingaben") or {}
    for n in sorted(set(a) | set(b)):
        if a.get(n) == b.get(n) or (fehlende_egal and b.get(n) is None):
            continue
        art = "neu" if a.get(n) is None else "fehlt" if b.get(n) is None else "geaendert"
        aus.append(f"Eingabe {n.replace('<Ziel>/', '')} {art}")
    return aus


def lauf_von(eintrag):
    """Laufkennung eines Eintrags; aeltere Eintraege nennen sie nur in den Argumenten von Schritt 2."""
    if eintrag.get("lauf"):
        return eintrag["lauf"]
    av = eintrag.get("argv") or []
    return av[av.index("--lauf") + 1] if "--lauf" in av[:-1] else None


def letzter(ctx, sid, lauf=None):
    """Der letzte Eintrag eines Schritts (mit lauf: unter dieser Laufkennung) oder None. Nur er zaehlt: Nach einer
    gescheiterten oder abgebrochenen Wiederholung gilt ein frueherer Erfolg nicht mehr."""
    for x in reversed(ctx.herkunft["schritte"]):
        if x["schritt"] == sid and (lauf is None or lauf_von(x) == lauf):
            return x
    return None


def will_erneut(ctx, sid):
    k = kennung(sid)
    return ctx.erneut and (not ctx.schritte or any(k == s or k.startswith(s + ".") for s in ctx.schritte))


def entscheide(ctx, sid, neu):
    """Rechnen oder nicht? Rueckgabe (rechnen, Grund). Abbruch, wenn Daten oder Einheiten mit anderen Angaben oder
    Eingaben gebildet wurden als jetzt verlangt."""
    alt = letzter(ctx, sid)
    if alt is None:
        return True, None
    if alt.get("rueckgabe") != 0:
        return True, "zuletzt abgebrochen" if alt.get("rueckgabe") is None else "zuletzt gescheitert"
    if will_erneut(ctx, sid):
        return True, "--erneut"
    if "stand" not in alt:
        return False, "ohne vermerkten Stand, nicht pruefbar"
    ab = abweichung(alt["stand"], neu)
    if ab and kennung(sid).startswith(("D.", "E.1.")):
        raise Abbruch(neuer_ordner(sid, ab))
    if ab:
        return True, "seit dem letzten Mal anders: " + kurzliste(ab)
    if ist_auswertung(sid) and lauf_von(alt) != ctx.lauf and alt.get("code") != ctx.code:
        return True, "neue Laufkennung und anderer Codestand"
    return False, None


def neuer_ordner(sid, ab):
    return (f"{sid} ist in diesem Ordner schon mit anderen Angaben oder Eingaben gerechnet: {kurzliste(ab)}. Daten und "
            "Einheiten entstehen in einem Ordner nur einmal. Fuer neue Phasen oder eine andere Lieferung eine neue wurzel "
            "in die Phasentabelle eintragen (oder --ziel <neuer Ordner>) und dort neu beginnen")


def beginne(ctx, sid, titel, modul, argv, st):
    """Eintrag in die Herkunft vor dem Rechnen, mit rueckgabe None; bricht der Treiber ab, gilt der Schritt als offen."""
    e = {"schritt": sid, "titel": titel, "modul": modul, "argv": argv, "lauf": ctx.lauf, "code": ctx.code,
         "tabelle_sha256": ctx.tabelle.sha256, "stand": st, "beginn": jetzt(), "ende": None, "sekunden": None,
         "rueckgabe": None}
    ctx.herkunft["schritte"].append(e)
    ctx.speichern()
    return e


def beende(ctx, eintrag, t0, rc):
    eintrag.update(ende=jetzt(), sekunden=round(time.time() - t0, 1), rueckgabe=rc)
    ctx.speichern()


def schritt(ctx, sid, titel, sp):
    """Ein Schritt als eigener Prozess. Rueckgabe: sein Eintrag in der Herkunft, wenn er gerechnet hat, sonst None."""
    ctx.log(f"\n{'=' * 78}\n  {sid}  {titel}\n{'=' * 78}\n  {sp['modul']} {' '.join(sp['argv'][1:])}")
    if sp["vorher"].strip():
        ctx.log("  vorher: " + sp["vorher"].strip().replace("\n", "; ")[:600])
    if sp["aufruf"] != "m.main()":
        ctx.log("  aufruf: " + sp["aufruf"][:600])
    if ctx.trocken:
        return None
    st = stand(ctx, sid, sp)
    if ctx.nur_pruefen:
        alt = letzter(ctx, sid)
        if alt and alt.get("rueckgabe") == 0 and "stand" in alt and abweichung(alt["stand"], st):
            ctx.veraltet.append(sid)
        return None
    rechnen, grund = entscheide(ctx, sid, st)
    if not rechnen:
        ctx.log(f"  schon erledigt: {sid}" + (f" ({grund})" if grund else ""))
        return None
    if grund:
        ctx.log(f"  rechnet neu: {grund}")
    for pfad, zweck, phase in sp["liest"]:
        if Path(pfad).is_file():
            protokolliere(ctx, pfad, zweck, phase)
    env = dict(os.environ)
    env.update(PYTHONDONTWRITEBYTECODE="1", MPLBACKEND="Agg", PYTHONUNBUFFERED="1")
    eintrag, t0 = beginne(ctx, sid, titel, sp["modul"], sp["argv"], st), time.time()
    auftrag = json.dumps({k: v for k, v in sp.items() if k not in ("eingaben", "liest")})
    proc = subprocess.Popen([sys.executable, "-B", "-c", BOOT, auftrag], cwd=sp["cwd"], env=env,
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    for zeile in proc.stdout:
        ctx.log("    " + zeile.rstrip("\n"))
    rc = proc.wait()
    beende(ctx, eintrag, t0, rc)
    if rc != 0:
        raise Abbruch(f"Schritt {sid} ist fehlgeschlagen (Rueckgabewert {rc})")
    ctx.log(f"  OK {sid}")
    return eintrag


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
    draussen = jahr[~((jahr >= F.phasen[0].jahr_min) & (jahr <= F.phasen[-1].jahr_max))]
    je_jahr = {("ohne Jahr" if j != j else str(int(j))): int(n)
               for j, n in draussen.value_counts(dropna=False).sort_index().items()}
    return {"zeilen_feld": int(len(df)), "je_phase": zaehl, "ausserhalb_der_phasen": ausserhalb,
            "ausserhalb_je_jahr": je_jahr}


def neue_regeln(ctx):
    return ctx.F.regeln != "berichtet"


def betrifft(regel, gruppe, kennung_=None):
    """Betrifft eine Einstellung einen Schritt? REGEL_NUR nennt Gruppen oder Kennungen; nicht genannte betreffen jeden."""
    nur = REGEL_NUR.get(regel)
    return nur is None or gruppe in nur or (kennung_ is not None and kennung_ in nur)


def regeln_fuer(werte, schritt_):
    """Die Rechenregeln, die einen Schritt betreffen (REGEL_NUR; nicht genannte betreffen jeden)."""
    return {k: w for k, w in (werte or {}).items() if betrifft(k, schritt_)}


def dokumente(datei, ph):
    """Kennung und Jahr der Dokumente, die Schritt 1 und Schritt 2 aus einer Phasendatei behalten, in deren Reihenfolge:
    Jahr im Fenster der Phase, mindestens zehn Woerter in Titel und Abstract (Filter wie step01_topic_modeling.
    load_and_clean und backtest_phase1.lade)."""
    import pandas as pd
    df = pd.read_csv(datei, usecols=["Title", "Year", "Abstract", "UID"])
    text = df["Title"].fillna("") + ". " + df["Abstract"].fillna("")
    woerter = text.map(lambda t: len(re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-]", " ", t.lower())).split()))
    jahr = pd.to_numeric(df["Year"], errors="coerce")
    drin = (jahr >= ph.jahr_min) & (jahr <= ph.jahr_max) & (woerter >= 10)
    return df.loc[drin, "UID"].astype(str).tolist(), jahr[drin].astype(int).tolist()


def pruefe_beleg(ctx):
    """Beleg der Uebernahme (kati.beleg in der Phasentabelle, geschrieben von uebernahme.py): Die Dateien im KATI-Ordner
    muessen die sein, die er nennt. Regeln der Uebernahme und Pruefsumme des Belegs kommen in die Herkunft."""
    F = ctx.F
    if not F.kati_beleg:
        if F.kati_art == "je_feld":
            ctx.hinweise.append("Die Phasentabelle nennt keinen Beleg der Uebernahme (kati.beleg); welche Regeln fuer die "
                                "Lieferung galten (Proceedings, Jahr 2027, doppelte Jahre), ist nicht geprueft")
        return
    f = ctx.kati / F.kati_beleg
    if not f.is_file():
        raise Abbruch(f"Beleg der Uebernahme fehlt: {f}")
    b = json.loads(f.read_text(encoding="utf-8"))
    ab = []
    for e in b.get("dateien") or []:
        p = ctx.kati / F.kati_ordner / e["ziel"]
        if not p.is_file():
            ab.append(f"{e['ziel']} fehlt")
        elif sha_einmal(p) != e["ziel_sha256"]:
            ab.append(f"{e['ziel']} geaendert")
    if not b.get("dateien") or b.get("tag") != F.kati_tag:
        ab.append(f"der Beleg gehoert zum Tag {b.get('tag')!r}, nicht zu {F.kati_tag!r}")
    if ab:
        raise Abbruch("Die Dateien im KATI-Ordner passen nicht zum Beleg der Uebernahme: " + ", ".join(ab))
    ctx.herkunft["uebernahme"] = {"beleg": F.kati_beleg, "sha256": sha_einmal(f), "lauf": b.get("lauf"),
                                  "regeln": b.get("regeln"), "dateien": len(b["dateien"])}
    ctx.log(f"  Uebernahme laut Beleg: {len(b['dateien'])} Dateien unveraendert, Regeln {b.get('regeln')}")


def pruefe_teilung(ctx, erg):
    """Nur nach den neuen Rechenregeln: Zahl der Publikationen je Phase gegen die Tabelle, erstes und letztes Jahr der
    Dokumente gegen jahre_feld. Rueckgabe: was nicht passt."""
    F, ab, jahre = ctx.F, [], []
    for ph in F.phasen:
        n = erg["je_phase"][ph.p]
        if ph.publikationen is not None and n != ph.publikationen:
            ab.append(f"Phase {ph.nr} hat {n} Publikationen mit Abstract, die Tabelle erwartet {ph.publikationen} "
                      "(phasen[].publikationen)")
        protokolliere(ctx, ctx.D / ph.daten_roh, "Phasendatei (Jahre der Dokumente gegen jahre_feld)", ph.nr)
        jahre += dokumente(ctx.D / ph.daten_roh, ph)[1]
    erg["jahre_der_dokumente"] = [min(jahre), max(jahre)] if jahre else None
    if not jahre:
        ab.append("keine Dokumente in den Phasen")
    elif erg["jahre_der_dokumente"] != [F.y_min, F.y_max]:
        text = (f"jahre_feld nennt {F.y_min} bis {F.y_max}, die Dokumente der Phasen reichen von {min(jahre)} bis "
                f"{max(jahre)}")
        if F.jahre_grund:
            ctx.hinweise.append(f"{text}; Grund laut Tabelle: {F.jahre_grund}")
        else:
            ab.append(text + "; jahre_feld anpassen oder den Grund in jahre_feld.grund nennen")
    return ab


def hinweis_aufbereitung(ctx, datei, wer):
    """Was die strenge Aufbereitung neben ihre Ausgabe schreibt (prepare_kati_data, <Ausgabe>_deckung.json): fehlende, aber
    erlaubte Dateien, Proceedings oder Buecher in der Basis, Kennungen mit mehreren Jahren."""
    f = ctx.D / (Path(datei).stem + "_deckung.json")
    if ctx.trocken or not f.is_file():
        return
    d, teile = json.loads(f.read_text(encoding="utf-8")), []
    if d["fehlende_dateien"]:
        teile.append("ohne " + ", ".join(phasen.ZUSATZDATEIEN[n].format(tag="<Tag>") for n in d["fehlende_dateien"]) + " (erlaubt)")
    if d["proceedings_oder_buch"]:
        teile.append(f"{d['proceedings_oder_buch']} Publikationen mit Proceedings- oder Buchtyp in der Basis")
    if d["uids_mit_mehreren_jahren"]:
        teile.append(f"{d['uids_mit_mehreren_jahren']} Kennungen mit mehreren Jahren, es zaehlt die erste Zeile")
    if teile:
        ctx.hinweise.append(f"{wer}, Aufbereitung: {'; '.join(teile)}")


def teilung(ctx, feld_csv):
    """Teilung des Feldes in die Phasendateien, als Schritt D.1t in der Herkunft. Einmal je Ordner: Aendern sich danach
    Phasen, Feld oder Phasendateien, haelt der Treiber an."""
    F, sid = ctx.F, "D.1t"
    st = teilung_stand(ctx, feld_csv)
    alt = letzter(ctx, sid)
    if alt is None and any((letzter(ctx, f"D.2.{ph.nr}") or {}).get("rueckgabe") == 0 for ph in F.phasen):
        ctx.log("  Teilung nach Jahren: schon erledigt (ohne vermerkten Stand, nicht pruefbar)")
        return
    if alt is not None and alt.get("rueckgabe") == 0:
        ab = abweichung(alt["stand"], st, fehlende_egal=True)
        for f, h in (alt.get("ausgaben") or {}).items():
            if (ctx.D / f).is_file() and sha_einmal(ctx.D / f) != h:
                ab.append(f"Phasendatei {f} geaendert")
        if ab:
            raise Abbruch(neuer_ordner("Die Teilung nach Jahren", ab))
        ctx.log("  Teilung nach Jahren: schon erledigt")
        return
    eintrag, t0 = beginne(ctx, sid, "Teilung nach Jahren", "teile_nach_jahr", [feld_csv], st), time.time()
    erg = teile_nach_jahr(ctx.D / feld_csv, F, ctx.D)
    ab = pruefe_teilung(ctx, erg) if neue_regeln(ctx) else []
    ctx.log(f"  Teilung nach Jahren: {erg}")
    ctx.herkunft["teilung"] = erg
    eintrag["ausgaben"] = {ph.daten_roh: sha_einmal(ctx.D / ph.daten_roh) for ph in F.phasen}
    beende(ctx, eintrag, t0, 1 if ab else 0)
    if ab:
        raise Abbruch("Die Daten passen nicht zur Phasentabelle: " + "; ".join(ab))


def teilung_stand(ctx, feld_csv=None):
    F = ctx.F
    return {"modul": "teile_nach_jahr",
            "tabelle": [[ph.nr, ph.jahr_min, ph.jahr_max, ph.daten_roh] for ph in F.phasen],
            "eingaben": eingaben_stand(ctx, [ctx.D / (feld_csv or feld_datei(F))])}


def feld_datei(F):
    return f"feld_{F.name}_aufbereitet.csv"


def pruefe_bereinigung(ctx, ph, eintrag):
    """Nur nach den neuen Rechenregeln: Schritt 1 liest die bereinigte Phasendatei, Schritt 2 die rohe; beide muessen
    dieselben Dokumente in derselben Folge behalten. Sonst braeche erst Schritt 2 ab, nach der Einheitenbildung."""
    for f, art in ((ph.daten_roh, "rohe"), (ph.daten_bereinigt, "bereinigte")):
        protokolliere(ctx, ctx.D / f, f"{art} Phasendatei (behalten beide dieselben Dokumente?)", ph.nr)
    roh, rein = dokumente(ctx.D / ph.daten_roh, ph)[0], dokumente(ctx.D / ph.daten_bereinigt, ph)[0]
    eintrag["dokumente"] = {"roh": len(roh), "bereinigt": len(rein), "gleiche_folge": roh == rein}
    if roh == rein:
        ctx.log(f"  Phase {ph.nr}: {len(roh)} Dokumente, roh und bereinigt dieselben")
        ctx.speichern()
        return
    nur_roh, nur_rein = sorted(set(roh) - set(rein)), sorted(set(rein) - set(roh))
    f = ctx.logs / f"dokumente_verschieden_phase{ph.nr}.csv"
    f.write_text("UID,nur_in\n" + "".join(f"{u},roh\n" for u in nur_roh) + "".join(f"{u},bereinigt\n" for u in nur_rein),
                 encoding="utf-8")
    eintrag["rueckgabe"] = 1
    ctx.speichern()
    raise Abbruch(f"Phase {ph.nr}: rohe und bereinigte Phasendatei behalten nicht dieselben Dokumente ({len(roh)} und "
                  f"{len(rein)}; {len(nur_roh)} nur roh, {len(nur_rein)} nur bereinigt; Kennungen in {f}). Schritt 2 wuerde "
                  "nach der Einheitenbildung abbrechen. Die genannten Datensaetze in der Uebernahme ausschliessen")


def stufe_daten(ctx):
    F = ctx.F
    if ctx.kati is None:
        raise Abbruch("Stufe daten braucht --kati <Ordner mit den KATI-Exporten>")
    streng = f", streng={list(F.kati_luecken)!r}" if neue_regeln(ctx) else ""

    def kati_dateien(ordner, tag, zweck, nr=None):
        muster = [phasen.KATI_BASIS] + list(phasen.ZUSATZDATEIEN.values())
        return [(ctx.kati / ordner / m.format(tag=tag), zweck, nr) for m in muster]

    if F.kati_art == "je_phase":
        for ph in F.phasen:
            schritt(ctx, f"D.1.{ph.nr}", f"Aufbereitung des KATI-Exports, {ph.label}",
                    spec(ctx, "prepare_kati_data", [], config=False,
                         aufruf=f"m.prepare_phase(phase_dir=K / {ph.kati_ordner!r}, tag={ph.kati_tag!r}, "
                                f"dst_path=D / {ph.daten_roh!r}, label={ph.label!r}{streng})",
                         liest=kati_dateien(ph.kati_ordner, ph.kati_tag, "KATI-Export der Phase (Aufbereitung)", ph.nr)))
            hinweis_aufbereitung(ctx, ph.daten_roh, f"Phase {ph.nr}")
    else:
        feld_csv = feld_datei(F)
        if neue_regeln(ctx) and not ctx.trocken:
            pruefe_beleg(ctx)
        schritt(ctx, "D.1", f"Aufbereitung des KATI-Exports, Feld {F.name}",
                spec(ctx, "prepare_kati_data", [], config=False,
                     aufruf=f"m.prepare_phase(phase_dir=K / {F.kati_ordner!r}, tag={F.kati_tag!r}, "
                            f"dst_path=D / {feld_csv!r}, label={F.name!r}{streng})",
                     liest=kati_dateien(F.kati_ordner, F.kati_tag, "KATI-Export des Feldes (Aufbereitung)")))
        hinweis_aufbereitung(ctx, feld_csv, f"Feld {F.name}")
        if not ctx.trocken:
            teilung(ctx, feld_csv)
    for ph in F.phasen:
        eintrag = schritt(ctx, f"D.2.{ph.nr}", f"Bereinigung, {ph.label}",
                          spec(ctx, "clean_pipeline_data", [], config=False,
                               aufruf=f"m.clean_phase(src_path=D / {ph.daten_roh!r}, dst_path=D / {ph.daten_bereinigt!r}, "
                                      f"label={ph.label!r})", eingaben=[ctx.D / ph.daten_roh]))
        if eintrag is not None and neue_regeln(ctx):
            pruefe_bereinigung(ctx, ph, eintrag)
    if not ctx.trocken:
        ctx.herkunft["daten_sha256"] = {f: sha_einmal(ctx.D / f) for ph in F.phasen
                                        for f in (ph.daten_roh, ph.daten_bereinigt)}
        ctx.speichern()


def sp_einheiten(ctx, ph):
    """Angaben fuer E.1, die Einheitenbildung einer Phase."""
    return spec(ctx, "run_phase", [ph.nr],
                vorher=f"m.BASE_DIR = E\nm.PARENT_DIR = D\nm.PHASES = {phasen_dict(ctx.F, 'daten_bereinigt')!r}\n",
                liest=[(ctx.D / ph.daten_bereinigt, "bereinigte Phasendatei (Schritt 1)", ph.nr)])


def pruefe_grundlage(ctx):
    """Vor jedem Aufruf, gleich welche Stufen er nennt: Phasen und Daten muessen die sein, mit denen dieser Ordner gebildet
    wurde. Sonst traefen neue Angaben der Tabelle auf alte Einheiten. Fehlende Zwischendateien stoeren hier nicht."""
    F, ab = ctx.F, []
    alt = letzter(ctx, "D.1t") if F.kati_art == "je_feld" else None
    if alt and alt.get("rueckgabe") == 0:
        ab += [f"Teilung: {x}" for x in abweichung(alt["stand"], teilung_stand(ctx), fehlende_egal=True)]
    for ph in F.phasen:
        alt = letzter(ctx, f"E.1.{ph.nr}")
        if alt and alt.get("rueckgabe") == 0 and "stand" in alt:
            neu = stand(ctx, f"E.1.{ph.nr}", sp_einheiten(ctx, ph))
            ab += [f"Phase {ph.nr}: {x}" for x in abweichung(alt["stand"], neu, fehlende_egal=True)]
    if ab:
        raise Abbruch(neuer_ordner("Die Grundlage", ab))


def hinweis_referenzen(ctx, ph):
    """Luecken der Referenzliste aus der Abdeckung, die step02b nach den neuen Rechenregeln schreibt; nur eine Meldung, weil
    auch der berichtete Lauf mit einer gekappten Liste gerechnet ist."""
    f = ctx.E / ph.ausgabe / f"reference_overlap_p{ph.nr}_abdeckung.json"
    if ctx.trocken or not neue_regeln(ctx) or not f.is_file():
        return
    a, teile = json.loads(f.read_text(encoding="utf-8")), []
    if (a.get("anteil") or 0) < 0.5:
        teile.append(f"nur {100 * (a.get('anteil') or 0):.0f} Prozent der Dokumente haben Referenzen")
    if a.get("auffaellige_jahre"):
        teile.append(f"wenig Referenzen in den Jahren {kurzliste(a['auffaellige_jahre'])}")
    if a["topics_mit_wert"] < a["topics"]:
        teile.append(f"{a['topics'] - a['topics_mit_wert']} von {a['topics']} Topics ohne Wert")
    if teile:
        ctx.hinweise.append(f"Phase {ph.nr}, Referenzliste: {'; '.join(teile)}. Vor der Abbildung zur Referenzkohaerenz die "
                            "Lieferung pruefen")


def stufe_einheiten(ctx):
    F = ctx.F
    if ctx.kati is None:
        raise Abbruch("Stufe einheiten braucht --kati (Referenzlisten fuer step02b)")
    for ph in F.phasen:
        schritt(ctx, f"E.1.{ph.nr}", f"Einheitenbildung (SBERT, UMAP, HDBSCAN), {ph.label}", sp_einheiten(ctx, ph))
    for q in F.paare:
        a, b = F.phase(q.von), F.phase(q.nach)
        schritt(ctx, f"E.2.{q.von}{q.nach}", f"Topic-Matching zwischen Phase {q.von} und {q.nach} (step01b)",
                spec(ctx, "step01b_cross_phase_matching",
                     ["--phase1-dir", ctx.E / a.ausgabe, "--phase2-dir", ctx.E / b.ausgabe, "--out-dir", ctx.E / q.ausgabe,
                      "--with-sbert"],
                     eingaben=[ctx.E / x.ausgabe / f for x in (a, b) for f in ("topic_keywords.csv", "model_results.pkl")]))
    for ph in F.phasen:
        refs = ctx.kati / ph.kati_ordner / ph.kati_refs
        schritt(ctx, f"E.3.{ph.nr}", f"Referenzueberlappung (step02b), {ph.label}",
                spec(ctx, "step02b_run_with_kati",
                     ["--phase", ph.nr, "--kati-refs", refs,
                      "--topics", ctx.E / ph.ausgabe / "topic_assignments.csv",
                      "--out", ctx.E / ph.ausgabe / f"reference_overlap_p{ph.nr}.csv"],
                     eingaben=[ctx.E / ph.ausgabe / "topic_assignments.csv"],
                     liest=[(refs, "Referenzliste der Phase (step02b)", ph.nr)]))
        hinweis_referenzen(ctx, ph)
    pc = {ph.p: {"input_csv": f"D / {ph.daten_bereinigt!r}", "model_pkl": f"E / {ph.ausgabe!r} / 'model_results.pkl'",
                 "output_dir": f"E / {ph.ausgabe!r}", "year_min": ph.jahr_min, "year_max": ph.jahr_max} for ph in F.phasen}
    pc_code = "{" + ", ".join(f"{k!r}: {{" + ", ".join(f"{kk!r}: {vv}" for kk, vv in v.items()) + "}" for k, v in pc.items()) + "}"
    schritt(ctx, "E.4", "Topic-Qualitaet: Kohaerenz und Diversitaet (step03c)",
            spec(ctx, "step03c_topic_quality", [], vorher=f"m.ROOT = E\nm.PHASE_CONFIG = {pc_code}\n",
                 eingaben=[ctx.E / ph.ausgabe / "model_results.pkl" for ph in F.phasen],
                 liest=[(ctx.D / ph.daten_bereinigt, "bereinigte Phasendatei (Topic-Qualitaet)", ph.nr) for ph in F.phasen]))
    if not ctx.ohne_schwer:
        for ph in F.phasen:
            schritt(ctx, f"E.5.{ph.nr}", f"Reproduzierbarkeit der Einheiten in dieser Umgebung, {ph.label}",
                    spec(ctx, "pruefe_reproduzierbarkeit",
                         ["--phase", ph.nr, "--dir", ctx.E / ph.ausgabe, "--out", ctx.E / f"reproduzierbarkeit_phase{ph.nr}.json"],
                         vorher="m.BASE_DIR = E\n", eingaben=[ctx.E / ph.ausgabe / "model_results.pkl"]))


def stufe_saat(ctx):
    F = ctx.F
    ctx.log(f"\n[{F.variante}] Uebernahme aus einheiten/ (Schritt 1, 1b, 2b, 3c)")
    if ctx.trocken:
        return
    paare = [(ctx.E / ph.ausgabe / f.format(nr=ph.nr), ctx.R / ph.ausgabe / f.format(nr=ph.nr))
             for ph in F.phasen for f in SAAT_PHASE]
    paare += [(ctx.E / q.ausgabe / f, ctx.R / q.ausgabe / f) for q in F.paare for f in SAAT_KREUZ]
    liste = {}
    fehlend = [str(src.relative_to(ctx.ziel)) for src, _ in paare if not src.is_file()]
    if fehlend:
        raise Abbruch(f"Fuer die Uebernahme aus einheiten/ fehlen {len(fehlend)} Dateien, etwa {fehlend[0]}; zuerst die "
                      "Stufe einheiten rechnen")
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
    pruefe_dokumente(ctx)
    ab = quellen_abweichung(ctx, lambda ph: ctx.R / ph.ausgabe / "schritt2_18_ergebnis.json")
    if ab:
        ctx.hinweise.append(f"Die Ergebnisse von Schritt 2 im Ergebnisordner gehoeren nicht zu diesem Stand ({'; '.join(ab)}); "
                            "schritt2 und ergebnis mit neuer Laufkennung rechnen")


def pruefe_dokumente(ctx):
    """Schritt 2 ordnet die Labels den Dokumenten der rohen Phasendatei ueber die Zeilenfolge zu. Hier, vor Schritt 2: Die
    Kennungen der Dokumente aus der rohen Datei stehen in derselben Folge wie in topic_assignments.csv. Fehlt eine der
    Dateien oder die Spalte UID, entfaellt die Pruefung."""
    import pandas as pd
    for ph in ctx.F.phasen:
        roh, zug = ctx.D / ph.daten_roh, ctx.R / ph.ausgabe / "topic_assignments.csv"
        if not roh.is_file() or not zug.is_file() or "UID" not in pd.read_csv(roh, nrows=0).columns:
            ctx.hinweise.append(f"Phase {ph.nr}: Folge der Dokumente nicht geprueft (Phasendatei oder UID fehlt)")
            continue
        protokolliere(ctx, roh, "Phasendatei (Folge der Kennungen gegen topic_assignments.csv)", ph.nr)
        a, b = dokumente(roh, ph)[0], pd.read_csv(zug, usecols=["UID"])["UID"].astype(str).tolist()
        if a != b:
            stelle = next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
            raise Abbruch(f"Phase {ph.nr}: Die Dokumente der rohen Phasendatei ({len(a)}) und der Topic-Zuordnung ({len(b)}) "
                          f"stehen nicht in derselben Folge (erste Abweichung in Zeile {stelle + 1}). Schritt 2 ordnete die "
                          "Topics falschen Dokumenten zu")
        ctx.log(f"  Phase {ph.nr}: {len(a)} Dokumente in derselben Folge wie die Topic-Zuordnung")


def quellen_abweichung(ctx, datei):
    """Gehoeren Ergebnisse von Schritt 2 zu Einheiten, Daten und Tabelle? datei(ph) nennt schritt2_18_ergebnis.json; fehlt
    sie (Gegenprobe, Lauf vor Schritt 2), entfaellt die Pruefung. Rueckgabe: was nicht passt."""
    F, ab, regel = ctx.F, [], etikett_regel()
    for ph in F.phasen:
        f = datei(ph)
        if not f.is_file():
            continue
        e = json.loads(f.read_text(encoding="utf-8"))
        quellen, s = e.get("quellen") or {}, e.get("schalter") or {}
        gerechnet = (e.get("etikett") or {}).get("regel", "2.7")      # runs before V2.8 do not name a label rule
        if gerechnet != regel:
            ab.append(f"Phase {ph.nr}: labels after rule {gerechnet}, now {regel}")
        for schluessel, p, name in (("daten_sha16", ctx.D / ph.daten_roh, "Phasendatei geaendert"),
                                    ("model_results_sha16", ctx.R / ph.ausgabe / "model_results.pkl", "andere Einheiten")):
            if quellen.get(schluessel) and p.is_file() and sha_einmal(p)[:16] != quellen[schluessel]:
                ab.append(f"Phase {ph.nr}: {name}")
        for k, soll in (("fenster", [ph.jahr_min, ph.jahr_max]), ("neu_ab", ph.neu_ab), ("kohorte_ab", ph.kohorte_ab),
                        ("ds3_prior", VARIANTEN[F.variante]), ("regeln", F.regeln),
                        ("jahre_feld", [F.y_min, F.y_max, F.y_cutoff, F.current_year])):
            if k in s and s[k] != soll:
                ab.append(f"Phase {ph.nr}: {k} {s[k]}, jetzt {soll}")
        if "regeln" in s and s["regeln"] == F.regeln:         # Laeufe vor dem 22.12.2026 nennen keine Rechenregeln
            ist, soll = regeln_fuer(s.get("rechenregeln"), "2"), regeln_fuer(F.rechenregeln(), "2")
            ab += [f"Phase {ph.nr}: Rechenregel {k} {ist.get(k, 'nicht genannt')}, jetzt {soll.get(k, 'keine')}"
                   for k in sorted(set(ist) | set(soll)) if ist.get(k) != soll.get(k)]
    return ab


def pruefe_ergebnis(ctx, datei, wo):
    ab = quellen_abweichung(ctx, datei)
    if ab:
        raise Abbruch(f"Die Ergebnisse von Schritt 2 {wo} gehoeren nicht zu den Einheiten, Daten oder Angaben, die jetzt "
                      f"gelten: {'; '.join(ab)}. Schritt 2 mit neuer Laufkennung rechnen (--nur schritt2,ergebnis --lauf <neu>), "
                      "danach die Auswertung")


def hinweis_anderer_lauf(ctx):
    """Im Ergebnisordner liegt immer nur ein Lauf von Schritt 2, der zuletzt uebernommene. Sagt, wenn es nicht der von --lauf
    ist; eine Auswertung unter eigener Laufkennung bleibt moeglich."""
    laeufe = set()
    for ph in ctx.F.phasen:
        f = ctx.R / ph.ausgabe / "schritt2_18_ergebnis.json"
        if f.is_file():
            laeufe.add(json.loads(f.read_text(encoding="utf-8")).get("lauf"))
    andere = sorted(x for x in laeufe if x and x != ctx.lauf)
    if andere:
        ctx.hinweise.append(f"Die Auswertung beruht auf Schritt 2 aus dem Lauf {', '.join(andere)}, nicht aus {ctx.lauf}. Mit "
                            f"--nur ergebnis kommen die Ergebnisse eines anderen Laufs in den Ergebnisordner")


def sens_schalter(ctx):
    """Die Schalter, mit denen schritt2_18.py die Sensitivitaet als weiteren Teil je Phase rechnet."""
    return (["--sensitivitaet"] + (["--sens-raster", ctx.sens_raster] if ctx.sens_raster else [])
            + (["--sens-nur", ctx.sens_nur] if ctx.sens_nur else []))


def stufe_schritt2(ctx):
    """Schritt 2 mit den 18 Fassungen fuer alle Phasen: schritt2_18.py alles (eigener Lauf des Phasenschalters im Modus
    rechnung mit derselben Laufkennung; die Lesezugriffe protokolliert phase.py). Steht in diesem Aufruf auch die Stufe
    sensitivitaet an, rechnet derselbe Lauf die Sensitivitaet mit (ausser mit --ohne-schwer und in der Gegenprobe)."""
    F = ctx.F
    argv = [str(HIER / "schritt2_18.py"), "alles", "--feld", F.name, "--lauf", ctx.lauf or "<Laufkennung>",
            "--basis", str(ctx.ziel)]
    st = schritt2_stand(ctx, argv[1:])
    if ctx.satzwerte_von:                     # not part of the state either: the same values from a finished run
        argv += ["--satzwerte-von", ctx.satzwerte_von]
    if "sensitivitaet" in ctx.nur and not ctx.ohne_schwer and not ctx.gegenprobe.get("sensitivitaet"):
        argv += sens_schalter(ctx)            # gehoert nicht zum Stand: Ohne sie gerechnet, hilft --sens-lauf
    rufe_schritt2(ctx, f"[{F.variante}] 2", "Schritt 2 mit den 18 Fassungen von V2.6, alle Phasen", argv, st)


def schritt2_stand(ctx, argv):
    """Stand eines Laufs von Schritt 2: Argumente, die Angaben der Phasentabelle, die phase.py daraus uebernimmt, und
    Pruefsummen der Eingaben (rohe Phasendateien und Einheiten)."""
    F = ctx.F
    if ctx.trocken:
        return None
    s = {"modul": "phasenschalter/schritt2_18.py", "argumente": [ortsfrei(ctx, x) for x in argv],
         "config": {"LABEL_RULE": etikett_regel()},
         "tabelle": {"jahre_feld": [F.y_min, F.y_max, F.y_cutoff, F.current_year], "variante": F.variante,
                     "regeln": regeln_fuer(F.rechenregeln(), "2"),
                     "phasen": [[ph.nr, ph.jahr_min, ph.jahr_max, ph.neu_ab, ph.kohorte_ab, ph.daten_roh, ph.ausgabe]
                                for ph in F.phasen]},
         "eingaben": eingaben_stand(ctx, [p for ph in F.phasen
                                          for p in (ctx.D / ph.daten_roh, ctx.R / ph.ausgabe / "model_results.pkl")])}
    return json.loads(json.dumps(s, ensure_ascii=False))


def rufe_schritt2(ctx, sid, titel, argv, st):
    """Ein Aufruf von schritt2_18.py als eigener Prozess, in der Herkunft vermerkt; scheitert er, bricht der Treiber ab.
    Erledigt ist er je Laufkennung: Unter einer neuen rechnet Schritt 2 neu. Derselbe Lauf mit anderen Angaben oder
    Eingaben wird verweigert; --erneut gilt hier nicht."""
    ctx.log(f"\n{'=' * 78}\n  {sid}  {titel}\n{'=' * 78}\n  " + " ".join(argv[1:]))
    if ctx.trocken or ctx.nur_pruefen:
        return
    alt = letzter(ctx, sid, ctx.lauf)
    if alt is not None and alt.get("rueckgabe") == 0:
        ab = abweichung(alt["stand"], st) if "stand" in alt else []
        if ab:
            raise Abbruch(f"Schritt 2 ist unter dieser Laufkennung schon mit anderen Angaben oder Eingaben gerechnet: "
                          f"{', '.join(ab)}. Ein Lauf von Schritt 2 wird nicht ueberschrieben; eine neue Laufkennung nehmen")
        ctx.log(f"  schon erledigt: {sid}" + ("" if "stand" in alt else " (ohne vermerkten Stand, nicht pruefbar)"))
        return
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_") or k == "V26_PHASENTABELLE"}
    env.update(PYTHONDONTWRITEBYTECODE="1", PYTHONUNBUFFERED="1")
    eintrag, t0 = beginne(ctx, sid, titel, "phasenschalter/schritt2_18.py", argv[1:], st), time.time()
    proc = subprocess.Popen([sys.executable, "-I", "-B"] + argv, cwd=V26, env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1)
    for zeile in proc.stdout:
        ctx.log("    " + zeile.rstrip("\n"))
    rc = proc.wait()
    beende(ctx, eintrag, t0, rc)
    if rc != 0:
        raise Abbruch(f"Schritt {sid} ist fehlgeschlagen (Rueckgabewert {rc})")
    ctx.log(f"  OK {sid}")


# ---------------------------------------------------------------- Stufen der Auswertung (ab Schritt 3)

def versuche(ctx, sid, titel, sp):
    """Wie schritt(); ein gescheiterter Schritt haelt die uebrigen nicht auf und wird am Ende gemeldet."""
    try:
        schritt(ctx, sid, titel, sp)
    except Abbruch as ex:
        ctx.fehlgeschlagen.append(sid)
        ctx.log(f"  GESCHEITERT {sid}: {ex}; weiter mit den uebrigen Schritten")


def aus_ergebnis(ctx, phasen_, namen):
    """Dateien aus den Ergebnisordnern der Phasen, als Eingaben eines Schritts."""
    return [ctx.R / ph.ausgabe / n.format(nr=ph.nr) for ph in phasen_ for n in namen]


def indikator_datei(ctx):
    return ctx.gegenprobe.get("config", {}).get("INDICATOR_FILE", INDIKATOR_DATEI)


def phasen_vorher(F):
    """Setzt im Aufrufer eines Schritts je Phase Ordner und Phasen aus der Tabelle (wie E.1 fuer run_phase)."""
    return f"m.BASE_DIR = R\nm.PARENT_DIR = D\nm.PHASES = {phasen_dict(F, 'daten_roh')!r}\n"


def stufe_ergebnis(ctx):
    F = ctx.F
    ordner = ctx.R / "v26" / (ctx.lauf or "<Laufkennung>")
    if not ctx.trocken:
        pruefe_ergebnis(ctx, lambda ph: ordner / ph.p / "schritt2_18_ergebnis.json", f"im Lauf {ctx.lauf}")
    for ph in F.phasen:
        quelle = f"R / 'v26' / {ctx.lauf or '<Laufkennung>'!r} / {ph.p!r}"
        schritt(ctx, f"[{F.variante}] 2e.{ph.nr}", f"Ergebnisse von Schritt 2 in den Ergebnisordner, {ph.label}",
                spec(ctx, "ergebnis18", [], aufruf=f"m.uebernimm({quelle}, R / {ph.ausgabe!r})",
                     eingaben=[ordner / ph.p / n for n in ERGEBNIS_DATEIEN]))


def stufe_efa(ctx):
    F = ctx.F
    for ph in F.phasen:
        versuche(ctx, f"[{F.variante}] 3.{ph.nr}", f"EFA/PCA, {ph.label}",
                 spec(ctx, "run_phase_efa", [ph.nr], vorher=phasen_vorher(F) + KOMPAT + KOMPAT_AN,
                      eingaben=aus_ergebnis(ctx, [ph], [indikator_datei(ctx)])))


def stufe_validierung(ctx):
    F = ctx.F
    for ph in F.phasen:
        versuche(ctx, f"[{F.variante}] 3b.{ph.nr}", f"Externe Validierung, {ph.label}",
                 spec(ctx, "run_phase_validation", [ph.nr], vorher=phasen_vorher(F),
                      eingaben=aus_ergebnis(ctx, [ph], [indikator_datei(ctx), "topic_assignments.csv"]),
                      liest=[(ctx.D / ph.daten_roh, "Phasendatei (externe Validierung: RTW und CTW je Dokument)", ph.nr)]))


def stufe_abbildungen(ctx):
    F = ctx.F
    for ph in F.phasen:
        versuche(ctx, f"[{F.variante}] 4.{ph.nr}", f"Abbildungen, {ph.label}",
                 spec(ctx, "run_phase_viz", [ph.nr], vorher=phasen_vorher(F),
                      eingaben=aus_ergebnis(ctx, [ph], ["signal_memberships.csv", "dimension_scores.csv", "tem_metrics.csv",
                                                        "topic_keywords.csv", "topic_assignments.csv"])))


def stufe_kreuz(ctx):
    F = ctx.F
    for q in F.paare:
        a, b = F.phase(q.von), F.phase(q.nach)
        versuche(ctx, f"[{F.variante}] 6.{q.von}{q.nach}", f"Uebergaenge zwischen Phase {q.von} und {q.nach} (step06)",
                 spec(ctx, "step06_cross_phase_transitions",
                      ["--phase1-dir", ctx.R / a.ausgabe, "--phase2-dir", ctx.R / b.ausgabe, "--cross-dir", ctx.R / q.ausgabe],
                      eingaben=aus_ergebnis(ctx, [a, b], ["signal_memberships.csv"])
                      + [ctx.R / q.ausgabe / "topic_matches_mutual.csv"]))
        vorher = (f"m.P1_DIR = R / {a.ausgabe!r}\nm.P2_DIR = R / {b.ausgabe!r}\nm.CROSS_DIR = R / {q.ausgabe!r}\n"
                  f"m.P1_NR, m.P2_NR = {a.nr}, {b.nr}\n"
                  f"m.P1_JAHRE, m.P2_JAHRE = ({a.jahr_min}, {a.jahr_max}), ({b.jahr_min}, {b.jahr_max})\n")
        versuche(ctx, f"[{F.variante}] 4b.{q.von}{q.nach}", f"Abbildungen ueber Phase {q.von} und {q.nach} (step04b)",
                 spec(ctx, "step04b_cross_phase_viz", [], vorher=vorher, aufruf="m.run()",
                      eingaben=aus_ergebnis(ctx, [a, b], ["signal_memberships.csv", "dimension_scores.csv",
                                                          "reference_overlap_p{nr}.csv"])
                      + [ctx.R / q.ausgabe / n for n in ("topic_matches_mutual.csv", "topic_matches_best_p1_to_p2.csv")]))


def stufe_robustheit(ctx):
    """Robustheit wie im berichteten Lauf (neulauf_voll.py, R.1 bis R.4), je Feld einmal ueber alle Phasen; fuer Felder mit
    den neuen Rechenregeln dazu die Monte-Carlo-Baender von V2.6 (R.5, monte_carlo_baender.py)."""
    F = ctx.F
    for ph in F.phasen:
        if ph.ausgabe != f"output_phase{ph.nr}":
            raise Abbruch("Die Skripte der Robustheit erwarten die Ergebnisordner output_phase<Nummer>")
    nummern = ",".join(str(ph.nr) for ph in F.phasen)
    v = F.variante
    basis = aus_ergebnis(ctx, F.phasen, [indikator_datei(ctx), "signal_memberships.csv"])
    versuche(ctx, f"[{v}] R.1", "Perturbationsexperiment",
             spec(ctx, "perturbation_experiment", ["--root", ctx.R, "--code", V26, "--phasen", nummern], eingaben=basis))
    versuche(ctx, f"[{v}] R.2", "Nullmodelle",
             spec(ctx, "nullmodel_experiment", ["--root", ctx.R, "--code", V26, "--phasen", nummern], eingaben=basis))
    versuche(ctx, f"[{v}] R.3", "Klassenanteile unter den Nullmodellen",
             spec(ctx, "nullmodel_class_shares", ["--root", ctx.R, "--out", ctx.R / "klassenanteile_null.csv",
                                                  "--phasen", nummern],
                  eingaben=aus_ergebnis(ctx, F.phasen, ["signal_memberships.csv", "nullmodel_replicates.csv"])))
    versuche(ctx, f"[{v}] R.4", "Standardisierungsvarianten",
             spec(ctx, "standardisation_variants", ["--root", ctx.R, "--code", V26, "--phasen", nummern], eingaben=basis))
    if neue_regeln(ctx):          # der berichtete Lauf bleibt, wie er ist; V2.6 hat die Baender dort schon gerechnet (entblinden.py)
        versuche(ctx, f"[{v}] R.5", "Monte-Carlo-Baender der Zugehoerigkeiten",
                 spec(ctx, "monte_carlo_baender", ["--root", ctx.R, "--code", V26, "--phasen", nummern], eingaben=basis))


def regeln_der_sensitivitaet(ctx, datei):
    """Rechenregeln, nach denen die Sensitivitaet eines Laufs anders gerechnet ist als jetzt verlangt; leer, wenn sie passen
    oder der Bericht fehlt (das meldet die Uebernahme) oder aus der Zeit vor den Rechenregeln stammt."""
    if ctx.trocken or ctx.nur_pruefen or not datei.is_file():
        return []
    s = json.loads(datei.read_text(encoding="utf-8")).get("schalter") or {}
    if s.get("regeln") != ctx.F.regeln:
        return []
    ist, soll = regeln_fuer(s.get("rechenregeln"), "5"), regeln_fuer(ctx.F.rechenregeln(), "5")
    return [f"{k} {ist.get(k, 'nicht genannt')}, jetzt {soll.get(k, 'keine')}" for k in sorted(set(ist) | set(soll))
            if ist.get(k) != soll.get(k)]


def stufe_sensitivitaet(ctx):
    """Sensitivitaet mit den 18 Fassungen (Bauplan Sensitivitaet vom 17.12.2026). Je Phase liegen die Ausgaben im Lauf
    von Schritt 2 unter phase<N>/sensitivitaet/; diese Stufe legt sie in den Ergebnisordner der Phase. Mit --sens-lauf
    rechnet zuerst ein neuer Lauf von Schritt 2 sie nach (Satzwerte aus dem Lauf von --lauf); seine Laufkennung steht dann
    in den Kennungen der Schritte 5 und 5.<Phase>, damit die Uebernahme nicht als erledigt gilt, wenn schon eine andere
    Sensitivitaet im Ergebnisordner liegt. Je Paar benachbarter Phasen kommt das Gewicht im Abgleich dazu (step05c, haengt
    nicht an den Indikatoren)."""
    F = ctx.F
    v = F.variante
    gp = ctx.gegenprobe.get("sensitivitaet")
    if gp:
        # Nur fuer die Gegenprobe der Umstellung: dieselben Analysen mit dem Rechner, den die Gegenprobe stellt
        # (Datenweg und Funktionen von v2.5.2), ohne Schritt 2 und ohne Phasenschalter. Die Gegenprobe kann die Phasen
        # (phasen) und das Gewicht im Abgleich (paare) auf getrennte Aufrufe verteilen.
        for ph in F.phasen:
            if gp.get("phasen") is not None and ph.nr not in gp["phasen"]:
                continue
            rechner = gp["rechner"].format(nr=ph.nr, ausgabe=repr(ph.ausgabe), daten=repr(ph.daten_roh),
                                           jahr_min=ph.jahr_min, jahr_max=ph.jahr_max)
            versuche(ctx, f"[{v}] 5.{ph.nr}", f"Sensitivitaet mit dem Rechner der Gegenprobe, {ph.label}",
                     spec(ctx, "step05_sensitivity", [], aufruf=f"m.analysen({rechner}, R / {ph.ausgabe!r})"))
    elif ctx.ohne_schwer:
        ctx.log(f"\n[{v}] Sensitivitaet je Phase ausgelassen (--ohne-schwer)")
    else:
        lauf, bereit = ctx.sens_lauf or ctx.lauf or "<Laufkennung>", True
        nach = f" ({ctx.sens_lauf})" if ctx.sens_lauf else ""
        if ctx.sens_lauf:
            argv = ([str(HIER / "schritt2_18.py"), "alles", "--feld", F.name, "--lauf", ctx.sens_lauf, "--basis",
                     str(ctx.ziel), "--satzwerte-von", ctx.lauf or "<Laufkennung>"] + sens_schalter(ctx))
            try:
                rufe_schritt2(ctx, f"[{v}] 5{nach}", f"Sensitivitaet mit den 18 Fassungen: neuer Lauf {ctx.sens_lauf} von "
                              f"Schritt 2 mit den Satzwerten des Laufs {ctx.lauf or '<Laufkennung>'}", argv,
                              schritt2_stand(ctx, argv[1:]))
            except Abbruch as ex:
                bereit = False
                ctx.fehlgeschlagen.append(f"[{v}] 5{nach}")
                ctx.log(f"  GESCHEITERT [{v}] 5{nach}: {ex}; die Uebernahme je Phase entfaellt")
        for ph in (F.phasen if bereit else []):
            ab = regeln_der_sensitivitaet(ctx, ctx.R / "v26" / lauf / ph.p / "sensitivitaet" / "sensitivitaet_ergebnis.json")
            if ab:
                ctx.fehlgeschlagen.append(f"[{v}] 5.{ph.nr}{nach}")
                ctx.log(f"  GESCHEITERT [{v}] 5.{ph.nr}{nach}: Die Sensitivitaet von Phase {ph.nr} im Lauf {lauf} ist nach anderen "
                        f"Rechenregeln gerechnet ({', '.join(ab)}); mit --sens-lauf <neue Laufkennung> nachrechnen")
                continue
            quelle = f"R / 'v26' / {lauf!r} / {ph.p!r} / 'sensitivitaet'"
            versuche(ctx, f"[{v}] 5.{ph.nr}{nach}", f"Sensitivitaet in den Ergebnisordner, {ph.label}",
                     spec(ctx, "ergebnis18", [], aufruf=f"m.uebernimm_sensitivitaet({quelle}, R / {ph.ausgabe!r})",
                          eingaben=[ctx.R / "v26" / lauf / ph.p / "sensitivitaet" / "sensitivitaet_ergebnis.json"]))
    for q in (F.paare if not gp or gp.get("paare", True) else []):
        a, b = F.phase(q.von), F.phase(q.nach)
        versuche(ctx, f"[{v}] 5c.{q.von}{q.nach}", f"Gewicht im Abgleich zwischen Phase {q.von} und {q.nach} (step05c)",
                 spec(ctx, "step05c_cross_phase_sensitivity",
                      ["--phase1-dir", ctx.R / a.ausgabe, "--phase2-dir", ctx.R / b.ausgabe, "--out-dir", ctx.R / q.ausgabe],
                      eingaben=aus_ergebnis(ctx, [a, b], ["topic_keywords.csv", "model_results.pkl"])))


def abbildungsordner(q):
    """Ordner der Abbildungen des Manuskripts fuer ein Paar: figures_rp wie im berichteten Lauf, sonst mit den
    Nummern der Phasen (output_cross_phase_23 gibt figures_rp_23)."""
    if q.ausgabe.startswith("output_cross_phase"):
        return "figures_rp" + q.ausgabe[len("output_cross_phase"):]
    return f"figures_rp_{q.von}{q.nach}"


def stufe_manuskript(ctx):
    """Abbildungen des Manuskripts je Paar benachbarter Phasen (wie A.2 im berichteten Lauf)."""
    F = ctx.F
    if not F.paare and not ctx.nur_pruefen:
        ctx.hinweise.append(f"{F.name} hat nur eine Phase: Die Stufe manuskript rechnet je Paar benachbarter Phasen und hat "
                            f"hier nichts gerechnet. Die Abbildungen fuer ein einzelnes Fenster zeichnet paper_figures_felder.py "
                            f"(--gruppe {F.name}:{F.phasen[0].nr if F.phasen else 1} --satz alle)")
    namen = ["signal_memberships.csv", "dimension_scores.csv", "topic_keywords.csv", "topic_assignments.csv", "tem_metrics.csv",
             "topic_quality_per_topic.csv", "reference_overlap_p{nr}.csv", "perturbation_topics.csv", "perturbation_summary.csv",
             "efa_summary.json"]
    for q in F.paare:
        a, b = F.phase(q.von), F.phase(q.nach)
        feld = f", feld={F.kurz!r}" if F.kurz else ""          # mit Kurznamen: Fenster nach Feld und Jahren benannt
        vorher = (f"m.P1_DIR = R / {a.ausgabe!r}\nm.P2_DIR = R / {b.ausgabe!r}\nm.CROSS_DIR = R / {q.ausgabe!r}\n"
                  f"m.PHASES[1].update(dir=m.P1_DIR, years=({a.jahr_min}, {a.jahr_max}), nr={a.nr}{feld})\n"
                  f"m.PHASES[2].update(dir=m.P2_DIR, years=({b.jahr_min}, {b.jahr_max}), nr={b.nr}{feld})\n")
        if F.kurz and ctx.lauf:                               # neue Felder: das Manifest der Abbildungen nennt den Lauf (Pruefbericht Nr. 32)
            vorher += f"m.LAUF = {ctx.lauf!r}\n"
        versuche(ctx, f"[{F.variante}] A.2.{q.von}{q.nach}", f"Abbildungen des Manuskripts, Phase {q.von} und {q.nach}",
                 spec(ctx, "paper_figures_rp", ["--out", ctx.R / abbildungsordner(q), "--perturbation-dir", ctx.R],
                      vorher=vorher, eingaben=aus_ergebnis(ctx, [a, b], namen)
                      + [p for ph in (a, b) for p in sorted((ctx.R / ph.ausgabe).glob("efa_p*_*f.csv"))]
                      + [ctx.R / q.ausgabe / "topic_matches_mutual.csv"]))


def stufe_supplement(ctx):
    """Datendateien des Supplements, einmal je Feld ueber alle Phasen (wie S im berichteten Lauf)."""
    F = ctx.F
    vorher = ("m.PHASES = {" + ", ".join(f"{ph.nr}: R / {ph.ausgabe!r}" for ph in F.phasen) + "}\n"
              "m.PHASE_YEARS = {" + ", ".join(f"{ph.nr}: '{ph.jahr_min}-{ph.jahr_max}'" for ph in F.phasen) + "}\n"
              + (f"m.FELD = {F.kurz!r}\n" if F.kurz else ""))
    versuche(ctx, f"[{F.variante}] S", "Datendateien des Supplements (build_supplement.py)",
             spec(ctx, "build_supplement", ["--out", ctx.R / "supplement_rp"], vorher=vorher,
                  eingaben=aus_ergebnis(ctx, F.phasen, ["signal_memberships.csv", "dimension_scores.csv", "zugehoerigkeiten.csv",
                                                        indikator_datei(ctx)] + (["efa_summary.json", "sensitivity_latency_topics.csv",
                                                                                  "sensitivity_latency_indicators.csv",
                                                                                  "schritt2_18_ergebnis.json",
                                                                                  "external_validation_corr_bootstrap.csv"]
                                                                                 if neue_regeln(ctx) else []))))


# ---------------------------------------------------------------- Hinweise am Ende

STUFE_VON = (("2e", "ergebnis"), ("3b", "validierung"), ("3", "efa"), ("4b", "kreuz"), ("4", "abbildungen"), ("6", "kreuz"),
             ("R", "robustheit"), ("5c", "sensitivitaet"), ("5", "sensitivitaet"), ("A", "manuskript"), ("S", "supplement"))


def stufe_von(sid):
    k = kennung(sid)
    return next((s for vorn, s in STUFE_VON if k == vorn or k.startswith(vorn + ".")), None)


def veraltete_schritte(ctx, stufen):
    """Schritte der Auswertung, die in diesem Aufruf nicht vorkamen und deren Eingaben oder Angaben sich seither geaendert
    haben, etwa Abbildungen nach neuen Referenzen. Vergleicht nur Staende."""
    ctx.nur_pruefen, ctx.veraltet = True, []
    try:
        for s, f in stufen.items():
            if s not in ctx.nur and STUFEN.index(s) > STUFEN.index("ergebnis"):
                try:
                    f(ctx)
                except Abbruch:
                    pass
    finally:
        ctx.nur_pruefen = False
    return ctx.veraltet


def hinweis_plaetze(ctx):
    """Indikatoren, die in einer Phase nicht oder nur zum Teil in die Zugehoerigkeiten eingehen (schritt2_18_ergebnis.json im
    Ergebnisordner): ausgefallene Plaetze mit Grund, dazu Plaetze, deren Wert bei ueber einem Zehntel der Topics fehlte
    und durch den Median ersetzt ist."""
    for ph in ctx.F.phasen:
        f = ctx.R / ph.ausgabe / "schritt2_18_ergebnis.json"
        if not f.is_file():
            continue
        e = json.loads(f.read_text(encoding="utf-8"))
        aus = e.get("ausgefallene_plaetze")
        if aus is None:
            continue
        teile = [f"{p} zaehlt nicht mit ({grund})" for p, grund in aus.items()]
        teile += [f"{p} bei {n} von {e['topics']} Topics durch den Median ersetzt"
                  for p, n in (e.get("ersetzt_durch_median") or {}).items() if p not in aus and n > 0.1 * e["topics"]]
        if teile:
            ctx.hinweise.append(f"Phase {ph.nr}, Indikatoren: {'; '.join(teile)}")


def hinweis_efa(ctx):
    """Phasen ohne Faktorenanalyse, weil der KMO unter der Schwelle liegt oder nicht bestimmbar ist (efa_summary.json)."""
    ohne = []
    for ph in ctx.F.phasen:
        f = ctx.R / ph.ausgabe / "efa_summary.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        if s.get("loadings_reported") is False:
            ohne.append(f"Phase {ph.nr} ({s.get('reason')})")
    if ohne:
        ctx.hinweise.append(f"Keine Faktorenanalyse fuer {', '.join(ohne)}. Der KMO jeder Phase steht in "
                            "supplement_rp/factor_analysis_suitability.csv")


def hinweis_wiederholung(ctx):
    """Weicht die Wiederholung der Einheitenbildung (Schritt E.5) vom Lauf ab, steht es in der Schlussmeldung. Der Schritt endet
    dann trotzdem mit 0, weil Unterschiede zwischen Umgebungen bekannt sind (Pruefbericht vom 21.12.2026, Nr. 44)."""
    for ph in ctx.F.phasen:
        f = ctx.E / f"reproduzierbarkeit_phase{ph.nr}.json"
        e = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        if not {"A", "B", "C"} <= set(e) or (e["A"]["identisch"] and e["C"]["identisch"]):
            continue
        ctx.hinweise.append(f"Phase {ph.nr}, Wiederholung der Einheitenbildung: In dieser Umgebung entstehen nicht genau dieselben "
                            f"Topics ({e['C']['topics_b']} statt {e['C']['topics_a']}, ARI {e['C']['adjusted_rand']:.3f}). "
                            f"{e['urteil']} Einzelheiten: {f.parent.name}/{f.name}")


def abschluss_hinweise(ctx, stufen):
    """Was der Lauf offen laesst: ausgefallene Indikatoren, abweichende Wiederholung der Einheitenbildung, veraltete Schritte,
    Schritte mit frueherem Codestand, Schritte ohne vermerkten Stand."""
    hinweis_plaetze(ctx)
    hinweis_efa(ctx)
    hinweis_wiederholung(ctx)
    draussen = (ctx.herkunft.get("teilung") or {}).get("ausserhalb_je_jahr") if neue_regeln(ctx) else None
    if draussen:
        ctx.hinweise.append(f"{sum(draussen.values())} Publikationen mit Abstract liegen ausserhalb der Phasen und gehen in keine "
                            f"Rechnung ein ({kurzliste([f'{j}: {n}' for j, n in draussen.items()], 14)})")
    alt = veraltete_schritte(ctx, stufen)
    if alt:
        nach_stufe = [s for s in STUFEN if s in {stufe_von(sid) for sid in alt}]
        ctx.hinweise.append(f"Mit frueheren Eingaben gerechnet und jetzt veraltet: {', '.join(alt)}. Ein Aufruf mit --nur "
                            f"{','.join(nach_stufe)} rechnet sie neu")
    stand_jetzt = ctx.herkunft.get("codestaende", {}).get(ctx.code, {}).get("dateien", {})
    frueher, geaendert, ohne = [], set(), []
    for sid in dict.fromkeys(x["schritt"] for x in ctx.herkunft["schritte"]):
        x = letzter(ctx, sid)
        if x.get("rueckgabe") != 0:
            continue
        if "stand" not in x:
            ohne.append(sid)
        elif x.get("code") and x["code"] != ctx.code:
            frueher.append(sid)
            dann = ctx.herkunft.get("codestaende", {}).get(x["code"], {}).get("dateien", {})
            geaendert |= {n for n in set(dann) | set(stand_jetzt) if dann.get(n) != stand_jetzt.get(n)}
    if frueher:
        ctx.hinweise.append(f"{len(frueher)} Schritte sind mit einem frueheren Codestand gerechnet ({kurzliste(frueher)}); "
                            f"seither geaendert: {kurzliste(sorted(geaendert))}. Die Auswertung rechnet --erneut neu, die "
                            "Schritte E.2 bis E.5 mit --schritte")
    if ohne:
        ctx.hinweise.append(f"{len(ohne)} Schritte haben keinen vermerkten Stand, weil sie vor dieser Pruefung gerechnet sind "
                            f"({kurzliste(ohne)}); ob sie zu Tabelle und Eingaben passen, prueft der Treiber nicht")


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
    verglichen = len(gleich) + len(anders)
    offen = offene_schritte(ctx.ziel) + (offene_schritte(alt) if art == "gegen" else [])
    erg = {"ziel": str(ctx.ziel.relative_to(V26)), "gegen": str(alt.relative_to(V26)), "lauf": ctx.lauf,
           "verglichen": verglichen, "bytegleich": len(gleich), "abweichend": anders, "ohne_gegenstueck": fehlt,
           "offene_schritte": offen, "zeit": jetzt()}
    if art == "gegen":
        erg["nur_im_vergleichsordner"] = nur_dort
        erg["aufzeichnungen_der_treiber"] = sorted(r for r in set(eigene) | set(dort) if r in AUFZEICHNUNGEN)
        erg["bestanden"] = bool(verglichen) and not offen and not anders and not fehlt and not nur_dort
    else:
        erg["bestanden"] = bool(verglichen) and not offen and not anders
    (ctx.ziel / datei).write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    return erg


def offene_schritte(ordner):
    """Schritte, die laut Herkunft eines Laufordners zuletzt gescheitert oder abgebrochen sind."""
    f = ordner / "felder_lauf_herkunft.json"
    if not f.is_file():
        return []
    letzte = {}
    for x in json.loads(f.read_text(encoding="utf-8")).get("schritte") or []:
        letzte[x["schritt"]] = x.get("rueckgabe")
    return [f"{ordner.name}: {sid}" for sid, rc in letzte.items() if rc != 0]


def vergleich(ctx, gegen=None):
    """Datenausgaben (CSV, JSON, TXT) des Ziels gegen den berichteten Lauf (output_neulauf_v2.5; nur fuer ein Feld mit
    eingefrorenen Ausgaben) und, mit --gegen, gegen einen zweiten Lauf, etwa den des alten Treibers vom selben Tag
    (alter_lauf.py); Ergebnis in vergleich_gegen_<Ordner>.json. Entscheidend ist mit --gegen der zweite Vergleich:
    bestanden, wenn jede Datenausgabe, die beide Laeufe schreiben, bytegleich ist und es ausser den Aufzeichnungen der
    Treiber keine Datei gibt, die nur ein Lauf schreibt. Der erste Vergleich zeigt, was sich seit dem berichteten Lauf
    durch die Umgebung geaendert hat. Nicht bestanden ist ein Vergleich auch, wenn keine Datei verglichen wurde oder die
    Herkunft eines der Ordner einen gescheiterten Schritt nennt."""
    erg, berichtet = {}, (V26 / ctx.F.wurzel).resolve()
    eingefroren = any(ph.eingefroren for ph in ctx.F.phasen)
    if gegen:
        g = Path(gegen).expanduser().resolve()
        if V26.resolve() not in g.parents or g == ctx.ziel or not g.is_dir():
            raise Abbruch(f"--gegen muss ein anderer vorhandener Ordner im Pipelineordner sein: {g}")
    elif not eingefroren:
        raise Abbruch(f"{ctx.F.name} hat keinen berichteten Lauf; mit --gegen <Ordner> einen zweiten Lauf nennen")
    if eingefroren:
        erg["berichteter_lauf"] = vergleiche(ctx, berichtet, "dem berichteten Lauf", "berichteter_lauf",
                                             "vergleich_berichteter_lauf.json")
    if gegen:
        erg["gegen " + g.name] = vergleiche(ctx, g, f"dem Lauf in {g.name}", "gegen", f"vergleich_gegen_{g.name}.json")
    for k, e in erg.items():
        print(f"{k}: {e['bytegleich']} bytegleich, {len(e['abweichend'])} abweichend, "
              f"{len(e['ohne_gegenstueck'])} ohne Gegenstueck"
              + (f", {len(e['nur_im_vergleichsordner'])} nur im Vergleichsordner" if "nur_im_vergleichsordner" in e else "")
              + f": {'bestanden' if e['bestanden'] else 'NICHT bestanden'}")
        if not e["verglichen"]:
            print("  keine Datei verglichen")
        for x in e["offene_schritte"]:
            print(f"  zuletzt gescheitert oder abgebrochen in {x}")
        for rel, d in e["abweichend"].items():
            print(f"  abweichend {rel}: {json.dumps(d, ensure_ascii=False)}")
        for rel in e["ohne_gegenstueck"] + (e.get("nur_im_vergleichsordner") or []):
            print(f"  nur in einem Lauf: {rel}")
    entscheidend = erg[("gegen " + Path(gegen).expanduser().resolve().name) if gegen else "berichteter_lauf"]
    print(("VERGLEICH BESTANDEN" if entscheidend["bestanden"] else "VERGLEICH NICHT BESTANDEN")
          + f" ({entscheidend['verglichen']} Dateien verglichen)")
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
    ap.add_argument("--gegenprobe", default=None)
    ap.add_argument("--erneut", action="store_true")
    ap.add_argument("--schritte", default=None, help="nur mit --erneut: kommagetrennte Schritte ohne Variante, etwa E.3 "
                                                    "oder R.2 (ein Anfang genuegt)")
    ap.add_argument("--sens-lauf", default=None, help="eigene Laufkennung, um die Sensitivitaet zu einem abgeschlossenen "
                                                     "Schritt 2 nachzurechnen")
    ap.add_argument("--sens-raster", default=None, help="klein: je Parameter ein Wert (Probe)")
    ap.add_argument("--sens-nur", default=None, help="kommagetrennte Analysen der Sensitivitaet (Standard: alle)")
    ap.add_argument("--satzwerte-von", default=None, help="stage schritt2: sentence values of EO4 from this finished run")
    a = ap.parse_args()
    ctx = Ctx(a)
    if a.vergleich:
        return vergleich(ctx, a.gegen)
    ctx.log(f"Feld {ctx.F.name}: {len(ctx.F.phasen)} Phasen "
            f"({', '.join(f'{ph.jahr_min}-{ph.jahr_max}' for ph in ctx.F.phasen)}), Ziel {ctx.ziel}, Stufen {', '.join(ctx.nur)}"
            + (" (trocken)" if ctx.trocken else ""))
    regeln = ctx.F.rechenregeln()
    ctx.log("Rechenregeln: " + ("wie im berichteten Lauf" if not regeln else
                                f"{ctx.F.regeln} (" + ", ".join(f"{k} {w}" for k, w in regeln.items()) + ")"))
    ctx.hinweise += [f"Phasentabelle, {x}" for x in ctx.F.hinweise]
    if not ctx.trocken:
        pruefe_grundlage(ctx)
        ctx.herkunft["tabelle_sha256"] = ctx.tabelle.sha256
        ctx.herkunft["feld"] = ctx.F.als_dict()
        ctx.herkunft.setdefault("umgebung", []).append(umgebung_erfassen())
        ctx.log(f"Python {ctx.herkunft['umgebung'][-1]['python']}, {ctx.herkunft['umgebung'][-1]['system']}")
        code = ctx.code
        ctx.herkunft.setdefault("codestaende", {}).setdefault(code, {"zuerst": jetzt(), **{
            k: w for k, w in ctx._code.items() if k != "code"}})
        ctx.herkunft.setdefault("aufrufe", []).append(
            {"zeit": jetzt(), "lauf": ctx.lauf, "argumente": sys.argv[1:], "tabelle": ortsfrei(ctx, str(ctx.tabelle.pfad)),
             "tabelle_sha256": ctx.tabelle.sha256, "regeln": ctx.F.regeln, "code": code, "commit": ctx._code["commit"]})
        ctx.log(f"Codestand {code}, Commit {(ctx._code['commit'] or '')[:7] or 'unbekannt'}, Laufkennung {ctx.lauf}, "
                f"Regel des Etiketts {etikett_regel()}")
        ctx.speichern()
    stufen = {"daten": stufe_daten, "einheiten": stufe_einheiten, "saat": stufe_saat, "schritt2": stufe_schritt2,
              "ergebnis": stufe_ergebnis, "efa": stufe_efa, "validierung": stufe_validierung,
              "abbildungen": stufe_abbildungen, "kreuz": stufe_kreuz, "robustheit": stufe_robustheit,
              "sensitivitaet": stufe_sensitivitaet, "manuskript": stufe_manuskript, "supplement": stufe_supplement}
    geprueft = ctx.trocken
    for s in STUFEN:
        if s not in ctx.nur:
            continue
        if not geprueft and STUFEN.index(s) > STUFEN.index("ergebnis"):
            pruefe_ergebnis(ctx, lambda ph: ctx.R / ph.ausgabe / "schritt2_18_ergebnis.json", "im Ergebnisordner")
            hinweis_anderer_lauf(ctx)
            geprueft = True
        stufen[s](ctx)
    if not ctx.trocken:
        abschluss_hinweise(ctx, stufen)
    ctx.speichern()
    for h in ctx.hinweise:
        ctx.log(f"Hinweis: {h}")
    if ctx.fehlgeschlagen:
        ctx.log("FERTIG MIT GESCHEITERTEN SCHRITTEN: " + ", ".join(ctx.fehlgeschlagen))
        return 1
    ctx.log("FERTIG")
    return 0


if __name__ == "__main__":
    sys.exit(main())
