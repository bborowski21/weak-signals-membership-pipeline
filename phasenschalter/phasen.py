#!/usr/bin/env python3
"""Phasentabelle fuer den Phasenschalter (Fahrplan Rang 8, Bauplan vom 4.12.2026). Nur Standardbibliothek.

Die Tabelle phasen.json beschreibt je Feld die Phasen mit ihren Jahren, Dateien und Ausgabeordnern, die Paare benachbarter
Phasen und die Groessen, die in V2.6 am Fenster haengen (DS2 A3: Dokumente ab einem Jahr; IP2 A5: die juengste Kohorte).
Der Eintrag quantum_bisher gibt die zwei festen Phasen des berichteten Laufs v2.5.2 wieder.

  lade(pfad=None)       liest und prueft die Tabelle (ohne Pfad: phasen.json neben dieser Datei oder V26_PHASENTABELLE)
  Tabelle.feld(name)    ein Feld; Feld.phase(nr), Feld.phasen, Feld.paare (benachbart, (1, 2), (2, 3), ...)

Abgeleitete Pfade, relativ zum Pipelineordner:
  Phase.daten_roh_pfad        <wurzel>/<daten_roh>             WoS-Export der Phase (Eingabe von V2.6)
  Phase.daten_bereinigt_pfad  <wurzel>/<daten_bereinigt>       bereinigte Fassung (Schritt 1, Phasengrenze)
  Phase.einheiten_pfad        <wurzel>/einheiten/<ausgabe>     Schritt 1, 2b und 3c
  Phase.ref_pfad              <wurzel>/<variante>/<ausgabe>    Schritte ab 2 (Eingabe von V2.6)
  Paar.einheiten_pfad, Paar.ref_pfad                           dasselbe fuer die phasenuebergreifenden Paare

Selbstpruefung beim Laden: Phasen 1, 2, ... ohne Luecke; Jahre je Phase aufsteigend, aneinander anschliessend und innerhalb
der Jahresgrenzen des Feldes; Dateien und Ausgabeordner eindeutig; die Paare sind genau die benachbarten; die V2.6-Werte
liegen im Fenster ihrer Phase. Jede Verletzung bricht mit einer Meldung ab.

Rechenregeln (Pruefbericht zum Scan vom 21.12.2026): Ein Feld rechnet entweder nach den Regeln des berichteten Laufs
("regeln": "berichtet") oder nach denen fuer neue Felder ("2026-12", NEUE_RECHENREGELN). Ohne Angabe gilt "berichtet" fuer
Felder mit eingefrorenen Ausgaben und fuer synthetische, sonst "2026-12". Feld.rechenregeln() nennt die Werte, die der
Treiber und der Phasenschalter dann in config setzen. Fuer echte Felder prueft der Lader ausserdem:
  wurzel        beginnt mit output_ (nur diese Ordner schliesst .gitignore ganz aus)
  v26.neu_ab    ist das erste Jahr der Phase plus drei (DS2 zaehlt Dokumente ab dem vierten Jahr), sonst nennt v26.grund warum
Freiwillige Angaben fuer neue Felder, die der Treiber in der Stufe daten prueft:
  phasen[].publikationen   erwartete Zahl der Publikationen mit Abstract; weicht die Teilung ab, haelt der Treiber an
  jahre_feld.grund         warum die Jahresgrenzen des Feldes nicht das erste und letzte Jahr der Daten sind
  kati.erlaubte_luecken    Zusatzdateien, die fehlen duerfen (Namen in ZUSATZDATEIEN; ohne Angabe nur citation_topics)
  kati.beleg               Beleg der Uebernahme (phasenschalter/uebernahme.py), Pfad unter dem KATI-Ordner

Aufruf zur Ansicht:  python3 -I -B phasen.py [feld]
"""
import hashlib
import json
import os
import sys
from pathlib import Path

HIER = Path(__file__).resolve().parent
STANDARD = HIER / "phasen.json"
MODI_ORIGINAL = ("entwicklung", "bestaetigung")
REGELN = ("berichtet", "2026-12")
# Voreinstellung in config.py sind die Werte des berichteten Laufs. Nr.: Punkt im Pruefbericht vom 21.12.2026.
NEUE_RECHENREGELN = {
    "REF_BASISPAARE": 200000,                # Basislinie der Referenzkohaerenz aus so vielen gezogenen Paaren (Nr. 3) und
                                             # ohne Referenzen ein fehlender Wert statt 0 (Nr. 4)
    "REF_TOPICPAARE": 20000,                 # je Topic alle Paare, hoechstens aber so viele gezogene (Nr. 3)
    "TOPIC_GUETE_STOPPWOERTER": "english",   # Topic-Guete ohne Fuellwoerter, wie Schritt 1 (Nr. 6)
    "DI3_OHNE_LAENDER": "leer",              # ohne Laenderdatei kein DI3 aus Adressen (Nr. 8)
    "BEGRIFFE_GLEICHSTAND": "alphabetisch",  # Gleichstaende in den Begriffslisten nach dem Begriff (Nr. 20)
    "BEGRIFFE_WOERTLICH": True,              # "null" und "nan" bleiben beim Abgleich der Phasen Begriffe (Nr. 20)
    # Bens Entscheidungen vom 22.12.2026 vor dem Hauptlauf
    "DS1_SPANNE": "phase",                   # DS1 an der Spanne der Phase statt des Feldes (Nr. 2)
    "ZITATIONEN_OHNE_LAUFENDES_JAHR": True,  # Sensitivitaet: IP2 und DI4 zusaetzlich ohne das laufende Jahr (Nr. 14)
    "EFA_KMO_MIN": 0.6,                      # Faktoren und Ladungen erst ab diesem KMO, sonst nur der KMO (Nr. 23)
    "SENSITIVITY_MIN_TOPIC_SIZE_GRID": [30, 40, 50],   # ueber HDBSCAN_MIN_CLUSTER_SIZE, darunter aendert sich nichts (Nr. 16)
    "SENSITIVITAET_WIEDERFINDEN": True,      # Kontrollen gekennzeichnet, ARI ohne Rauschen, wiedergefundene Topics (Nr. 16, 17)
    # Korrekturen vom 23.12.2026
    "NULLMODELL_P": "mit_beobachtung",       # p-Werte der Nullmodelle zaehlen den beobachteten Wert mit, Klassenanteile als
                                             # ganze Topic-Zahlen, Zahl der Tests und Holm (Nr. 27)
    "EXTVAL_MIN_TOPICS": 80,                 # Muster der externen Validierung erst ab so vielen Topics, sonst "not
                                             # determinable"; ohne Korrelation "not computable"; Intervalle (Nr. 25)
    "UEBERGAENGE_ZUFALL": True,              # Uebergaenge mit dem Vergleich gegen den Zufall in eigener Datei (Nr. 28)
}
# Dateien eines KATI-Ordners, die prepare_kati_data.prepare_phase liest: die Basis und die Zusatzdateien
KATI_BASIS = "QC_{tag}_01.csv"
ZUSATZDATEIEN = {"journals": "QC_{tag} journals.csv", "auto_kw": "QC_{tag}_auto KW.csv",
                 "manual_kw": "QC_{tag}_manual KW.csv", "wos_kategorien": "QC_{tag} WoS Categories.csv",
                 "adressen": "QC_{tag} Adress Org.csv", "laender": "QC_{tag} Countries.csv",
                 "citation_topics": "QC_{tag} Citation Topics.csv", "autoren": "QC_{tag} Authors ORCID.csv"}


class Tabellenfehler(SystemExit):
    pass


def _fehler(text):
    raise Tabellenfehler("Phasentabelle: " + text)


def _relativ(wert, was):
    if not isinstance(wert, str) or not wert.strip():
        _fehler(f"{was} fehlt")
    p = Path(wert)
    if p.is_absolute() or ".." in p.parts:
        _fehler(f"{was} muss ein Pfad innerhalb des Pipelineordners sein: {wert!r}")
    return wert


def _ganz(wert, was):
    if not isinstance(wert, int) or isinstance(wert, bool):
        _fehler(f"{was} muss eine ganze Zahl sein: {wert!r}")
    return wert


class Phase:
    def __init__(self, feld, d):
        self.feld = feld
        self.nr = _ganz(d.get("nr"), f"{feld.name}: Nummer einer Phase")
        j = d.get("jahre")
        if not (isinstance(j, list) and len(j) == 2):
            _fehler(f"{feld.name}, Phase {self.nr}: jahre muss [von, bis] sein")
        self.jahr_min = _ganz(j[0], f"{feld.name}, Phase {self.nr}: erstes Jahr")
        self.jahr_max = _ganz(j[1], f"{feld.name}, Phase {self.nr}: letztes Jahr")
        if self.jahr_min > self.jahr_max:
            _fehler(f"{feld.name}, Phase {self.nr}: erstes Jahr nach dem letzten")
        self.label = d.get("label") or f"Phase {self.nr} ({self.jahr_min}-{self.jahr_max})"
        self.daten_roh = _relativ(d.get("daten_roh"), f"{feld.name}, Phase {self.nr}: daten_roh")
        self.daten_bereinigt = _relativ(d.get("daten_bereinigt"), f"{feld.name}, Phase {self.nr}: daten_bereinigt")
        self.ausgabe = _relativ(d.get("ausgabe"), f"{feld.name}, Phase {self.nr}: ausgabe")
        if feld.kati_art == "je_phase":
            self.kati_ordner = _relativ(d.get("kati_ordner"), f"{feld.name}, Phase {self.nr}: kati_ordner")
            self.kati_tag = d.get("kati_tag") or _fehler(f"{feld.name}, Phase {self.nr}: kati_tag fehlt")
            self.kati_refs = d.get("kati_refs") or _fehler(f"{feld.name}, Phase {self.nr}: kati_refs fehlt")
        else:
            self.kati_ordner, self.kati_tag, self.kati_refs = feld.kati_ordner, feld.kati_tag, feld.kati_refs
        v = d.get("v26")
        if not isinstance(v, dict):
            _fehler(f"{feld.name}, Phase {self.nr}: v26 fehlt (neu_ab, kohorte_ab)")
        self.neu_ab = _ganz(v.get("neu_ab"), f"{feld.name}, Phase {self.nr}: v26.neu_ab")
        self.kohorte_ab = _ganz(v.get("kohorte_ab"), f"{feld.name}, Phase {self.nr}: v26.kohorte_ab")
        for name, w in (("neu_ab", self.neu_ab), ("kohorte_ab", self.kohorte_ab)):
            if not self.jahr_min <= w <= self.jahr_max:
                _fehler(f"{feld.name}, Phase {self.nr}: v26.{name} {w} liegt nicht im Fenster "
                        f"{self.jahr_min} bis {self.jahr_max}")
        self.v26_grund = (v.get("grund") or "").strip() or None
        n = d.get("publikationen")
        self.publikationen = None if n is None else _ganz(n, f"{feld.name}, Phase {self.nr}: publikationen")
        self.modus_original = v.get("modus_original")
        if self.modus_original is not None and self.modus_original not in MODI_ORIGINAL:
            _fehler(f"{feld.name}, Phase {self.nr}: modus_original muss {' oder '.join(MODI_ORIGINAL)} sein")
        self.eingefroren = {k: _relativ(w, f"{feld.name}, Phase {self.nr}: eingefroren.{k}")
                            for k, w in (v.get("eingefroren") or {}).items()}

    @property
    def p(self):
        return f"phase{self.nr}"

    @property
    def daten_roh_pfad(self):
        return f"{self.feld.wurzel}/{self.daten_roh}"

    @property
    def daten_bereinigt_pfad(self):
        return f"{self.feld.wurzel}/{self.daten_bereinigt}"

    @property
    def einheiten_pfad(self):
        return f"{self.feld.wurzel}/einheiten/{self.ausgabe}"

    @property
    def ref_pfad(self):
        return f"{self.feld.wurzel}/{self.feld.variante}/{self.ausgabe}"

    def als_dict(self):
        return {"nr": self.nr, "jahre": [self.jahr_min, self.jahr_max], "label": self.label,
                "daten_roh": self.daten_roh_pfad, "daten_bereinigt": self.daten_bereinigt_pfad,
                "einheiten": self.einheiten_pfad, "ref": self.ref_pfad, "kati": [self.kati_ordner, self.kati_tag, self.kati_refs],
                "neu_ab": self.neu_ab, "kohorte_ab": self.kohorte_ab, "v26_grund": self.v26_grund,
                "publikationen": self.publikationen, "modus_original": self.modus_original,
                "eingefroren": self.eingefroren}


class Paar:
    def __init__(self, feld, d):
        self.feld = feld
        self.von = _ganz(d.get("von"), f"{feld.name}: Paar von")
        self.nach = _ganz(d.get("nach"), f"{feld.name}: Paar nach")
        self.ausgabe = _relativ(d.get("ausgabe"), f"{feld.name}, Paar {self.von}-{self.nach}: ausgabe")

    @property
    def einheiten_pfad(self):
        return f"{self.feld.wurzel}/einheiten/{self.ausgabe}"

    @property
    def ref_pfad(self):
        return f"{self.feld.wurzel}/{self.feld.variante}/{self.ausgabe}"

    def als_dict(self):
        return {"von": self.von, "nach": self.nach, "einheiten": self.einheiten_pfad, "ref": self.ref_pfad}


class Feld:
    def __init__(self, name, d):
        self.name = name
        if not isinstance(d, dict):
            _fehler(f"{name}: Eintrag fehlt")
        self.beschreibung = d.get("beschreibung", "")
        # Kurzname fuer Abbildungen (QC, PIC): Mit ihm heissen die Fenster nach Feld und Jahren statt nach der Nummer der Phase
        self.kurz = (d.get("kurz") or "").strip() or None
        self.synthetisch = bool(d.get("synthetisch", False))
        self.wurzel = _relativ(d.get("wurzel"), f"{name}: wurzel")
        self.variante = _relativ(d.get("variante"), f"{name}: variante")
        jf = d.get("jahre_feld") or {}
        self.y_min = _ganz(jf.get("y_min"), f"{name}: jahre_feld.y_min")
        self.y_max = _ganz(jf.get("y_max"), f"{name}: jahre_feld.y_max")
        self.y_cutoff = _ganz(jf.get("y_cutoff"), f"{name}: jahre_feld.y_cutoff")
        self.current_year = _ganz(jf.get("current_year"), f"{name}: jahre_feld.current_year")
        self.jahre_grund = (jf.get("grund") or "").strip() or None
        if not self.y_min <= self.y_cutoff <= self.y_max or self.y_max > self.current_year:
            _fehler(f"{name}: jahre_feld verlangt y_min <= y_cutoff <= y_max <= current_year")
        k = d.get("kati") or {}
        self.kati_art = k.get("art")
        if self.kati_art not in ("je_phase", "je_feld"):
            _fehler(f"{name}: kati.art muss je_phase oder je_feld sein")
        if self.kati_art == "je_feld":
            self.kati_ordner = _relativ(k.get("ordner"), f"{name}: kati.ordner")
            self.kati_tag = k.get("tag") or _fehler(f"{name}: kati.tag fehlt")
            self.kati_refs = k.get("refs") or _fehler(f"{name}: kati.refs fehlt")
        self.kati_luecken = k.get("erlaubte_luecken", ["citation_topics"])
        if not isinstance(self.kati_luecken, list) or any(x not in ZUSATZDATEIEN for x in self.kati_luecken):
            _fehler(f"{name}: kati.erlaubte_luecken ist eine Liste aus {', '.join(ZUSATZDATEIEN)}")
        self.kati_beleg = _relativ(k["beleg"], f"{name}: kati.beleg") if k.get("beleg") else None
        roh = d.get("phasen")
        if not isinstance(roh, list) or not roh:
            _fehler(f"{name}: keine Phasen")
        self.phasen = [Phase(self, x) for x in roh]
        nrn = [ph.nr for ph in self.phasen]
        if nrn != list(range(1, len(nrn) + 1)):
            _fehler(f"{name}: Phasen muessen 1, 2, ... ohne Luecke heissen (gefunden: {nrn})")
        for a, b in zip(self.phasen, self.phasen[1:]):
            if b.jahr_min != a.jahr_max + 1:
                art = "ueberschneiden sich" if b.jahr_min <= a.jahr_max else "lassen eine Luecke"
                _fehler(f"{name}: Phase {a.nr} ({a.jahr_min}-{a.jahr_max}) und Phase {b.nr} "
                        f"({b.jahr_min}-{b.jahr_max}) {art}")
        if self.phasen[0].jahr_min < self.y_min or self.phasen[-1].jahr_max > self.y_max:
            _fehler(f"{name}: Phasen reichen ueber die Jahresgrenzen des Feldes ({self.y_min} bis {self.y_max}) hinaus")
        self.paare = [Paar(self, x) for x in (d.get("paare") or [])]
        soll = [(i, i + 1) for i in range(1, len(self.phasen))]
        ist = [(q.von, q.nach) for q in self.paare]
        if ist != soll:
            _fehler(f"{name}: Paare muessen genau die benachbarten sein: {soll} (gefunden: {ist})")
        for was, werte in (("daten_roh", [ph.daten_roh for ph in self.phasen]),
                           ("daten_bereinigt", [ph.daten_bereinigt for ph in self.phasen]),
                           ("Ausgabeordner", [ph.ausgabe for ph in self.phasen] + [q.ausgabe for q in self.paare])):
            doppelt = sorted({w for w in werte if werte.count(w) > 1})
            if doppelt:
                _fehler(f"{name}: {was} doppelt: {', '.join(doppelt)}")
        self._regeln_pruefen(d.get("regeln"))

    def _regeln_pruefen(self, angabe):
        """Rechenregeln des Feldes und die Pruefungen, die nur fuer echte Felder gelten (synthetische sind ausgenommen,
        ausser sie nennen die neuen Regeln ausdruecklich)."""
        eingefroren = any(ph.eingefroren or ph.modus_original for ph in self.phasen)
        self.regeln = angabe or ("berichtet" if eingefroren or self.synthetisch else "2026-12")
        if self.regeln not in REGELN:
            _fehler(f"{self.name}: regeln muss {' oder '.join(REGELN)} sein, nicht {angabe!r}")
        if eingefroren and self.regeln != "berichtet":
            _fehler(f"{self.name}: ein Feld mit eingefrorenen Ausgaben rechnet nach den Regeln des berichteten Laufs")
        self.hinweise = []
        if self.synthetisch and self.regeln == "berichtet":
            return
        if not self.synthetisch and not Path(self.wurzel).parts[0].startswith("output_"):
            _fehler(f"{self.name}: wurzel muss mit output_ beginnen ({self.wurzel!r}); nur diese Ordner schliesst "
                    ".gitignore ganz aus")
        for ph in self.phasen:
            soll = ph.jahr_min + 3
            if ph.neu_ab != soll and not ph.v26_grund:
                lang = "" if soll <= ph.jahr_max else " Die Phase ist kuerzer als vier Jahre, DS2 haette keine Dokumente."
                _fehler(f"{self.name}, Phase {ph.nr}: v26.neu_ab {ph.neu_ab} statt {soll} (erstes Jahr plus drei).{lang} "
                        "Eine gewollte Abweichung in v26.grund begruenden")
            kohorte = max(ph.jahr_min, ph.jahr_max - 4)
            if ph.kohorte_ab != kohorte and not ph.v26_grund:
                self.hinweise.append(f"Phase {ph.nr}: v26.kohorte_ab {ph.kohorte_ab} statt {kohorte} (die juengsten fuenf Jahre)")

    def rechenregeln(self):
        """Werte fuer config nach den Rechenregeln des Feldes; leer fuer die Regeln des berichteten Laufs."""
        return dict(NEUE_RECHENREGELN) if self.regeln == "2026-12" else {}

    def phase(self, nr):
        try:
            nr = int(nr)
        except (TypeError, ValueError):
            _fehler(f"{self.name}: Phase {nr!r} ist keine Zahl")
        if not 1 <= nr <= len(self.phasen):
            _fehler(f"{self.name}: Phase {nr} gibt es nicht (1 bis {len(self.phasen)})")
        return self.phasen[nr - 1]

    def paar_vor(self, nr):
        """Das Paar (nr - 1, nr) oder None fuer Phase 1."""
        return self.paare[nr - 2] if nr >= 2 else None

    def als_dict(self):
        return {"feld": self.name, "beschreibung": self.beschreibung, "synthetisch": self.synthetisch,
                "wurzel": self.wurzel, "variante": self.variante,
                "regeln": self.regeln,
                "jahre_feld": {"y_min": self.y_min, "y_max": self.y_max, "y_cutoff": self.y_cutoff,
                               "current_year": self.current_year, "grund": self.jahre_grund},
                "kati_luecken": self.kati_luecken, "kati_beleg": self.kati_beleg,
                "phasen": [ph.als_dict() for ph in self.phasen], "paare": [q.als_dict() for q in self.paare]}


class Tabelle:
    def __init__(self, d, pfad):
        self.pfad = Path(pfad)
        self.sha256 = hashlib.sha256(self.pfad.read_bytes()).hexdigest()
        if not isinstance(d, dict) or d.get("version") != 1:
            _fehler("version 1 erwartet")
        f = d.get("felder")
        if not isinstance(f, dict) or not f:
            _fehler("keine Felder")
        self.felder = {name: Feld(name, x) for name, x in f.items()}

    def feld(self, name):
        if name not in self.felder:
            _fehler(f"Feld {name!r} gibt es nicht (vorhanden: {', '.join(sorted(self.felder))})")
        return self.felder[name]


def tabellen_pfad():
    roh = os.environ.get("V26_PHASENTABELLE", "").strip()
    return Path(roh).expanduser().resolve() if roh else STANDARD


def ist_standard(pfad):
    return Path(pfad).resolve() == STANDARD.resolve()


def lade(pfad=None):
    p = Path(pfad) if pfad is not None else tabellen_pfad()
    try:
        d = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        _fehler(f"Datei fehlt: {p}")
    except json.JSONDecodeError as e:
        _fehler(f"{p.name} ist kein gueltiges JSON ({e})")
    return Tabelle(d, p)


if __name__ == "__main__":
    t = lade()
    namen = sys.argv[1:] or sorted(t.felder)
    print(json.dumps({"tabelle": str(t.pfad), "sha256": t.sha256[:16],
                      "felder": [t.feld(n).als_dict() for n in namen]}, ensure_ascii=False, indent=1))
