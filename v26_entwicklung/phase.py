#!/usr/bin/env python3
"""V2.6: Phasenschalter fuer die Skripte in v26_entwicklung (Protokoll V2.6, Abschnitt 3, Eintrag zur Umsetzung von
3.3 und 3.4, Punkte a bis c).

Umgebungsvariablen:
  V26_PHASE    1 (Standard) oder 2.
  V26_AUSGABE  Wurzel fuer alle Ausgaben (Trockenlauf, Test). Ohne Angabe gelten bei Phase 1 die Ordner der Entwicklung
               (1a bis 1i) und bei Phase 2 der Ordner output_v26_bestaetigung.

Entwicklungsmodus (Phase 1 ohne V26_AUSGABE): dieselben Pfade, derselbe Umfang (mit Rarefaktion, K7 und Pruefblatt) und
dasselbe Verhalten wie in 1a bis 1i. Bestaetigungsmodus (Phase 2, oder Phase 1 mit V26_AUSGABE fuer den Trockenlauf):
Ausgaben unter <Wurzel>/phase<N>/, Umfang wie in 3.4 (Referenz, 50 Teilungen, 50 Permutationen, vier Seeds; ohne
Rarefaktion, K7 und Pruefblatt).

Zugriffsprotokoll: Im Bestaetigungsmodus geht jeder Lesezugriff auf die Eingaben der Phase (WoS-Export und Ausgaben des
berichteten Laufs unter output_neulauf_v2.5/prior/output_phase<N>) und jeder Zugriff auf die phasenuebergreifenden Paare
ueber lies(). lies() verlangt einen gestarteten Lauf (bestaetigung.py start) und schreibt vor dem Lesen Zeit (UTC), Datei,
Groesse, SHA-256, Zweck, Skript und Teil in zugriffsprotokoll.jsonl. Fuer Phase 2 liegen Laufregister und Protokoll immer
in V26/output_v26_bestaetigung, gleich welche Ausgabewurzel gesetzt ist; ein zweiter Lauf braucht einen ausdruecklich
angegebenen Grund und wird gezaehlt. Die phasenuebergreifenden Paare sind nur in einem Lauf der Phase 2 lesbar.

Phasentabelle (Fahrplan Rang 8, Bauplan vom 4.12.2026; ohne V26_FELD gilt alles oben Gesagte unveraendert):
  V26_FELD     Feld aus phasenschalter/phasen.json. Eingaben, Fenster, DS2 A3 (NEU_AB) und IP2 A5 (KOHORTE_AB) kommen
               dann aus der Tabelle. V26_PHASE darf jede Phase des Feldes sein; V26_MODUS ist Pflicht. Die
               Jahresgrenzen des Feldes (Y_MIN, Y_MAX, Y_CUTOFF, CURRENT_YEAR) setzt der Schalter in config, bevor
               step02_indicators geladen wird.
  V26_MODUS    wiedergabe: nur fuer Phasen mit modus_original in der Tabelle (Phasen mit eingefrorenen Ausgaben). Gerechnet
               wird mit den Einstellungen des urspruenglichen Modus (Entwicklung: mit Rarefaktion, K7 und Pruefblatt;
               Bestaetigung: ohne), geschrieben nur unter output_v26_wiedergabe/<V26_LAUF>/<Feld>/phase<N>/. Laufregister
               in output_v26_wiedergabe/<V26_LAUF>/lauf.json; jeder Lesezugriff auf die Eingaben der Phase und auf die
               Paare steht vorher mit Laufkennung und Feld im Zugriffsprotokoll der explorativen Auswertungen
               (output_v26_explorativ/zugriffsprotokoll.jsonl). Laufregister und Zugriffsprotokoll der Bestaetigung
               bleiben unberuehrt. Nur mit der Phasentabelle des Repos.
               test: nur fuer Felder, die in der Tabelle als synthetisch markiert sind; Ausgaben, Register und
               Zugriffsprotokoll unter V26_AUSGABE.
               rechnung: Schritt 2 mit den 18 Fassungen (phasenschalter/schritt2_18.py; Bauplan 18 Indikatoren vom
               4.12.2026). Eingaben aus <Basis> (V26_BASIS, sonst wurzel der Tabelle): <Basis>/<daten_roh>,
               <Basis>/<variante>/<ausgabe> und die Paare <Basis>/<variante>/<Paar>. Ausgaben, Laufregister (lauf.json)
               unter V26_AUSGABE oder <Basis>/<variante>/v26/<V26_LAUF>; fuer Felder mit eingefrorenen Ausgaben und
               Eingaben aus der wurzel der Tabelle ist V26_AUSGABE Pflicht. Einstellungen wie in der Bestaetigung (ohne
               Rarefaktion, K7 und Pruefblatt), auch in Phasen mit urspruenglichem Modus Entwicklung; DS3 nach der
               Variante des Feldes (prior: phase_share, alpha5: symmetric). Zugriffsprotokoll wie in der Wiedergabe.
               Echte Felder nur mit der Phasentabelle des Repos.
  V26_LAUF     Laufkennung, im Modus wiedergabe Pflicht (Form W-JJJJMMTT oder W-JJJJMMTT-<Zusatz>), im Modus rechnung
               ebenso (Form <Kennbuchstaben>-JJJJMMTT oder mit Zusatz, etwa R-20261205-T2).
  V26_BASIS    nur im Modus rechnung: Ordner mit den Eingaben des Feldes (Ziel von felder_lauf.py).
Die phasenuebergreifenden Paare sind in Phase N nur als Paar (N - 1, N) lesbar.

Nur Standardbibliothek: dieselbe Datei laeuft in der Pipeline-Umgebung auf dem Mac und in der Linux-Umgebung.
"""
import hashlib
import json
import os
import platform
import re
import secrets
import sys
from datetime import datetime, timezone
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26 = HIER.parent
DS3_PRIOR = {"prior": "phase_share", "alpha5": "symmetric"}  # Modus rechnung: Variante -> REVIEW_ABSENCE_PRIOR (wie felder_lauf)

FELD_NAME = os.environ.get("V26_FELD", "").strip()

if not FELD_NAME:
    # ------------------------------------------------------------ bisheriger Schalter (zwei feste Phasen), unveraendert
    FELD = None
    TABELLE = None
    PHASE_T = None
    MODUS = None
    LAUF_ID = None

    _roh = os.environ.get("V26_PHASE", "1").strip() or "1"
    if _roh not in ("1", "2"):
        raise SystemExit(f"V26_PHASE muss 1 oder 2 sein, nicht {_roh!r}")
    PHASE = int(_roh)
    P = f"phase{PHASE}"

    LAUF = V26 / "output_neulauf_v2.5"
    REF = LAUF / "prior" / f"output_{P}"
    KREUZ = LAUF / "prior" / "output_cross_phase"
    KREUZ_ALLE = [KREUZ]
    DATA = LAUF / ("wos_qc_phase1_2000_2015.csv" if PHASE == 1 else "wos_qc_phase2_2016_2025.csv")
    JAHR_MIN, JAHR_MAX = (2000, 2015) if PHASE == 1 else (2016, 2025)
    NEU_AB = JAHR_MIN + 3        # DS2 A3: Dokumente ab dem vierten Jahr des Fensters (Phase 1: 2003, Phase 2: 2019)
    KOHORTE_AB = JAHR_MAX - 4    # IP2 A5: die juengsten fuenf Jahre (Phase 1: 2011 bis 2015, Phase 2: 2021 bis 2025)

    _aus = os.environ.get("V26_AUSGABE", "").strip()
    if _aus:
        WURZEL = Path(_aus).expanduser()
        if not WURZEL.is_absolute():
            WURZEL = V26 / WURZEL
    elif PHASE == 2:
        WURZEL = V26 / "output_v26_bestaetigung"
    else:
        WURZEL = None
    ENTWICKLUNG = WURZEL is None
    RARE_N = 30 if ENTWICKLUNG else 0   # Rarefaktion nur in der Entwicklung (3.4: entfaellt, geht nicht in B1 und B2 ein)
    K7 = ENTWICKLUNG                    # K7 nur in der Entwicklung (ebenso)
    PRUEFBLATT = ENTWICKLUNG            # Pruefblatt nur in der Entwicklung (3.4: auf Phase 2 nicht wiederholt)

    # Laufregister: Phase 2 immer am festen Ort dieses Baums; Trockenlauf mit Phase 1 in seiner eigenen Wurzel
    REGISTER = (V26 / "output_v26_bestaetigung") if PHASE == 2 else WURZEL
else:
    # ------------------------------------------------------------ Phasentabelle (Felder mit beliebig vielen Phasen)
    sys.path.insert(0, str(V26 / "phasenschalter"))
    import phasen as _phasen  # noqa: E402  (nur Standardbibliothek)

    TABELLE = _phasen.lade()
    FELD = TABELLE.feld(FELD_NAME)
    MODUS = os.environ.get("V26_MODUS", "").strip()
    if MODUS not in ("wiedergabe", "test", "rechnung"):
        raise SystemExit("Mit V26_FELD muss V26_MODUS wiedergabe, test oder rechnung sein")
    if MODUS != "rechnung" and os.environ.get("V26_BASIS", "").strip():
        raise SystemExit("V26_BASIS gilt nur im Modus rechnung")
    PHASE_T = FELD.phase(os.environ.get("V26_PHASE", "1").strip() or "1")
    PHASE = PHASE_T.nr
    P = f"phase{PHASE}"

    LAUF = V26 / FELD.wurzel
    REF = V26 / PHASE_T.ref_pfad
    _paar = FELD.paar_vor(PHASE) or (FELD.paare[0] if FELD.paare else None)
    KREUZ = (V26 / _paar.ref_pfad) if _paar is not None else None
    KREUZ_ALLE = [V26 / q.ref_pfad for q in FELD.paare]
    DATA = V26 / PHASE_T.daten_roh_pfad
    JAHR_MIN, JAHR_MAX = PHASE_T.jahr_min, PHASE_T.jahr_max
    NEU_AB = PHASE_T.neu_ab
    KOHORTE_AB = PHASE_T.kohorte_ab

    if MODUS == "wiedergabe":
        if FELD.synthetisch:
            raise SystemExit("Wiedergabe nur fuer Felder mit echten eingefrorenen Ausgaben; dieses Feld ist synthetisch")
        if not _phasen.ist_standard(TABELLE.pfad):
            raise SystemExit("Wiedergabe nur mit der Phasentabelle des Repos (V26_PHASENTABELLE nicht setzen)")
        if PHASE_T.modus_original is None:
            raise SystemExit(f"{FELD.name}, Phase {PHASE}: kein urspruenglicher Modus in der Tabelle, keine Wiedergabe")
        if os.environ.get("V26_AUSGABE", "").strip():
            raise SystemExit("Im Modus wiedergabe gilt die feste Wurzel; V26_AUSGABE nicht setzen")
        LAUF_ID = os.environ.get("V26_LAUF", "").strip()
        if not re.fullmatch(r"W-\d{8}(-[A-Za-z0-9]+)?", LAUF_ID):
            raise SystemExit("V26_LAUF fehlt oder hat nicht die Form W-JJJJMMTT (Laufkennung der Wiedergabe)")
        REGISTER = V26 / "output_v26_wiedergabe" / LAUF_ID
        WURZEL = REGISTER / FELD.name
        PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    elif MODUS == "test":
        if not FELD.synthetisch:
            raise SystemExit("Modus test nur fuer Felder, die in der Phasentabelle als synthetisch markiert sind")
        _aus = os.environ.get("V26_AUSGABE", "").strip()
        if not _aus:
            raise SystemExit("Modus test verlangt V26_AUSGABE")
        WURZEL = Path(_aus).expanduser()
        if not WURZEL.is_absolute():
            WURZEL = V26 / WURZEL
        REGISTER = WURZEL
        PROTOKOLL = WURZEL / "zugriffsprotokoll.jsonl"
        LAUF_ID = os.environ.get("V26_LAUF", "").strip() or "T-test"
    else:
        # rechnung: Schritt 2 mit den 18 Fassungen fuer Felder ohne eingefrorene Ausgaben (und fuer T2 auf quantum_bisher)
        if not FELD.synthetisch and not _phasen.ist_standard(TABELLE.pfad):
            raise SystemExit("Modus rechnung fuer echte Felder nur mit der Phasentabelle des Repos "
                             "(V26_PHASENTABELLE nicht setzen)")
        if FELD.variante not in DS3_PRIOR:
            raise SystemExit(f"Variante {FELD.variante} unbekannt; moeglich: {', '.join(DS3_PRIOR)}")
        LAUF_ID = os.environ.get("V26_LAUF", "").strip()
        if not re.fullmatch(r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?", LAUF_ID):
            raise SystemExit("V26_LAUF fehlt oder hat nicht die Form R-JJJJMMTT (Laufkennung der Rechnung)")

        def _im_baum(roh):
            p = Path(roh).expanduser()
            return p if p.is_absolute() else V26 / p

        _basis = os.environ.get("V26_BASIS", "").strip()
        BASIS = _im_baum(_basis) if _basis else V26 / FELD.wurzel
        if V26.resolve() not in BASIS.resolve().parents:
            raise SystemExit("V26_BASIS muss ein Ordner innerhalb des Pipelineordners sein")
        LAUF = BASIS
        REF = BASIS / FELD.variante / PHASE_T.ausgabe
        KREUZ = (BASIS / FELD.variante / _paar.ausgabe) if _paar is not None else None
        KREUZ_ALLE = [BASIS / FELD.variante / q.ausgabe for q in FELD.paare]
        REF_ALLE = [BASIS / FELD.variante / ph.ausgabe for ph in FELD.phasen]
        DATA = BASIS / PHASE_T.daten_roh
        EINGEFROREN_FELD = any(ph.modus_original is not None or ph.eingefroren for ph in FELD.phasen)
        _aus = os.environ.get("V26_AUSGABE", "").strip()
        if _aus:
            WURZEL = _im_baum(_aus)
        elif EINGEFROREN_FELD and BASIS.resolve() == (V26 / FELD.wurzel).resolve():
            raise SystemExit(f"{FELD.name} hat eingefrorene Ausgaben; mit Eingaben aus {FELD.wurzel} V26_AUSGABE angeben")
        else:
            WURZEL = BASIS / FELD.variante / "v26" / LAUF_ID
        REGISTER = WURZEL
        PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    ENTWICKLUNG = MODUS != "rechnung" and PHASE_T.modus_original == "entwicklung"
    RARE_N = 30 if ENTWICKLUNG else 0
    K7 = ENTWICKLUNG
    PRUEFBLATT = ENTWICKLUNG

    if "step02_indicators" in sys.modules:
        raise SystemExit("step02_indicators wurde vor dem Phasenschalter geladen; die Jahresgrenzen des Feldes "
                         "kaemen nicht an")
    if str(V26) not in sys.path:
        sys.path.insert(0, str(V26))
    try:
        import config as _config  # noqa: E402  (nur pathlib)
    except ImportError:
        _config = None
    if _config is not None:
        _config.Y_MIN, _config.Y_MAX = FELD.y_min, FELD.y_max
        _config.Y_CUTOFF, _config.CURRENT_YEAR = FELD.y_cutoff, FELD.current_year
        if MODUS == "rechnung":
            _config.REVIEW_ABSENCE_PRIOR = DS3_PRIOR[FELD.variante]
            for _name, _wert in FELD.rechenregeln().items():     # leer fuer die Regeln des berichteten Laufs
                setattr(_config, _name, _wert)


def _pruefe_wurzel():
    """Die Ausgabewurzel liegt im Pipelineordner, aber nicht in den Entwicklungsausgaben, nicht im berichteten Lauf und
    (fuer den Trockenlauf mit Phase 1) nicht im Laufregister der Phase 2."""
    w, v = WURZEL.resolve(), V26.resolve()
    if v not in w.parents:
        raise SystemExit("V26_AUSGABE muss ein Ordner innerhalb des Pipelineordners sein")
    verboten = [V26 / "output_v26_entwicklung", LAUF] + ([V26 / "output_v26_bestaetigung"] if PHASE == 1 else [])
    for d in verboten:
        d = d.resolve()
        if w == d or d in w.parents or w in d.parents:
            raise SystemExit(f"V26_AUSGABE darf nicht auf {d.name} zeigen oder darin liegen")


def _pruefe_wurzel_tabelle():
    """Wie _pruefe_wurzel fuer die Modi der Phasentabelle: nie in Entwicklung, Bestaetigung, Entblinden, Seeds,
    Zertifiziertheit, explorativen Auswertungen oder in der Wurzel des Feldes. Im Modus rechnung statt der Wurzel des
    Feldes: nie in Wiedergabe, berichtetem Lauf, Skriptordnern und den Eingaben der Phasen und Paare; die Wurzel eines
    Feldes mit eingefrorenen Ausgaben bleibt verboten."""
    w, v = WURZEL.resolve(), V26.resolve()
    if v not in w.parents:
        raise SystemExit("Die Ausgabewurzel muss innerhalb des Pipelineordners liegen")
    verboten = [V26 / x for x in ("output_v26_entwicklung", "output_v26_bestaetigung", "output_v26_entblinden",
                                  "output_v26_seeds", "output_v26_zertifiziertheit", "output_v26_explorativ")]
    if MODUS == "rechnung":
        # nie in Wiedergabe, berichtetem Lauf und Skriptordnern, nie in oder ueber den Eingaben der Phasen und Paare;
        # bei Feldern mit eingefrorenen Ausgaben nie in deren wurzel
        verboten += [V26 / x for x in ("output_v26_wiedergabe", "output_neulauf_v2.5", "berichteter_lauf",
                                       "v26_entwicklung", "v26_zweitumsetzung", "v26_explorativ", "phasenschalter")]
        verboten += REF_ALLE + KREUZ_ALLE + [BASIS / "einheiten"]
        if EINGEFROREN_FELD:
            verboten.append(V26 / FELD.wurzel)
    else:
        verboten.append(LAUF)
    for d in verboten:
        d = d.resolve()
        if w == d or d in w.parents or w in d.parents:
            raise SystemExit(f"Die Ausgabewurzel darf nicht auf {d.name} zeigen oder darin liegen")


if FELD is not None:
    _pruefe_wurzel_tabelle()
elif not ENTWICKLUNG:
    _pruefe_wurzel()


def ordner(alt, neu):
    """Ausgabeordner: in der Entwicklung der bisherige Ordner (relativ zu V26), sonst <Wurzel>/phase<N>/<neu>. In den
    Modi der Phasentabelle immer <Wurzel>/phase<N>/<neu>."""
    if FELD is not None:
        return WURZEL / P / neu
    return V26 / alt if ENTWICKLUNG else WURZEL / P / neu


def csv_atomar(df, pfad, **kw):
    """Schreibt df als CSV erst in eine temporaere Datei und ersetzt dann pfad; ein Abbruch hinterlaesst keinen halben Stand."""
    pfad = Path(pfad)
    tmp = pfad.with_name(pfad.name + ".tmp")
    df.to_csv(tmp, **kw)
    os.replace(tmp, pfad)


# ---------------------------------------------------------------- Laufregister und Zugriffsprotokoll

def jetzt():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def relativ(pfad):
    p = Path(pfad).resolve()
    try:
        return str(p.relative_to(V26.resolve()))
    except ValueError:
        return p.name


_SHA = {}


def sha256(pfad):
    p = Path(pfad)
    st = p.stat()
    schluessel = (str(p.resolve()), st.st_size, st.st_mtime_ns)
    if schluessel not in _SHA:
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 20), b""):
                h.update(b)
        _SHA[schluessel] = h.hexdigest()
    return _SHA[schluessel]


def _unter(p, basis):
    b = Path(basis).resolve()
    return p == b or b in p.parents


def geschuetzt(pfad):
    """'kreuz' fuer die phasenuebergreifenden Paare, 'phase' fuer Eingaben der Phase im Bestaetigungsmodus, sonst None.
    In den Modi der Phasentabelle sind die Eingaben der Phase immer geschuetzt."""
    p = Path(pfad).resolve()
    if FELD is not None:
        if any(_unter(p, k) for k in KREUZ_ALLE):
            return "kreuz"
        if p == DATA.resolve() or _unter(p, REF):
            return "phase"
        return None
    if _unter(p, KREUZ):
        return "kreuz"
    if not ENTWICKLUNG and (p == DATA.resolve() or _unter(p, REF)):
        return "phase"
    return None


def _register_datei():
    return REGISTER / "lauf.json"


def lies_register():
    f = _register_datei()
    return json.loads(f.read_text(encoding="utf-8")) if REGISTER is not None and f.exists() else None


def _schreibe_register(reg):
    REGISTER.mkdir(parents=True, exist_ok=True)
    tmp = _register_datei().with_suffix(".tmp")
    tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, _register_datei())


# Skripte im Pipelineordner, die Schritt 2 mitbenutzt (Pruefbericht vom 21.12.2026, Nr. 13): Aendert sich eines waehrend
# eines offenen Laufs, haelt der Lauf an. Nur mit der Phasentabelle; der bisherige Schalter bleibt, wie er war.
SCHRITT2_SKRIPTE = ("config.py", "step02_indicators.py", "step05_sensitivity.py", "step01c_tem_robustness.py")


def skript_pruefsummen():
    aus = {}
    ordnernamen = ("v26_entwicklung", "v26_zweitumsetzung") + (("phasenschalter",) if FELD is not None else ())
    for ordnername in ordnernamen:
        d = V26 / ordnername
        if d.is_dir():
            for f in sorted(d.glob("*.py")):
                aus[f"{ordnername}/{f.name}"] = sha256(f)
    if FELD is not None:
        aus["phasenschalter/" + TABELLE.pfad.name] = sha256(TABELLE.pfad)
        for name in SCHRITT2_SKRIPTE:
            if (V26 / name).is_file():
                aus[name] = sha256(V26 / name)
    return aus


_SKRIPTE = {}


def _aktiver_lauf_tabelle():
    reg = lies_register()
    if reg is None or not reg.get("laeufe"):
        raise SystemExit(f"Kein Lauf gestartet: zuerst den Lauf {LAUF_ID} starten (Modus {MODUS})")
    lauf = reg["laeufe"][-1]
    if reg.get("feld") != FELD.name or lauf.get("lauf_id") != LAUF_ID or lauf.get("modus") != MODUS:
        raise SystemExit(f"Das Register gehoert zu {reg.get('feld')}, Lauf {lauf.get('lauf_id')}; erwartet "
                         f"{FELD.name}, Lauf {LAUF_ID}")
    if lauf.get("abgeschlossen_utc"):
        raise SystemExit(f"Lauf {LAUF_ID} ist abgeschlossen; ein neuer Lauf braucht eine neue Laufkennung")
    if "jetzt" not in _SKRIPTE:
        _SKRIPTE["jetzt"] = skript_pruefsummen()
    if _SKRIPTE["jetzt"] != lauf.get("skripte_sha256"):
        abw = sorted(k for k in set(_SKRIPTE["jetzt"]) | set(lauf.get("skripte_sha256", {}))
                     if _SKRIPTE["jetzt"].get(k) != lauf.get("skripte_sha256", {}).get(k))
        raise SystemExit(f"Skripte seit dem Start des Laufs geaendert: {', '.join(abw)}")
    return lauf


def aktiver_lauf():
    """Der offene Lauf dieses Registers. Verlangt dieselbe Phase, dieselbe Ausgabewurzel und dieselben Skripte wie beim
    Start, fuer Phase 2 zusaetzlich V26_GETAGGT=v2.6-frozen; sonst Abbruch ohne Lesezugriff."""
    if FELD is not None:
        return _aktiver_lauf_tabelle()
    if ENTWICKLUNG:
        raise SystemExit("Im Entwicklungsmodus gibt es keinen Lauf")
    reg = lies_register()
    if reg is None or not reg.get("laeufe"):
        raise SystemExit("Kein Lauf gestartet: zuerst 'python3 bestaetigung.py start' (mit derselben V26_PHASE)")
    lauf = reg["laeufe"][-1]
    if reg.get("phase") != PHASE or lauf.get("phase") != PHASE:
        raise SystemExit(f"Das Register gehoert zu Phase {reg.get('phase')}, nicht zu Phase {PHASE}")
    if lauf.get("abgeschlossen_utc"):
        raise SystemExit(f"Lauf {lauf['lauf_id']} ist abgeschlossen; ein weiterer Lauf braucht "
                         "'python3 bestaetigung.py start --grund \"...\"' und eine neue Ausgabewurzel")
    if PHASE == 2 and os.environ.get("V26_GETAGGT") != "v2.6-frozen":
        raise SystemExit("Phase 2 erst nach dem Tag v2.6-frozen (Protokoll 3.7): V26_GETAGGT=v2.6-frozen setzen")
    if relativ(WURZEL) != lauf.get("wurzel"):
        raise SystemExit(f"Ausgabewurzel {relativ(WURZEL)} weicht vom Start des Laufs ab ({lauf.get('wurzel')})")
    if "jetzt" not in _SKRIPTE:
        _SKRIPTE["jetzt"] = skript_pruefsummen()
    if _SKRIPTE["jetzt"] != lauf.get("skripte_sha256"):
        abw = sorted(k for k in set(_SKRIPTE["jetzt"]) | set(lauf.get("skripte_sha256", {}))
                     if _SKRIPTE["jetzt"].get(k) != lauf.get("skripte_sha256", {}).get(k))
        raise SystemExit(f"Skripte seit dem Start des Laufs geaendert: {', '.join(abw)}")
    return lauf


def _starte_lauf_tabelle(grund=None):
    if lies_register() is not None:
        raise SystemExit(f"Laufkennung {LAUF_ID} ist schon vergeben ({relativ(REGISTER)}); ein neuer Lauf braucht "
                         "eine neue Laufkennung")
    lauf = {"lauf_id": LAUF_ID, "nummer": 1, "start_utc": jetzt(), "grund": (grund or None), "modus": MODUS,
            "wurzel": relativ(WURZEL), "python": platform.python_version(), "plattform": platform.platform(),
            "skripte_sha256": skript_pruefsummen()}
    _schreibe_register({"feld": FELD.name, "modus": MODUS, "tabelle_sha256": TABELLE.sha256, "laeufe": [lauf]})
    return lauf


def starte_lauf(grund=None):
    """Neuer Lauf. Besteht schon einer, nur mit ausdruecklichem Grund (wird gezaehlt und berichtet)."""
    if FELD is not None:
        return _starte_lauf_tabelle(grund)
    if ENTWICKLUNG:
        raise SystemExit("Im Entwicklungsmodus gibt es keinen Lauf (V26_PHASE=2 oder V26_AUSGABE setzen)")
    if PHASE == 2 and os.environ.get("V26_GETAGGT") != "v2.6-frozen":
        raise SystemExit("Phase 2 erst nach dem Tag v2.6-frozen (Protokoll 3.7): V26_GETAGGT=v2.6-frozen setzen")
    reg = lies_register() or {"phase": PHASE, "laeufe": []}
    if reg.get("phase") != PHASE:
        raise SystemExit(f"Das Register gehoert zu Phase {reg.get('phase')}, nicht zu Phase {PHASE}")
    if reg["laeufe"] and not (grund and grund.strip()):
        alt = reg["laeufe"][-1]
        raise SystemExit(f"Es besteht bereits Lauf {alt['lauf_id']} (gestartet {alt['start_utc']}). Ein Wiederaufsetzen "
                         "gehoert zu diesem Lauf und braucht keinen Start. Ein zweiter Lauf braucht einen Grund: "
                         "'python3 bestaetigung.py start --grund \"...\"'")
    if relativ(WURZEL) in [x.get("wurzel") for x in reg["laeufe"]]:
        raise SystemExit("Ein zweiter Lauf braucht eine neue Ausgabewurzel (V26_AUSGABE); die alten Ausgaben bleiben")
    if reg["laeufe"] and not reg["laeufe"][-1].get("abgeschlossen_utc"):
        reg["laeufe"][-1]["abgebrochen_utc"] = jetzt()
    lauf = {"lauf_id": datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + secrets.token_hex(3),
            "nummer": len(reg["laeufe"]) + 1, "start_utc": jetzt(), "grund": (grund or None), "phase": PHASE,
            "wurzel": relativ(WURZEL), "python": platform.python_version(), "plattform": platform.platform(),
            "skripte_sha256": skript_pruefsummen()}
    reg["laeufe"].append(lauf)
    _schreibe_register(reg)
    return lauf


def schliesse_lauf(zusammenfassung=None, ergebnis_datei=None):
    aktiver_lauf()
    reg = lies_register()
    lauf = reg["laeufe"][-1]
    lauf["abgeschlossen_utc"] = jetzt()
    if zusammenfassung is not None:
        lauf["ergebnis"] = zusammenfassung
    if ergebnis_datei is not None:
        lauf["ergebnis_datei"] = {"datei": relativ(ergebnis_datei), "sha256": sha256(ergebnis_datei)}
    _schreibe_register(reg)
    return lauf


def _lies_tabelle(pfad, zweck):
    art = geschuetzt(pfad)
    if art is None:
        return pfad
    p = Path(pfad).resolve()
    if art == "kreuz" and (PHASE < 2 or KREUZ is None or not _unter(p, KREUZ)):
        raise SystemExit(f"In Phase {PHASE} sind die phasenuebergreifenden Paare nur als Paar ({PHASE - 1}, {PHASE}) "
                         "lesbar")
    lauf = aktiver_lauf()
    eintrag = {"zeit_utc": jetzt(), "datei": relativ(p), "groesse": p.stat().st_size, "sha256": sha256(p),
               "zweck": zweck, "skript": Path(sys.argv[0]).name, "phase": PHASE, "lauf": lauf["lauf_id"],
               "feld": FELD.name, "modus": MODUS, "art": art, "teil": " ".join(sys.argv[1:])[:200]}
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with open(PROTOKOLL, "a", encoding="utf-8") as f:
        f.write(json.dumps(eintrag, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return pfad


def lies(pfad, zweck):
    """Gibt pfad zurueck. Bei geschuetzten Eingaben vorher Eintrag ins Zugriffsprotokoll (verlangt einen aktiven Lauf)."""
    if FELD is not None:
        return _lies_tabelle(pfad, zweck)
    art = geschuetzt(pfad)
    if art is None:
        return pfad
    if art == "kreuz" and PHASE != 2:
        raise SystemExit("Die phasenuebergreifenden Paare sind nur in einem Lauf der Phase 2 lesbar")
    lauf = aktiver_lauf()
    p = Path(pfad)
    eintrag = {"zeit_utc": jetzt(), "lauf_id": lauf["lauf_id"], "phase": PHASE, "wurzel": relativ(WURZEL), "art": art,
               "datei": relativ(p), "bytes": p.stat().st_size, "sha256": sha256(p), "zweck": zweck,
               "skript": Path(sys.argv[0]).name, "teil": " ".join(sys.argv[1:])[:200]}
    REGISTER.mkdir(parents=True, exist_ok=True)
    with open(REGISTER / "zugriffsprotokoll.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(eintrag, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return pfad


def zugriffe():
    if FELD is not None:
        if not PROTOKOLL.exists():
            return []
        alle = [json.loads(z) for z in PROTOKOLL.read_text(encoding="utf-8").splitlines() if z.strip()]
        return [e for e in alle if e.get("lauf") == LAUF_ID and e.get("feld") == FELD.name]
    f = (REGISTER / "zugriffsprotokoll.jsonl") if REGISTER is not None else None
    if f is None or not f.exists():
        return []
    return [json.loads(z) for z in f.read_text(encoding="utf-8").splitlines() if z.strip()]


def beschreibung():
    d = {"phase": PHASE, "entwicklung": ENTWICKLUNG, "wurzel": None if WURZEL is None else relativ(WURZEL),
         "fenster": [JAHR_MIN, JAHR_MAX], "neu_ab": NEU_AB, "kohorte_ab": KOHORTE_AB, "rarefaktion": RARE_N,
         "k7": K7, "pruefblatt": PRUEFBLATT}
    if FELD is not None:
        d.update({"feld": FELD.name, "modus": MODUS, "lauf": LAUF_ID, "tabelle_sha256": TABELLE.sha256[:16]})
        if MODUS == "rechnung":
            d.update({"basis": relativ(BASIS), "ds3_prior": DS3_PRIOR[FELD.variante], "regeln": FELD.regeln,
                      "jahre_feld": [FELD.y_min, FELD.y_max, FELD.y_cutoff, FELD.current_year]})
            if FELD.rechenregeln():
                d["rechenregeln"] = FELD.rechenregeln()
    return d


if __name__ == "__main__":
    print(json.dumps(beschreibung(), ensure_ascii=False))
