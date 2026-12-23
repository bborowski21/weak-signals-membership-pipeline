"""Stufe ergebnis (Pipeline V2.7): legt die Ergebnisse von Schritt 2 in den Ergebnisordner einer Phase.

Schritt 2 (phasenschalter/schritt2_18.py) schreibt je Phase nach <Ziel>/<variante>/v26/<Laufkennung>/phase<N>/.
Die Auswertungen ab Schritt 3 lesen aus dem Ergebnisordner der Phase (<Ziel>/<variante>/<ausgabe>), in dem auch
die Dateien aus Schritt 1 liegen. Diese Stufe schreibt dorthin:

  indicators_18.csv   Topics mal 18 Plaetze (EO1 bis IP3): die Spalten wert_<Platz> aus zugehoerigkeiten.csv, also die
                      Werte nach Ersetzung fehlender Werte durch den Median der Phase, wie sie in die Zugehoerigkeiten
                      eingehen. Die Rohwerte je Fassung (mit Luecken) bleiben in der Datei gleichen Namens im Ordner
                      von Schritt 2; deren Spalten heissen nach den Fassungen (EO1_A1 ...).
  dimension_scores.csv, signal_memberships.csv, zugehoerigkeiten.csv, multiversum_dominant.csv,
  multiversum_varianten.csv, schritt2_18_ergebnis.json   unveraenderte Kopien

Geprueft wird dabei: Jeder vorhandene Rohwert einer Fassung steht unveraendert in der Matrix, jeder fehlende ist als
ersetzt vermerkt, und die geschriebene Matrix liest sich bitgleich wieder ein.

Stufe sensitivitaet: uebernimm_sensitivitaet legt die Ausgaben der Sensitivitaet einer Phase (Teil sensitivitaet von
schritt2_18.py, <Laufkennung>/phase<N>/sensitivitaet/) in denselben Ergebnisordner. Kopiert werden genau die Dateien,
die der Bericht des Teils nennt (sensitivitaet_ergebnis.json), jede gegen die dort vermerkte Pruefsumme.
"""
import hashlib
import json
import shutil
from pathlib import Path

import pandas as pd

import config
import indikatoren

KOPIEN = ["dimension_scores.csv", "signal_memberships.csv", "zugehoerigkeiten.csv", "multiversum_dominant.csv",
          "multiversum_varianten.csv", "schritt2_18_ergebnis.json"]


def _sha(p: Path) -> str:
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def uebernimm(quelle, ziel) -> int:
    quelle, ziel = Path(quelle), Path(ziel)
    fehlend = [n for n in KOPIEN + ["indicators_18.csv"] if not (quelle / n).is_file()]
    if fehlend:
        raise SystemExit(f"Schritt 2 unvollstaendig in {quelle}: {', '.join(fehlend)}")
    zug = pd.read_csv(quelle / "zugehoerigkeiten.csv", index_col="topic", float_precision="round_trip")
    x = indikatoren.aus_zugehoerigkeiten(zug)
    roh = pd.read_csv(quelle / "indicators_18.csv", index_col="topic", float_precision="round_trip")
    if list(roh.index) != list(x.index):
        raise SystemExit("Topics in indicators_18.csv und zugehoerigkeiten.csv verschieden")
    ersetzt = 0
    for platz, fassung in config.INDICATOR_FASSUNG.items():
        da = roh[fassung].notna()
        if not (roh.loc[da, fassung] == x.loc[da, platz]).all():
            raise SystemExit(f"{platz}: Rohwerte der Fassung {fassung} stehen nicht unveraendert in der Matrix")
        if not (zug.loc[~da, f"ersetzt_{platz}"] == 1).all() or int(zug[f"ersetzt_{platz}"].sum()) != int((~da).sum()):
            raise SystemExit(f"{platz}: fehlende Rohwerte und Vermerk der Ersetzung passen nicht zusammen")
        ersetzt += int((~da).sum())
    if x.isna().any().any():
        raise SystemExit("Die Matrix enthaelt fehlende Werte")
    ziel.mkdir(parents=True, exist_ok=True)
    x.to_csv(indikatoren.pfad(ziel))
    if not indikatoren.lade(ziel).equals(x):
        raise SystemExit("Die geschriebene Matrix liest sich nicht bitgleich wieder ein")
    kopiert = {}
    for name in KOPIEN:
        shutil.copy2(quelle / name, ziel / name)
        if _sha(quelle / name) != _sha(ziel / name):
            raise SystemExit(f"Kopie weicht ab: {name}")
        kopiert[name] = _sha(ziel / name)[:16]
    beleg = {"quelle": str(quelle), "matrix": config.INDICATOR_FILE, "matrix_sha16": _sha(indikatoren.pfad(ziel))[:16],
             "topics": int(len(x)), "plaetze": int(x.shape[1]), "ersetzte_werte": ersetzt, "kopien": kopiert}
    (ziel / "ergebnis_herkunft.json").write_text(json.dumps(beleg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"  {ziel.name}: {len(x)} Topics mal {x.shape[1]} Plaetze, {ersetzt} ersetzte Werte, {len(kopiert)} Kopien")
    return 0


SENS_BERICHT = "sensitivitaet_ergebnis.json"


def pruefe_prior_tabelle(quelle, dateien):
    """Zaehlt DS3 in der Phase nicht, muss die Tabelle zum Prior das sagen (Spalte indicator_valid, Pruefbericht vom
    21.12.2026, Nr. 46). Eine Tabelle aus der Zeit davor zeigt dort lauter Korrelationen von 1 und wird nicht uebernommen.
    Die gueltigen Plaetze stehen im Ergebnis von Schritt 2 neben dem Ordner der Sensitivitaet."""
    tabelle, ergebnis = quelle / "sensitivity_parameter_alpha.csv", quelle.parent / "schritt2_18_ergebnis.json"
    if "sensitivity_parameter_alpha.csv" not in dateien or not tabelle.is_file() or not ergebnis.is_file():
        return
    gueltig = json.loads(ergebnis.read_text(encoding="utf-8")).get("gueltige_fassungen")
    if gueltig is None or any(str(g).startswith("DS3") for g in gueltig):
        return
    with open(tabelle, encoding="utf-8") as f:
        kopf = f.readline().strip().split(",")
    if "indicator_valid" not in kopf:
        raise SystemExit(f"{tabelle}: DS3 zaehlt in dieser Phase nicht, die Tabelle zum Prior sagt das nicht (Stand vor dem "
                         "23.12.2026). Die Sensitivitaet in einem neuen Lauf nachrechnen "
                         "(felder_lauf.py --nur sensitivitaet --sens-lauf <neue Laufkennung>)")


def uebernimm_sensitivitaet(quelle, ziel) -> int:
    """Ausgaben der Sensitivitaet einer Phase in den Ergebnisordner: die Dateien aus dem Bericht des Teils, jede Quelle
    und jede Kopie gegen die dort vermerkte Pruefsumme, dazu der Bericht selbst."""
    quelle, ziel = Path(quelle), Path(ziel)
    f = quelle / SENS_BERICHT
    if not f.is_file():
        raise SystemExit(f"Sensitivitaet fehlt in {quelle}: Schritt 2 lief ohne sie. In einem neuen Lauf nachrechnen "
                         "(felder_lauf.py --nur sensitivitaet --sens-lauf <neue Laufkennung>)")
    bericht = json.loads(f.read_text(encoding="utf-8"))
    dateien = bericht.get("dateien") or {}
    if not dateien:
        raise SystemExit(f"Der Bericht der Sensitivitaet nennt keine Dateien: {f}")
    pruefe_prior_tabelle(quelle, dateien)
    ziel.mkdir(parents=True, exist_ok=True)
    for name, soll in sorted(dateien.items()):
        if Path(name).name != name or not (quelle / name).is_file():
            raise SystemExit(f"Datei der Sensitivitaet fehlt: {name}")
        if _sha(quelle / name)[:16] != soll:
            raise SystemExit(f"{name}: Pruefsumme weicht vom Bericht des Teils ab")
        shutil.copy2(quelle / name, ziel / name)
        if _sha(ziel / name)[:16] != soll:
            raise SystemExit(f"Kopie weicht ab: {name}")
    shutil.copy2(f, ziel / SENS_BERICHT)
    if _sha(f) != _sha(ziel / SENS_BERICHT):
        raise SystemExit(f"Kopie weicht ab: {SENS_BERICHT}")
    print(f"  {ziel.name}: {len(dateien)} Dateien der Sensitivitaet uebernommen (Lauf {bericht.get('lauf')}, Raster "
          f"{bericht.get('raster')}, Analysen: {', '.join(bericht.get('analysen') or [])})")
    return 0
