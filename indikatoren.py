"""Indikatormatrix je Phase fuer die Auswertungen ab Schritt 3 (Pipeline V2.7).

Topics mal Indikatoren, wie sie in die Zugehoerigkeiten eingehen: die 18 Plaetze von V2.6 (EO1 bis IP3)
mit den Werten nach Ersetzung fehlender Werte durch den Median der Phase. Dateiname und Lesart stehen in
config (INDICATOR_FILE, INDICATOR_READ_KWARGS), die Zuordnung zu den Dimensionen in
config.INDICATOR_DIMENSIONS. Die Datei entsteht in der Stufe "ergebnis" von phasenschalter/felder_lauf.py
aus zugehoerigkeiten.csv (Schritt 2, phasenschalter/schritt2_18.py).

begriffe() liest die Begriffe je Topic (topic_keywords.csv aus Schritt 1) fuer Abbildungen und Tabellen.
"""
from pathlib import Path

import pandas as pd

import config


def pfad(ordner) -> Path:
    """Pfad der Indikatormatrix im Ergebnisordner einer Phase."""
    return Path(ordner) / config.INDICATOR_FILE


def lade(ordner) -> pd.DataFrame:
    """Topics (Index topic) mal Indikatoren."""
    return pd.read_csv(pfad(ordner), index_col="topic", **config.INDICATOR_READ_KWARGS)


def begriffe(ordner) -> pd.DataFrame:
    """topic_keywords.csv einer Phase mit den Begriffen im Wortlaut: pandas liest sonst die Woerter "null" und "nan" als
    fehlend, und die Aufrufer brechen beim Verketten ab (Pruefbericht vom 21.12.2026, Nr. 20)."""
    return pd.read_csv(Path(ordner) / "topic_keywords.csv", dtype={"keyword": str}, keep_default_na=False)


def namen() -> list:
    """All eighteen indicators: first by dimension, then those without a dimension (IP3 under label rule 2.8). The order is
    the same under both rules, EO1 to IP3."""
    return [ind for inds in config.INDICATOR_DIMENSIONS.values() for ind in inds] + list(config.INDICATORS_WITHOUT_DIMENSION)


def dimension_von() -> dict:
    """Indicator -> dimension, in the order of config.INDICATOR_DIMENSIONS; indicators without a dimension are missing."""
    return {ind: dim for dim, inds in config.INDICATOR_DIMENSIONS.items() for ind in inds}


def gruppen() -> list:
    """The indicators in groups for tables, block permutations and figures: one group per dimension, then one group for
    each indicator without a dimension. Under label rule 2.7 these are the five dimensions."""
    return [list(inds) for inds in config.INDICATOR_DIMENSIONS.values()] + [[p] for p in config.INDICATORS_WITHOUT_DIMENSION]


def aus_zugehoerigkeiten(zug: pd.DataFrame) -> pd.DataFrame:
    """Die Matrix aus zugehoerigkeiten.csv von schritt2_18.py: die Spalten wert_<Platz> (Werte nach
    Ersetzung), umbenannt auf die Plaetze und in deren Reihenfolge."""
    plaetze = namen()
    fehlend = [p for p in plaetze if f"wert_{p}" not in zug.columns]
    if fehlend:
        raise KeyError(f"zugehoerigkeiten.csv ohne die Spalten: {', '.join('wert_' + p for p in fehlend)}")
    x = zug[[f"wert_{p}" for p in plaetze]].copy()
    x.columns = plaetze
    x.index.name = "topic"
    return x
