#!/usr/bin/env python3
"""V2.6, Messblatt je Fassung (Validierungsrahmen (l); Auftrag Ben vom 28.10.2026).

Stellt die vorhandenen Kennzahlen der 18 eingefrorenen Fassungen aus den Ergebnisdateien von 1a bis 1i, 3.2 bis 3.4 und
den explorativen Laeufen (Strukturpruefung, Lauf 1, Lauf 2) zusammen. Das Skript rechnet keine neue Statistik, ist kein
Auswertungslauf nach (h)(2) und aendert nichts an V2.6. Jeder Lesezugriff steht vorher im Zugriffsprotokoll der
explorativen Auswertungen (zugriff.lies). Gelesen werden nur Ergebnisdateien mit Kennzahlen; Werte je Topic werden weder
gelesen noch geschrieben (multiversum_varianten.csv hat eine Zeile je Variante).

Ausgabe: output_v26_explorativ/messblatt/messblatt_daten.json, nur Kennzahlen; eine vorhandene Ausgabe wird nicht
ueberschrieben. Nur Standardbibliothek.

Aufruf (im Ordner v26_explorativ):  PYTHONDONTWRITEBYTECODE=1 python3 messblatt_v26.py
"""
import csv
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import zugriff  # noqa: E402

V26 = zugriff.V26
AUS = V26 / "output_v26_explorativ" / "messblatt"
ZIEL = AUS / "messblatt_daten.json"
SKRIPT = "v26_explorativ/messblatt_v26.py"
ZWECK = ("Messblatt je Fassung (Validierungsrahmen (l), Auftrag Ben vom 28.10.2026): Zusammenstellung vorhandener "
         "Kennzahlen, kein Auswertungslauf, aendert nichts an V2.6")

# Platz, Code in B1 und 1i, Code in den Entwicklungsdateien (1a: Platz; 1b bis 1g: Kandidatencode), Status nach E9
FASSUNGEN = [
    ("EO1", "EO1_A1", "EO1_A1", "voll"), ("EO2", "EO2_A1", "EO2_A1", "voll"),
    ("EO3", "EO3_A1", "EO3_A1", "eingeschraenkt"), ("EO4", "EO4_R3B", "EO4_R3B", "voll"),
    ("EO5", "EO5_A1", "EO5_A1", "voll"),
    ("PE1", "PE1_BEST", "PE1", "voll"), ("PE2", "PE2_BEST", "PE2", "eingeschraenkt"), ("PE3", "PE3_BEST", "PE3", "voll"),
    ("DS1", "DS1_BEST", "DS1", "eingeschraenkt"), ("DS2", "DS2_A3", "DS2_A3", "eingeschraenkt"),
    ("DS3", "DS3_BEST", "DS3", "voll"),
    ("DI1", "DI1_A1", "DI1_A1", "eingeschraenkt"), ("DI2", "DI2_A1", "DI2_A1", "eingeschraenkt"),
    ("DI3", "DI3_BEST", "DI3", "voll"), ("DI4", "DI4_A4", "DI4_A4", "voll"),
    ("IP1", "IP1_BEST", "IP1", "voll"), ("IP2", "IP2_A4", "IP2_A4", "voll"), ("IP3", "IP3_A1", "IP3_A1", "voll"),
]
PLAETZE = [f[0] for f in FASSUNGEN]

DATEIEN = {
    "backtest_1a": "output_v26_entwicklung/backtest_phase1/backtest_phase1_kennzahlen.json",
    "kandidaten_1b": "output_v26_entwicklung/kandidaten_phase1/kandidaten_kennzahlen.json",
    "repro_1b": "output_v26_entwicklung/kandidaten_phase1/repro_kandidaten.json",
    "regeln_1b": "output_v26_entwicklung/kandidaten_phase1/entscheidungsvorlage_regeln.json",
    "k7_1f": "output_v26_entwicklung/kandidaten_phase1/k7_ergebnis.json",
    "eo4_1g": "output_v26_entwicklung/kandidaten_phase1/eo4_ergebnis.json",
    "k3_1h": "output_v26_entwicklung/kandidaten_phase1/k3_ergebnis.json",
    "vermerke_e9": "output_v26_entwicklung/kandidaten_phase1/diag_vermerke_text.json",
    "optimismus_1i": "output_v26_entwicklung/optimismus_phase1/optimismus_ergebnis.json",
    "zweitumsetzung_3_2": "output_v26_zweitumsetzung/abgleich_phase1.json",
    "entblinden_p1": "output_v26_entblinden/phase1/entblinden_ergebnis.json",
    "multiversum_p1": "output_v26_entblinden/phase1/multiversum_varianten.csv",
    "bestaetigung_p2": "output_v26_bestaetigung/phase2/bestaetigung_ergebnis.json",
    "entblinden_p2": "output_v26_bestaetigung/phase2/entblinden/entblinden_ergebnis.json",
    "multiversum_p2": "output_v26_bestaetigung/phase2/entblinden/multiversum_varianten.csv",
    "struktur": "output_v26_explorativ/struktur/struktur_ergebnis.json",
    "lauf1": "output_v26_explorativ/lauf1/lauf1_ergebnis.json",
    "lauf2": "output_v26_explorativ/lauf2/lauf2_ergebnis.json",
}


def lade(schluessel, quellen):
    rel = DATEIEN[schluessel]
    p, h = zugriff.lies(V26 / rel, ZWECK, SKRIPT)
    quellen[schluessel] = {"datei": rel, "sha256_16": h}
    if rel.endswith(".csv"):
        with open(p, encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    return json.loads(p.read_text(encoding="utf-8"))


def nur(d, schluessel):
    return {k: d[k] for k in schluessel if k in d}


def main():
    if ZIEL.exists():
        raise SystemExit(f"{ZIEL.relative_to(V26)} besteht schon; nicht ueberschrieben")
    q = {}
    aus = {"skript": SKRIPT, "zweck": ZWECK,
           "fassungen": [{"platz": p, "code": c, "code_entwicklung": e, "status_e9": s} for p, c, e, s in FASSUNGEN]}

    # 1a: bestehende Indikatoren auf Phase 1
    aus["p1_bestehend_1a"] = lade("backtest_1a", q)

    # 1b bis 1f: Kandidaten (auch verworfene), Abdeckung, Regeln, K7
    aus["p1_kandidaten_1b"] = lade("kandidaten_1b", q)
    r = lade("repro_1b", q)
    aus["p1_repro_1b"] = nur(r, ["meta", "info", "gegenproben", "abdeckung"])
    aus["p1_regeln_1b"] = lade("regeln_1b", q)
    aus["p1_k7_1f"] = lade("k7_1f", q)

    # 1g: EO4
    e = lade("eo4_1g", q)
    aus["p1_eo4_1g"] = {"kennzahlen": e["kennzahlen"], "k7": e["k7"], "korrelationen_im_platz": e["korrelationen_im_platz"],
                        "info": nur(e["info"], ["saetze", "anteil_befundsaetze", "anteil_dok_mit_befundsatz", "vermerke",
                                                "modelllauf", "pseudokorpora"]),
                        "a2_aus_1b": e.get("a2_aus_1b")}

    # 1h: K3 (Mittel, Spanne je Fassung, Anbindung je Seed)
    k3 = lade("k3_1h", q)
    aus["p1_k3_1h"] = {"referenz": k3["referenz"], "je_seed": k3["je_seed"],
                       "k3": {c: nur(v, ["mittel", "min", "max", "seeds", "erfuellt", "rho_je_seed"]) for c, v in k3["k3"].items()},
                       "schwellen": k3.get("schwellen")}

    # E9: Verlagsvermerke in EO1 A1, EO5 A1, DS2 A3
    aus["p1_vermerke_e9"] = lade("vermerke_e9", q)

    # 1i: Optimismus je Platz und Spanne fuer B2
    o = lade("optimismus_1i", q)
    aus["p1_optimismus_1i"] = nur(o, ["folds", "kriterien", "nullprobe", "ohne_angleich", "spanne_b2", "plaetze", "erfuellt",
                                      "gleiche_wahl_je_fold", "quellen"])

    # 3.2: Zweitumsetzung, zweiter Abgleich
    aus["zweitumsetzung_3_2"] = lade("zweitumsetzung_3_2", q)

    # 3.3: Entblinden Phase 1 (Fassungsliste, Einschraenkungen) und Multiversum je Variante
    ep1 = lade("entblinden_p1", q)
    aus["entblinden_p1"] = nur(ep1, ["fassungen", "eingeschraenkt", "gueltige_fassungen", "ersetzt_durch_median",
                                     "multiversum", "parameter"])
    aus["multiversum_p1"] = lade("multiversum_p1", q)

    # 3.4: Bestaetigung (B1 je Fassung, B2 je Platz, A2, Deutung, Schalter der Phase 2)
    b = lade("bestaetigung_p2", q)
    aus["bestaetigung_p2"] = nur(b, ["topics", "b1", "b2", "a2", "deutung", "grenzen_aus_1i", "schalter",
                                     "abgleich_kriterien_mit_berichten", "zweite_laeufe"])
    ep2 = lade("entblinden_p2", q)
    aus["entblinden_p2"] = nur(ep2, ["fassungen", "eingeschraenkt", "gueltige_fassungen", "ersetzt_durch_median",
                                     "multiversum", "parameter"])
    aus["multiversum_p2"] = lade("multiversum_p2", q)

    # Strukturpruefung B bis D (nur Kennzahlen; Zeilen von Teil C je Fassung und fremder Dimension)
    s = lade("struktur", q)
    aus["struktur"] = {"parameter": s["parameter"], "lesarten": s["lesarten"],
                       "phasen": {ph: {"topics": s["phasen"][ph]["topics"], "C": s["phasen"][ph]["C"],
                                       "D": s["phasen"][ph]["D"], "B": s["phasen"][ph]["B"]} for ph in ("1", "2")}}

    # Lauf 1: Pruefung (3) je Fassung, Pruefung (5) Ereignisse
    l1 = lade("lauf1", q)
    aus["lauf1"] = {"lauf": l1["lauf"], "parameter": l1["parameter"],
                    "pruefung_3": {"fassungen": {ph: l1["pruefung_3"]["je_phase"][ph]["fassungen"] for ph in ("1", "2")},
                                   "lesart": l1["pruefung_3"]["lesart"]},
                    "pruefung_5": {"ereignisse": l1["pruefung_5"]["ereignisse"], "zaehlung": l1["pruefung_5"]["zaehlung"]}}

    # Lauf 2: Ausschluss je Fassung (Stufen von F5), Faktorstufen, Teil E je Fassung (keine Werte je Topic)
    l2 = lade("lauf2", q)
    st = {}
    for ph in ("1", "2"):
        for des in ("design_I", "design_II"):
            st[f"{ph}_{des}"] = l2["pruefung_2"]["je_phase"][ph][des]["stufen"]
    aus["lauf2"] = {"lauf": l2["lauf"], "stufen": st,
                    "aussenkriterien_je_fassung": {ph: l2["pruefung_1"]["aussenkriterien"][ph]["je_fassung"]
                                                   for ph in ("1", "2")},
                    "aussenkriterien_topics": {ph: nur(l2["pruefung_1"]["aussenkriterien"][ph],
                                                       ["topics_mit_mass", "publikationen_ctw", "publikationen_rtw"])
                                               for ph in ("1", "2")}}

    aus["quellen"] = q
    aus["umgebung"] = {"python": platform.python_version(),
                       "skript_sha256_16": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:16],
                       "erstellt_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}

    AUS.mkdir(parents=True, exist_ok=True)
    tmp = ZIEL.with_suffix(".tmp")
    tmp.write_text(json.dumps(aus, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(ZIEL)
    h = hashlib.sha256(ZIEL.read_bytes()).hexdigest()[:16]
    print(f"geschrieben: {ZIEL.relative_to(V26)} ({ZIEL.stat().st_size} Bytes, SHA-256 {h}); {len(q)} Dateien gelesen")


if __name__ == "__main__":
    main()
