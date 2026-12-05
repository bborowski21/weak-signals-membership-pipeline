#!/usr/bin/env python3
"""Datenbeschreibung zu RTW und CTW (V2.6, Protokoll, Eintrag vom 20.10.2026 zur Datenbeschreibung, vor dem Lauf
eingetragen; Vorschlag 5 in Analysen/V2.6/Validierungsmethodik/Aussenkriterien_Teil_E.md). Kein Auswertungslauf nach
(h)(2) des Validierungsrahmens: Es wird keine Kennzahl zu einer Behauptung ausgegeben, keine Topics, Fassungen oder
Zugehoerigkeiten werden gelesen.

Liest je Phase aus output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv und wos_qc_phase2_2016_2025.csv nur die Spalten
Year, RTW, CTW und "Times Cited, WoS Core"; jeder Lesezugriff steht vorher im Zugriffsprotokoll der explorativen
Auswertungen (zugriff.py, mit Laufkennung). Ausgegeben werden je Phase und Jahrgang: Zahl der Records, Anteil mit
Zahlwert, Anteil der Nullen, Minimum, Quartile, Median und Maximum von RTW und CTW, der Anteil CTW = 0 unter den nicht
zitierten und unter den zitierten Arbeiten (nach Times Cited) und die Rangkorrelation von CTW mit Times Cited.
Keine Werte je Arbeit. Ausgabe: output_v26_explorativ/aussenkriterien/datenbeschreibung_rtw_ctw.json; eine vorhandene
Ausgabe wird nicht ueberschrieben.

Aufruf: python3 datenbeschreibung_rtw_ctw.py rechnen   (auf Bens Mac)
        python3 datenbeschreibung_rtw_ctw.py test      (synthetische Daten, liest und schreibt nichts im Projekt)
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import os  # noqa: E402
import platform  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))

SKRIPT = "v26_explorativ/datenbeschreibung_rtw_ctw.py"
LAUF = "DB-RTW-CTW-20261020"
DATEIEN = {1: "output_neulauf_v2.5/wos_qc_phase1_2000_2015.csv", 2: "output_neulauf_v2.5/wos_qc_phase2_2016_2025.csv"}
FENSTER = {1: (2000, 2015), 2: (2016, 2025)}
SPALTEN = ["Year", "RTW", "CTW", "Times Cited, WoS Core"]
TC = "Times Cited, WoS Core"


def r(x, k=4):
    if x is None:
        return None
    x = float(x)
    return None if not np.isfinite(x) else round(x, k)


def lage(s):
    s = pd.to_numeric(s, errors="coerce")
    w = s.dropna().to_numpy(float)
    if len(w) == 0:
        return {"n_zahl": 0}
    q = np.quantile(w, [0.0, 0.25, 0.5, 0.75, 1.0])
    return {"n_zahl": int(len(w)), "anteil_zahl": r(len(w) / len(s)), "anteil_null": r(float((w == 0).mean())),
            "anteil_negativ": r(float((w < 0).mean())), "anteil_ganzzahlig": r(float((w == np.round(w)).mean())),
            "min": r(q[0]), "q1": r(q[1]), "median": r(q[2]), "q3": r(q[3]), "max": r(q[4]), "mittel": r(w.mean())}


def ctw_gegen_tc(df):
    c = pd.to_numeric(df["CTW"], errors="coerce")
    t = pd.to_numeric(df[TC], errors="coerce")
    ok = c.notna() & t.notna()
    c, t = c[ok], t[ok]
    out = {"n": int(ok.sum()), "n_nicht_zitiert": int((t == 0).sum()), "n_zitiert": int((t > 0).sum())}
    out["anteil_ctw_null_unter_nicht_zitierten"] = r(float((c[t == 0] == 0).mean())) if (t == 0).any() else None
    out["anteil_ctw_null_unter_zitierten"] = r(float((c[t > 0] == 0).mean())) if (t > 0).any() else None
    out["rho_ctw_tc"] = r(spearmanr(c, t)[0]) if len(c) > 10 and c.nunique() > 1 and t.nunique() > 1 else None
    return out


def beschreibe(df, fenster):
    jahr = pd.to_numeric(df["Year"], errors="coerce")
    im = jahr.between(*fenster)
    d = df[im].copy()
    d["Year"] = jahr[im].astype(int)
    erg = {"records": int(len(df)), "records_im_fenster": int(im.sum()), "records_ausserhalb_oder_ohne_jahr": int((~im).sum()),
           "gesamt": {"RTW": lage(d["RTW"]), "CTW": lage(d["CTW"]), "CTW_gegen_TC": ctw_gegen_tc(d)}, "je_jahr": {}}
    for y, g in d.groupby("Year"):
        erg["je_jahr"][str(y)] = {"records": int(len(g)), "RTW": lage(g["RTW"]), "CTW": lage(g["CTW"]),
                                  "CTW_gegen_TC": ctw_gegen_tc(g)}
    return erg


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def schreibe(ziel, erg):
    ziel = Path(ziel)
    if ziel.exists():
        raise SystemExit(f"Abbruch: {ziel.name} liegt schon vor und wird nicht ueberschrieben")
    ziel.parent.mkdir(parents=True, exist_ok=True)
    tmp = ziel.with_name(ziel.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(erg, f, ensure_ascii=False, indent=1)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, ziel)


def rechnen():
    import zugriff as zg
    if Path(zg.__file__).resolve().parent != HIER:
        raise SystemExit("Abbruch: zugriff.py liegt nicht neben dem Skript")
    ziel = zg.AUS / "aussenkriterien" / "datenbeschreibung_rtw_ctw.json"
    if ziel.exists():
        raise SystemExit(f"Abbruch: {ziel.name} liegt schon vor und wird nicht ueberschrieben")
    erg = {"skript": SKRIPT, "lauf": LAUF, "phasen": {}, "quellen": {}}
    for ph, rel in DATEIEN.items():
        p, s = zg.lies(zg.V26 / rel, "Datenbeschreibung RTW und CTW: nur die Spalten Year, RTW, CTW und Times Cited, "
                       "je Phase und Jahrgang Anteile und Quartile, keine Werte je Arbeit", SKRIPT, lauf=LAUF)
        df = pd.read_csv(p, usecols=SPALTEN, low_memory=False)
        erg["phasen"][str(ph)] = beschreibe(df, FENSTER[ph])
        erg["quellen"][rel] = s
    erg["umgebung"] = {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
                       "skript_sha256": sha256(Path(__file__))}
    schreibe(ziel, erg)
    kurz = {ph: {"records_im_fenster": e["records_im_fenster"], "RTW": e["gesamt"]["RTW"], "CTW": e["gesamt"]["CTW"],
                 "CTW_gegen_TC": e["gesamt"]["CTW_gegen_TC"]} for ph, e in erg["phasen"].items()}
    print(json.dumps(kurz, ensure_ascii=False))


def test():
    rng = np.random.default_rng(3)
    n = 3000
    jahr = rng.integers(2016, 2026, n)
    tc = rng.poisson(np.clip(2025 - jahr, 0, None) * 2.0)
    ctw = np.where(tc == 0, 0, 1 + rng.poisson(np.sqrt(tc)))
    rtw = rng.poisson(8, n).astype(float)
    rtw[:5] = np.nan
    df = pd.DataFrame({"Year": jahr, "RTW": rtw, "CTW": ctw, TC: tc})
    df.loc[0, "Year"] = 2030
    e = beschreibe(df, (2016, 2025))
    assert e["records"] == n and e["records_ausserhalb_oder_ohne_jahr"] == 1
    g = e["gesamt"]
    assert g["RTW"]["n_zahl"] == n - 1 - 4
    assert g["CTW_gegen_TC"]["anteil_ctw_null_unter_nicht_zitierten"] == 1.0
    assert g["CTW_gegen_TC"]["anteil_ctw_null_unter_zitierten"] == 0.0
    assert set(e["je_jahr"]) == {str(y) for y in range(2016, 2026)}
    j25 = e["je_jahr"]["2025"]
    assert j25["CTW"]["anteil_null"] == 1.0 and j25["CTW_gegen_TC"]["n_zitiert"] == 0
    assert sum(v["records"] for v in e["je_jahr"].values()) == e["records_im_fenster"]
    print("Test bestanden")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modus", choices=["rechnen", "test"])
    a = ap.parse_args()
    rechnen() if a.modus == "rechnen" else test()


if __name__ == "__main__":
    main()
