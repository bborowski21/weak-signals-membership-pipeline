#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_datendateien.py

Proben fuer die Datendateien des Supplements (build_supplement.py) und das Pruefskript, das ihnen beiliegt (check_data_files.py).
Nur erfundene Daten.

  D1  Ohne Schalter keine Begriffe: keine Spalte keywords_top3, topic_keywords.csv wird nicht gelesen; mit --begriffe wie bisher.
      Der Treiber (phasenschalter/felder_lauf.py) nennt genau die Dateien als Eingaben, die das Skript liest
  D2  Zahl der Publikationen je Topic: ueber die Nummer verbunden, haelt an, wenn sie nicht passt; Laeufe vor V2.7 ohne sie
  D3  README: jede Datei und jede Spalte beschrieben, auf Englisch, ohne Gedankenstriche, mit Feld und Phasen
  D4  check_data_files.py: stimmt an den Dateien, auch wenn ein Indikator kaum streut; braucht nur die Standardbibliothek
  D5  check_data_files.py bemerkt eingebaute Fehler
  D6  Seine Varianten gleichen schicht18.multiversum, auch auf den gerundeten Werten der Dateien (20 under rule 2.8, 30 under 2.7)
  D7  The README names the indicators behind the dominant configuration; the copy of the script is set to the label rule in force

Aufruf im Pipeline-Ordner:  python3 test_datendateien.py [--regel 2.7]
--regel tests the other label rule than the one in force (config.LABEL_RULE).
"""
import ast
import contextlib
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
if "--regel" in sys.argv:                       # config with another label rule, before any module of the pipeline is imported
    _r = sys.argv[sys.argv.index("--regel") + 1]
    _q = (HIER / "config.py").read_text(encoding="utf-8").splitlines()
    assert sum(z.startswith("LABEL_RULE = ") for z in _q) == 1
    _c = types.ModuleType("config")
    _c.__file__ = str(HIER / "config.py")
    exec(compile("\n".join(f'LABEL_RULE = "{_r}"' if z.startswith("LABEL_RULE = ") else z for z in _q), "config.py", "exec"), _c.__dict__)
    sys.modules["config"] = _c
import build_supplement as bs  # noqa: E402
import config  # noqa: E402
import schicht18  # noqa: E402

ERGEBNIS = []


def ok(b, text):
    ERGEBNIS.append((bool(b), text))
    print(("  ok      " if b else "  FEHLER  ") + text)


def still(f, *a):
    puffer = io.StringIO()
    with contextlib.redirect_stdout(puffer):
        r = f(*a)
    return r, puffer.getvalue()


def erfinde(ordner, n, rng, kaum=(), nummern=None):
    """Ein Phasenordner mit n erfundenen Topics; Dimensionswerte und Zugehoerigkeiten rechnet schicht18."""
    ordner.mkdir(parents=True)
    f = rng.normal(size=(n, 5))
    spalte = {i: j for j, d in enumerate(config.DIM_NAMES) for i in config.INDICATOR_DIMENSIONS[d]}
    x = pd.DataFrame({i: 0.5 * f[:, spalte.get(i, 4)] + rng.normal(size=n) for i in bs.IND_ORDER},
                     index=pd.Index(range(n) if nummern is None else nummern, name="topic"))
    x["DS1"] = 2015 + 2 * x["DS1"]
    for i in kaum:
        x[i] = 0.4 + 0.004 * rng.normal(size=n)
    g = schicht18.gueltige(x)
    x.to_csv(ordner / config.INDICATOR_FILE)
    schicht18.dimensionswerte(x, g).to_csv(ordner / "dimension_scores.csv")
    m = schicht18.memberships(x, g)
    m.to_csv(ordner / "signal_memberships.csv")
    z = pd.DataFrame({"topic": x.index, "n": np.exp(rng.normal(4, 0.8, n)).round().astype(int) + 25})
    z.iloc[::-1].to_csv(ordner / "zugehoerigkeiten.csv", index=False)         # absichtlich in anderer Reihenfolge
    pd.DataFrame([{"topic": t, "keyword": f"geheim{t}x{k}", "score": 1 - k / 10} for t in x.index for k in range(4)]).to_csv(ordner / "topic_keywords.csv", index=False)
    return x, m, z.set_index("topic")["n"]


def schreibe(phasen, ziel, *schalter, feld=""):
    """build_supplement.main an den Ordnern phasen {Nummer: (Ordner, Jahre)}."""
    bs.PHASES.clear(), bs.PHASE_YEARS.clear()
    bs.PHASES.update({k: v[0] for k, v in phasen.items()}), bs.PHASE_YEARS.update({k: v[1] for k, v in phasen.items()})
    alt, bs.FELD, sys.argv = (sys.argv, bs.FELD), feld, ["build_supplement.py", "--out", str(ziel), *schalter]
    try:
        return still(bs.main)[1]
    finally:
        sys.argv, bs.FELD = alt


def pruefe(ordner, *schalter):
    r = subprocess.run([sys.executable, "-I", "-B", str(Path(ordner) / "check_data_files.py"), *schalter], capture_output=True, text=True)
    return r.returncode, r.stdout + r.stderr


def treiber():
    """Vorspann und Eingaben, die felder_lauf.stufe_supplement fuer ein Feld angibt."""
    sys.path.insert(0, str(HIER / "phasenschalter"))
    import felder_lauf as fl
    r = []
    ersatz = {"aus_ergebnis": lambda ctx, phasen, namen: list(namen), "indikator_datei": lambda ctx: config.INDICATOR_FILE, "neue_regeln": lambda ctx: True, "versuche": lambda *a: None,
              "spec": lambda ctx, modul, argv, vorher="", eingaben=(), **k: r.append((vorher, list(eingaben)))}
    alt = {k: getattr(fl, k) for k in ersatz}
    for k, v in ersatz.items():
        setattr(fl, k, v)
    try:
        ph = types.SimpleNamespace(nr=1, ausgabe="output_phase1", jahr_min=1991, jahr_max=2002)
        fl.stufe_supplement(types.SimpleNamespace(F=types.SimpleNamespace(phasen=[ph], kurz="QC", variante="prior"), R=Path("R")))
    finally:
        for k, v in alt.items():
            setattr(fl, k, v)
    return r[0]


def haelt(f, *a):
    try:
        f(*a)
        return ""
    except SystemExit as e:
        return str(e)


def main():
    rng = np.random.default_rng(29)
    with tempfile.TemporaryDirectory(prefix="t_datendateien_") as t:
        tmp = Path(t)
        a = erfinde(tmp / "a", 30, rng, kaum=("DI2",))
        b = erfinde(tmp / "b", 120, rng, nummern=[int(v) for v in rng.permutation(120)])
        vier = {1: (tmp / "a", "1991-2002"), 2: (tmp / "b", "2003-2026")}

        # D1
        for o in ("a", "b"):
            (tmp / o / "topic_keywords.csv").rename(tmp / o / "weg.csv")      # liest das Skript sie doch, bricht es hier ab
        schreibe(vier, tmp / "aus", feld="QC")
        alle = "".join(f.read_text(encoding="utf-8") for f in (tmp / "aus").iterdir())
        ok("keywords_top3" not in alle and "geheim" not in alle and "leading terms of the topics are not included" in alle, "D1 ohne Schalter keine Begriffe, die Datei der Begriffe wird nicht gebraucht")
        for o in ("a", "b"):
            (tmp / o / "weg.csv").rename(tmp / o / "topic_keywords.csv")
        schreibe(vier, tmp / "mit", "--begriffe")
        drei = [pd.read_csv(tmp / "mit" / f"topic_{n}.csv") for n in ("indicators", "dimension_scores", "memberships")]
        r = (tmp / "mit" / "README_supplement.md").read_text(encoding="utf-8")
        ok(all(x["keywords_top3"].str.count("geheim").eq(3).all() for x in drei) and "`keywords_top3`" in r and "leading terms of the topics are not included" not in r
           and all(x.drop(columns="keywords_top3").equals(pd.read_csv(tmp / "aus" / f"topic_{n}.csv")) for x, n in zip(drei, ("indicators", "dimension_scores", "memberships"))),
           "D1 mit --begriffe die Spalte in drei Tabellen, sonst gleiche Dateien")

        # D2
        ind = pd.read_csv(tmp / "aus" / "topic_indicators.csv")
        ok(list(ind.columns) == ["topic", "phase", "period", "publications"] + bs.IND_ORDER and ind["publications"].dtype.kind == "i"
           and all((g.set_index("topic")["publications"] == n.loc[g["topic"].to_numpy()].to_numpy()).all() for (_, g), n in zip(ind.groupby("phase"), (a[2], b[2]))),
           "D2 Zahl der Publikationen steht beim richtigen Topic, obwohl ihre Datei anders sortiert ist")
        shutil.copytree(tmp / "a", tmp / "kurz")
        z = pd.read_csv(tmp / "kurz" / "zugehoerigkeiten.csv")
        z.iloc[1:].to_csv(tmp / "kurz" / "zugehoerigkeiten.csv", index=False)
        s = haelt(schreibe, {1: (tmp / "kurz", "1991-2002")}, tmp / "nichts")
        z.assign(n=z["n"].where(z.index > 0, 0)).to_csv(tmp / "kurz" / "zugehoerigkeiten.csv", index=False)
        s2 = haelt(schreibe, {1: (tmp / "kurz", "1991-2002")}, tmp / "nichts")
        ok("nicht dieselben Topics" in s and "keine gueltige Zahl" in s2 and not (tmp / "nichts").exists(), "D2 fehlt ein Topic oder hat es keine Publikation, haelt das Skript an, bevor es schreibt")
        (tmp / "kurz" / "zugehoerigkeiten.csv").unlink()
        s = schreibe({1: (tmp / "kurz", "1991-2002"), 2: (tmp / "b", "2003-2026")}, tmp / "frueher")
        r = (tmp / "frueher" / "README_supplement.md").read_text(encoding="utf-8")
        ok("publications" not in pd.read_csv(tmp / "frueher" / "topic_indicators.csv").columns and not (tmp / "frueher" / "check_data_files.py").exists()
           and "Lauf vor V2.7" in s and "`publications`" not in r and "check_data_files" not in r, "D2 Lauf ohne diese Datei: ohne Spalte, ohne Pruefskript, das README nennt beides nicht")

        # D3
        for name, d in (("mit Zusaetzen", tmp / "voll"), ("ohne Zusaetze", tmp / "aus")):
            if name == "mit Zusaetzen":                                       # dieselben Zusatzdateien wie ein Lauf mit laufendem Jahr und Breitenmassen
                g = tmp / "b"
                (g / "efa_summary.json").write_text(json.dumps({"loadings_reported": True, "n_topics": 120, "n_valid_indicators": 18, "kmo": 0.71, "bartlett_chi2": 900.4, "bartlett_p": 1e-20,
                                                                "kmo_min": 0.6, "n_reference": 3}), encoding="utf-8")
                pd.DataFrame({"topic": b[0].index, "DI4": b[0]["DI4"], "DI4_without": b[0]["DI4"], "IP2": b[0]["IP2"], "IP2_without": b[0]["IP2"], "margin": 0.2, "margin_without": 0.1,
                              "argmax_baseline": "m_ws", "argmax_without": "m_latent", "changed": True}).to_csv(g / "sensitivity_latency_topics.csv", index=False)
                pd.DataFrame([{"indicators": i, "n_publications": 1000, "n_excluded": 180, "rho_indicator": v, "n_configuration_changed": 120}
                              for i, v in (("DI4", 0.97), ("IP2", 0.88), ("DI4, IP2", np.nan))]).to_csv(g / "sensitivity_latency_indicators.csv", index=False)
                pd.DataFrame([{"external": e, "indicator": i, "spearman_rho": 0.1, "ci_low": -0.1, "ci_high": 0.3, "n_topics": 120} for e in ("RTW", "CTW") for i in bs.IND_ORDER]).to_csv(
                    g / "external_validation_corr_bootstrap.csv", index=False)
                (g / "schritt2_18_ergebnis.json").write_text(json.dumps({"topics": 120, "ausgefallene_plaetze": {}, "ersetzt_durch_median": {}}), encoding="utf-8")
                alt, config.CURRENT_YEAR = config.CURRENT_YEAR, 2026
                gelesen, an = set(), [True]
                sys.addaudithook(lambda ereignis, x: gelesen.add(Path(os.fsdecode(x[0])).name) if an[0] and ereignis == "open" and isinstance(x[0], (str, bytes, os.PathLike))
                                 and Path(os.fsdecode(x[0])).parent == g else None)
                schreibe(vier, d, feld="PIC")
                an[0], config.CURRENT_YEAR = False, alt
                gemeldet = treiber()
                ok(gelesen == set(gemeldet[1]) and "m.FELD = 'QC'" in gemeldet[0] and "topic_keywords.csv" not in gelesen,
                   f"D1 der Treiber nennt genau die {len(gelesen)} Dateien als Eingaben, die das Skript je Phase liest {sorted(gelesen ^ set(gemeldet[1]))}")
            r = (d / "README_supplement.md").read_text(encoding="utf-8")
            fehlt = []
            for f in sorted(x for x in d.iterdir() if x.name != "README_supplement.md"):
                muster = re.sub(r"phase\d+", "phase<N>", f.name)
                if f.name not in r and muster not in r:
                    fehlt.append(f.name)
                if f.suffix == ".csv":
                    teil = r[r.index(f"### `{muster}`"):] if f"### `{muster}`" in r else ""
                    teil = teil[:teil.index("\n### ", 5)] if "\n### " in teil[5:] else teil
                    gemein = r[r.index("### All files with one row per topic"):r.index("### `topic_indicators.csv`")] if f.name.startswith("topic_") else ""
                    for c in pd.read_csv(f).columns:
                        if f"`{c}`" not in teil + gemein and not (f.name.startswith("indicator_correlations") and c in bs.IND_ORDER):
                            fehlt.append(f"{f.name}: {c}")
            ok(not fehlt, f"D3 README {name}: jede Datei und jede Spalte beschrieben {fehlt[:4] if fehlt else ''}")
            deutsch = re.findall(r"\b(und|oder|nicht|der|die|das|Topics je|Zugehoerigkeit|Konfiguration)\b", r)
            ok(not deutsch and "\u2014" not in r and "\u2013" not in r and "\n\n\n" not in r and "nan" not in r.lower().split(), f"D3 README {name}: Englisch, ohne Gedankenstriche und Leerstellen {deutsch[:3] if deutsch else ''}")
        ok("# Data files: photonic integrated circuits (PIC)" in (tmp / "voll" / "README_supplement.md").read_text(encoding="utf-8")
           and f"| 1 | 1991-2002 | 30 | {int(a[2].sum())} |" in r and f"| 2 | 2003-2026 | 120 | {int(b[2].sum())} |" in r and "# Data files: quantum computing (QC)" in r, "D3 README nennt Feld, Phasen, Topics und zugeordnete Publikationen")
        zeile = {i: next(z_ for z_ in r.splitlines() if z_.startswith(f"| `{i}` | ")).strip("|").split("|") for i in bs.IND_ORDER}
        ok(all(z_[1].startswith(f" {bs.IND_EN[i][0]}: ") and len(z_) == 4 and all(y.strip() for y in z_) for i, z_ in zeile.items()) and len(bs.IND_EN) == 18, "D3 README nennt alle achtzehn Indikatoren mit Namen, Skala und Richtung")
        q = ast.parse((HIER / "step02_indicators.py").read_text(encoding="utf-8")).body
        raum = {"np": np, "pd": pd}
        exec(compile(ast.Module([k for k in q if isinstance(k, ast.FunctionDef) and k.name == "compute_growth_rate"], []), "step02", "exec"), raum)      # nur diese Funktion
        wachstum = raum["compute_growth_rate"](pd.DataFrame({"topic": [1, 2, 3, 4], "growth_rate": [0.0, 0.25, -0.9, 3.0]}), [1, 2, 3, 4])
        ok("(g + 0.5) / 1.5" in zeile["IP1"][2] and [round(float(wachstum[k]), 3) for k in (1, 2, 3, 4)] == [0.333, 0.5, 0.0, 1.0], "D3 Skala des Wachstums (IP1) im README wie im Code")

        # D4
        c, s = pruefe(tmp / "aus")
        ok(c == 0 and "phase 1 (1991-2002): 30 topics" in s and "same dominant configuration for 30; not used: DI2" in s and "same dominant configuration for 120\n" in s and "150 topics checked, all values agree." in s,
           "D4 Pruefskript: alle Werte stimmen, der kaum streuende Indikator ist genannt")
        gross = max(float(x) for x in re.findall(r"largest difference ([\d.]+)", s))
        ok(0 < gross < 1e-4, f"D4 groesste Abweichung {gross:.6f}, nur Rundung")
        c, s = pruefe(tmp / "aus", str(tmp / "voll"))
        ok(c == 0 and "all values agree" in s, "D4 Pruefskript nimmt den Ordner auch als Angabe")
        baum = ast.parse((HIER / "check_data_files.py").read_text(encoding="utf-8"))
        module = {x.name.split(".")[0] for y in ast.walk(baum) if isinstance(y, ast.Import) for x in y.names} | {y.module.split(".")[0] for y in ast.walk(baum) if isinstance(y, ast.ImportFrom)}
        text = (HIER / "check_data_files.py").read_text(encoding="utf-8")
        gesetzt = re.sub(r'(?m)^LABEL = .*$', f'LABEL = "{config.LABEL_RULE}"', text)
        ok(module <= set(sys.stdlib_module_names) and (tmp / "aus" / "check_data_files.py").read_text(encoding="utf-8") == gesetzt and text.isascii(), f"D4 nur Standardbibliothek ({', '.join(sorted(module))})")

        # D5
        def stoere(datei, f):
            o = tmp / "stoer"
            shutil.rmtree(o, ignore_errors=True)
            shutil.copytree(tmp / "aus", o)
            x = pd.read_csv(o / datei)
            f(x).to_csv(o / datei, index=False)
            return pruefe(o)

        def setze(zeile, spalte, wert):
            def f(x):
                x[spalte] = x[spalte].astype(object)
                x.loc[zeile, spalte] = wert if not callable(wert) else wert(x.loc[zeile, spalte])
                return x
            return f
        faelle = [("Zugehoerigkeit um 0,0003 verschoben", "topic_memberships.csv", setze(40, "m_trend", lambda w: w + 0.0003)), ("Dimensionswert um 0,0003 verschoben", "topic_dimension_scores.csv", setze(3, "low_diffusion", lambda w: w - 0.0003)),
                  ("Margin um 0,0003 verschoben", "topic_memberships.csv", setze(77, "margin", lambda w: w + 0.0003)), ("Indikatorwert veraendert", "topic_indicators.csv", setze(60, "EO3", lambda w: w + 1)),
                  ("andere Konfiguration", "topic_memberships.csv", setze(5, "configuration", lambda w: "Trend" if w != "Trend" else "Settled")), ("andere Klasse der Margin", "topic_dimension_scores.csv", setze(9, "margin_class", lambda w: "<0.05" if w != "<0.05" else ">=0.10"))]
        for name, datei, f in faelle:
            c, s = stoere(datei, f)
            ok(c == 1 and "do not agree" in s, f"D5 bemerkt: {name}")
        c, s = stoere("topic_memberships.csv", lambda x: x.iloc[1:])
        ok(c != 0 and "do not list the same topics" in s, "D5 bemerkt: fehlendes Topic")
        c, s = stoere("topic_indicators.csv", lambda x: pd.concat([x, x.iloc[:1]]))
        ok(c != 0 and "appears twice" in s, "D5 bemerkt: doppeltes Topic")

        # D6
        spec = importlib.util.spec_from_file_location("cdf", tmp / "aus" / "check_data_files.py")
        cdf = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cdf)
        zahl = {"2.8": 20, "2.7": 30}[config.LABEL_RULE]
        gleich, gerundet = [], []
        for x, _, n in (a, b):
            g = schicht18.gueltige(x)
            basis = schicht18.zugehoerigkeit(x, g)
            dom, tab, _, _ = schicht18.multiversum(x, g, np.log(n.loc[x.index].astype(float)), basis)
            for quelle, ziel in ((x, gleich), (x.round(9), gerundet)):
                w = {i: quelle[i].tolist() for i in bs.IND_ORDER}
                v = list(cdf.variants(w, n.loc[x.index].tolist()))
                um = {v_: k for k, v_ in bs.MEMB_LABEL.items()}
                ziel.append(len(v) == zahl and all([um[r_["configuration"]] for r_ in rows] == dom[name].tolist() for (_, rows), name in zip(v, dom.columns)))
        ok(all(gleich) and all(gerundet), f"D6 {zahl} Varianten: dieselbe Konfiguration bei jedem Topic wie in der Pipeline, auch auf den gerundeten Werten")
        c, s = pruefe(tmp / "aus", "--variants")
        zeilen = [z_ for z_ in s.splitlines() if re.match(r"(k = |lambda = |without |twelve |seven |openness from |adjusted |with |all eighteen )", z_)]
        soll = [100 * float((dom[k] == basis["dominant"]).mean()) for k in dom.columns]
        ok(c == 0 and len(zeilen) == zahl and all(abs(float(z_.split()[-1]) - w_) < 0.051 for z_, w_ in zip(zeilen, soll)), f"D6 --variants druckt {zahl} Zeilen mit denselben Anteilen")
        ok(all(abs(w1[c_] - w2) < 1e-9 for x, _, n in (a, b) for c_, sp in (("m_ws", "m_ws"), ("m_settled", "m_latent"), ("m_trend", "m_trend"), ("m_emergent", "m_ec"))
               for w1, w2 in zip(cdf.memberships({i: x[i].tolist() for i in bs.IND_ORDER}, offsetting=False), schicht18.zugehoerigkeit(x, schicht18.gueltige(x), ausgleich=False)[sp])),
           "D6 without offsetting: the same four memberships as in the pipeline")

        # D7
        r = (tmp / "aus" / "README_supplement.md").read_text(encoding="utf-8")
        drin = schicht18.plaetze_des_etiketts()
        satz = f"Twelve of the 18 indicators enter a membership: {', '.join(drin)}."
        ok((satz in r and "EO1, EO2, EO3, EO4, EO5, IP3." in r and "(IP3 belongs to no dimension)" in r) if config.LABEL_RULE == "2.8" else ("Indicators behind" not in r and "belongs to no dimension" not in r),
           f"D7 README names the {len(drin)} indicators behind the dominant configuration")
        ok(cdf.LABEL == config.LABEL_RULE and f"recomputes the {zahl} variants" in r, "D7 the copy of the script follows the label rule in force")
    fehler = [x for x, _ in ERGEBNIS if not x]
    print(f"Datendateien: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
