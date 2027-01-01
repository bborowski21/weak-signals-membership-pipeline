#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""test_zerlege_nullmodell.py: Tests fuer zerlege_nullmodell.py an erfundenen Daten (keine Daten des Laufs).

Aufruf:  python -I -B test_zerlege_nullmodell.py --wurzel <Ordner der Pipeline> [--reps 300] [--regel 2.7]
--regel tests the other label rule than the one in force (config.LABEL_RULE); the numbers of models follow from the rule.
Braucht aus der Pipeline nur die Module config, indikatoren, schicht18 und nullmodel_experiment. Die erfundenen Tabellen
liegen in einem temporaeren Ordner. Das Skript bricht nie ab: Jede Pruefung meldet in Ordnung oder FEHLER, am Ende die Bilanz.
"""
import argparse
import importlib.util
import itertools
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--wurzel", required=True)
ap.add_argument("--reps", type=int, default=1000)
ap.add_argument("--skript", default=str(Path(__file__).resolve().parent / "zerlege_nullmodell.py"))
ap.add_argument("--regel", default=None)
A = ap.parse_args()
sys.path.insert(0, str(Path(A.wurzel).resolve()))
if A.regel:                                     # config with another label rule, before any module of the pipeline is imported
    import types
    _q = (Path(A.wurzel) / "config.py").read_text(encoding="utf-8").splitlines()
    assert sum(z.startswith("LABEL_RULE = ") for z in _q) == 1
    _c = types.ModuleType("config")
    _c.__file__ = str(Path(A.wurzel).resolve() / "config.py")
    exec(compile("\n".join(f'LABEL_RULE = "{A.regel}"' if z.startswith("LABEL_RULE = ") else z for z in _q), "config.py", "exec"), _c.__dict__)
    sys.modules["config"] = _c
spec = importlib.util.spec_from_file_location("zerlege_nullmodell", A.skript)
Z = importlib.util.module_from_spec(spec)
spec.loader.exec_module(Z)
import config                      # noqa: E402
import schicht18                   # noqa: E402
import nullmodel_experiment as ne  # noqa: E402

ERG = []


def pruefe(name, ok, text=""):
    ERG.append(bool(ok))
    print(("   in Ordnung  " if ok else "   FEHLER      ") + name + (": " + text if text else ""))


def versuche(name, f):
    try:
        f()
    except Exception as ex:                     # eine gescheiterte Pruefung ist ein Befund, kein Abbruch
        pruefe(name, False, f"gescheitert mit {type(ex).__name__}: {ex}")


DIM = config.INDICATOR_DIMENSIONS
GR, CODES = Z.aufteilung()                       # groups of indicators; codes of the dimensions in the label
ALLE = list(GR)
COLS = [c for inds in GR.values() for c in inds]
N_PAARE, N_OHNE = len(CODES) * (len(CODES) - 1) // 2, len(CODES)
N_MOD = 1 + N_PAARE + N_OHNE
EP = "EO" if "EO" in CODES else "DI"             # second planted relation: EO and IP, or DI and IP if openness is not in the label
PAAR2 = f"paar_{EP}_IP"
KNAPP = "paar_EO_PE" if EP == "EO" else "paar_PE_DI"


def erfinde(n, saat, bindung=None, staerke=0.9):
    """Tabelle Topics mal 18 Indikatoren. Innerhalb jeder Dimension ein gemeinsamer Anteil. bindung: Paar von Dimensionskuerzeln,
    deren Indikatoren einen weiteren gemeinsamen Anteil bekommen (eine Beziehung zwischen genau diesen zwei Dimensionen)."""
    rng = np.random.default_rng(saat)
    f = {k: rng.normal(size=n) for k in ALLE}
    g = rng.normal(size=n)
    d = {}
    for k, inds in GR.items():
        for c in inds:
            x = 0.6 * f[k] + 0.8 * rng.normal(size=n)
            if bindung and k in bindung:
                x = staerke * g + (1 - staerke ** 2) ** 0.5 * x
            d[c] = x
    ind = pd.DataFrame(d, index=pd.RangeIndex(n, name="topic"))[COLS]
    return ind


def lege_an(wurzel, feld, phase, ind, reps_nm=120):
    ordner = Path(wurzel) / f"output_lauf_{Z.HAUPT}_{feld}" / "prior" / f"output_phase{phase}"
    ordner.mkdir(parents=True, exist_ok=True)
    ind.to_csv(ordner / config.INDICATOR_FILE)
    ind2 = pd.read_csv(ordner / config.INDICATOR_FILE, index_col="topic", **config.INDICATOR_READ_KWARGS)
    m = schicht18.memberships(ind2, schicht18.gueltige(ind2))
    m.to_csv(ordner / "signal_memberships.csv")
    ne.run_phase(ordner.parent, phase, reps_nm, 20260904)          # schreibt nullmodel_summary.csv wie im Lauf
    return ordner


def t1_modelle():
    mod = Z.modelle(CODES, ALLE)
    namen = [m[0] for m in mod]
    soll = {"2.7": (16, 10, 5, 5), "2.8": (11, 6, 4, 6)}[config.LABEL_RULE]
    pruefe(f"T1 rule {config.LABEL_RULE}: {soll[0]} models, {soll[1]} pairs, {soll[2]} without one dimension, {soll[3]} groups",
           (len(mod), sum(n.startswith("paar_") for n in namen), sum(n.startswith("ohne_") for n in namen), len(ALLE)) == soll
           and namen[0] == "block" and (N_MOD, N_PAARE, N_OHNE) == soll[:3], str(len(mod)))
    ok = all(sorted(c for g in gr for c in g) == sorted(ALLE) for _, gr in mod)
    pruefe("T1 jedes Modell zerlegt die Gruppen genau einmal", ok)
    gr = dict(mod)
    rest = [c for c in ALLE if c not in CODES]
    pruefe("T1 groups: block all, a pair one less, without one dimension two and the rest", len(gr["block"]) == len(ALLE)
           and all(len(gr[n]) == len(ALLE) - 1 for n in namen if n.startswith("paar_")) and all(len(gr[n]) == 2 + len(rest) for n in namen if n.startswith("ohne_")))
    pruefe("T1 indicators outside the label stay on their own in every model", all([c] in g for _, g in mod for c in rest), str(rest))
    pruefe("T1 block in der Reihenfolge von config", gr["block"] == [[c] for c in ALLE], str(gr["block"]))


def t2_verschieben():
    ind = erfinde(60, 11)
    w = ind.values.copy()
    sp_dim = {k: [COLS.index(c) for c in inds] for k, inds in GR.items()}
    for name, gruppen in Z.modelle(CODES, ALLE):
        sp = [[j for c in g for j in sp_dim[c]] for g in gruppen]
        v = Z.verschiebe(w, sp, np.random.default_rng(5))
        rand = all(np.array_equal(np.sort(v[:, j]), np.sort(w[:, j])) for j in range(w.shape[1]))
        innen = True
        for cols in sp:                               # innerhalb der Gruppe: dieselben Zeilen, nur umgestellt
            a = {tuple(z) for z in np.round(w[:, cols], 12)}
            b = {tuple(z) for z in np.round(v[:, cols], 12)}
            innen = innen and a == b
        if not (rand and innen):
            pruefe(f"T2 Modell {name}: Randverteilung und Gruppen bleiben", False)
            return
    pruefe("T2 alle Modelle: Randverteilung jedes Indikators exakt, Zeilen jeder Gruppe bleiben beisammen", True)
    # zwischen den Gruppen: Im Modell paar_DS_IP bleiben DS und IP zeilengleich, EO loest sich
    gruppen = dict(Z.modelle(CODES, ALLE))["paar_DS_IP"]
    sp = [[j for c in g for j in sp_dim[c]] for g in gruppen]
    v = Z.verschiebe(w, sp, np.random.default_rng(5))
    zus = sp_dim["DS"] + sp_dim["IP"]
    a = {tuple(z) for z in np.round(w[:, zus], 12)}
    b = {tuple(z) for z in np.round(v[:, zus], 12)}
    quer = sp_dim["DS"] + sp_dim["EO"]
    c = {tuple(z) for z in np.round(w[:, quer], 12)}
    d = {tuple(z) for z in np.round(v[:, quer], 12)}
    pruefe("T2 paar_DS_IP: DS und IP bleiben zeilengleich, DS und EO nicht", a == b and c != d)


def t3_wie_nullmodell2():
    ind = erfinde(83, 3)
    sp_dim = {k: [COLS.index(c) for c in inds] for k, inds in GR.items()}
    gruppen = Z.modelle(CODES, ALLE)[0][1]
    sp = [[j for c in g for j in sp_dim[c]] for g in gruppen]
    import indikatoren
    groups = [[COLS.index(c) for c in inds] for inds in indikatoren.gruppen()]
    gleich = True
    r1, r2 = np.random.default_rng(99), np.random.default_rng(99)
    for _ in range(5):                               # fuenf Replikate nacheinander aus demselben Strom
        gleich = gleich and np.array_equal(Z.verschiebe(ind.values.copy(), sp, r1), ne.permute(ind, "block", groups, r2).values)
    pruefe("T3 Modell block verschiebt Replikat fuer Replikat wie nullmodel_experiment.permute('block')", gleich)
    pruefe("T3 Selbsttest des Skripts meldet ja", Z.selbsttest(A.wurzel, melde=lambda s: None))


def t4_fasse():
    k = np.array([10, 12, 14, 16, 18, 20, 22, 24, 26, 28] * 10)
    f = Z.fasse(40, k, 100)
    pruefe("T4 fasse: Mittel, Bereich, ausserhalb", abs(f["mittel"] - 19.0) < 1e-12 and f["ausserhalb_95"] is True
           and abs(f["p_zweiseitig"] - 1 / 101) < 1e-12, json.dumps({x: f[x] for x in ("mittel", "p2_5", "p97_5", "p_zweiseitig")}))
    f = Z.fasse(19, k, 100)
    pruefe("T4 fasse: Wert in der Mitte liegt innen, p = 1", f["ausserhalb_95"] is False and abs(f["p_zweiseitig"] - 1.0) < 1e-12)
    f = Z.fasse(28, k, 100)       # Gleichstand mit dem Rand: zaehlt als innen, p zaehlt Gleichstaende mit
    zahl = int((np.abs(k - 19.0) >= 9.0 - 1e-9).sum())
    pruefe("T4 fasse: Gleichstand am Rand zaehlt mit", f["ausserhalb_95"] is False and abs(f["p_zweiseitig"] - (1 + zahl) / 101) < 1e-12)


def t5_kennwerte():
    m = pd.DataFrame({"m_ws": [0.9, 0.2, 0.5, 0.1], "m_trend": [0.1, 0.8, 0.5, 0.1], "m_ec": [0.3, 0.3, 0.2, 0.6],
                      "m_latent": [0.2, 0.1, 0.1, 0.55], "margin": [0.6, 0.5, 0.0, 0.05]})
    k, klar, r = Z.kennwerte(m)
    pruefe("T5 kennwerte: Zahl je Konfiguration, Gleichstand an die erste, Zahl ab 0,10", [int(x) for x in k] == [2, 1, 1, 0] and klar == 2, f"{[int(x) for x in k]}, {klar}")
    pruefe("T5 kennwerte: Korrelation von m_ws und m_ec", abs(r - float(np.corrcoef(m["m_ws"], m["m_ec"])[0, 1])) < 1e-12)


def t11_rechenweg():
    """schnell() gegen schicht18.memberships, auch mit einem ungueltigen Platz, einer Dimension ohne gueltigen Platz und
    einem konstanten Platz der Zugehoerigkeit Emergent."""
    sp_dim = {k: [COLS.index(c) for c in inds] for k, inds in GR.items()}
    faelle = {"gewoehnlich": erfinde(120, 4, bindung=(EP, "IP")), "ein Platz ungueltig": erfinde(90, 6), "Dimension ohne gueltigen Platz": erfinde(70, 8),
              "Platz von Emergent konstant": erfinde(64, 10), "wenige Topics": erfinde(19, 12)}
    faelle["ein Platz ungueltig"]["EO2"] = 0.5 + 0.001 * faelle["ein Platz ungueltig"]["EO2"]
    for c in DIM["Wahrnehmbarkeit"]:
        faelle["Dimension ohne gueltigen Platz"][c] = 1.0
    faelle["Platz von Emergent konstant"]["IP2"] = 3.0
    for name, ind in faelle.items():
        g = schicht18.gueltige(ind)
        ab, gleich, zahl = Z.abgleich(ind, g, sp_dim, CODES, [1, 2, 3])
        ref = schicht18.memberships(ind, g)
        m, margin = Z.schnell(ind.values.copy(), Z.plan(COLS, g))
        k1 = Z.kennwerte(ref)
        k2 = Z.kennwerte_schnell(m, margin)
        pruefe(f"T11 Rechenweg, Fall {name} ({len(g)} gueltige Plaetze): gleiche Zugehoerigkeiten und Kennwerte", ab < 1e-9 and gleich
               and [int(x) for x in k1[0]] == [int(x) for x in k2[0]] and k1[1] == k2[1] and abs(k1[2] - k2[2]) < 1e-9, f"groesster Abstand {ab:.1e} an {zahl} Matrizen")
    # fehlender Wert: Die Zugehoerigkeiten des "Laufs" sind mit dem fehlenden Wert gerechnet, der Abgleich mit dem Lauf stimmt also;
    # danach muss das Skript an der Pruefung auf fehlende Werte abbrechen
    ind = erfinde(42, 14)
    ind.iloc[3, 2] = np.nan
    tmp2 = tempfile.mkdtemp()
    try:
        o = Path(tmp2) / f"output_lauf_{Z.HAUPT}_quantum" / "prior" / "output_phase2"
        o.mkdir(parents=True)
        ind.to_csv(o / config.INDICATOR_FILE)
        ind2 = pd.read_csv(o / config.INDICATOR_FILE, index_col="topic", **config.INDICATOR_READ_KWARGS)
        schicht18.memberships(ind2, schicht18.gueltige(ind2)).to_csv(o / "signal_memberships.csv")
        try:
            Z.rechne_phase(tmp2, "quantum", 2, 5, melde=lambda s: None)
            pruefe("T11 fehlender Indikatorwert: Abbruch mit dem Grund", False, "lief durch")
        except SystemExit as ex:
            pruefe("T11 fehlender Indikatorwert: Abbruch mit dem Grund", "fehlende oder unendliche" in str(ex), str(ex)[:90])
    finally:
        import shutil
        shutil.rmtree(tmp2, ignore_errors=True)


def _topics(beob, mittel, lo, hi, n):
    return {"beobachtet": beob, "mittel": float(mittel), "sd": 2.0, "p2_5": float(lo), "p97_5": float(hi),
            "ausserhalb_95": bool(beob < lo or beob > hi), "p_zweiseitig": 0.5, "n_topics": n}


def _phase(feld, phase, n, beob, block, paare=None, ohne=None):
    """Von Hand gebaute Phase: beob und block als Topic-Zahlen in der Reihenfolge MEMB; paare und ohne: Modell -> Mittel."""
    mod = {}
    for name, gruppen in Z.modelle(CODES, ALLE):
        if name == "block":
            mittel = block
        elif paare and name in paare:
            mittel = paare[name]
        elif ohne and name in ohne:
            mittel = ohne[name]
        else:
            mittel = block
        mod[name] = {"gruppen": gruppen, "replikate": 1000,
                     "topics": {c: _topics(beob[i], mittel[i], mittel[i] - 6, mittel[i] + 6, n) for i, c in enumerate(Z.MEMB)},
                     "klar": _topics(50, 50, 40, 60, n), "r_ws_ec": {"beobachtet": 0.5, "mittel": 0.1, "p2_5": 0.0, "p97_5": 0.2}}
    return {"feld": feld, "phase": phase, "fenster": Z.ERWARTET[(feld, phase)][0], "n_topics": n, "gueltige_plaetze": COLS, "abstand_zum_lauf": 0.0,
            "eingaben": {}, "beobachtet": {"topics": dict(zip(Z.MEMB, beob)), "klar": 50, "r_ws_ec": 0.5}, "modelle": mod}


def t12_auswertung():
    """Auswertung und Leseregel an von Hand gebauten Zahlen (kein Zufall)."""
    # Phase 4 (271 Topics): Emergent beobachtet 80, block 60 (Abstand +20); Weak Signal 60 gegen 80 (Abstand -20); Trend und Complement ohne Abstand
    beob, block = [60, 55, 80, 76], [80, 58, 60, 73]
    paare = {"paar_DS_IP": [80, 58, 72, 61],      # schliesst 12 von 20 bei Emergent = 0,6; Weak Signal 0
             PAAR2: [69, 58, 65, 79],             # Weak Signal 11 von 20 = 0,55; Emergent 5 von 20 = 0,25
             KNAPP: [70.5, 58, 60, 82.5]}         # Weak Signal 9,5 von 20 = 0,475: knapp unter der Schwelle
    ohne = {"ohne_DS": [62, 55, 62, 92]}          # Emergent: Rest (80 - 62) / 20 = 0,9
    e4 = _phase("quantum", 4, 271, beob, block, paare, ohne)
    w = Z.werte_phase(e4)
    k = w["konfigurationen"]
    pruefe("T12 Abstand in Prozentpunkten und hat_abstand", abs(k["m_ec"]["abstand_prozentpunkte"] - 100 * 20 / 271) < 1e-9 and k["m_ec"]["hat_abstand"]
           and k["m_ws"]["hat_abstand"] and not k["m_trend"]["hat_abstand"] and not k["m_latent"]["hat_abstand"])
    pruefe("T12 geschlossen: 0,6 und 0,25 bei Emergent, 0,55 und 0,475 bei Weak Signal", abs(k["m_ec"]["paare"]["paar_DS_IP"]["geschlossen"] - 0.6) < 1e-9
           and abs(k["m_ec"]["paare"][PAAR2]["geschlossen"] - 0.25) < 1e-9 and abs(k["m_ws"]["paare"][PAAR2]["geschlossen"] - 0.55) < 1e-9
           and abs(k["m_ws"]["paare"][KNAPP]["geschlossen"] - 0.475) < 1e-9)
    pruefe("T12 Schwelle 0,5: genau die Paare ab der Schwelle", k["m_ec"]["paare_ab_schwelle"] == ["paar_DS_IP"] and k["m_ws"]["paare_ab_schwelle"] == [PAAR2],
           f"{k['m_ec']['paare_ab_schwelle']}, {k['m_ws']['paare_ab_schwelle']}")
    pruefe("T12 staerkstes Paar und ohne Abstand kein Wert", k["m_ec"]["staerkstes_paar"] == "paar_DS_IP" and k["m_trend"]["staerkstes_paar"] is None
           and k["m_trend"]["paare"]["paar_DS_IP"]["geschlossen"] is None)
    pruefe("T12 Rest im Modell ohne_DS: 0,9", abs(k["m_ec"]["ohne"]["ohne_DS"]["rest"] - 0.9) < 1e-9)
    t_blk = 0.5 * (20 + 3 + 20 + 3) / 271
    t_p = 0.5 * (20 + 3 + 8 + 15) / 271
    g = w["gesamt"]
    pruefe("T12 gesamt: Abstand im Modell block und Anteil geschlossen", abs(g["abstand_block_prozentpunkte"] - 100 * t_blk) < 1e-9
           and abs(g["modelle"]["paar_DS_IP"]["geschlossen"] - (1 - t_p / t_blk)) < 1e-9)
    # Leseregel ueber zwei Phasen: Phase 3 (146 Topics) mit Abstand bei Emergent und demselben Paar, bei Weak Signal ohne Abstand
    e3 = _phase("quantum", 3, 146, [40, 30, 45, 31], [43, 31, 30, 42], {"paar_DS_IP": [43, 31, 39, 33], PAAR2: [43, 31, 31, 41]})
    ep = _phase("pic", 1, 101, [27, 23, 24, 27], [27, 23, 24, 27])
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "zerlegung_quantum.json").write_text(json.dumps({"lauf": Z.LAUF, "feld": "quantum", "phasen": {"3": e3, "4": e4}}), encoding="utf-8")
        (t / "zerlegung_pic.json").write_text(json.dumps({"lauf": Z.LAUF, "feld": "pic", "phasen": {"1": ep}}), encoding="utf-8")
        erg = Z.sammle(t, melde=lambda s: None)
    r = erg["leseregel"]
    pruefe("T12 Leseregel Emergent: Abstand in beiden Phasen, genannt wird paar_DS_IP", r["m_ec"]["phasen_mit_abstand"] == 2 and r["m_ec"]["paare"] == ["paar_DS_IP"], r["m_ec"]["urteil"])
    pruefe(f"T12 Leseregel Weak Signal: nur eine Phase mit Abstand, genannt wird {PAAR2}", r["m_ws"]["phasen_mit_abstand"] == 1 and r["m_ws"]["paare"] == [PAAR2], r["m_ws"]["urteil"])
    pruefe("T12 Leseregel Trend: kein Abstand, nichts genannt", r["m_trend"]["phasen_mit_abstand"] == 0 and r["m_trend"]["paare"] == [], r["m_trend"]["urteil"])
    # ein Paar, das nur in einer der zwei Phasen die Schwelle erreicht, wird nicht genannt
    e3b = _phase("quantum", 3, 146, [40, 30, 45, 31], [43, 31, 30, 42], {"paar_DS_IP": [43, 31, 36, 36]})     # 6 von 15 = 0,4
    with tempfile.TemporaryDirectory() as t:
        t = Path(t)
        (t / "zerlegung_quantum.json").write_text(json.dumps({"lauf": Z.LAUF, "feld": "quantum", "phasen": {"3": e3b, "4": e4}}), encoding="utf-8")
        (t / "zerlegung_pic.json").write_text(json.dumps({"lauf": Z.LAUF, "feld": "pic", "phasen": {"1": ep}}), encoding="utf-8")
        erg = Z.sammle(t, melde=lambda s: None)
    pruefe("T12 Leseregel: Schwelle nur in einer von zwei Phasen erreicht, nichts genannt", erg["leseregel"]["m_ec"]["paare"] == [], erg["leseregel"]["m_ec"]["urteil"])


def t6_gepflanzt(tmp):
    """Eine einzige Beziehung zwischen zwei Dimensionen (DS und IP). Dann muss das Paar DS+IP den Abstand schliessen,
    die Modelle ohne DS und ohne IP muessen ihn wieder oeffnen, alle anderen duerfen nichts ausrichten."""
    ind = erfinde(271, 2026, bindung=("DS", "IP"))
    lege_an(tmp, "quantum", 4, ind)
    e, rep = Z.rechne_phase(tmp, "quantum", 4, A.reps, melde=lambda s: None)
    w = Z.werte_phase(e)
    mit = [c for c in Z.MEMB if w["konfigurationen"][c]["hat_abstand"]]
    pruefe("T6 gepflanzte Beziehung: mindestens eine Konfiguration hat einen Abstand zum Modell block", len(mit) >= 1, ", ".join(mit))
    g = w["gesamt"]["modelle"]
    andere = [n for n in g if n.startswith("paar_") and n != "paar_DS_IP"]
    pruefe("T6 gesamt: paar_DS_IP schliesst mindestens 70 Prozent", g["paar_DS_IP"]["geschlossen"] >= 0.70, f"{g['paar_DS_IP']['geschlossen']:.2f}")
    gr = max(g[n]["geschlossen"] for n in andere)
    pruefe("T6 gesamt: kein anderes Paar schliesst mehr als 30 Prozent", gr <= 0.30, f"hoechstens {gr:.2f}")
    pruefe("T6 gesamt: ohne_DS und ohne_IP schliessen hoechstens 30 Prozent", max(g["ohne_DS"]["geschlossen"], g["ohne_IP"]["geschlossen"]) <= 0.30,
           f"{g['ohne_DS']['geschlossen']:.2f}, {g['ohne_IP']['geschlossen']:.2f}")
    frei = [f"ohne_{c}" for c in CODES if c not in ("DS", "IP")]
    pruefe(f"T6 gesamt: {', '.join(frei)} schliessen mindestens 70 Prozent", min(g[n]["geschlossen"] for n in frei) >= 0.70,
           ", ".join(f"{g[n]['geschlossen']:.2f}" for n in frei))
    ok = True
    for c in mit:
        k = w["konfigurationen"][c]
        ok = ok and k["staerkstes_paar"] == "paar_DS_IP" and k["paare"]["paar_DS_IP"]["geschlossen"] >= 0.6 and k["paare"]["paar_DS_IP"]["beobachtet_im_bereich"]
        ok = ok and k["ohne"]["ohne_DS"]["rest"] >= 0.6 and k["ohne"]["ohne_IP"]["rest"] >= 0.6
    pruefe("T6 je Konfiguration mit Abstand: staerkstes Paar ist paar_DS_IP, beobachtet liegt in seinem Bereich, ohne DS oder IP bleibt der Abstand", ok)
    z = e["vergleich_nullmodell2_groesstes_z"]
    pruefe("T6 Bezug zum gespeicherten Nullmodell 2: Mittel im Rahmen des Zufallsfehlers gleich", z < 4.0, f"{z:.2f} Standardfehler")
    pruefe(f"T6 Replikate: {N_MOD} Modelle mal Replikate Zeilen, Summen je Zeile gleich der Topic-Zahl",
           len(rep) == N_MOD * A.reps and bool((rep[["k_ws", "k_trend", "k_ec", "k_latent"]].sum(axis=1) == 271).all()))
    return e


def t7_ohne_beziehung(tmp):
    ind = erfinde(146, 77, bindung=None)
    lege_an(tmp, "quantum", 3, ind)
    e, _ = Z.rechne_phase(tmp, "quantum", 3, A.reps, melde=lambda s: None)
    w = Z.werte_phase(e)
    mit = [c for c in Z.MEMB if w["konfigurationen"][c]["hat_abstand"]]
    pruefe("T7 ohne Beziehung zwischen Dimensionen: hoechstens eine Konfiguration mit Abstand", len(mit) <= 1, ", ".join(mit) or "keine")
    ohne_wert = all(w["konfigurationen"][c]["paare"][p]["geschlossen"] is None for c in Z.MEMB if c not in mit for p in w["konfigurationen"][c]["paare"])
    pruefe("T7 ohne Abstand kein Anteil 'geschlossen'", ohne_wert)
    return e


def t8_gleicher_lauf(tmp, e_vorher):
    e, _ = Z.rechne_phase(tmp, "quantum", 4, A.reps, melde=lambda s: None)
    gleich = json.dumps(e["modelle"], sort_keys=True) == json.dumps(e_vorher["modelle"], sort_keys=True)
    pruefe("T8 zweiter Lauf mit derselben Saat: dieselben Zahlen", gleich)
    e2, _ = Z.rechne_phase(tmp, "quantum", 4, A.reps, saat=Z.SAAT + 1, melde=lambda s: None)
    pruefe("T8 andere Saat: andere Replikate", json.dumps(e2["modelle"], sort_keys=True) != json.dumps(e_vorher["modelle"], sort_keys=True))


def t9_abbrueche(tmp):
    ordner = Path(tmp) / f"output_lauf_{Z.HAUPT}_quantum" / "prior" / "output_phase4"
    alt = (ordner / "signal_memberships.csv").read_text(encoding="utf-8")
    m = pd.read_csv(ordner / "signal_memberships.csv", index_col=0)
    m.iloc[3, 0] += 0.01
    m.to_csv(ordner / "signal_memberships.csv")
    try:
        Z.rechne_phase(tmp, "quantum", 4, 5, melde=lambda s: None)
        pruefe("T9 veraenderte Zugehoerigkeiten: Abbruch", False, "lief durch")
    except SystemExit as ex:
        pruefe("T9 veraenderte Zugehoerigkeiten: Abbruch", "weichen vom Lauf ab" in str(ex), str(ex)[:80])
    (ordner / "signal_memberships.csv").write_text(alt, encoding="utf-8")
    ind = erfinde(50, 5)
    lege_an(tmp, "pic", 1, ind, reps_nm=20)
    try:
        Z.rechne_phase(tmp, "pic", 1, 5, melde=lambda s: None)
        pruefe("T9 falsche Topic-Zahl: Abbruch", False, "lief durch")
    except SystemExit as ex:
        pruefe("T9 falsche Topic-Zahl: Abbruch", "statt 101" in str(ex), str(ex)[:80])


def t10_sammeln(tmp):
    aus = Path(tmp) / "ergebnisse"
    aus.mkdir(exist_ok=True)
    ind = erfinde(101, 9, bindung=(EP, "IP"))
    lege_an(tmp, "pic", 1, ind, reps_nm=60)
    for feld, phasen in (("quantum", "3,4"), ("pic", "1")):
        rc = Z.main(["rechnen", "--wurzel", str(tmp), "--code", str(Path(A.wurzel).resolve()), "--feld", feld, "--phasen", phasen, "--aus", str(aus), "--reps", str(A.reps)])
        if rc != 0:
            pruefe(f"T10 rechnen {feld}", False, f"Rueckgabe {rc}")
            return
    erg = Z.sammle(aus, melde=lambda s: None)
    pruefe("T10 sammeln: drei Phasen, Leseregel fuer vier Konfigurationen", len(erg["phasen"]) == 3 and len(erg["leseregel"]) == 4)
    tab = pd.read_csv(aus / "zerlegung_tabelle.csv")
    pruefe(f"T10 Tabelle: 3 Phasen mal {N_MOD} Modelle mal 4 Konfigurationen", len(tab) == 3 * N_MOD * 4, str(len(tab)))
    # Nachrechnen eines Eintrags aus den Replikaten
    rep = pd.read_csv(aus / "zerlegung_replikate_quantum.csv")
    sub = rep[(rep["phase"] == 4) & (rep["modell"] == "paar_DS_IP")]
    z = tab[(tab["feld"] == "quantum") & (tab["phase"] == 4) & (tab["modell"] == "paar_DS_IP") & (tab["konfiguration"] == "Emergent")].iloc[0]
    blk = rep[(rep["phase"] == 4) & (rep["modell"] == "block")]
    mittel = 100 * sub["k_ec"].mean() / 271
    versch = 100 * (sub["k_ec"].mean() - blk["k_ec"].mean()) / 271
    pruefe("T10 Tabelle gegen Replikate: Mittel und Verschiebung von Emergent im Modell paar_DS_IP", abs(z["mittel_prozent"] - mittel) < 1e-3
           and abs(z["verschiebung_prozentpunkte"] - versch) < 1e-3, f"{mittel:.2f} %, {versch:+.2f}")
    w = erg["phasen"]["quantum_4"]
    k = w["konfigurationen"]["m_ec"]
    if k["hat_abstand"]:
        soll = (sub["k_ec"].mean() - blk["k_ec"].mean()) / (k["beobachtet_prozent"] / 100 * 271 - blk["k_ec"].mean())
        pruefe("T10 geschlossen = Verschiebung durch Abstand", abs(k["paare"]["paar_DS_IP"]["geschlossen"] - soll) < 1e-9, f"{soll:.3f}")
    else:
        pruefe("T10 geschlossen = Verschiebung durch Abstand", True, "Emergent ohne Abstand in diesem Lauf, nichts zu pruefen")
    g = w["gesamt"]["modelle"]["paar_DS_IP"]
    beob = np.array([w["konfigurationen"][c]["beobachtet_prozent"] for c in Z.MEMB])
    def tvd(sub_):
        return 0.5 * np.abs(100 * sub_[["k_ws", "k_trend", "k_ec", "k_latent"]].mean().to_numpy() / 271 - beob).sum()
    pruefe("T10 gesamt geschlossen = 1 minus Abstand im Paar durch Abstand im Modell block", abs(g["geschlossen"] - (1 - tvd(sub) / tvd(blk))) < 1e-9)
    # zweiter Aufruf rechnet nicht noch einmal
    vor = (aus / "zerlegung_quantum.json").read_bytes()
    Z.main(["rechnen", "--wurzel", str(tmp), "--code", str(Path(A.wurzel).resolve()), "--feld", "quantum", "--phasen", "3,4", "--aus", str(aus), "--reps", "7"])
    pruefe("T10 zweiter Aufruf laesst das Ergebnis stehen", (aus / "zerlegung_quantum.json").read_bytes() == vor)
    pic = erg["phasen"]["pic_1"]["gesamt"]["modelle"]
    pruefe(f"T10 PIC mit gepflanzter Beziehung {EP} und IP: {PAAR2} schliesst am meisten", max(pic, key=lambda n: pic[n]["geschlossen"] if n.startswith("paar_") else -9) == PAAR2,
           f"{pic[PAAR2]['geschlossen']:.2f}")


print(f"Tests fuer zerlege_nullmodell.py ({Z.s16(A.skript)}), label rule {config.LABEL_RULE}, {A.reps} Replikate je Modell, numpy {np.__version__}, pandas {pd.__version__}")
versuche("T1", t1_modelle)
versuche("T2", t2_verschieben)
versuche("T3", t3_wie_nullmodell2)
versuche("T4", t4_fasse)
versuche("T5", t5_kennwerte)
versuche("T11", t11_rechenweg)
versuche("T12", t12_auswertung)
with tempfile.TemporaryDirectory() as tmp:
    halter = {}
    versuche("T6", lambda: halter.update(e=t6_gepflanzt(tmp)))
    versuche("T7", lambda: t7_ohne_beziehung(tmp))
    versuche("T8", lambda: t8_gleicher_lauf(tmp, halter["e"]))
    versuche("T9", lambda: t9_abbrueche(tmp))
    versuche("T10", lambda: t10_sammeln(tmp))
f = sum(1 for x in ERG if not x)
print(f"Bilanz: {len(ERG)} Pruefungen, {f} Fehler")
sys.exit(1 if f else 0)
