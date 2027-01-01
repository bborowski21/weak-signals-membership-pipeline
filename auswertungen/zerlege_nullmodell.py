#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""zerlege_nullmodell.py (Lauf Z-20261226 zum Lauf H-20261222, Lauf Z-20270101 zum Lauf H-20270101)

Frage: Die Anteile der vier dominanten Konfigurationen weichen in den Daten von dem ab, was die Konstruktion der
Zugehoerigkeiten allein ergibt (Nullmodelle des Laufs). Welche Beziehungen zwischen den Dimensionen verschieben sie?

Ausgangspunkt ist Nullmodell 2 des Laufs (nullmodel_experiment.py, "block"): Die Indikatoren jeder Dimension bekommen
dieselbe Permutation der Topics, jede Dimension eine eigene. Innerhalb einer Dimension bleibt alles, zwischen den
Dimensionen bleibt nichts. Dieses Skript rechnet Zwischenmodelle zwischen Nullmodell 2 und den Daten:

  block        jede Dimension fuer sich (Bezug; rechnerisch dasselbe Verfahren wie Nullmodell 2)
  paar_A_B     die Dimensionen A und B gemeinsam, die drei uebrigen je fuer sich (10 Modelle)
  ohne_A       die vier uebrigen Dimensionen gemeinsam, A fuer sich (5 Modelle)

These numbers hold for label rule 2.7, where all five dimensions enter the memberships. Since V2.8 only dimensions that enter a
membership under the rule in force are paired (rule 2.8: PE, DS, DI, IP; 6 pairs, 4 models without one dimension). The other
indicators (openness, IP3) cannot move a share; they are permuted on their own in every model, as in null model 2.

"Gemeinsam" heisst: Alle Indikatoren der Gruppe bekommen dieselbe Permutation. Innerhalb der Gruppe bleibt jede Beziehung
so, wie sie in den Daten ist; zwischen den Gruppen bleibt keine. Die Randverteilung jedes Indikators bleibt exakt.

Je Modell und Phase: Replikate (Standard 1.000), Zugehoerigkeiten nach der Schicht von V2.6 (gueltige Plaetze an der
unveraenderten Matrix der Phase, wie in den Nullmodellen des Laufs). Je Replikat: Zahl der Topics je dominanter
Konfiguration, Zahl der Topics mit Margin ab 0,10, Korrelation der Zugehoerigkeiten zu Weak Signal und Emergent.

Rechenweg: schicht18.memberships braucht je Aufruf einige hundertstel Sekunden, bei 80.000 Aufrufen zu lange. Die Replikate
rechnet deshalb schnell(), dieselbe Rechnung ohne Tabellenobjekte. Vor den Replikaten jeder Phase prueft abgleich() an der
unveraenderten Matrix und an 24 verschobenen, dass schnell() dieselben Zugehoerigkeiten liefert wie schicht18.memberships
(groesster Abstand unter 1e-9, dieselbe dominante Konfiguration bei jedem Topic); sonst bricht der Lauf ab.

Auswertung (Teil sammeln), je Phase und Konfiguration, alles gegen das Modell block:
  Abstand        beobachteter Anteil minus Mittel im Modell block, in Prozentpunkten
  hat_abstand    der beobachtete Wert liegt ausserhalb der mittleren 95 Prozent des Modells block
  verschiebung   Mittel im Paarmodell minus Mittel im Modell block
  geschlossen    verschiebung geteilt durch Abstand (nur wenn hat_abstand); 1 heisst: Das Paar allein erklaert den Abstand
  rest           (beobachtet minus Mittel im Modell ohne_A) geteilt durch Abstand; 1 heisst: Ohne A ist der Abstand wieder da
  gesamt         dasselbe ueber alle vier Anteile zugleich: 1 minus (halbe Summe der Betraege der Abstaende im Modell
                 geteilt durch dieselbe Groesse im Modell block)
p-Werte und Bereiche wie nullmodel_class_shares.py nach den Rechenregeln 2026-12: ganze Topic-Zahlen, zweiseitig,
p = (1 + Zahl) / (1 + Replikate), Bereich = Perzentile 2,5 und 97,5.

Aufruf (im Ordner der Pipeline V2.7, mit dem Python der Pipeline):
  python -I -B zerlege_nullmodell.py rechnen --wurzel . --feld quantum --phasen 1,2,3,4 --aus <Ordner>/ergebnisse
  python -I -B zerlege_nullmodell.py rechnen --wurzel . --feld pic --phasen 1 --aus <Ordner>/ergebnisse
  python -I -B zerlege_nullmodell.py sammeln --aus <Ordner>/ergebnisse
  (--code <Ordner>: die Module der Pipeline liegen woanders als die Ausgaben; nur fuer die Tests. --lauf <run id>: the run id
  of the decomposition, part of the file name of the key figures)
Liest  : output_lauf_H-20261222_<feld>/prior/output_phase<N>/indicators_18.csv, signal_memberships.csv, nullmodel_summary.csv
Schreibt: <aus>/zerlegung_<feld>.json, zerlegung_replikate_<feld>.csv; sammeln: kennzahlen_Z-20261226.json, zerlegung_tabelle.csv
Aendert keine Ausgabe des Laufs H-20261222. Keine Rohdaten beteiligt, nur abgeleitete Indikatorwerte je Topic.
"""
import argparse
import hashlib
import itertools
import json
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

LAUF = "Z-20270101"             # Laufkennung dieser Zerlegung (--lauf)
HAUPT = "H-20261222"            # folder name of the main run: output_lauf_<HAUPT>_<field>; the run id of its labels: hauptlauf()
SAAT = 20261226
MEMB = ["m_ws", "m_trend", "m_ec", "m_latent"]
NAME = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Complement"}
TOL = 1e-9
KLAR_AB = 0.10
FELD_NR = {"quantum": 1, "pic": 2}
ERWARTET = {("quantum", 1): ("QC, 1991 to 2002", 19), ("quantum", 2): ("QC, 2003 to 2007", 42),
            ("quantum", 3): ("QC, 2008 to 2017", 146), ("quantum", 4): ("QC, 2018 to 2026", 271),
            ("pic", 1): ("PIC, 2001 to 2026", 101)}
GROSS = [("quantum", 3), ("quantum", 4), ("pic", 1)]          # die drei Phasen mit mindestens 50 Topics
SCHWELLE_GESCHLOSSEN = 0.5                                     # Leseregel: ab hier wird eine Beziehung genannt


def s16(pfad):
    return hashlib.sha256(Path(pfad).read_bytes()).hexdigest()[:16]


def kuerzel(dimensionen):
    """Kuerzel je Dimension: die zwei Buchstaben ihrer Indikatoren (EO, PE, DS, DI, IP), in der Reihenfolge von config."""
    aus = {}
    for d, inds in dimensionen.items():
        k = {i[:2] for i in inds}
        if len(k) != 1:
            raise SystemExit(f"Dimension {d}: Indikatoren mit verschiedenen Kuerzeln {sorted(k)}")
        aus[d] = k.pop()
    if len(set(aus.values())) != len(aus):
        raise SystemExit("Zwei Dimensionen mit demselben Kuerzel")
    return aus


def aufteilung():
    """Groups of indicators in the order of config (as in nullmodel_experiment: the five dimensions, then each indicator without a
    dimension): code -> indicators, and the codes of the dimensions that enter a membership under the label rule in force."""
    import config
    import schicht18
    kz = kuerzel(config.INDICATOR_DIMENSIONS)
    gruppen = {kz[d]: list(inds) for d, inds in config.INDICATOR_DIMENSIONS.items()}
    gruppen.update({p: [p] for p in config.INDICATORS_WITHOUT_DIMENSION})
    drin = [kz[d] for d in config.INDICATOR_DIMENSIONS if d in schicht18.KERN + [schicht18.WP]]
    fremd = [p for p in schicht18.EC if p not in [x for c in drin for x in gruppen[c]]]
    if fremd:
        raise SystemExit(f"Emergent uses indicators outside the dimensions of the label: {fremd}")
    return gruppen, drin


def modelle(codes, alle=None):
    """Liste (Name, Gruppen). Gruppen: Zerlegung der Dimensionskuerzel; jede Gruppe bekommt eine Permutation.
    Im Modell block stehen die Dimensionen einzeln in der Reihenfolge von config, wie in nullmodel_experiment.permute.
    alle: all groups in the order of config; those outside codes enter no membership and stay on their own in every model."""
    codes = list(codes)
    alle = codes if alle is None else list(alle)
    aus = [("block", [[c] for c in alle])]
    for a, b in itertools.combinations(codes, 2):
        aus.append((f"paar_{a}_{b}", [[a, b]] + [[c] for c in alle if c not in (a, b)]))
    for a in codes:
        aus.append((f"ohne_{a}", [[c for c in codes if c != a], [a]] + [[c] for c in alle if c not in codes]))
    for name, gr in aus:                                  # jede Dimension genau einmal
        flach = [c for g in gr for c in g]
        if sorted(flach) != sorted(alle):
            raise SystemExit(f"Modell {name}: keine Zerlegung der Dimensionen")
    return aus


def verschiebe(werte, spalten_je_gruppe, rng):
    """Eine Permutation der Topics je Gruppe (Listen von Spaltennummern); alle Spalten einer Gruppe gemeinsam."""
    v = werte.copy()
    n = v.shape[0]
    for cols in spalten_je_gruppe:
        p = rng.permutation(n)
        v[:, cols] = werte[p][:, cols]
    return v


def kennwerte(memb):
    """Zahl der Topics je dominanter Konfiguration (Reihenfolge MEMB, bei Gleichstand die erste, wie numpy.argmax),
    Zahl mit Margin ab 0,10, Korrelation der Zugehoerigkeiten zu Weak Signal und Emergent."""
    a = memb[MEMB].to_numpy(dtype=float)
    k = np.bincount(a.argmax(axis=1), minlength=4)
    klar = int((memb["margin"].to_numpy(dtype=float) >= KLAR_AB).sum())
    r = float(np.corrcoef(a[:, 0], a[:, 2])[0, 1])
    return k, klar, r


def fasse(k_beob, k_rep, n):
    """Ganze Topic-Zahlen: Mittel, Streuung, mittlere 95 Prozent, ausserhalb, zweiseitiges p (wie nullmodel_class_shares)."""
    k_rep = np.asarray(k_rep, dtype=float)
    mu = float(k_rep.mean())
    lo, hi = np.percentile(k_rep, [2.5, 97.5])
    zahl = int((np.abs(k_rep - mu) >= abs(k_beob - mu) - TOL).sum())
    return {"beobachtet": int(k_beob), "mittel": mu, "sd": float(k_rep.std(ddof=1)) if k_rep.size > 1 else 0.0,
            "p2_5": float(lo), "p97_5": float(hi), "ausserhalb_95": bool(k_beob < lo - TOL or k_beob > hi + TOL),
            "p_zweiseitig": (1 + zahl) / (1 + k_rep.size), "n_topics": int(n)}


def _robust_z(a):
    """Wie schicht18.robust_z, spaltenweise: (x - Median) / max(IQR / 2, 1e-9), lineare Quantile."""
    med = np.median(a, axis=0)
    q75, q25 = np.percentile(a, [75, 25], axis=0)
    return (a - med) / np.maximum((q75 - q25) / 2.0, 1e-9)


def _klassisch_z(a):
    """Wie schicht18.klassisch_z, spaltenweise: Standardabweichung mit n im Nenner, bei 0 durch 1."""
    sd = a.std(axis=0, ddof=0)
    return (a - a.mean(axis=0)) / np.where(sd > 0, sd, 1.0)


def plan(cols, gueltig):
    """Spaltennummern fuer schnell(): gueltige Plaetze je Dimension, Lage der Kerndimensionen und des Wirkungspotenzials,
    Plaetze der Zugehoerigkeit Emergent. Alles aus schicht18, also aus config."""
    import schicht18
    idx = {c: j for j, c in enumerate(cols)}
    namen = list(schicht18.DIMENSIONEN.keys())
    return {"dim": [[idx[p] for p in ps if p in gueltig] for ps in schicht18.DIMENSIONEN.values()],
            "kern": [namen.index(d) for d in schicht18.KERN], "wp": namen.index(schicht18.WP),
            "ec": [idx[p] for p in schicht18.EC], "k": float(schicht18.K_BASIS), "lam": float(schicht18.L_BASIS)}


def schnell(v, pl):
    """Die vier Zugehoerigkeiten (Spalten in der Reihenfolge MEMB) und die Margin, wie schicht18.zugehoerigkeit mit gleichen
    Gewichten und klassischer Standardisierung; v: Topics mal Plaetze ohne fehlende Werte."""
    Zs = _klassisch_z(v)
    dims = np.column_stack([Zs[:, ix].sum(axis=1) / float(len(ix)) if ix else np.zeros(v.shape[0]) for ix in pl["dim"]])
    zd = _robust_z(dims)
    zec = _robust_z(v[:, pl["ec"]])
    kern = zd[:, pl["kern"]].mean(axis=1)
    k, lam = pl["k"], pl["lam"]
    sig = lambda x: 1.0 / (1.0 + np.exp(-k * x))
    m = np.column_stack([sig(kern), sig(-kern + lam * zd[:, pl["wp"]]), sig(zec.sum(axis=1) / float(len(pl["ec"]))),
                         sig(-zd[:, pl["kern"] + [pl["wp"]]].mean(axis=1))])
    so = np.sort(m, axis=1)
    return m, so[:, -1] - so[:, -2]


def kennwerte_schnell(m, margin):
    k = np.bincount(m.argmax(axis=1), minlength=4)
    return k, int((margin >= KLAR_AB).sum()), float(np.corrcoef(m[:, 0], m[:, 2])[0, 1])


def abgleich(ind, gueltig, spalten, codes, saat_folge, zahl=24):          # codes: those of modelle()
    """Groesster Abstand zwischen schnell() und schicht18.memberships an der unveraenderten Matrix und an verschobenen;
    dazu, ob die dominante Konfiguration bei jedem Topic dieselbe ist. Eigener Zufallsstrom, die Replikate bleiben unberuehrt."""
    import schicht18
    pl = plan(list(ind.columns), gueltig)
    werte = ind.values.copy()
    rng = np.random.default_rng(saat_folge)
    mod = modelle(codes, list(spalten))
    groesst, gleich = 0.0, True
    for i in range(zahl + 1):
        if i == 0:
            v = werte
        else:
            gruppen = mod[(i - 1) % len(mod)][1]
            v = verschiebe(werte, [[j for c in g for j in spalten[c]] for g in gruppen], rng)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            ref = schicht18.memberships(pd.DataFrame(v, index=ind.index, columns=ind.columns), gueltig)
        m, margin = schnell(v, pl)
        a = ref[MEMB].to_numpy(dtype=float)
        groesst = max(groesst, float(np.abs(m - a).max()), float(np.abs(margin - ref["margin"].to_numpy(dtype=float)).max()))
        gleich = gleich and bool(np.array_equal(m.argmax(axis=1), a.argmax(axis=1)))
    return groesst, gleich, zahl + 1


def hauptlauf(ordner):
    """Run id of step 2 whose labels lie in the result folder; None for folders without a record (tests)."""
    f = Path(ordner) / "schritt2_18_ergebnis.json"
    return json.loads(f.read_text(encoding="utf-8")).get("lauf") if f.is_file() else None


def rechne_phase(wurzel, feld, phase, reps, saat=SAAT, nur_pruefen=False, melde=print):
    import indikatoren
    import schicht18

    ordner = Path(wurzel) / f"output_lauf_{HAUPT}_{feld}" / "prior" / f"output_phase{phase}"
    ind = indikatoren.lade(ordner)
    ref = pd.read_csv(ordner / "signal_memberships.csv", index_col=0)
    n = len(ind)
    if (feld, phase) in ERWARTET and ERWARTET[(feld, phase)][1] != n:
        raise SystemExit(f"{feld} Phase {phase}: {n} Topics statt {ERWARTET[(feld, phase)][1]}; falscher Lauf?")
    gr, codes = aufteilung()
    cols = list(ind.columns)
    spalten = {k: [cols.index(c) for c in inds] for k, inds in gr.items()}
    if sorted(c for g in spalten.values() for c in g) != list(range(len(cols))):
        raise SystemExit(f"{feld} Phase {phase}: Die Dimensionen decken die Spalten der Indikatoren nicht genau einmal ab")
    gueltig = schicht18.gueltige(ind)
    basis = schicht18.memberships(ind, gueltig)
    abw = float(np.abs(basis[MEMB].to_numpy(dtype=float) - ref.loc[basis.index, MEMB].to_numpy(dtype=float)).max())
    if not abw < 1e-6:
        raise SystemExit(f"{feld} Phase {phase}: Zugehoerigkeiten weichen vom Lauf ab (groesster Abstand {abw:.2e})")
    k_b, klar_b, r_b = kennwerte(basis)
    aus = {"feld": feld, "phase": phase, "fenster": ERWARTET.get((feld, phase), ("", n))[0], "n_topics": n,
           "hauptlauf": hauptlauf(ordner), "etikett": schicht18.beschreibung(),
           "gueltige_plaetze": list(gueltig), "abstand_zum_lauf": abw,
           "eingaben": {f: s16(ordner / f) for f in ("indicators_18.csv", "signal_memberships.csv")},
           "beobachtet": {"topics": {c: int(k_b[i]) for i, c in enumerate(MEMB)}, "klar": klar_b, "r_ws_ec": r_b},
           "modelle": {}}
    melde(f"   {feld} Phase {phase} ({aus['fenster']}): {n} Topics, {len(gueltig)} gueltige Plaetze, Zugehoerigkeiten wie im Lauf "
          f"(Abstand {abw:.1e}); beobachtet {', '.join(str(int(x)) for x in k_b)}")
    werte = ind.values.copy()
    if not np.isfinite(np.asarray(werte, dtype=float)).all():
        raise SystemExit(f"{feld} Phase {phase}: fehlende oder unendliche Indikatorwerte; dafuer ist der Rechenweg nicht gebaut")
    werte = np.asarray(werte, dtype=float)
    ab, gleich, zahl = abgleich(ind, gueltig, spalten, codes, [saat, FELD_NR[feld], phase, 999])
    aus["abgleich_schnell"] = {"matrizen": zahl, "groesster_abstand": ab, "dominante_konfiguration_gleich": gleich}
    melde(f"      Rechenweg: schnell() gegen schicht18.memberships an {zahl} Matrizen, groesster Abstand {ab:.1e}, "
          f"dominante Konfiguration {'ueberall gleich' if gleich else 'NICHT gleich'}")
    if not (ab < 1e-9 and gleich):
        raise SystemExit(f"{feld} Phase {phase}: schnell() weicht von schicht18.memberships ab; nichts gerechnet")
    if nur_pruefen:
        return aus, None
    pl = plan(cols, gueltig)
    zeilen = []
    for mi, (name, gruppen) in enumerate(modelle(codes, list(spalten))):
        rng = np.random.default_rng([saat, FELD_NR[feld], phase, mi])
        sp = [[j for c in g for j in spalten[c]] for g in gruppen]
        K = np.empty((reps, 4), dtype=np.int64)
        KL = np.empty(reps, dtype=np.int64)
        R = np.empty(reps)
        for r in range(reps):
            v = verschiebe(werte, sp, rng)
            K[r], KL[r], R[r] = kennwerte_schnell(*schnell(v, pl))
        e = {"gruppen": gruppen, "replikate": reps,
             "topics": {c: fasse(k_b[i], K[:, i], n) for i, c in enumerate(MEMB)},
             "klar": fasse(klar_b, KL, n),
             "r_ws_ec": {"beobachtet": r_b, "mittel": float(np.nanmean(R)), "p2_5": float(np.nanpercentile(R, 2.5)),
                         "p97_5": float(np.nanpercentile(R, 97.5))}}
        aus["modelle"][name] = e
        for r in range(reps):
            zeilen.append((feld, phase, name, r, int(K[r, 0]), int(K[r, 1]), int(K[r, 2]), int(K[r, 3]), int(KL[r]), float(R[r])))
        if name == "block" or name.startswith("paar_DS_IP") or name.startswith("paar_EO_IP"):
            melde(f"      {name:12s} Mittel der Anteile (Prozent): " + ", ".join(
                f"{NAME[c]} {100 * e['topics'][c]['mittel'] / n:.1f}" for c in MEMB))
    rep = pd.DataFrame(zeilen, columns=["feld", "phase", "modell", "replikat", "k_ws", "k_trend", "k_ec", "k_latent", "k_klar", "r_ws_ec"])
    # Bezug zum gespeicherten Nullmodell 2 des Laufs (andere Zufallszahlen, deshalb nur im Rahmen des Zufallsfehlers gleich)
    try:
        ns = pd.read_csv(ordner / "nullmodel_summary.csv")
        z = ns[ns["model"] == "block"].iloc[0]
        vgl = {}
        for c in MEMB:
            mein = aus["modelle"]["block"]["topics"][c]
            alt = float(z[f"null_share_{c}_mean"]) * n
            reps_lauf = int(z["reps"]) if "reps" in z.index else reps
            se = mein["sd"] * (1.0 / reps + 1.0 / reps_lauf) ** 0.5
            vgl[c] = {"lauf_mittel_topics": alt, "hier_mittel_topics": mein["mittel"], "z": (mein["mittel"] - alt) / se if se > 0 else 0.0}
        aus["vergleich_nullmodell2"] = vgl
        aus["vergleich_nullmodell2_groesstes_z"] = max(abs(v["z"]) for v in vgl.values())
        melde(f"      Bezug zum Nullmodell 2 des Laufs: groesster Abstand der Mittel {aus['vergleich_nullmodell2_groesstes_z']:.2f} Standardfehler"
              + ("  HINWEIS: ueber 4" if aus["vergleich_nullmodell2_groesstes_z"] > 4 else ""))
    except Exception as ex:                                     # der Vergleich ist ein Zusatz, kein Abbruchgrund
        aus["vergleich_nullmodell2"] = {"fehler": str(ex)}
        melde(f"      Bezug zum Nullmodell 2 des Laufs nicht lesbar: {ex}")
    return aus, rep


def selbsttest(wurzel, melde=print):
    """Das Modell block verschiebt mit denselben Zufallszahlen genau wie nullmodel_experiment.permute(..., 'block')."""
    import indikatoren
    import nullmodel_experiment as ne
    gr, codes = aufteilung()
    cols = indikatoren.namen()
    rng0 = np.random.default_rng(1)
    ind = pd.DataFrame(rng0.normal(size=(37, len(cols))), columns=cols)
    spalten = {k: [cols.index(c) for c in inds] for k, inds in gr.items()}
    name, gruppen = modelle(codes, list(spalten))[0]
    sp = [[j for c in g for j in spalten[c]] for g in gruppen]
    a = verschiebe(ind.values.copy(), sp, np.random.default_rng(7))
    groups = [[cols.index(c) for c in inds] for inds in indikatoren.gruppen()]
    b = ne.permute(ind, "block", groups, np.random.default_rng(7)).values
    gleich = bool(name == "block" and np.array_equal(a, b))
    melde(f"   Selbsttest: Modell block verschiebt wie Nullmodell 2 des Laufs: {'ja' if gleich else 'NEIN'}")
    return gleich


def prozent(x, n):
    return 100.0 * x / n


def werte_phase(e):
    """Auswertung einer Phase gegen das Modell block."""
    n = e["n_topics"]
    mod = e["modelle"]
    blk = mod["block"]
    aus = {"feld": e["feld"], "phase": e["phase"], "fenster": e["fenster"], "n_topics": n, "konfigurationen": {}, "gesamt": {}}
    beob = {c: e["beobachtet"]["topics"][c] for c in MEMB}

    def tvd(name):
        return 0.5 * sum(abs(mod[name]["topics"][c]["mittel"] - beob[c]) for c in MEMB) / n
    t_blk = tvd("block")
    aus["gesamt"]["abstand_block_prozentpunkte"] = 100.0 * t_blk
    aus["gesamt"]["modelle"] = {name: {"abstand_prozentpunkte": 100.0 * tvd(name),
                                       "geschlossen": (1.0 - tvd(name) / t_blk) if t_blk > 0 else None}
                                for name in mod if name != "block"}
    for c in MEMB:
        b = blk["topics"][c]
        abstand = beob[c] - b["mittel"]
        k = {"name": NAME[c], "beobachtet_prozent": prozent(beob[c], n), "block_mittel_prozent": prozent(b["mittel"], n),
             "block_bereich_prozent": [prozent(b["p2_5"], n), prozent(b["p97_5"], n)],
             "abstand_prozentpunkte": prozent(abstand, n), "hat_abstand": b["ausserhalb_95"], "p_block": b["p_zweiseitig"],
             "paare": {}, "ohne": {}}
        for name, m in mod.items():
            t = m["topics"][c]
            if name.startswith("paar_"):
                k["paare"][name] = {"mittel_prozent": prozent(t["mittel"], n),
                                    "verschiebung_prozentpunkte": prozent(t["mittel"] - b["mittel"], n),
                                    "geschlossen": ((t["mittel"] - b["mittel"]) / abstand) if b["ausserhalb_95"] and abs(abstand) > TOL else None,
                                    "beobachtet_im_bereich": not t["ausserhalb_95"]}
            elif name.startswith("ohne_"):
                k["ohne"][name] = {"mittel_prozent": prozent(t["mittel"], n),
                                   "rest": ((beob[c] - t["mittel"]) / abstand) if b["ausserhalb_95"] and abs(abstand) > TOL else None,
                                   "beobachtet_im_bereich": not t["ausserhalb_95"]}
        fol = sorted((p for p in k["paare"] if k["paare"][p]["geschlossen"] is not None),
                     key=lambda p: -k["paare"][p]["geschlossen"])
        k["paare_ab_schwelle"] = [p for p in fol if k["paare"][p]["geschlossen"] >= SCHWELLE_GESCHLOSSEN]
        k["staerkstes_paar"] = fol[0] if fol else None
        aus["konfigurationen"][c] = k
    return aus


def sammle(aus_ordner, melde=print):
    aus_ordner = Path(aus_ordner)
    teile = {}
    for feld in ("quantum", "pic"):
        p = aus_ordner / f"zerlegung_{feld}.json"
        if not p.exists():
            raise SystemExit(f"Es fehlt {p.name}; erst den Teil rechnen fuer {feld}")
        teile[feld] = json.loads(p.read_text(encoding="utf-8"))
    haupt = sorted({str(e.get("hauptlauf")) for t in teile.values() for e in t["phasen"].values()})
    erg = {"lauf": LAUF, "hauptlauf": ", ".join(haupt), "saat": SAAT, "schwelle_geschlossen": SCHWELLE_GESCHLOSSEN, "klar_ab": KLAR_AB,
           "felder": {f: {k: v for k, v in t.items() if k != "phasen"} for f, t in teile.items()}, "phasen": {}, "leseregel": {}}
    zeilen = []
    for feld, t in teile.items():
        for ph, e in sorted(t["phasen"].items(), key=lambda x: int(x[0])):
            w = werte_phase(e)
            w["roh"] = e
            erg["phasen"][f"{feld}_{ph}"] = w
            for c in MEMB:
                k = w["konfigurationen"][c]
                for name, m in e["modelle"].items():
                    tt = m["topics"][c]
                    zus = k["paare"].get(name) or k["ohne"].get(name) or {}
                    zeilen.append({"feld": feld, "phase": int(ph), "fenster": e["fenster"], "n_topics": e["n_topics"], "modell": name,
                                   "gruppen": " | ".join("+".join(g) for g in m["gruppen"]), "konfiguration": NAME[c],
                                   "beobachtet_prozent": round(k["beobachtet_prozent"], 4),
                                   "mittel_prozent": round(prozent(tt["mittel"], e["n_topics"]), 4),
                                   "p2_5_prozent": round(prozent(tt["p2_5"], e["n_topics"]), 4),
                                   "p97_5_prozent": round(prozent(tt["p97_5"], e["n_topics"]), 4),
                                   "ausserhalb_95": tt["ausserhalb_95"], "p_zweiseitig": round(tt["p_zweiseitig"], 4),
                                   "verschiebung_prozentpunkte": None if "verschiebung_prozentpunkte" not in zus else round(zus["verschiebung_prozentpunkte"], 4),
                                   "geschlossen": None if zus.get("geschlossen") is None else round(zus["geschlossen"], 4),
                                   "rest": None if zus.get("rest") is None else round(zus["rest"], 4)})
    # Leseregel (vor dem Lauf festgelegt): Eine Beziehung zwischen zwei Dimensionen wird fuer eine Konfiguration genannt, wenn
    # ihr Paarmodell in beiden grossen Phasen von QC mindestens die Haelfte des Abstands schliesst. Hat nur eine der beiden
    # Phasen einen Abstand, gilt die Regel fuer diese eine und wird so gekennzeichnet. PIC wird daneben berichtet.
    qc3, qc4 = erg["phasen"].get("quantum_3"), erg["phasen"].get("quantum_4")
    if qc3 and qc4:
        for c in MEMB:
            a, b = qc3["konfigurationen"][c], qc4["konfigurationen"][c]
            mit = [x for x in (a, b) if x["hat_abstand"]]
            if not mit:
                urteil, paare = "kein Abstand in beiden grossen Phasen von QC", []
            else:
                paare = sorted(set.intersection(*[set(x["paare_ab_schwelle"]) for x in mit]))
                urteil = ("beide Phasen" if len(mit) == 2 else "nur eine Phase mit Abstand") + (
                    ": genannt wird " + ", ".join(paare) if paare else ": kein einzelnes Paar schliesst mindestens die Haelfte")
            erg["leseregel"][c] = {"name": NAME[c], "phasen_mit_abstand": len(mit), "paare": paare, "urteil": urteil,
                                   "staerkstes_paar": {"quantum_3": a["staerkstes_paar"], "quantum_4": b["staerkstes_paar"]}}
    (aus_ordner / f"kennzahlen_{LAUF}.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    pd.DataFrame(zeilen).to_csv(aus_ordner / "zerlegung_tabelle.csv", index=False)
    for key in ("quantum_3", "quantum_4", "pic_1"):
        w = erg["phasen"].get(key)
        if not w:
            continue
        melde(f"   {w['fenster']} ({w['n_topics']} Topics): Abstand ueber alle vier Anteile im Modell block {w['gesamt']['abstand_block_prozentpunkte']:.1f} Prozentpunkte")
        for c in MEMB:
            k = w["konfigurationen"][c]
            st = k["staerkstes_paar"]
            melde(f"      {k['name']:12s} beobachtet {k['beobachtet_prozent']:5.1f} %, block {k['block_mittel_prozent']:5.1f} % "
                  f"({k['block_bereich_prozent'][0]:.1f} bis {k['block_bereich_prozent'][1]:.1f}), Abstand {k['abstand_prozentpunkte']:+5.1f}"
                  + (f"; staerkstes Paar {st}: schliesst {100 * k['paare'][st]['geschlossen']:.0f} %" if st else "; kein Abstand ausserhalb der mittleren 95 %"))
    for c in MEMB:
        if c in erg["leseregel"]:
            melde(f"   Leseregel {NAME[c]}: {erg['leseregel'][c]['urteil']}")
    melde(f"   geschrieben: kennzahlen_{LAUF}.json ({s16(aus_ordner / f'kennzahlen_{LAUF}.json')}), zerlegung_tabelle.csv ({len(zeilen)} Zeilen)")
    return erg


def main(argv=None):
    global LAUF
    ap = argparse.ArgumentParser()
    ap.add_argument("teil", choices=["rechnen", "sammeln"])
    ap.add_argument("--wurzel", default=".", help="Ordner mit den Ausgaben des Laufs (output_lauf_...)")
    ap.add_argument("--code", default=None, help="Ordner mit den Modulen der Pipeline; Standard: wie --wurzel")
    ap.add_argument("--feld", choices=list(FELD_NR))
    ap.add_argument("--phasen", default="")
    ap.add_argument("--aus", required=True)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--nur-pruefen", action="store_true")
    ap.add_argument("--lauf", default=LAUF, help="run id of this decomposition")
    a = ap.parse_args(argv)
    LAUF = a.lauf
    aus_ordner = Path(a.aus)
    aus_ordner.mkdir(parents=True, exist_ok=True)
    if a.teil == "sammeln":
        sammle(aus_ordner)
        return 0
    if not a.feld or not a.phasen:
        raise SystemExit("rechnen braucht --feld und --phasen")
    wurzel = Path(a.wurzel).resolve()
    code = Path(a.code).resolve() if a.code else wurzel
    sys.path.insert(0, str(code))
    t0 = time.time()
    if not selbsttest(code):
        raise SystemExit("Selbsttest gescheitert; nichts gerechnet")
    ziel = aus_ordner / f"zerlegung_{a.feld}.json"
    if ziel.exists() and not a.nur_pruefen:
        print(f"   {ziel.name} liegt schon vor; dieser Teil wird nicht noch einmal gerechnet")
        return 0
    erg = {"lauf": LAUF, "feld": a.feld, "saat": SAAT, "replikate": a.reps,
           "umgebung": {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__},
           "code": {f: s16(code / f) for f in ("config.py", "indikatoren.py", "schicht18.py", "nullmodel_experiment.py")},
           "skript": s16(Path(__file__).resolve()), "phasen": {}}
    reps_alle = []
    for ph in [int(x) for x in a.phasen.split(",")]:
        e, rep = rechne_phase(wurzel, a.feld, ph, a.reps, nur_pruefen=a.nur_pruefen)
        erg["phasen"][str(ph)] = e
        if rep is not None:
            reps_alle.append(rep)
    erg["dauer_sekunden"] = round(time.time() - t0, 1)
    if a.nur_pruefen:
        print(f"   nur geprueft: {a.feld}, {len(erg['phasen'])} Phasen lesbar; nichts gerechnet, nichts geschrieben")
        return 0
    pd.concat(reps_alle).to_csv(aus_ordner / f"zerlegung_replikate_{a.feld}.csv", index=False)
    ziel.write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"   geschrieben: {ziel.name} ({s16(ziel)}), zerlegung_replikate_{a.feld}.csv; Dauer {erg['dauer_sekunden']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
