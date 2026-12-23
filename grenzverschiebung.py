#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Verschobene Phasengrenzen: Wie stark haengen Topics und Konfigurationen an der Lage der Grenzen? (Robustheit gegenueber der
Phasengrenze fuer Felder mit den Rechenregeln ab 2026-12, Pipeline V2.7; erster Lauf G-20261223.)

Die verschobenen Fassungen eines Feldes sind eigene Eintraege der Phasentabelle (etwa quantum_frueher und quantum_spaeter:
dieselben Daten, alle Grenzen ein Jahr frueher oder spaeter). Sie laufen ueber den Treiber bis zu den Zugehoerigkeiten:
  python3 -I -B phasenschalter/felder_lauf.py --feld quantum_frueher --lauf <Laufkennung> --kati <KATI-Ordner>
          --nur daten,einheiten,saat,schritt2,ergebnis
Dieses Skript vergleicht danach je Phase das Hauptfeld mit jeder verschobenen Fassung. Verglichen wird ueber die gemeinsamen
Publikationen, also die, deren Jahr in beiden Fenstern liegt; nur fuer sie laesst sich sagen, ob zwei Zuordnungen
uebereinstimmen. Auf sie beschraenkt gelten die Groessen der Analyse wiederkehr (step05_sensitivity.wiederkehr):
  ari                     Adjusted Rand Index ueber alle gemeinsamen Publikationen (ohne Topic zaehlt als eigene Klasse)
  ari_assigned            derselbe nur ueber Publikationen mit Topic in beiden
  share_assigned_both     Publikationen mit Topic in beiden, Anteil an denen mit Topic im Hauptfeld
  share_topics_recovered  Topics des Hauptfelds, die wieder entstehen: Ueberlappung (Jaccard) ab JACCARD mit einem Topic der
                          verschobenen Fassung, gezaehlt ueber die gemeinsamen Publikationen. Nenner sind alle Topics der Phase,
                          auch die ohne gemeinsame Publikation
  median_jaccard          Median der besten Ueberlappung je Topic des Hauptfelds
  share_recovered_same_configuration   unter den wieder entstandenen: Anteil mit derselben staerksten Konfiguration
Massstab sind die Clusterungen derselben Phase mit anderen Startwerten (sensitivity_topic_recurrence_runs.csv eines Laufs der
Analyse wiederkehr, --massstab <Laufkennung>): dort aendert sich nur der Startwert, hier aendern sich ausserdem die
Publikationen am Rand der Phase und mit dem Fenster die zeitabhaengigen Fassungen.

Leseregel (im V2.6-Protokoll vor dem Lauf G-20261223 festgelegt): Geurteilt wird fuer Phasen mit mindestens URTEIL_AB Topics im
Hauptfeld. Die Verschiebung wirkt dort nicht staerker als ein anderer Startwert, wenn weder share_topics_recovered noch
share_recovered_same_configuration unter dem kleinsten Wert der Clusterungen mit anderen Startwerten liegt. Liegt einer
darunter, wirkt sie staerker; berichtet wird dann der Abstand zum kleinsten Wert und zum Median. Kleinere Phasen werden nur
beschrieben.

Vor dem Vergleich prueft das Skript die Dokumente: Jede Publikation des Hauptfelds, deren Jahr im Zeitraum der verschobenen
Fassung liegt, muss dort stehen und umgekehrt, mit demselben Jahr. Weicht etwas ab, rechnet es trotzdem ueber die gemeinsamen
Publikationen, nennt die Abweichung und endet mit Rueckgabe 1.

Liest je Publikation nur Kennung, Jahr und Topic (topic_assignments.csv), vorher ein Eintrag im Zugriffsprotokoll
(output_v26_explorativ/zugriffsprotokoll.jsonl, Format wie felder_lauf.protokolliere); dazu die Zugehoerigkeiten je Topic.
Gibt nur Zahlen je Phase und je Topic aus. Braucht numpy und pandas.

Ausgaben in --aus (Spalten und Schluessel englisch wie in den Dateien der Sensitivitaet):
  grenzverschiebung_<Feld>.json         alle Zahlen je verschobener Fassung und Phase, Massstab, Urteil, alle Richtungen zusammen
  grenzverschiebung_<Feld>_phasen.csv   dieselben Kennzahlen als Tabelle, eine Zeile je Fassung und Phase
  grenzverschiebung_<Feld>_topics.csv   je Fassung, Phase und Topic des Hauptfelds: gemeinsame Publikationen, beste Ueberlappung,
                                        wieder entstanden, Konfiguration dort
Aufruf:
  python3 -I -B grenzverschiebung.py --lauf <Laufkennung> --feld quantum --verschoben quantum_frueher,quantum_spaeter
          --massstab <Laufkennung der Analyse wiederkehr> --aus <Ordner> [--belastbar <CSV mit feld, phase, topic, belastbar>]
          [--nur-pruefen] [--wurzel <Pipelineordner>] [--tabelle <phasen.json>]
  --nur-pruefen liest nur das Hauptfeld (Zuordnungen, Zugehoerigkeiten, Massstab, belastbare Topics) und prueft die Tabelle:
  gedacht vor den Laeufen der verschobenen Fassungen, damit der Vergleich danach nicht an den Eingaben des Hauptfelds scheitert.
  Es schreibt keine Ausgaben.
"""
import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
SKRIPT = "grenzverschiebung.py"
KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]          # Reihenfolge wie schicht18.KONFIG (zaehlt bei Gleichstand)
NAME = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Complement"}
JACCARD = 0.75                                            # wie config.SENSITIVITAET_JACCARD_MIN
MARGIN_KLAR = 0.10
URTEIL_AB = 50                                            # Urteil nach der Leseregel ab so vielen Topics im Hauptfeld
REGEL = ("share_topics_recovered", "share_recovered_same_configuration")
MASS = ("n_topics", "ari", "ari_assigned", "share_assigned_both", "share_topics_recovered", "median_jaccard",
        "share_recovered_same_configuration", "share_m_ws", "share_m_trend", "share_m_ec", "share_m_latent",
        "share_margin_below_0_10")
LAUF_MUSTER = r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?"             # wie felder_lauf.LAUF_MUSTER
NICHT_STAERKER, STAERKER = "not stronger than another seed", "stronger than another seed"


class Abbruch(SystemExit):
    pass


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def zahl(x, stellen=6):
    """Zahl fuer JSON: None statt NaN, gerundet."""
    if x is None:
        return None
    x = float(x)
    return None if x != x else round(x, stellen)


def ari(a, b):
    """Adjusted Rand Index wie sklearn.metrics.adjusted_rand_score."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    n = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(n, (a, b), 1)
    z = lambda x: float((x * (x - 1) / 2).sum())  # noqa: E731
    s, sa, sb, g = z(n), z(n.sum(axis=1)), z(n.sum(axis=0)), len(a) * (len(a) - 1) / 2
    e, m = sa * sb / g, (sa + sb) / 2
    return 1.0 if m == e else (s - e) / (m - e)


def spearman(x, y):
    """Rangkorrelation; None bei weniger als drei Paaren oder ohne Streuung."""
    x, y = pd.Series(list(x), dtype=float).rank(), pd.Series(list(y), dtype=float).rank()
    if len(x) < 3 or x.nunique() < 2 or y.nunique() < 2:
        return None
    return float(x.corr(y))


def abgleich(a, b, topics_a):
    """Uebereinstimmung zweier Zuordnungen derselben (gemeinsamen) Publikationen; -1 heisst ohne Topic. topics_a: alle Topics
    des Hauptfelds in der Phase, auch die ohne gemeinsame Publikation. Groessen wie step05_sensitivity.wiederfinden, die
    Ueberlappung aber nur ueber die uebergebenen Publikationen. Rueckgabe: Kennzahlen und je Topic aus topics_a die Zahl seiner
    gemeinsamen Publikationen, die beste Ueberlappung und das Topic aus b dazu (-1: keines)."""
    a, b = np.asarray(a), np.asarray(b)
    ta, tb, beide = np.asarray(sorted(int(t) for t in topics_a)), np.unique(b[b >= 0]), (a >= 0) & (b >= 0)
    if not set(np.unique(a[a >= 0]).tolist()) <= set(ta.tolist()):
        raise Abbruch("abgleich: die Zuordnung nennt Topics, die in den Zugehoerigkeiten fehlen")
    na = np.array([(a == t).sum() for t in ta], float)
    beste, partner = np.zeros(len(ta)), np.full(len(ta), -1)
    if len(ta) and len(tb):
        s = np.zeros((len(ta), len(tb)))
        np.add.at(s, (np.searchsorted(ta, a[beide]), np.searchsorted(tb, b[beide])), 1)
        nb = np.array([(b == t).sum() for t in tb], float)
        j = s / (na[:, None] + nb[None, :] - s)
        beste, partner = j.max(axis=1), tb[j.argmax(axis=1)].astype(int)
        partner[beste == 0] = -1
    g = {"ari": ari(a, b) if len(a) >= 2 else None,
         "ari_assigned": ari(a[beide], b[beide]) if beide.sum() >= 2 else None,
         "share_assigned_both": float(beide.sum() / max((a >= 0).sum(), 1)),
         "share_topics_recovered": float((beste >= JACCARD).mean()) if len(ta) else None,
         "median_jaccard": float(np.median(beste)) if len(ta) else None}
    return g, pd.DataFrame({"topic": ta, "n_common": na.astype(int), "best_jaccard": beste, "matched_topic": partner})


def protokolliere(wurzel, p, zweck, lauf, feld, phase):
    """Vor dem Lesen: Eintrag ins Zugriffsprotokoll der explorativen Auswertungen (Format wie felder_lauf.protokolliere)."""
    e = {"zeit_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datei": os.path.relpath(p, wurzel),
         "groesse": p.stat().st_size, "sha256": sha256(p), "zweck": zweck, "skript": SKRIPT, "phase": phase, "lauf": lauf,
         "feld": feld}
    f = wurzel / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    f.parent.mkdir(parents=True, exist_ok=True)
    with open(f, "a", encoding="utf-8") as h:
        h.write(json.dumps(e, ensure_ascii=False) + "\n")
        h.flush()
        os.fsync(h.fileno())


def zuordnung(wurzel, F, ph, lauf):
    """Kennung, Jahr und Topic je Publikation einer Phase (Index: Kennung)."""
    p = wurzel / ph.ref_pfad / "topic_assignments.csv"
    if not p.is_file():
        raise Abbruch(f"{F.name}, Phase {ph.nr}: {p.relative_to(wurzel)} fehlt (Stufe ergebnis des Treibers gelaufen?)")
    protokolliere(wurzel, p, "Kennung, Jahr und Topic je Publikation (Vergleich bei verschobenen Phasengrenzen)", lauf, F.name, ph.nr)
    d = pd.read_csv(p, usecols=["UID", "Year", "topic"], dtype={"UID": str})
    if d["UID"].isna().any() or not d["UID"].is_unique:
        raise Abbruch(f"{F.name}, Phase {ph.nr}: Kennungen fehlen oder sind doppelt")
    jahr = pd.to_numeric(d["Year"], errors="coerce")
    if jahr.isna().any() or d["topic"].isna().any():
        raise Abbruch(f"{F.name}, Phase {ph.nr}: {int(jahr.isna().sum())} Publikationen ohne Jahr, {int(d['topic'].isna().sum())} "
                      "ohne Angabe zum Topic")
    if not ((jahr >= ph.jahr_min) & (jahr <= ph.jahr_max)).all():
        raise Abbruch(f"{F.name}, Phase {ph.nr}: Jahre ausserhalb des Fensters {ph.jahr_min} bis {ph.jahr_max}")
    return pd.DataFrame({"Year": jahr.astype(int).to_numpy(), "topic": d["topic"].astype(int).to_numpy()},
                        index=pd.Index(d["UID"], name="UID"))


def zugehoerigkeiten(wurzel, F, ph, zu):
    """Zugehoerigkeiten je Topic mit staerkster Konfiguration; die Topics muessen die der Zuordnung sein."""
    p = wurzel / ph.ref_pfad / "signal_memberships.csv"
    if not p.is_file():
        raise Abbruch(f"{F.name}, Phase {ph.nr}: {p.relative_to(wurzel)} fehlt")
    t = pd.read_csv(p).set_index("topic")
    if set(t.index) != set(zu.loc[zu["topic"] >= 0, "topic"]):
        raise Abbruch(f"{F.name}, Phase {ph.nr}: Zuordnung und Zugehoerigkeiten nennen verschiedene Topics")
    t["configuration"] = t[KONFIG].idxmax(axis=1)
    return t.sort_index()


def massstab(wurzel, F, ph, lauf_c):
    """Clusterungen derselben Phase mit anderen Startwerten: kleinster Wert, Median, groesster Wert je Groesse."""
    p = wurzel / F.wurzel / F.variante / "v26" / lauf_c / ph.p / "sensitivitaet" / "sensitivity_topic_recurrence_runs.csv"
    if not p.is_file():
        raise Abbruch(f"{F.name}, Phase {ph.nr}: Massstab fehlt ({p.relative_to(wurzel)}); die Analyse wiederkehr im Lauf "
                      f"{lauf_c} rechnen oder --massstab anpassen")
    d = pd.read_csv(p)
    if "control" in d.columns:
        d = d[d["control"].astype(str) != "yes"]
    if len(d) < 2 or any(k not in d.columns for k in REGEL):
        raise Abbruch(f"{F.name}, Phase {ph.nr}: Massstab hat zu wenige Laeufe oder nicht die Spalten der Leseregel")
    m = {"run": lauf_c, "n_runs": int(len(d)), "file_sha256": sha256(p)[:16]}
    for k in MASS:
        if k in d.columns and d[k].notna().any():
            m[k] = {"min": zahl(d[k].min()), "median": zahl(d[k].median()), "max": zahl(d[k].max())}
    return m, d


def verschiebung(F, V):
    """Jahre, um die alle verschobenen Grenzen von V gegenueber F liegen (negativ: frueher). Abbruch, wenn die Phasen nicht
    zueinander passen."""
    if len(F.phasen) != len(V.phasen):
        raise Abbruch(f"{V.name} hat {len(V.phasen)} Phasen, {F.name} hat {len(F.phasen)}")
    d = set()
    for a, b in zip(F.phasen, V.phasen):
        d |= {b.jahr_min - a.jahr_min, b.jahr_max - a.jahr_max}
        if max(a.jahr_min, b.jahr_min) > min(a.jahr_max, b.jahr_max):
            raise Abbruch(f"{V.name}, Phase {b.nr}: kein gemeinsames Jahr mit {F.name}")
    d -= {0}
    if len(d) != 1:
        raise Abbruch(f"{V.name}: Grenzen nicht einheitlich gegen {F.name} verschoben (Unterschiede in Jahren: "
                      f"{sorted(d) or 'keine'})")
    return int(d.pop())


def pruefe_dokumente(F, V, H, W):
    """Dokumente beider Fassungen gegeneinander. H, W: Zuordnungen je Phase (Hauptfeld, verschobene Fassung)."""
    h, w = pd.concat(H), pd.concat(W)
    if not h.index.is_unique or not w.index.is_unique:
        raise Abbruch(f"{F.name} oder {V.name}: eine Kennung steht in mehreren Phasen")
    zh, zw = (F.phasen[0].jahr_min, F.phasen[-1].jahr_max), (V.phasen[0].jahr_min, V.phasen[-1].jahr_max)
    fehlt_v = h.index[(h["Year"] >= zw[0]) & (h["Year"] <= zw[1])].difference(w.index)
    fehlt_h = w.index[(w["Year"] >= zh[0]) & (w["Year"] <= zh[1])].difference(h.index)
    beide = h.index.intersection(w.index)
    jahr_anders = int((h.loc[beide, "Year"].to_numpy() != w.loc[beide, "Year"].to_numpy()).sum())
    return {"n_main": int(len(h)), "n_shifted": int(len(w)), "n_in_both": int(len(beide)),
            "n_only_main_outside_shifted_years": int(len(h) - len(beide) - len(fehlt_v)),
            "n_only_shifted_outside_main_years": int(len(w) - len(beide) - len(fehlt_h)),
            "n_missing_in_shifted": int(len(fehlt_v)), "n_missing_in_main": int(len(fehlt_h)), "n_year_differs": jahr_anders,
            "as_expected": bool(len(fehlt_v) == 0 and len(fehlt_h) == 0 and jahr_anders == 0)}


def teil(je, maske):
    """Zaehlung fuer eine Teilmenge der Topics: Zahl, wieder entstanden, davon gleiche Konfiguration."""
    t = je[maske]
    return {"n": int(len(t)), "recovered": int(t["recovered"].sum()), "same_configuration": int(t["same_configuration"].sum())}


def vergleiche_phase(F, V, a_ph, b_ph, H, W, mh, mw, m, md):
    """Eine Phase des Hauptfelds gegen dieselbe Phase der verschobenen Fassung. Rueckgabe: Kennzahlen, Tabelle je Topic."""
    gemeinsam = H.index.intersection(W.index)
    g, je = abgleich(H.loc[gemeinsam, "topic"].to_numpy(), W.loc[gemeinsam, "topic"].to_numpy(), mh.index)
    je = je.set_index("topic")
    je.insert(0, "n_publications", H.loc[H["topic"] >= 0, "topic"].value_counts().reindex(je.index).fillna(0).astype(int))
    je.insert(0, "margin", mh["margin"].reindex(je.index))
    je.insert(0, "configuration", mh["configuration"].reindex(je.index))
    je["recovered"] = je["best_jaccard"] >= JACCARD
    da = je["matched_topic"] >= 0
    je["matched_configuration"] = None
    je["matched_margin"] = np.nan
    je.loc[da, "matched_configuration"] = mw["configuration"].reindex(je.loc[da, "matched_topic"]).to_numpy()
    je.loc[da, "matched_margin"] = mw["margin"].reindex(je.loc[da, "matched_topic"]).to_numpy()
    je["same_configuration"] = je["recovered"] & (je["matched_configuration"] == je["configuration"])
    wieder = je[je["recovered"]]
    klar = je["margin"] >= MARGIN_KLAR
    z = {"field": F.name, "shifted_field": V.name, "phase": a_ph.nr, "years_main": [a_ph.jahr_min, a_ph.jahr_max],
         "years_shifted": [b_ph.jahr_min, b_ph.jahr_max],
         "years_common": [max(a_ph.jahr_min, b_ph.jahr_min), min(a_ph.jahr_max, b_ph.jahr_max)],
         "n_publications_main": int(len(H)), "n_publications_shifted": int(len(W)), "n_common": int(len(gemeinsam)),
         "share_common": zahl(len(gemeinsam) / len(H)),
         "n_topics_main": int(len(mh)), "n_topics_shifted": int(len(mw)),
         "share_noise_main": zahl((H["topic"] < 0).mean()), "share_noise_shifted": zahl((W["topic"] < 0).mean()),
         **{k: zahl(w) for k, w in g.items()},
         "n_topics_recovered": int(len(wieder)), "n_recovered_same_configuration": int(wieder["same_configuration"].sum()),
         "share_recovered_same_configuration": zahl(wieder["same_configuration"].mean()) if len(wieder) else None,
         "n_topics_without_common": int((je["n_common"] == 0).sum()),
         "n_topics_half_lost": int((je["n_common"] < 0.5 * je["n_publications"]).sum()),
         "clear": teil(je, klar), "close": teil(je, ~klar),
         "by_configuration": {k: teil(je, je["configuration"] == k) for k in KONFIG},
         "shares_main": {k: zahl((mh["configuration"] == k).mean()) for k in KONFIG},
         "shares_shifted": {k: zahl((mw["configuration"] == k).mean()) for k in KONFIG},
         "share_margin_below_0_10_main": zahl((mh["margin"] < MARGIN_KLAR).mean()),
         "share_margin_below_0_10_shifted": zahl((mw["margin"] < MARGIN_KLAR).mean()),
         "membership_rho": {k: zahl(spearman(mh.loc[wieder.index, k], mw.loc[wieder["matched_topic"], k])) for k in KONFIG},
         "benchmark": m}
    regel = {"applies": bool(len(mh) >= URTEIL_AB), "verdict": None}
    for k in REGEL:
        wert, reihe = z[k], md[k].dropna()
        regel[k] = {"value": wert, "min": zahl(reihe.min()), "median": zahl(reihe.median()),
                    "at_least_min": None if wert is None else bool(wert >= zahl(reihe.min())),
                    "distance_to_min": None if wert is None else zahl(wert - reihe.min()),
                    "distance_to_median": None if wert is None else zahl(wert - reihe.median()),
                    "n_runs_below": None if wert is None else int((reihe.round(6) < wert).sum())}
    if regel["applies"]:
        regel["verdict"] = NICHT_STAERKER if all(regel[k]["at_least_min"] for k in REGEL) else STAERKER
    z["rule"] = regel
    return z, je


def zusammen(tabellen, belastbar):
    """Alle Richtungen zusammen, je Topic des Hauptfelds: in allen wieder entstanden, in allen mit derselben Konfiguration."""
    erste = next(iter(tabellen.values()))
    alle = pd.DataFrame({"configuration": erste["configuration"], "margin": erste["margin"],
                         "recovered": np.logical_and.reduce([t["recovered"].to_numpy() for t in tabellen.values()]),
                         "same_configuration": np.logical_and.reduce([t["same_configuration"].to_numpy() for t in tabellen.values()])},
                        index=erste.index)
    klar = alle["margin"] >= MARGIN_KLAR
    z = {"directions": list(tabellen), "all": teil(alle, slice(None)), "clear": teil(alle, klar), "close": teil(alle, ~klar),
         "by_configuration": {k: teil(alle, alle["configuration"] == k) for k in KONFIG}}
    z["share_topics_recovered"] = zahl(z["all"]["recovered"] / len(alle)) if len(alle) else None
    z["share_recovered_same_configuration"] = (zahl(z["all"]["same_configuration"] / z["all"]["recovered"])
                                               if z["all"]["recovered"] else None)
    if belastbar is not None:
        b = alle.index.isin(belastbar)
        z["robust"] = {"all_directions": teil(alle, b), "weak_signals_all_directions": teil(alle, b & (alle["configuration"] == "m_ws")),
                       **{n: teil(t, b) for n, t in tabellen.items()}}
    return z, alle


def lade_belastbar(datei, F):
    """Belastbare Topics des Hauptfelds je Phase aus einer Tabelle mit feld, phase, topic, belastbar (1 oder 0)."""
    d = pd.read_csv(datei)
    fehlt = [s for s in ("feld", "phase", "topic", "belastbar") if s not in d.columns]
    if fehlt:
        raise Abbruch(f"--belastbar: Spalten fehlen: {', '.join(fehlt)}")
    d = d[d["feld"].astype(str) == F.name]
    if d.empty:
        raise Abbruch(f"--belastbar: keine Zeilen fuer das Feld {F.name}")
    return {int(nr): set(g.loc[g["belastbar"].astype(int) == 1, "topic"].astype(int)) for nr, g in d.groupby("phase")}, \
           {int(nr): set(g["topic"].astype(int)) for nr, g in d.groupby("phase")}


def prozent(w, n=0):
    return "ohne Wert" if w is None else f"{100 * w:.{n}f} %".replace(".", ",")


def komma(w):
    return "ohne Wert" if w is None else f"{w:.2f}".replace(".", ",")


def richtung(d):
    return f"{abs(d)} Jahr{'e' if abs(d) != 1 else ''} {'frueher' if d < 0 else 'spaeter'}"


def flach(z):
    """Eine Zeile der Tabelle je Fassung und Phase."""
    e = {k: z[k] for k in ("field", "shifted_field", "shift_years", "phase")}
    for k in ("years_main", "years_shifted", "years_common"):
        e[k] = f"{z[k][0]}-{z[k][1]}"
    for k in ("n_publications_main", "n_publications_shifted", "n_common", "share_common", "n_topics_main", "n_topics_shifted",
              "share_noise_main", "share_noise_shifted", "ari", "ari_assigned", "share_assigned_both", "n_topics_recovered",
              "share_topics_recovered", "median_jaccard", "n_recovered_same_configuration", "share_recovered_same_configuration",
              "n_topics_without_common", "n_topics_half_lost"):
        e[k] = z[k]
    for n in ("clear", "close"):
        e.update({f"{n}_{k}": w for k, w in z[n].items()})
    e.update({f"weak_signal_{k}": w for k, w in z["by_configuration"]["m_ws"].items()})
    for k in KONFIG:
        e[f"share_{k}_main"], e[f"share_{k}_shifted"] = z["shares_main"][k], z["shares_shifted"][k]
    e["share_margin_below_0_10_main"], e["share_margin_below_0_10_shifted"] = (z["share_margin_below_0_10_main"],
                                                                                z["share_margin_below_0_10_shifted"])
    e.update({f"rho_{k}": w for k, w in z["membership_rho"].items()})
    e["benchmark_run"], e["benchmark_n_runs"] = z["benchmark"]["run"], z["benchmark"]["n_runs"]
    for k in ("ari", "ari_assigned", "share_assigned_both", "share_topics_recovered", "median_jaccard",
              "share_recovered_same_configuration"):
        for s in ("min", "median", "max"):
            e[f"benchmark_{k}_{s}"] = (z["benchmark"].get(k) or {}).get(s)
    e["rule_applies"], e["verdict"] = z["rule"]["applies"], z["rule"]["verdict"]
    for k in REGEL:
        e[f"n_runs_below_{k}"] = z["rule"][k]["n_runs_below"]
    return e


def berichte(z, d):
    """Zahlen einer Phase und Richtung auf der Konsole."""
    r, m = z["rule"], z["benchmark"]
    print(f"  Phase {z['phase']} ({z['years_main'][0]} bis {z['years_main'][1]}), {richtung(d)} ({z['years_shifted'][0]} bis "
          f"{z['years_shifted'][1]}): {z['n_common']} gemeinsame Publikationen ({prozent(z['share_common'])} der Phase), Topics "
          f"{z['n_topics_main']} und {z['n_topics_shifted']}")
    for k, name in (("ari", "ARI ueber alle"), ("ari_assigned", "ARI ueber zugeordnete"), ("share_assigned_both", "mit Topic in beiden")):
        b = m.get(k) or {}
        print(f"    {name}: {komma(z[k])}; andere Startwerte {komma(b.get('min'))} bis {komma(b.get('max'))}")
    for k, name in ((REGEL[0], "Topics wieder entstanden"), (REGEL[1], "davon gleiche staerkste Konfiguration")):
        b = m.get(k) or {}
        print(f"    {name}: {prozent(z[k])}; andere Startwerte {prozent(b.get('min'))} bis {prozent(b.get('max'))}, Median "
              f"{prozent(b.get('median'))}; Startwerte darunter: {r[k]['n_runs_below']} von {m['n_runs']}")
    print(f"    wieder entstanden {z['n_topics_recovered']} von {z['n_topics_main']}, davon gleiche Konfiguration "
          f"{z['n_recovered_same_configuration']}; klare Topics {z['clear']['same_configuration']} von {z['clear']['recovered']}, "
          f"knappe {z['close']['same_configuration']} von {z['close']['recovered']}; Weak Signals "
          f"{z['by_configuration']['m_ws']['same_configuration']} von {z['by_configuration']['m_ws']['recovered']} "
          f"(im Hauptfeld {z['by_configuration']['m_ws']['n']}); ohne gemeinsame Publikation {z['n_topics_without_common']}, "
          f"mehr als die Haelfte verloren {z['n_topics_half_lost']}")
    print("    Anteile der Konfigurationen, Hauptfeld und verschoben: "
          + ", ".join(f"{NAME[k]} {prozent(z['shares_main'][k])} und {prozent(z['shares_shifted'][k])}" for k in KONFIG)
          + f"; knapp {prozent(z['share_margin_below_0_10_main'])} und {prozent(z['share_margin_below_0_10_shifted'])}")
    if r["applies"]:
        text = "nicht staerker als ein anderer Startwert" if r["verdict"] == NICHT_STAERKER else "STAERKER als ein anderer Startwert"
        print(f"    Urteil nach der Leseregel: {text}")
    else:
        print(f"    kein Urteil (weniger als {URTEIL_AB} Topics im Hauptfeld), nur beschrieben")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--lauf", required=True, help="Laufkennung fuer das Zugriffsprotokoll")
    ap.add_argument("--feld", required=True, help="Hauptfeld der Phasentabelle")
    ap.add_argument("--verschoben", required=True, help="verschobene Fassungen, durch Komma getrennt")
    ap.add_argument("--massstab", required=True, help="Laufkennung der Analyse wiederkehr im Hauptfeld")
    ap.add_argument("--aus", required=True)
    ap.add_argument("--belastbar", default=None)
    ap.add_argument("--nur-pruefen", action="store_true", help="nur das Hauptfeld lesen und pruefen, nichts schreiben")
    ap.add_argument("--wurzel", default=None, help="Pipelineordner (Standard: Ordner dieses Skripts)")
    ap.add_argument("--tabelle", default=None, help="Phasentabelle (Standard: phasenschalter/phasen.json)")
    a = ap.parse_args(argv)
    if not re.fullmatch(LAUF_MUSTER, a.lauf) or not re.fullmatch(LAUF_MUSTER, a.massstab):
        raise Abbruch("--lauf und --massstab sind Laufkennungen wie im V2.6-Protokoll, etwa G-20261223")
    wurzel = Path(a.wurzel).resolve() if a.wurzel else HIER
    sys.path.insert(0, str(HIER / "phasenschalter"))
    import phasen
    tab = phasen.lade(a.tabelle)
    F = tab.feld(a.feld)
    namen = [n.strip() for n in a.verschoben.split(",") if n.strip()]
    if not namen or len(set(namen)) != len(namen) or a.feld in namen:
        raise Abbruch("--verschoben nennt die verschobenen Fassungen, jede einmal und ohne das Hauptfeld")
    fassungen = [tab.feld(n) for n in namen]
    schub = {V.name: verschiebung(F, V) for V in fassungen}
    belastbar, bekannt = lade_belastbar(a.belastbar, F) if a.belastbar else (None, None)

    print(f"Verschobene Phasengrenzen, Feld {F.name}, Lauf {a.lauf}; Massstab: Clusterungen mit anderen Startwerten ({a.massstab})")
    H = {ph.nr: zuordnung(wurzel, F, ph, a.lauf) for ph in F.phasen}
    MH = {ph.nr: zugehoerigkeiten(wurzel, F, ph, H[ph.nr]) for ph in F.phasen}
    M = {ph.nr: massstab(wurzel, F, ph, a.massstab) for ph in F.phasen}
    if belastbar is not None:
        for ph in F.phasen:
            if bekannt.get(ph.nr, set()) != set(MH[ph.nr].index):
                raise Abbruch(f"--belastbar: Phase {ph.nr} nennt andere Topics als das Hauptfeld")
    if a.nur_pruefen:
        for ph in F.phasen:
            text = f"  Phase {ph.nr} ({ph.jahr_min} bis {ph.jahr_max}): {len(H[ph.nr])} Publikationen, {len(MH[ph.nr])} Topics, Massstab mit {M[ph.nr][0]['n_runs']} Startwerten"
            if belastbar is not None:
                text += f", belastbare Topics {len(belastbar.get(ph.nr, set()))}"
            print(text + ("" if len(MH[ph.nr]) >= URTEIL_AB else "; kein Urteil, nur beschrieben"))
        print("Hauptfeld lesbar; verschobene Fassungen: " + ", ".join(f"{n} ({richtung(d)})" for n, d in schub.items()) + ". Nur geprueft, nichts geschrieben.")
        return 0
    erg = {"run": a.lauf, "field": F.name, "shifted_fields": namen, "shift_years": schub, "benchmark_run": a.massstab,
           "jaccard_min": JACCARD, "margin_clear": MARGIN_KLAR, "verdict_from_topics": URTEIL_AB,
           "table_sha256": tab.sha256[:16], "documents": {}, "phases": []}
    je_phase = {ph.nr: {} for ph in F.phasen}
    zeilen, topics, passt = [], [], True
    for V in fassungen:
        W = {ph.nr: zuordnung(wurzel, V, ph, a.lauf) for ph in V.phasen}
        MW = {ph.nr: zugehoerigkeiten(wurzel, V, ph, W[ph.nr]) for ph in V.phasen}
        dok = pruefe_dokumente(F, V, [H[ph.nr] for ph in F.phasen], [W[ph.nr] for ph in V.phasen])
        erg["documents"][V.name] = dok
        passt = passt and dok["as_expected"]
        print(f"{V.name} ({richtung(schub[V.name])}): {dok['n_shifted']} Publikationen, {dok['n_in_both']} auch im Hauptfeld; Dokumente "
              + ("wie erwartet" if dok["as_expected"] else
                 f"NICHT wie erwartet (fehlen verschoben {dok['n_missing_in_shifted']}, fehlen im Hauptfeld "
                 f"{dok['n_missing_in_main']}, anderes Jahr {dok['n_year_differs']})"))
        for a_ph, b_ph in zip(F.phasen, V.phasen):
            m, md = M[a_ph.nr]
            z, je = vergleiche_phase(F, V, a_ph, b_ph, H[a_ph.nr], W[b_ph.nr], MH[a_ph.nr], MW[b_ph.nr], m, md)
            z["shift_years"] = schub[V.name]
            berichte(z, schub[V.name])
            je_phase[a_ph.nr][V.name] = (z, je)
            zeilen.append(flach(z))
            t = je.reset_index()
            t.insert(0, "phase", a_ph.nr)
            t.insert(0, "shift_years", schub[V.name])
            t.insert(0, "shifted_field", V.name)
            t.insert(0, "field", F.name)
            topics.append(t)
    urteile = {}
    for ph in F.phasen:
        z_alle, _ = zusammen({n: je for n, (_, je) in je_phase[ph.nr].items()}, None if belastbar is None else belastbar.get(ph.nr, set()))
        erg["phases"].append({"phase": ph.nr, "years": [ph.jahr_min, ph.jahr_max], "n_topics": int(len(MH[ph.nr])),
                              "directions": {n: z for n, (z, _) in je_phase[ph.nr].items()}, "all_directions": z_alle})
        u = [z["rule"]["verdict"] for z, _ in je_phase[ph.nr].values()]
        if any(x is not None for x in u):
            urteile[str(ph.nr)] = {n: z["rule"]["verdict"] for n, (z, _) in je_phase[ph.nr].items()}
        al = z_alle["all"]
        text = (f"  Phase {ph.nr}, alle Richtungen zusammen: wieder entstanden {al['recovered']} von {al['n']} Topics, davon gleiche "
                f"Konfiguration {al['same_configuration']}; klare {z_alle['clear']['same_configuration']} von "
                f"{z_alle['clear']['recovered']}")
        if "robust" in z_alle:
            rb = z_alle["robust"]["all_directions"]
            text += (f"; belastbare Topics: {rb['same_configuration']} von {rb['n']} in allen Richtungen wieder entstanden mit "
                     f"gleicher Konfiguration (wieder entstanden {rb['recovered']})")
        print(text)
    erg["verdicts"], erg["documents_as_expected"] = urteile, bool(passt)
    aus = Path(a.aus)
    aus.mkdir(parents=True, exist_ok=True)
    (aus / f"grenzverschiebung_{F.name}.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    pd.DataFrame(zeilen).to_csv(aus / f"grenzverschiebung_{F.name}_phasen.csv", index=False)
    pd.concat(topics).to_csv(aus / f"grenzverschiebung_{F.name}_topics.csv", index=False)
    if urteile:
        staerker = sum(v == STAERKER for u in urteile.values() for v in u.values())
        print(f"Urteile nach der Leseregel: {sum(len(u) for u in urteile.values())}, davon staerker als ein anderer Startwert: {staerker}")
    if not passt:
        print("ACHTUNG: Die Dokumente der Fassungen passen nicht wie erwartet zusammen; Zahlen oben nur ueber die gemeinsamen "
              "Publikationen. Erst klaeren, dann berichten.")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
