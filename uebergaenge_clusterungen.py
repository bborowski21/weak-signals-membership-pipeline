#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Uebergaenge ueber mehrere Clusterungen: Tragen die Uebergaenge der staerksten Konfiguration zwischen zwei Phasen auch dann,
wenn UMAP mit anderen Startwerten rechnet? (Rechnung R2 des Fahrplans vom 22.12.2026, erster Lauf U-20261223, Pipeline V2.7.)

Die Analyse uebergaenge der Sensitivitaet (step05_sensitivity.uebergaenge, auf Wunsch in schritt2_18.py) schreibt je Phase und
Startwert die Kennwerte einer Clusterung: Topics, staerkste Konfiguration, Begriffe und Zentroide wie in Schritt 1. Dieses
Skript verbindet je Paar benachbarter Phasen die Clusterungen mit demselben Startwert mit dem Verfahren des Abgleichs
(step01b_cross_phase_matching: Kosinus der Zentroide mal ALPHA plus Ueberlappung der Begriffe mal 1 - ALPHA, gegenseitig beste
Paare) und zaehlt wie step06_cross_phase_transitions:
  n_pairs                     gegenseitig beste Paare; expected_pairs: so viele sind bei zufaelligen Aehnlichkeiten zu erwarten
  n_same, expected_same, p    Paare mit gleicher staerkster Konfiguration gegen eine zufaellige Paarung (gleiche Randsummen)
  ws_*                        Verbleib der Weak Signals der frueheren Phase mit Partner

Selbsttest vor jeder Zaehlung: Mit der Zuordnung des Laufs (clusterung_lauf) muss die Rechnung fuer jedes Paar die gegenseitig
besten Paare (topic_matches_mutual.csv) und die Uebergangsmatrix des Laufs (cross_phase_transitions.json) genau wiedergeben.
Mit --vergleich <Laufkennung der Analyse wiederkehr> muss ausserdem die Zahl der Topics je Startwert der dieses Laufs gleichen
(dieselben Clusterungen). Scheitert eine Pruefung, wird nichts geschrieben.

Leseregel (im V2.6-Protokoll am 23.12.2026 vor der Rechnung festgelegt): Geurteilt wird fuer Paare, deren Phasen im Lauf beide
mindestens URTEIL_AB Topics haben; die uebrigen werden nur beschrieben.
  (a) Ein Weak Signal kann zur Emergenz fuehren, muss es aber nicht: getragen, wenn in mindestens ANTEIL der Clusterungen
      unter den Weak Signals mit Partner mindestens eines einen Partner mit der Konfiguration Emergent hat und mindestens
      eines einen Partner mit Weak Signal oder Complement.
  (b) Paare behalten ihre Konfiguration haeufiger als bei zufaelliger Paarung: getragen, wenn der einseitige p-Wert in
      mindestens ANTEIL der Clusterungen hoechstens P_GRENZE betraegt.

Liest nur Kennwerte je Topic (keine Dokumente) und gibt nur Zahlen aus; die Begriffe bleiben in den Dateien der Clusterungen.
Braucht numpy, pandas, scikit-learn und die Module der Pipeline.

Aufruf:
  python3 -I -B uebergaenge_clusterungen.py --feld quantum --lauf <Laufkennung> --aus <Ordner> [--vergleich <Laufkennung>]
          [--wurzel <Pipelineordner>] [--tabelle <phasen.json>]
Ausgaben in --aus:
  uebergaenge_clusterungen_<Feld>.json   alle Zahlen je Paar: Lauf, jede Clusterung, Zusammenfassung, Urteil
  uebergaenge_clusterungen_<Feld>.csv    eine Zeile je Paar und Clusterung (und je Paar eine fuer den Lauf)
"""
import argparse
import json
import math
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]
URTEIL_AB = 50                 # Urteil nach der Leseregel ab so vielen Topics in beiden Phasen des Laufs
ANTEIL = 0.9                   # Anteil der Clusterungen, in dem eine Aussage gelten muss (18 von 20)
P_GRENZE = 0.05
LAUF_MUSTER = r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?"
GETRAGEN, NICHT_GETRAGEN = "supported by the clusterings", "not supported by the clusterings"


class Abbruch(SystemExit):
    pass


def zahl(x, stellen=6):
    if x is None:
        return None
    x = float(x)
    return None if x != x else round(x, stellen)


def lies_clusterung(pfad):
    """Kennwerte einer Clusterung (step05_sensitivity._digest_schreiben)."""
    with np.load(pfad, allow_pickle=False) as d:
        c = {k: d[k] for k in ("topics", "art", "margin", "n", "zentroide", "begriffe")}
    n = len(c["topics"])
    if not (len(c["art"]) == len(c["margin"]) == len(c["n"]) == c["zentroide"].shape[0] == c["begriffe"].shape[0] == n):
        raise Abbruch(f"{pfad}: Felder verschieden lang")
    if n and not set(c["art"].tolist()) <= set(KONFIG):
        raise Abbruch(f"{pfad}: unbekannte Konfiguration")
    c["begriffe"] = [set(z.tolist()) - {""} for z in c["begriffe"]]
    return c


def paare(a, b, alpha, m1b):
    """Gegenseitig beste Paare zweier Clusterungen mit den Zeilen aus step01b_cross_phase_matching.compute_pairwise_scores
    (Zentroide statt der Datei) und step01b.best_matches. Rueckgabe: Tabelle der gegenseitig besten Paare."""
    from sklearn.metrics.pairwise import cosine_similarity
    if not len(a["topics"]) or not len(b["topics"]):
        return pd.DataFrame(columns=["phase1_topic", "phase2_topic", "cosine", "jaccard", "hybrid"])
    cos_used = cosine_similarity(a["zentroide"], b["zentroide"])
    rows = []
    for i, t1 in enumerate(a["topics"].tolist()):
        s1 = a["begriffe"][i]
        for j, t2 in enumerate(b["topics"].tolist()):
            jac = m1b.jaccard_topk(s1, b["begriffe"][j])
            cos = float(cos_used[i, j])
            hyb = alpha * cos + (1.0 - alpha) * jac
            rows.append((t1, t2, cos, jac, hyb))
    scores = pd.DataFrame(rows, columns=["phase1_topic", "phase2_topic", "cosine", "jaccard", "hybrid"])
    m = m1b.best_matches(scores)
    return m[m["mutual_best"]].reset_index(drop=True)


def zaehle(a, b, mutual, s6, matrizen, permutationen, zufall_paare_speicher):
    """Kennzahlen eines Paars zweier Clusterungen. zufall_paare_speicher: Erwartung und Spanne der Zahl der Paare je
    (n1, n2), damit gleiche Groessen nur einmal gezogen werden (derselbe Startwert gibt ohnehin dieselben Ziehungen)."""
    art_a = dict(zip(a["topics"].tolist(), a["art"].tolist()))
    art_b = dict(zip(b["topics"].tolist(), b["art"].tolist()))
    x = [s6.LABELS[art_a[t]] for t in mutual["phase1_topic"].tolist()]
    y = [s6.LABELS[art_b[t]] for t in mutual["phase2_topic"].tolist()]
    n1, n2, n = len(a["topics"]), len(b["topics"]), len(mutual)
    if (n1, n2) not in zufall_paare_speicher:
        zufall_paare_speicher[(n1, n2)] = s6.zufall_paare(n1, n2, 0, matrizen)
    zp = dict(zufall_paare_speicher[(n1, n2)])
    gl = s6.zufall_gleiche_konfiguration(x, y, permutationen)
    matrix = {r: {c: 0 for c in s6.ORDER} for r in s6.ORDER}
    for u, v in zip(x, y):
        matrix[u][v] += 1
    ws = matrix[s6.LABELS["m_ws"]]
    n_ws = sum(ws.values())
    return {"n_topics_phase1": n1, "n_topics_phase2": n2, "n_pairs": n,
            "expected_pairs_random_similarity": zp["expected_random_similarity"], "pairs_simulated_p2_5": zp["simulated_p2_5"],
            "pairs_simulated_p97_5": zp["simulated_p97_5"],
            "median_hybrid": zahl(mutual["hybrid"].median()) if n else None,
            "n_same": gl["observed"], "expected_same": gl["expected"], "same_p2_5": gl["p2_5"], "same_p97_5": gl["p97_5"],
            "p_same": gl["p_at_least_observed"], "changed_share": gl["changed_share_observed"],
            "changed_share_expected": gl["changed_share_expected"],
            "n_ws_pairs": n_ws, "ws_to_ws": ws[s6.LABELS["m_ws"]], "ws_to_emergent": ws[s6.LABELS["m_ec"]],
            "ws_to_trend": ws[s6.LABELS["m_trend"]], "ws_to_complement": ws[s6.LABELS["m_latent"]],
            "share_ws_stay": zahl(ws[s6.LABELS["m_ws"]] / n_ws) if n_ws else None,
            "share_ws_to_emergent": zahl(ws[s6.LABELS["m_ec"]] / n_ws) if n_ws else None,
            "matrix": matrix}


def selbsttest(R, q, mutual, z, s6):
    """Gibt die Rechnung mit der Zuordnung des Laufs dessen Paare und dessen Uebergangsmatrix wieder?"""
    soll = pd.read_csv(R / q.ausgabe / "topic_matches_mutual.csv")
    ist = set(zip(mutual["phase1_topic"].astype(int), mutual["phase2_topic"].astype(int)))
    paare_gleich = ist == set(zip(soll["phase1_topic"].astype(int), soll["phase2_topic"].astype(int)))
    hyb = soll.set_index(["phase1_topic", "phase2_topic"])["hybrid"]
    d = float(np.abs(mutual.set_index(["phase1_topic", "phase2_topic"])["hybrid"].reindex(hyb.index) - hyb).max()) if paare_gleich and len(soll) else (
        0.0 if paare_gleich else float("inf"))
    k = json.loads((R / q.ausgabe / "cross_phase_transitions.json").read_text(encoding="utf-8"))
    matrix_gleich = k["n_pairs"] == z["n_pairs"] and k["matrix"] == z["matrix"] and k["changed"] == z["n_pairs"] - z["n_same"]
    return {"pairs_equal": bool(paare_gleich), "max_difference_hybrid": None if d == float("inf") else d,
            "matrix_equal": bool(matrix_gleich), "passed": bool(paare_gleich and matrix_gleich and d <= 1e-9)}


def regel(haupt, laeufe):
    """Urteil nach der Leseregel fuer ein Paar: haupt sind die Kennzahlen des Laufs, laeufe die der Clusterungen."""
    gilt = haupt["n_topics_phase1"] >= URTEIL_AB and haupt["n_topics_phase2"] >= URTEIL_AB and len(laeufe) > 0
    noetig = int(math.ceil(ANTEIL * len(laeufe) - 1e-9))
    a = sum(1 for z in laeufe if z["ws_to_emergent"] >= 1 and z["ws_to_ws"] + z["ws_to_complement"] >= 1)
    b = sum(1 for z in laeufe if z["n_pairs"] > 0 and z["p_same"] <= P_GRENZE)
    r = {"applies": bool(gilt), "n_clusterings": len(laeufe), "needed": noetig,
         "a_may_but_need_not": {"n_clusterings_holding": a, "verdict": None},
         "b_same_more_often_than_chance": {"n_clusterings_holding": b, "verdict": None}}
    if gilt:
        r["a_may_but_need_not"]["verdict"] = GETRAGEN if a >= noetig else NICHT_GETRAGEN
        r["b_same_more_often_than_chance"]["verdict"] = GETRAGEN if b >= noetig else NICHT_GETRAGEN
    return r


def zusammenfassung(haupt, laeufe):
    """Median und Spanne ueber die Clusterungen, dazu die Lage des Laufs in der Spanne."""
    aus = {}
    for k in ("n_pairs", "n_same", "expected_same", "changed_share", "changed_share_expected", "n_ws_pairs", "ws_to_ws", "ws_to_emergent",
              "ws_to_trend", "ws_to_complement", "share_ws_stay", "share_ws_to_emergent", "median_hybrid", "n_topics_phase1",
              "n_topics_phase2", "expected_pairs_random_similarity"):
        w = np.array([z[k] for z in laeufe if z[k] is not None], dtype=float)
        if not len(w):
            aus[k] = None
            continue
        h = haupt[k]
        aus[k] = {"median": zahl(np.median(w)), "min": zahl(w.min()), "max": zahl(w.max()), "run": h,
                  "run_within_range": None if h is None else bool(w.min() - 1e-12 <= h <= w.max() + 1e-12)}
    aus["n_clusterings_pairs_above_expected"] = sum(1 for z in laeufe if z["n_pairs"] > z["expected_pairs_random_similarity"])
    aus["n_clusterings_pairs_above_simulated_range"] = sum(1 for z in laeufe if z["n_pairs"] > z["pairs_simulated_p97_5"])
    return aus


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--feld", required=True)
    ap.add_argument("--lauf", required=True, help="Laufkennung des Laufs von Schritt 2 mit der Analyse uebergaenge")
    ap.add_argument("--aus", required=True)
    ap.add_argument("--vergleich", default=None, help="Laufkennung der Analyse wiederkehr: gleiche Zahl der Topics je Startwert")
    ap.add_argument("--wurzel", default=None, help="Pipelineordner (Standard: Ordner dieses Skripts)")
    ap.add_argument("--tabelle", default=None, help="Phasentabelle (Standard: phasenschalter/phasen.json)")
    a = ap.parse_args(argv)
    if not re.fullmatch(LAUF_MUSTER, a.lauf) or (a.vergleich and not re.fullmatch(LAUF_MUSTER, a.vergleich)):
        raise Abbruch("--lauf und --vergleich sind Laufkennungen wie im V2.6-Protokoll, etwa U-20261223")
    wurzel = Path(a.wurzel).resolve() if a.wurzel else HIER
    sys.path.insert(0, str(HIER))
    sys.path.insert(0, str(HIER / "phasenschalter"))
    import phasen
    import config
    import step01b_cross_phase_matching as m1b
    import step06_cross_phase_transitions as s6
    F = phasen.lade(a.tabelle).feld(a.feld)
    if not F.paare:
        raise Abbruch(f"{F.name} hat nur eine Phase: keine Uebergaenge")
    R = wurzel / F.wurzel / F.variante
    alpha = m1b.DEFAULT_ALPHA
    matrizen = int(getattr(config, "UEBERGAENGE_ZUFALL_MATRIZEN", 2000))
    permutationen = int(getattr(config, "UEBERGAENGE_ZUFALL_PERMUTATIONEN", 10000))

    # ---- Clusterungen je Phase
    C, je_phase = {}, {}
    for ph in F.phasen:
        ordner = R / "v26" / a.lauf / ph.p / "sensitivitaet" / "uebergaenge"
        dateien = sorted(ordner.glob("clusterung_*.npz")) if ordner.is_dir() else []
        if not (ordner / "clusterung_lauf.npz").is_file():
            raise Abbruch(f"{F.name}, Phase {ph.nr}: Kennwerte fehlen ({ordner.relative_to(wurzel)}); die Analyse uebergaenge im Lauf "
                          f"{a.lauf} rechnen (schritt2_18.py alles --sensitivitaet --sens-nur uebergaenge)")
        C[ph.nr] = {f.stem[len("clusterung_"):]: lies_clusterung(f) for f in dateien}
        je_phase[ph.nr] = sorted((k for k in C[ph.nr] if k != "lauf"), key=int)
    startwerte = je_phase[F.phasen[0].nr]
    if not startwerte or any(je_phase[ph.nr] != startwerte for ph in F.phasen):
        raise Abbruch("Die Phasen haben nicht dieselben Startwerte: " + json.dumps(je_phase))
    print(f"Uebergaenge ueber {len(startwerte)} Clusterungen, Feld {F.name}, Lauf {a.lauf}")

    # ---- gleiche Clusterungen wie im Lauf der Analyse wiederkehr?
    vergleich = None
    if a.vergleich:
        vergleich = {}
        for ph in F.phasen:
            p = R / "v26" / a.vergleich / ph.p / "sensitivitaet" / "sensitivity_topic_recurrence_runs.csv"
            if not p.is_file():
                raise Abbruch(f"{F.name}, Phase {ph.nr}: {p.relative_to(wurzel)} fehlt")
            t = pd.read_csv(p)
            soll = {str(int(s)): int(n) for s, n in zip(t["seed"], t["n_topics"])}
            ist = {s: int(len(C[ph.nr][s]["topics"])) for s in startwerte}
            vergleich[str(ph.nr)] = bool(soll == ist)
            if soll != ist:
                anders = sorted(set(soll) ^ set(ist)) or [s for s in ist if soll.get(s) != ist[s]]
                raise Abbruch(f"{F.name}, Phase {ph.nr}: andere Clusterungen als im Lauf {a.vergleich} (Startwerte {', '.join(anders[:5])}); "
                              "nichts gezaehlt")
        print(f"  Zahl der Topics je Startwert wie im Lauf {a.vergleich}: in allen {len(F.phasen)} Phasen")

    # ---- Selbsttest und Zaehlung je Paar
    speicher, erg_paare, zeilen, tests = {}, [], [], {}
    for q in F.paare:
        pa, pb = F.phase(q.von), F.phase(q.nach)
        m0 = paare(C[q.von]["lauf"], C[q.nach]["lauf"], alpha, m1b)
        haupt = zaehle(C[q.von]["lauf"], C[q.nach]["lauf"], m0, s6, matrizen, permutationen, speicher)
        tests[f"{q.von}{q.nach}"] = selbsttest(R, q, m0, haupt, s6)
    gescheitert = [k for k, t in tests.items() if not t["passed"]]
    if gescheitert:
        raise Abbruch(f"Selbsttest gescheitert fuer Paar {', '.join(gescheitert)}: Die Rechnung gibt die Paare oder die Uebergangsmatrix "
                      f"des Laufs nicht wieder ({json.dumps({k: tests[k] for k in gescheitert})}); nichts gezaehlt")
    print(f"  Selbsttest: Paare und Uebergangsmatrix des Laufs wiedergegeben, {len(tests)} von {len(tests)} Paaren")
    for q in F.paare:
        pa, pb = F.phase(q.von), F.phase(q.nach)
        m0 = paare(C[q.von]["lauf"], C[q.nach]["lauf"], alpha, m1b)
        haupt = zaehle(C[q.von]["lauf"], C[q.nach]["lauf"], m0, s6, matrizen, permutationen, speicher)
        laeufe = []
        for s in startwerte:
            m = paare(C[q.von][s], C[q.nach][s], alpha, m1b)
            z = zaehle(C[q.von][s], C[q.nach][s], m, s6, matrizen, permutationen, speicher)
            z["seed"] = int(s)
            laeufe.append(z)
        r = regel(haupt, laeufe)
        zs = zusammenfassung(haupt, laeufe)
        erg_paare.append({"from": q.von, "to": q.nach, "years_from": [pa.jahr_min, pa.jahr_max], "years_to": [pb.jahr_min, pb.jahr_max],
                          "run": haupt, "self_test": tests[f"{q.von}{q.nach}"], "clusterings": laeufe, "summary": zs, "rule": r})
        for name, z in [("run", haupt)] + [(str(z_["seed"]), z_) for z_ in laeufe]:
            zeilen.append({"field": F.name, "pair": f"{q.von}-{q.nach}", "clustering": name,
                           **{k: v for k, v in z.items() if k not in ("matrix", "seed")}})
        sp = zs["n_same"]
        text = (f"  Paar {q.von} nach {q.nach} ({pa.jahr_min}-{pa.jahr_max} nach {pb.jahr_min}-{pb.jahr_max}): im Lauf {haupt['n_pairs']} Paare, "
                f"{haupt['n_same']} mit gleicher Konfiguration (erwartet {haupt['expected_same']:.1f}); ueber die Clusterungen "
                f"{sp['min']:.0f} bis {sp['max']:.0f} (Median {sp['median']:.0f}); p hoechstens {P_GRENZE} in "
                f"{r['b_same_more_often_than_chance']['n_clusterings_holding']} von {len(laeufe)}; Weak Signal mit Partner Emergent und mit "
                f"Partner Weak Signal oder Complement in {r['a_may_but_need_not']['n_clusterings_holding']} von {len(laeufe)}")
        if r["applies"]:
            text += (f"; Urteil (a) {r['a_may_but_need_not']['verdict']}, (b) {r['b_same_more_often_than_chance']['verdict']}")
        else:
            text += "; nur beschrieben"
        print(text)
    erg = {"field": F.name, "run": a.lauf, "compared_run": a.vergleich, "same_clusterings_as_compared_run": vergleich,
           "seeds": [int(s) for s in startwerte], "alpha": alpha, "verdict_from_topics": URTEIL_AB, "share_needed": ANTEIL,
           "p_limit": P_GRENZE, "n_random_matrices": matrizen, "n_permutations": permutationen,
           "p_rule": "(1 + count) / (1 + draws)", "pairs": erg_paare}
    aus = Path(a.aus)
    aus.mkdir(parents=True, exist_ok=True)
    (aus / f"uebergaenge_clusterungen_{F.name}.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    pd.DataFrame(zeilen).to_csv(aus / f"uebergaenge_clusterungen_{F.name}.csv", index=False)
    print(f"geschrieben: uebergaenge_clusterungen_{F.name}.json und .csv in {aus}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
