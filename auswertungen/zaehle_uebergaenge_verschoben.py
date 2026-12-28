#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Zaehlung V-20261228: Halten die Aussagen zu den Uebergaengen (Abschnitt 4.4, RQ3), wenn alle Phasengrenzen von QC ein Jahr
frueher oder spaeter liegen? Kein neuer Lauf: gezaehlt wird aus den Dateien des Laufs G-20261223, der Hauptlauf H-20261222
dient als Selbsttest.

Gelesen werden je Fassung nur:
  output_phase3/signal_memberships.csv, output_phase4/signal_memberships.csv   Zugehoerigkeiten je Topic (staerkste Konfiguration)
  output_cross_phase_34/topic_matches_mutual.csv                              gegenseitig beste Paare; NUR die zwei Spalten mit den
                                                                              Nummern der Topics, der Rest jeder Zeile wird verworfen
  Grenzverschiebung_G-20261223/ergebnisse/grenzverschiebung_quantum_topics.csv   Gegenstuecke der zwei Topics zum Laborgeraet
Ausgegeben werden nur Zahlen. Braucht nur die Standardbibliothek.

Leseregel (im V2.6-Protokoll vor dem Blick auf die Werte festgelegt):
  A  Auf Weak Signals folgen haeufiger Weak Signals als bei zufaelliger Paarung: beobachtet / erwartet > 1 in beiden Richtungen und
     p <= 0,05 in mindestens einer.
  B  Emergent folgt in keiner Richtung nachweisbar haeufiger als bei zufaelliger Paarung (p > 0,05 in beiden).
  V  Ueber beide Richtungen zusammen (Summe beobachtet durch Summe erwartet) ist das Verhaeltnis fuer Weak Signal groesser als fuer Emergent.
  C  Verbundene Topics behalten ihre Konfiguration haeufiger als bei zufaelliger Paarung: beobachtet > erwartet in beiden Richtungen und
     p <= 0,05 in mindestens einer.
  D  Emergent-Topics der spaeteren Phase haben in beiden Richtungen seltener einen Partner in der frueheren als die uebrigen Topics.
Alle p-Werte sind einseitig und exakt (alle Zuordnungen der Partner gleich wahrscheinlich).
Urteil: gestuetzt, wenn A, B, V, C und D gelten. Teilweise gestuetzt, wenn B, C und D gelten und das Verhaeltnis aus A in beiden Richtungen
ueber 1 liegt, p <= 0,05 in A oder V aber fehlt. Sonst nicht gestuetzt. Geeicht an bekannten Zahlen (eichung_leseregel.py).

Aufruf:
  python3 -I -B zaehle_uebergaenge_verschoben.py --wurzel <Pipelineordner> --topics <grenzverschiebung_quantum_topics.csv>
          --clusterungen <uebergaenge_clusterungen_quantum.json> --aus <Ordner> [--nur-selbsttest]
"""
import argparse, csv, json, math, os, sys
from fractions import Fraction

SPALTEN = ["m_ws", "m_trend", "m_ec", "m_latent"]                      # Reihenfolge wie in der Pipeline (bei Gleichstand gilt die erste)
NAME = {"m_ws": "Weak Signal", "m_ec": "Emergent", "m_trend": "Trend", "m_latent": "Complement"}
K = ["Weak Signal", "Emergent", "Trend", "Complement"]; P_GRENZE = 0.05
HAUPT = "output_lauf_H-20261222_quantum"; FASSUNG = [("ein Jahr frueher", "quantum_frueher", (2007, 2016), (2017, 2026)), ("ein Jahr spaeter", "quantum_spaeter", (2009, 2018), (2019, 2026))]
# Zahlen des Hauptlaufs, wie sie im Paper und im Supplement stehen (Tabellen S28 bis S30): der Selbsttest muss sie genau treffen
SOLL = {"n1": 146, "n2": 271, "paare": 104, "gleich": 44, "matrix": [[10, 5, 7, 12], [2, 5, 7, 11], [3, 1, 14, 4], [3, 2, 3, 15]], "erwartet_gleich": 24.9,
        "erwartet_ws": [5.9, 4.3, 10.1, 13.7], "p_treue": [0.025, 0.168, 0.0, 0.006], "ohne": {"p": 0.044, "n": 33, "k": 9, "e": 5.4}, "vor_em": (13, 76), "vor_rest": (91, 195)}


class Abbruch(SystemExit):
    pass


def nr(x):
    v = float(x); assert v == int(v); return int(v)


def konfiguration(pfad):
    """Staerkste Konfiguration je Topic."""
    with open(pfad, encoding="utf-8", newline="") as f:
        r = csv.reader(f); kopf = next(r); it = kopf.index("topic"); i = [kopf.index(s) for s in SPALTEN]; d = {}
        for z in r:
            t = nr(z[it]); w = [float(z[j]) for j in i]
            if t in d or any(x != x for x in w): raise Abbruch("Zugehoerigkeiten: Topic doppelt oder Wert fehlt")
            d[t] = NAME[SPALTEN[w.index(max(w))]]
    return d


def paare(pfad):
    """Nur die zwei Nummern je Paar; alle uebrigen Spalten werden nicht aufgehoben."""
    with open(pfad, encoding="utf-8", newline="") as f:
        r = csv.reader(f); kopf = next(r); a, b = kopf.index("phase1_topic"), kopf.index("phase2_topic"); aus = [(nr(z[a]), nr(z[b])) for z in r]
    if len({x for x, _ in aus}) != len(aus) or len({y for _, y in aus}) != len(aus): raise Abbruch("Paare: ein Topic steht in zwei Paaren")
    return aus


def p_mindestens(N, k, n, c):
    """P(X >= c) bei n Zuegen aus N, davon k mit dem Merkmal (hypergeometrisch, exakt)."""
    return float(Fraction(sum(math.comb(k, x) * math.comb(N - k, n - x) for x in range(max(c, 0), min(k, n) + 1)), math.comb(N, n))) if N else None


def p_hoechstens(N, k, n, c):
    return float(Fraction(sum(math.comb(k, x) * math.comb(N - k, n - x) for x in range(0, min(c, k, n) + 1)), math.comb(N, n))) if N else None


def p_gleich(M):
    """P(mindestens so viele Paare mit gleicher Konfiguration) bei zufaelliger Paarung mit denselben Randsummen, exakt ueber die Binomialmomente."""
    r = [sum(z) for z in M]; c = [sum(M[i][j] for i in range(4)) for j in range(4)]; n = sum(r); beob = sum(M[i][i] for i in range(4)); poly = [Fraction(1)]
    for i in range(4):
        q = [Fraction(math.comb(r[i], j) * math.comb(c[i], j) * math.factorial(j)) for j in range(min(r[i], c[i]) + 1)]; neu = [Fraction(0)] * (len(poly) + len(q) - 1)
        for a, x in enumerate(poly):
            for b, y in enumerate(q): neu[a + b] += x * y
        poly = neu
    S = [x * math.factorial(n - j) / math.factorial(n) for j, x in enumerate(poly)]                         # S[j] = Erwartung von (Zahl gleicher Paare ueber j)
    P = [sum((-1) ** (j - k) * math.comb(j, k) * S[j] for j in range(k, len(S))) for k in range(len(S))]; assert sum(P) == 1 and min(P) >= 0
    return float(sum(P[beob:]))


def werte(d1, d2, pp, ohne=None):
    """Alle Kennzahlen eines Paars von Phasen. ohne: ein Paar, das nicht mitzaehlt."""
    pp = [x for x in pp if x != ohne]; fehlt = [x for x in pp if x[0] not in d1 or x[1] not in d2]
    if fehlt: raise Abbruch("Paare: %d nennen ein Topic ohne Zugehoerigkeit" % len(fehlt))
    M = [[sum(1 for a, b in pp if d1[a] == x and d2[b] == y) for y in K] for x in K]; n = len(pp); r = [sum(z) for z in M]; c = [sum(M[i][j] for i in range(4)) for j in range(4)]
    e = {"topics_frueher": len(d1), "topics_spaeter": len(d2), "paare": n, "anteil_mit_partner": 100 * n / len(d1), "matrix": M, "zeilen": r, "spalten": c}
    e["gleich"] = sum(M[i][i] for i in range(4)); e["gleich_erwartet"] = sum(r[i] * c[i] for i in range(4)) / n; e["gleich_prozent"] = 100 * e["gleich"] / n; e["gleich_erwartet_prozent"] = 100 * e["gleich_erwartet"] / n; e["gleich_p"] = p_gleich(M)
    e["ws"] = {K[j]: {"beobachtet": M[0][j], "erwartet": r[0] * c[j] / n, "prozent": 100 * M[0][j] / r[0], "erwartet_prozent": 100 * c[j] / n, "verhaeltnis": M[0][j] / (r[0] * c[j] / n) if c[j] else None, "p_mehr": p_mindestens(n, c[j], r[0], M[0][j]), "p_weniger": p_hoechstens(n, c[j], r[0], M[0][j])} for j in range(4)}
    e["treue"] = {K[i]: {"verbunden": r[i], "beobachtet": M[i][i], "erwartet": r[i] * c[i] / n, "verhaeltnis": M[i][i] / (r[i] * c[i] / n) if r[i] * c[i] else None, "p": p_mindestens(n, c[i], r[i], M[i][i])} for i in range(4)}
    nk = {k: sum(1 for v in d2.values() if v == k) for k in K}; em, rest = nk["Emergent"], len(d2) - nk["Emergent"]
    e["vorlaeufer"] = {"emergent": c[1], "emergent_topics": em, "emergent_prozent": 100 * c[1] / em if em else None, "uebrige": n - c[1], "uebrige_topics": rest, "uebrige_prozent": 100 * (n - c[1]) / rest, "p_weniger": p_hoechstens(len(d2), em, n, c[1])}
    andere = n - r[0]; e["emergent_partner_uebrige"] = {"verbunden": andere, "beobachtet": c[1] - M[0][1], "prozent": 100 * (c[1] - M[0][1]) / andere if andere else None}
    return e


def leseregel(e):
    """Je Richtung: was fuer sich allein feststeht."""
    a, b, v = e["ws"]["Weak Signal"], e["ws"]["Emergent"], e["vorlaeufer"]
    return {"A_ueber_1": a["beobachtet"] > a["erwartet"], "A_p": a["p_mehr"] <= P_GRENZE, "B": b["p_mehr"] > P_GRENZE, "C_ueber_erwartet": e["gleich"] > e["gleich_erwartet"], "C_p": e["gleich_p"] <= P_GRENZE, "D": v["emergent_prozent"] is not None and v["emergent_prozent"] < v["uebrige_prozent"]}


def urteil(faelle, regeln):
    """Beide Richtungen zusammen nach der Leseregel."""
    v = [sum(e["ws"][k]["beobachtet"] for e in faelle) / sum(e["ws"][k]["erwartet"] for e in faelle) for k in ("Weak Signal", "Emergent")]
    g = {"A": all(r["A_ueber_1"] for r in regeln) and any(r["A_p"] for r in regeln), "B": all(r["B"] for r in regeln), "V": v[0] > v[1], "C": all(r["C_ueber_erwartet"] for r in regeln) and any(r["C_p"] for r in regeln), "D": all(r["D"] for r in regeln)}
    if all(g.values()): u = "gestuetzt"
    elif g["B"] and g["C"] and g["D"] and all(r["A_ueber_1"] for r in regeln): u = "teilweise gestuetzt"
    else: u = "nicht gestuetzt"
    return u, g, {"verhaeltnis_ws_zusammen": v[0], "verhaeltnis_em_zusammen": v[1]}


def selbsttest(e, o, clus):
    f = []; p = lambda n, b: None if b else f.append(n); r = lambda x, k: round(x + 1e-12, k)
    p("Topics", (e["topics_frueher"], e["topics_spaeter"]) == (SOLL["n1"], SOLL["n2"])); p("Paare", e["paare"] == SOLL["paare"]); p("Matrix", e["matrix"] == SOLL["matrix"]); p("gleich", e["gleich"] == SOLL["gleich"]); p("erwartet gleich", r(e["gleich_erwartet"], 1) == SOLL["erwartet_gleich"]); p("p gleich", e["gleich_p"] < 0.001)
    p("erwartete Partner", all(abs(e["ws"][k]["erwartet"] - x) <= 0.051 for k, x in zip(K, SOLL["erwartet_ws"]))); p("p der Treue", all(abs(e["treue"][k]["p"] - x) <= 0.00051 for k, x in zip(K, SOLL["p_treue"])))
    p("Vorlaeufer", (e["vorlaeufer"]["emergent"], e["vorlaeufer"]["emergent_topics"]) == SOLL["vor_em"] and (e["vorlaeufer"]["uebrige"], e["vorlaeufer"]["uebrige_topics"]) == SOLL["vor_rest"])
    t = o["treue"]["Weak Signal"]; p("ohne das Laborgeraet", (t["verbunden"], t["beobachtet"]) == (SOLL["ohne"]["n"], SOLL["ohne"]["k"]) and abs(t["p"] - SOLL["ohne"]["p"]) <= 0.00051 and r(t["erwartet"], 1) == SOLL["ohne"]["e"])
    # exakte p-Werte gegen die gezogenen der 20 Clusterungen (je 10.000 Ziehungen)
    ab = 0
    for c in clus:
        M = [[c["matrix"][x][y] for y in ("WS", "Emergent", "Trend", "Complement")] for x in ("WS", "Emergent", "Trend", "Complement")]; q = p_gleich(M); s = math.sqrt(max(q * (1 - q), 1e-9) / 10000); ab += abs(q - c["p_same"]) > 4.5 * s + 2e-4
    p("exakt gegen gezogen (%d Abweichungen)" % ab, len(clus) == 20 and ab == 0); return f


def spannen(clus):
    N = ("WS", "Emergent", "Trend", "Complement"); a = {"verhaeltnis_ws": [], "verhaeltnis_em": [], "ws_prozent": [], "em_prozent": [], "gleich_prozent": []}
    for c in clus:
        M = [[c["matrix"][x][y] for y in N] for x in N]; n = sum(map(sum, M)); r = sum(M[0]); s = [sum(M[i][j] for i in range(4)) for j in range(4)]
        a["verhaeltnis_ws"].append(M[0][0] / (r * s[0] / n)); a["verhaeltnis_em"].append(M[0][1] / (r * s[1] / n) if s[1] else 0.0); a["ws_prozent"].append(100 * M[0][0] / r); a["em_prozent"].append(100 * M[0][1] / r); a["gleich_prozent"].append(100 * sum(M[i][i] for i in range(4)) / n)
    return {k: (min(v), sorted(v)[9] / 2 + sorted(v)[10] / 2, max(v)) for k, v in a.items()}


def zeige(n, e, g=None):
    w = e["ws"]; v = e["vorlaeufer"]; print("== " + n); print("   Topics %d und %d, Paare %d (%.0f %% der frueheren Topics)" % (e["topics_frueher"], e["topics_spaeter"], e["paare"], e["anteil_mit_partner"]))
    print("   gleiche Konfiguration: %d von %d (%.1f %%), erwartet %.1f (%.1f %%), p = %.4f" % (e["gleich"], e["paare"], e["gleich_prozent"], e["gleich_erwartet"], e["gleich_erwartet_prozent"], e["gleich_p"]))
    print("   Weak Signals mit Partner: %d" % e["zeilen"][0]); [print("      %-11s %2d (%.1f %%), erwartet %.1f (%.1f %%), Verhaeltnis %s, p mehr %.3f, p weniger %.3f" % (k, w[k]["beobachtet"], w[k]["prozent"], w[k]["erwartet"], w[k]["erwartet_prozent"], "%.2f" % w[k]["verhaeltnis"] if w[k]["verhaeltnis"] is not None else "--", w[k]["p_mehr"], w[k]["p_weniger"])) for k in K]
    print("   Treue: " + "; ".join("%s %d von %d, Verhaeltnis %s, p %.3f" % (k, t["beobachtet"], t["verbunden"], "%.2f" % t["verhaeltnis"] if t["verhaeltnis"] is not None else "--", t["p"]) for k, t in e["treue"].items()))
    print("   Vorlaeufer: Emergent %d von %d (%.1f %%), uebrige %d von %d (%.1f %%), p %.4f | Emergent-Partner der uebrigen verbundenen Topics: %d von %d (%.1f %%)" % (v["emergent"], v["emergent_topics"], v["emergent_prozent"], v["uebrige"], v["uebrige_topics"], v["uebrige_prozent"], v["p_weniger"], e["emergent_partner_uebrige"]["beobachtet"], e["emergent_partner_uebrige"]["verbunden"], e["emergent_partner_uebrige"]["prozent"]))
    if g: print("   Leseregel: " + ", ".join("%s %s" % (k, "ja" if x else "NEIN") for k, x in g.items()))


def laborgeraet(pfad, feld):
    """Nummern der Gegenstuecke von T0 (Phase 3) und T0 (Phase 4) des Hauptlaufs in der verschobenen Fassung, mit Ueberlappung."""
    aus = {}
    with open(pfad, encoding="utf-8", newline="") as f:
        r = csv.reader(f); k = next(r); i = {s: k.index(s) for s in ("shifted_field", "phase", "topic", "best_jaccard", "matched_topic")}
        for z in r:
            if z[i["shifted_field"]] == feld and nr(z[i["topic"]]) == 0 and nr(z[i["phase"]]) in (3, 4): aus[nr(z[i["phase"]])] = (nr(z[i["matched_topic"]]), float(z[i["best_jaccard"]]))
    if set(aus) != {3, 4}: raise Abbruch("Gegenstuecke zum Laborgeraet nicht gefunden: " + feld)
    return aus


def main(argv=None):
    ap = argparse.ArgumentParser(); [ap.add_argument(x, required=True) for x in ("--wurzel", "--topics", "--clusterungen", "--aus")]; ap.add_argument("--nur-selbsttest", action="store_true"); a = ap.parse_args(argv)
    with open(a.clusterungen, encoding="utf-8") as f: P = json.load(f)["pairs"]
    clus = [p for p in P if (p["from"], p["to"]) == (3, 4)][0]["clusterings"]
    def lade(o):
        d = os.path.join(a.wurzel, o, "prior"); return konfiguration(os.path.join(d, "output_phase3", "signal_memberships.csv")), konfiguration(os.path.join(d, "output_phase4", "signal_memberships.csv")), paare(os.path.join(d, "output_cross_phase_34", "topic_matches_mutual.csv"))
    d1, d2, pp = lade(HAUPT)
    if (0, 0) not in pp: raise Abbruch("Hauptlauf: das Paar der Topics zum Laborgeraet fehlt")
    h, ho = werte(d1, d2, pp), werte(d1, d2, pp, (0, 0)); f = selbsttest(h, ho, clus); print("Selbsttest am Hauptlauf:", "bestanden" if not f else "GESCHEITERT: " + "; ".join(f))
    if f: raise Abbruch(1)
    s = spannen(clus); zeige("Hauptlauf (2008 bis 2017 nach 2018 bis 2026)", h); print("   Spannen der 20 Clusterungen (kleinster Wert, Median, groesster): " + "; ".join("%s %.2f, %.2f, %.2f" % (k, *x) for k, x in s.items()))
    if a.nur_selbsttest: return 0
    aus = {"zaehlung": "V-20261228", "hauptlauf": h, "hauptlauf_ohne_laborgeraet": ho, "spannen_der_clusterungen": s, "fassungen": {}}; regeln, faelle = [], []
    for n, feld, j1, j2 in FASSUNG:
        d1, d2, pp = lade("output_lauf_G-20261223_" + feld); e = werte(d1, d2, pp); g = leseregel(e); regeln.append(g); faelle.append(e); zeige("%s (%d bis %d nach %d bis %d)" % (n, *j1, *j2), e, g)
        w = {"verhaeltnis_ws": e["ws"]["Weak Signal"]["verhaeltnis"], "verhaeltnis_em": e["ws"]["Emergent"]["verhaeltnis"], "ws_prozent": e["ws"]["Weak Signal"]["prozent"], "em_prozent": e["ws"]["Emergent"]["prozent"], "gleich_prozent": e["gleich_prozent"]}
        lage = {k: "darunter" if x is None or x < s[k][0] else "darueber" if x > s[k][2] else "darin" for k, x in w.items()}; print("   gegen die Spannen der Clusterungen: " + ", ".join("%s %s" % x for x in lage.items()))
        L = laborgeraet(a.topics, feld); q = (L[3][0], L[4][0]); o = werte(d1, d2, pp, q) if q in pp else None
        print("   Laborgeraet: Gegenstuecke T%d (Ueberlappung %.2f) und T%d (%.2f), %s" % (*L[3], *L[4], "ein Paar" if o else "kein Paar")); 
        if o: t = o["treue"]["Weak Signal"]; b = o["ws"]["Emergent"]; print("   ohne dieses Paar: Weak Signal %d von %d, erwartet %.1f, Verhaeltnis %.2f, p %.3f; Emergent-Partner %d, erwartet %.1f, p %.3f" % (t["beobachtet"], t["verbunden"], t["erwartet"], t["verhaeltnis"], t["p"], b["beobachtet"], b["erwartet"], b["p_mehr"]))
        aus["fassungen"][feld] = {"werte": e, "leseregel": g, "gegen_die_clusterungen": lage, "laborgeraet": {"phase3": L[3], "phase4": L[4], "ist_paar": o is not None}, "ohne_laborgeraet": o}
    aus["urteil"], aus["regel"], aus["zusammen"] = urteil(faelle, regeln); print("== beide Richtungen zusammen: Verhaeltnis Weak Signal %.2f, Emergent %.2f | " % tuple(aus["zusammen"].values()) + ", ".join("%s %s" % (k, "ja" if x else "NEIN") for k, x in aus["regel"].items())); print("URTEIL nach der Leseregel:", aus["urteil"])
    os.makedirs(a.aus, exist_ok=True); z = os.path.join(a.aus, "uebergaenge_verschobene_grenzen.json")
    with open(z, "w", encoding="utf-8", newline="\n") as f: json.dump(aus, f, ensure_ascii=False, indent=1); f.write("\n")
    print("geschrieben:", os.path.basename(z)); return 0


if __name__ == "__main__":
    sys.exit(main())
