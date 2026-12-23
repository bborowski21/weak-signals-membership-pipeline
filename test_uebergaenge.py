#!/usr/bin/env python3
"""Test zu den Uebergaengen gegen den Zufall (step06, Pruefbericht vom 21.12.2026, Nr. 28) und zu uebergaenge_clusterungen.py
(Uebergaenge ueber mehrere Clusterungen, Rechnung R2): synthetisch, liest keine Daten des Projekts.

  U1  erwartete_paare: n1 n2 / (n1 + n2 - 1); gezogene Matrizen treffen den Wert; zaehle_gegenseitig_beste wie eine
      Nachrechnung mit Schleifen.
  U2  zufall_paare und zufall_gleiche_konfiguration: p = (1 + Zahl) / (1 + Ziehungen); die zufaellige Paarung gibt Erwartung
      und Spanne der Auswertung des Laufs H-20261222 wieder (woertliche Nachrechnung), haengt nicht an der Reihenfolge der
      Paare und trifft die Erwartung aus den Randsummen.
  U3  step06 nach beiden Regeln: bisherige Ausgaben Byte fuer Byte gleich; die neue Datei nur nach der neuen Regel, ihre
      Zahlen wie die Funktionen.
  U4  uebergaenge_clusterungen.py auf einem erfundenen Feld mit drei Phasen: Der Selbsttest gibt die Paare von step01b und die
      Matrix von step06 wieder; je Clusterung und Paar alle Zahlen wie eine zweite Rechnung ohne pandas; Zusammenfassung;
      Kennwerte ueberstehen Schreiben und Lesen.
  U5  Leseregel: 18 von 20 noetig; Urteil nur, wenn beide Phasen im Lauf mindestens URTEIL_AB Topics haben.
  U6  Abbrueche ohne Ausgabe: Kennwerte fehlen, Phasen mit verschiedenen Startwerten, Selbsttest gescheitert, andere
      Clusterungen als im Vergleichslauf, Feld mit einer Phase, falsche Laufkennung.
  U7  Aufruf als eigener Prozess mit -I -B; keine Begriffe in Ausgaben und Konsole.

Aufruf (im Pipelineordner, braucht numpy, pandas, scipy, scikit-learn):  python3 -I -B test_uebergaenge.py
"""
import contextlib
import io
import json
import pickle
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []
K = ["m_ws", "m_trend", "m_ec", "m_latent"]
LAUF, VGL = "U-20990101", "C-20990101"


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def still(fn, *a, **k):
    puffer = io.StringIO()
    with contextlib.redirect_stdout(puffer):
        r = fn(*a, **k)
    return r, puffer.getvalue()


def zufall_auswertung(m, n=10000):
    """vergleich.zufall aus der Auswertung des Laufs H-20261222, woertlich (ohne die Rundung der Ausgabe)."""
    a = np.concatenate([[i] * int(sum(z_.values())) for i, z_ in enumerate(m.values())])
    b = np.concatenate([[j] * int(w) for z_ in m.values() for j, w in enumerate(z_.values())])
    rng = np.random.default_rng(20261222)
    gleich = int((a == b).sum())
    zug = np.array([(a == rng.permutation(b)).sum() for _ in range(n)])
    return {"gleich": gleich, "erwartet": float(zug.mean()), "bereich": [float(np.percentile(zug, 2.5)), float(np.percentile(zug, 97.5))], "p": float((zug >= gleich).mean())}


# ---------------------------------------------------------------- erfundene Welt fuer U4 bis U7

def feld(name, phasen):
    return {"beschreibung": name, "synthetisch": True, "wurzel": f"aus_{name}", "variante": "prior",
            "jahre_feld": {"y_min": phasen[0][0], "y_max": phasen[-1][1], "y_cutoff": phasen[-1][1], "current_year": phasen[-1][1]},
            "kati": {"art": "je_feld", "ordner": "k", "tag": "k", "refs": "r.csv"},
            "phasen": [{"nr": i + 1, "jahre": [a, b], "daten_roh": f"roh{i + 1}.csv", "daten_bereinigt": f"rein{i + 1}.csv",
                        "ausgabe": f"output_phase{i + 1}", "v26": {"neu_ab": min(a + 3, b), "kohorte_ab": max(a, b - 4)}}
                       for i, (a, b) in enumerate(phasen)],
            "paare": [{"von": i, "nach": i + 1, "ausgabe": f"output_cross_phase_{i}{i + 1}"} for i in range(1, len(phasen))]}


TABELLE = {"version": 1, "felder": {"u": feld("u", [(2001, 2005), (2006, 2010), (2011, 2015)]), "e": feld("e", [(2001, 2010)])}}
GEHEIM = [f"geheimwort{i:03d}" for i in range(400)]


def clusterung(rng, mitten, woerter, n_topics, stoerung):
    """Eine erfundene Clusterung: Topics um Mitten im Raum der Einbettungen, Begriffe aus dem Wortschatz der Mitte, eine
    staerkste Konfiguration je Topic. stoerung verschiebt Zentroide und tauscht Begriffe."""
    wahl = rng.choice(len(mitten), size=n_topics, replace=False)
    z = mitten[wahl] + rng.normal(scale=stoerung, size=(n_topics, mitten.shape[1]))
    begriffe = []
    for w in wahl:
        eigen = list(woerter[w])
        tausch = rng.random(len(eigen)) < stoerung
        begriffe.append([GEHEIM[rng.integers(300, 400)] if t else x for x, t in zip(eigen, tausch)])
    memb = rng.random((n_topics, 4)) * 0.5
    memb[np.arange(n_topics), wahl % 4] += 0.5 * (rng.random(n_topics) > stoerung)      # Konfiguration haengt an der Mitte
    m = pd.DataFrame(memb, index=pd.Index(range(n_topics), name="topic"), columns=K)
    o = np.sort(memb, axis=1)
    m["margin"] = o[:, -1] - o[:, -2]
    return {"topics": np.arange(n_topics), "begriffe": begriffe, "zentroide": z, "n": rng.integers(25, 90, size=n_topics)}, m


def welt(w, s5, n_seeds=4, topics=(55, 70, 60)):
    """Feld u mit drei Phasen: Ergebnisordner des Laufs (Begriffe, Einbettungen, Zugehoerigkeiten), Kennwerte je Clusterung
    und die Tabelle des Vergleichslaufs. Die Ausgaben von step01b und step06 entstehen mit den echten Skripten."""
    import step01b_cross_phase_matching as m1b
    import step06_cross_phase_transitions as s6
    w = Path(w)
    w.mkdir(parents=True)
    (w / "phasen.json").write_text(json.dumps(TABELLE), encoding="utf-8")
    rng = np.random.default_rng(42)
    mitten = rng.normal(size=(90, 24))
    woerter = [[GEHEIM[j] for j in rng.choice(300, size=15, replace=False)] for _ in range(90)]
    R = w / "aus_u" / "prior"
    alle = {}
    for nr, n_t in zip((1, 2, 3), topics):
        o = R / f"output_phase{nr}"
        o.mkdir(parents=True)
        werte, memb = clusterung(rng, mitten, woerter, n_t, 0.15)
        # Dokumente, deren Mittel je Topic der Zentroid sein soll: step01b rechnet ihn aus model_results.pkl
        labels, emb = [], []
        for t in range(n_t):
            k = int(werte["n"][t])
            e = rng.normal(scale=0.3, size=(k, 24)).astype(np.float32)
            labels += [t] * k
            emb.append(e + werte["zentroide"][t].astype(np.float32))
        labels += [-1] * 40
        emb.append(rng.normal(size=(40, 24)).astype(np.float32))
        labels, emb = np.array(labels), np.vstack(emb)
        werte["zentroide"] = np.vstack([emb[labels == t].mean(axis=0) for t in range(n_t)]).astype(np.float64)
        with open(o / "model_results.pkl", "wb") as f:
            pickle.dump({"labels": labels, "embeddings_sbert": emb, "embeddings_reduced": emb[:, :5]}, f)
        pd.DataFrame([{"topic": t, "keyword": x, "score": 1.0 - 0.01 * i} for t in range(n_t) for i, x in enumerate(werte["begriffe"][t])]
                     ).to_csv(o / "topic_keywords.csv", index=False)
        memb.reset_index().to_csv(o / "signal_memberships.csv", index=False)
        d = R / "v26" / LAUF / f"phase{nr}" / "sensitivitaet" / "uebergaenge"
        d.mkdir(parents=True)
        s5._digest_schreiben(d / "clusterung_lauf.npz", werte, memb, 15)
        alle[(nr, "lauf")] = (werte, memb)
        zeilen = []
        for s in range(101, 101 + n_seeds):
            g = np.random.default_rng([nr, s])
            ws, ms = clusterung(g, mitten, woerter, n_t + int(g.integers(-6, 7)), 0.25)
            s5._digest_schreiben(d / f"clusterung_{s}.npz", ws, ms, 15)
            alle[(nr, str(s))] = (ws, ms)
            zeilen.append({"seed": s, "n_topics": len(ws["topics"])})
        v = R / "v26" / VGL / f"phase{nr}" / "sensitivitaet"
        v.mkdir(parents=True)
        pd.DataFrame(zeilen).to_csv(v / "sensitivity_topic_recurrence_runs.csv", index=False)
    for a, b in ((1, 2), (2, 3)):
        k = R / f"output_cross_phase_{a}{b}"
        argv = sys.argv
        try:
            sys.argv = ["step01b", "--phase1-dir", str(R / f"output_phase{a}"), "--phase2-dir", str(R / f"output_phase{b}"), "--out-dir", str(k), "--with-sbert"]
            still(m1b.main)
            sys.argv = ["step06", "--phase1-dir", str(R / f"output_phase{a}"), "--phase2-dir", str(R / f"output_phase{b}"), "--cross-dir", str(k)]
            still(s6.main)
        finally:
            sys.argv = argv
    return w, R, alle


def naiv(a, ma, b, mb, alpha=0.6):
    """Zweite Rechnung ohne pandas und ohne step01b: Aehnlichkeiten, gegenseitig beste Paare, Uebergaenge."""
    za, zb = a["zentroide"], b["zentroide"]
    cos = (za @ zb.T) / np.outer(np.linalg.norm(za, axis=1), np.linalg.norm(zb, axis=1))
    jac = np.array([[len(set(x) & set(y)) / len(set(x) | set(y)) for y in b["begriffe"]] for x in a["begriffe"]])
    H = alpha * cos + (1 - alpha) * jac
    paare = [(i, int(H[i].argmax())) for i in range(H.shape[0]) if int(H[:, H[i].argmax()].argmax()) == i]
    art_a, art_b = ma[K].to_numpy().argmax(axis=1), mb[K].to_numpy().argmax(axis=1)
    name = {0: "WS", 1: "Trend", 2: "Emergent", 3: "Complement"}
    matrix = {r: {c: 0 for c in ("WS", "Emergent", "Trend", "Complement")} for r in ("WS", "Emergent", "Trend", "Complement")}
    for i, j in paare:
        matrix[name[art_a[i]]][name[art_b[j]]] += 1
    n = len(paare)
    zeile = np.array([sum(matrix[r].values()) for r in matrix])
    spalte = np.array([sum(matrix[r][c] for r in matrix) for c in matrix])
    return {"paare": set(paare), "n": n, "matrix": matrix, "gleich": sum(matrix[r][r] for r in matrix),
            "erwartet_gleich": float((zeile * spalte).sum() / n) if n else 0.0, "median_hybrid": float(np.median([H[i, j] for i, j in paare])) if n else None}


def main():
    import config
    import step05_sensitivity as s5
    import step06_cross_phase_transitions as s6
    import uebergaenge_clusterungen as uc
    ok(config.UEBERGAENGE_ZUFALL is False and config.UEBERGAENGE_ZUFALL_MATRIZEN == 2000 and config.UEBERGAENGE_ZUFALL_PERMUTATIONEN == 10000,
       "config: Voreinstellung ist die Regel des berichteten Laufs; 2.000 Matrizen, 10.000 Permutationen")

    # U1
    ok(abs(s6.erwartete_paare(146, 271) - 146 * 271 / 416) < 1e-12 and s6.erwartete_paare(1, 1) == 1.0 and s6.erwartete_paare(0, 5) == 0.0
       and abs(s6.erwartete_paare(19, 42) - 13.3) < 0.01, "U1 erwartete Paare: n1 n2 / (n1 + n2 - 1), etwa 95,1 bei 146 und 271 Topics")
    rng = np.random.default_rng(0)
    gut = True
    for _ in range(40):
        M = rng.random((int(rng.integers(1, 9)), int(rng.integers(1, 9))))
        soll = sum(1 for i in range(M.shape[0]) for j in range(M.shape[1]) if M[i, j] == M[i].max() and M[i, j] == M[:, j].max())
        gut &= s6.zaehle_gegenseitig_beste(M) == soll
    ok(gut and s6.zaehle_gegenseitig_beste(np.eye(7)) == 7 and s6.zaehle_gegenseitig_beste(np.zeros((0, 3))) == 0, "U1 gegenseitig beste Eintraege wie eine Nachrechnung mit Schleifen")
    z = s6.zufall_paare(30, 50, 25, 3000)
    ok(abs(z["simulated_mean"] - 30 * 50 / 79) < 0.25 and z["simulated_p2_5"] < z["expected_random_similarity"] < z["simulated_p97_5"]
       and z["n_draws"] == 3000 and z["observed"] == 25, f"U1 gezogene Matrizen treffen die Erwartung ({z['simulated_mean']} gegen {z['expected_random_similarity']})")

    # U2
    ok(abs(s6.zufall_paare(30, 50, 1000, 500)["p_at_least_observed"] - 1 / 501) < 1e-15 and s6.zufall_paare(30, 50, 0, 500)["p_at_least_observed"] == 1.0,
       "U2 Zahl der Paare: p = (1 + Zahl) / (1 + Ziehungen), nie 0")
    matrix = {"WS": {"WS": 10, "Emergent": 5, "Trend": 7, "Complement": 12}, "Emergent": {"WS": 2, "Emergent": 5, "Trend": 7, "Complement": 11},
              "Trend": {"WS": 3, "Emergent": 1, "Trend": 14, "Complement": 4}, "Complement": {"WS": 3, "Emergent": 2, "Trend": 3, "Complement": 15}}
    a = [r for r, z_ in matrix.items() for c, w in z_.items() for _ in range(w)]
    b = [c for r, z_ in matrix.items() for c, w in z_.items() for _ in range(w)]
    soll = zufall_auswertung(matrix)
    g = s6.zufall_gleiche_konfiguration(a, b, 10000)
    ok(g["observed"] == soll["gleich"] == 44 and abs(g["expected"] - round(soll["erwartet"], 4)) < 1e-12 and [g["p2_5"], g["p97_5"]] == soll["bereich"]
       and g["n_pairs"] == 104 and abs(g["p_at_least_observed"] - (1 + round(soll["p"] * 10000)) / 10001) < 1e-12,
       f"U2 zufaellige Paarung wie die Auswertung des Laufs: erwartet {g['expected']}, Spanne {g['p2_5']:.0f} bis {g['p97_5']:.0f}; p mit dem beobachteten Wert")
    misch = np.random.default_rng(3).permutation(len(a))
    g2 = s6.zufall_gleiche_konfiguration([a[i] for i in misch], [b[i] for i in misch], 10000)
    ok(g2 == g, "U2 die Reihenfolge der Paare aendert nichts")
    zeile = np.array([sum(z_.values()) for z_ in matrix.values()])
    spalte = np.array([sum(matrix[r][c] for r in matrix) for c in matrix])
    ok(abs(g["expected"] - (zeile * spalte).sum() / 104) < 0.15 and abs(g["changed_share_observed"] - round(60 / 104, 4)) < 1e-12
       and abs(g["changed_share_expected"] - round(1 - g["expected"] / 104, 4)) < 1e-4, "U2 Erwartung nahe am Wert aus den Randsummen; Anteil der Wechsel")
    ka, kb = ["WS", "WS", "WS", "Trend", "Trend", "Complement"], ["WS", "Trend", "WS", "Trend", "WS", "Complement"]
    klein = s6.zufall_gleiche_konfiguration(ka, kb, 4000)
    code = {name: i for i, name in enumerate(s6.ORDER)}
    px = sorted((code[u], code[v]) for u, v in zip(ka, kb))
    xk, yk = np.array([q[0] for q in px]), np.array([q[1] for q in px])
    gk = np.random.default_rng(s6.SAAT_PAARUNG)
    zk = np.array([(xk == gk.permutation(yk)).sum() for _ in range(4000)])
    ok(klein["observed"] == 4 and int((zk == 4).sum()) > 100 and abs(klein["p_at_least_observed"] - (1 + int((zk >= 4).sum())) / 4001) < 1e-15
       and abs(klein["p_at_least_observed"] - (1 + int((zk > 4).sum())) / 4001) > 0.02,
       f"U2 Ziehungen mit genau dem beobachteten Wert zaehlen mit ({int((zk == 4).sum())} von 4000 Gleichstaenden, p = {klein['p_at_least_observed']:.4f})")
    zp = s6.zufall_paare(6, 9, 4, 3000)
    gp = np.random.default_rng(s6.SAAT_MATRIZEN)
    zz = np.array([s6.zaehle_gegenseitig_beste(gp.random((6, 9))) for _ in range(3000)])
    ok(int((zz == 4).sum()) > 100 and abs(zp["p_at_least_observed"] - (1 + int((zz >= 4).sum())) / 3001) < 1e-15 and abs(zp["simulated_mean"] - round(float(zz.mean()), 4)) < 1e-12,
       "U2 Zahl der Paare: Ziehungen mit genau dem beobachteten Wert zaehlen mit")
    gleich = s6.zufall_gleiche_konfiguration(["WS"] * 6 + ["Trend"] * 6, ["WS"] * 6 + ["Trend"] * 6, 2000)
    leer = s6.zufall_gleiche_konfiguration([], [], 100)
    ok(gleich["observed"] == 12 and gleich["p_at_least_observed"] < 0.01 and leer["n_pairs"] == 0 and leer["changed_share_observed"] is None, "U2 volle Uebereinstimmung und kein Paar")

    with tempfile.TemporaryDirectory() as tmp:
        w, R, alle = welt(Path(tmp) / "w", s5)
        # U3 step06 nach beiden Regeln
        k = R / "output_cross_phase_12"
        vorher = {p.name: p.read_bytes() for p in k.iterdir()}
        argv, alt = sys.argv, config.UEBERGAENGE_ZUFALL
        try:
            config.UEBERGAENGE_ZUFALL = True
            sys.argv = ["step06", "--phase1-dir", str(R / "output_phase1"), "--phase2-dir", str(R / "output_phase2"), "--cross-dir", str(k)]
            _, text = still(s6.main)
        finally:
            sys.argv, config.UEBERGAENGE_ZUFALL = argv, alt
        nachher = {p.name: p.read_bytes() for p in k.iterdir()}
        ok("cross_phase_transitions_null.json" not in vorher and set(nachher) == set(vorher) | {"cross_phase_transitions_null.json"}
           and all(nachher[n] == vorher[n] for n in vorher), "U3 neue Regel: eine Datei dazu, die bisherigen Byte fuer Byte gleich")
        null = json.loads(nachher["cross_phase_transitions_null.json"])
        kz = json.loads(vorher["cross_phase_transitions.json"])
        mut = pd.read_csv(k / "topic_matches_mutual.csv")
        d1 = s6.dominant(R / "output_phase1" / "signal_memberships.csv")
        d2 = s6.dominant(R / "output_phase2" / "signal_memberships.csv")
        xa, xb = mut["phase1_topic"].astype(str).map(d1).tolist(), mut["phase2_topic"].astype(str).map(d2).tolist()
        ok(null["pairs"] == s6.zufall_paare(55, 70, kz["n_pairs"], 2000) and null["same_configuration"] == s6.zufall_gleiche_konfiguration(xa, xb, 10000)
           and null["same_configuration"]["observed"] == kz["n_pairs"] - kz["changed"] and "zufaelligen Aehnlichkeiten" in text,
           "U3 die neue Datei nennt die Zahlen der beiden Funktionen, passend zur Uebergangsmatrix")

        # U4 uebergaenge_clusterungen.py
        aus = Path(tmp) / "aus"
        rc, text = still(uc.main, ["--feld", "u", "--lauf", LAUF, "--aus", str(aus), "--vergleich", VGL, "--wurzel", str(w), "--tabelle", str(w / "phasen.json")])
        erg = json.loads((aus / "uebergaenge_clusterungen_u.json").read_text(encoding="utf-8"))
        tab = pd.read_csv(aus / "uebergaenge_clusterungen_u.csv")
        ok(rc == 0 and erg["seeds"] == [101, 102, 103, 104] and [(p["from"], p["to"]) for p in erg["pairs"]] == [(1, 2), (2, 3)]
           and all(p["self_test"]["passed"] and p["self_test"]["pairs_equal"] and p["self_test"]["matrix_equal"] for p in erg["pairs"])
           and erg["same_clusterings_as_compared_run"] == {"1": True, "2": True, "3": True} and len(tab) == 2 * 5,
           "U4 Lauf endet ohne Fehler; Selbsttest gibt Paare und Matrix des Laufs wieder; gleiche Clusterungen wie der Vergleichslauf")
        gut, erw = True, True
        for p in erg["pairs"]:
            for name, z in [("lauf", p["run"])] + [(str(c["seed"]), c) for c in p["clusterings"]]:
                (wa, ma), (wb, mb) = alle[(p["from"], name)], alle[(p["to"], name)]
                n_ = naiv(wa, ma, wb, mb)
                gut &= z["n_pairs"] == n_["n"] and z["matrix"] == n_["matrix"] and z["n_same"] == n_["gleich"] \
                    and z["n_topics_phase1"] == len(wa["topics"]) and z["n_topics_phase2"] == len(wb["topics"]) \
                    and abs(z["median_hybrid"] - n_["median_hybrid"]) < 1e-6 \
                    and z["n_ws_pairs"] == sum(n_["matrix"]["WS"].values()) and z["ws_to_emergent"] == n_["matrix"]["WS"]["Emergent"] \
                    and z["ws_to_ws"] == n_["matrix"]["WS"]["WS"] and z["ws_to_trend"] == n_["matrix"]["WS"]["Trend"] \
                    and z["ws_to_complement"] == n_["matrix"]["WS"]["Complement"] \
                    and abs(z["expected_pairs_random_similarity"] - round(len(wa["topics"]) * len(wb["topics"]) / (len(wa["topics"]) + len(wb["topics"]) - 1), 4)) < 1e-9 \
                    and abs(z["changed_share"] - round((n_["n"] - n_["gleich"]) / n_["n"], 4)) < 1e-9
                erw &= abs(z["expected_same"] - n_["erwartet_gleich"]) < 0.2 and z["same_p2_5"] <= z["expected_same"] <= z["same_p97_5"] and 0 < z["p_same"] <= 1
        ok(gut, "U4 je Clusterung und Paar: Paare, Uebergangsmatrix, Weak Signals und Erwartungen wie die zweite Rechnung")
        ok(erw, "U4 Paare mit gleicher Konfiguration: Erwartung bei zufaelliger Paarung nahe am Wert aus den Randsummen, p zwischen 0 und 1")
        p12 = erg["pairs"][0]
        ws = [c["n_same"] for c in p12["clusterings"]]
        s_ = p12["summary"]["n_same"]
        ok(s_["median"] == float(np.median(ws)) and s_["min"] == min(ws) and s_["max"] == max(ws) and s_["run"] == p12["run"]["n_same"]
           and s_["run_within_range"] == (min(ws) <= p12["run"]["n_same"] <= max(ws))
           and p12["summary"]["n_clusterings_pairs_above_expected"] == sum(c["n_pairs"] > c["expected_pairs_random_similarity"] for c in p12["clusterings"]),
           "U4 Zusammenfassung: Median, Spanne und Lage des Laufs")
        ok(p12["run"]["n_same"] > p12["run"]["expected_same"] + 5 and p12["run"]["p_same"] < 0.01 and p12["run"]["n_pairs"] > p12["run"]["expected_pairs_random_similarity"],
           "U4 erfundene Stetigkeit wird erkannt: mehr gleiche Konfigurationen und mehr Paare als bei Zufall")
        zeile = tab[(tab["pair"] == "1-2") & (tab["clustering"] == "run")].iloc[0]
        ok(zeile["n_pairs"] == p12["run"]["n_pairs"] and zeile["ws_to_emergent"] == p12["run"]["ws_to_emergent"] and "matrix" not in tab.columns
           and set(tab["clustering"]) == {"run", "101", "102", "103", "104"}, "U4 Tabelle: eine Zeile je Paar und Clusterung, dazu der Lauf")
        c = uc.lies_clusterung(R / "v26" / LAUF / "phase2" / "sensitivitaet" / "uebergaenge" / "clusterung_102.npz")
        wb, mb = alle[(2, "102")]
        ok(c["topics"].tolist() == list(range(len(wb["topics"]))) and np.allclose(c["zentroide"], wb["zentroide"]) and c["n"].tolist() == wb["n"].tolist()
           and c["begriffe"] == [set(x) for x in wb["begriffe"]] and c["art"].tolist() == mb[K].idxmax(axis=1).tolist() and np.allclose(c["margin"], mb["margin"]),
           "U4 Kennwerte ueberstehen Schreiben und Lesen")

        # U5 Leseregel
        def lauf_(ws_e=1, ws_ws=1, ws_c=0, p=0.01, n=30):
            return {"ws_to_emergent": ws_e, "ws_to_ws": ws_ws, "ws_to_complement": ws_c, "p_same": p, "n_pairs": n}
        haupt = {"n_topics_phase1": 146, "n_topics_phase2": 271}
        r = uc.regel(haupt, [lauf_()] * 18 + [lauf_(ws_e=0, p=0.2)] * 2)
        ok(r["applies"] and r["needed"] == 18 and r["a_may_but_need_not"] == {"n_clusterings_holding": 18, "verdict": uc.GETRAGEN}
           and r["b_same_more_often_than_chance"] == {"n_clusterings_holding": 18, "verdict": uc.GETRAGEN}, "U5 18 von 20 reichen fuer beide Aussagen")
        r = uc.regel(haupt, [lauf_()] * 17 + [lauf_(ws_e=0, p=0.051)] * 3)
        ok(r["a_may_but_need_not"]["verdict"] == uc.NICHT_GETRAGEN and r["b_same_more_often_than_chance"]["verdict"] == uc.NICHT_GETRAGEN, "U5 17 von 20 reichen nicht")
        r = uc.regel(haupt, [lauf_(ws_ws=0, ws_c=1)] * 10 + [lauf_(ws_ws=0, ws_c=0)] * 10)
        ok(r["a_may_but_need_not"]["n_clusterings_holding"] == 10 and r["b_same_more_often_than_chance"]["n_clusterings_holding"] == 20
           and uc.regel(haupt, [lauf_(p=0.05)] * 20)["b_same_more_often_than_chance"]["n_clusterings_holding"] == 20
           and uc.regel(haupt, [lauf_(p=0.0501)] * 20)["b_same_more_often_than_chance"]["n_clusterings_holding"] == 0
           and uc.regel(haupt, [lauf_(n=0, p=0.01)] * 20)["b_same_more_often_than_chance"]["n_clusterings_holding"] == 0,
           "U5 (a) braucht ein Weak Signal mit Partner Emergent und eines mit Partner Weak Signal oder Complement; p genau 0,05 zaehlt, ohne Paare nichts")
        r = uc.regel({"n_topics_phase1": 49, "n_topics_phase2": 271}, [lauf_()] * 20)
        ok(not r["applies"] and r["a_may_but_need_not"]["verdict"] is None and r["b_same_more_often_than_chance"]["verdict"] is None
           and r["a_may_but_need_not"]["n_clusterings_holding"] == 20, "U5 unter 50 Topics in einer Phase: gezaehlt, kein Urteil")
        ok(uc.regel(haupt, [lauf_()] * 10)["needed"] == 9 and uc.regel(haupt, [lauf_()] * 4)["needed"] == 4 and uc.URTEIL_AB == 50 and uc.ANTEIL == 0.9
           and uc.P_GRENZE == 0.05, "U5 noetig sind 90 Prozent der Clusterungen, aufgerundet")
        ok(all(p["rule"]["applies"] and p["rule"]["needed"] == 4 for p in erg["pairs"]) and erg["verdict_from_topics"] == 50, "U5 im erfundenen Feld gilt die Regel fuer beide Paare")

        # U6 Abbrueche
        def abbruch(name, text, argv, vorbereiten=None, aufraeumen=None):
            ziel = Path(tmp) / f"ab_{len(ERGEBNIS)}"
            if vorbereiten:
                vorbereiten()
            try:
                still(uc.main, argv + ["--aus", str(ziel), "--wurzel", str(w), "--tabelle", str(w / "phasen.json")])
                ok(False, f"U6 {name}: Abbruch erwartet")
            except SystemExit as ex:
                ok(text in str(ex) and not ziel.exists(), f"U6 {name}: Abbruch ohne Ausgabe")
            finally:
                if aufraeumen:
                    aufraeumen()
        d2 = R / "v26" / LAUF / "phase2" / "sensitivitaet" / "uebergaenge"
        basis = ["--feld", "u", "--lauf", LAUF]
        abbruch("Feld mit einer Phase", "nur eine Phase", ["--feld", "e", "--lauf", LAUF])
        abbruch("falsche Laufkennung", "Laufkennungen", ["--feld", "u", "--lauf", "heute"])
        abbruch("Lauf ohne Kennwerte", "Kennwerte fehlen", ["--feld", "u", "--lauf", "U-20990102"])
        abbruch("Startwert fehlt in einer Phase", "nicht dieselben Startwerte", basis,
                lambda: (d2 / "clusterung_103.npz").rename(d2 / "weg.bin"), lambda: (d2 / "weg.bin").rename(d2 / "clusterung_103.npz"))
        vgl = R / "v26" / VGL / "phase3" / "sensitivitaet" / "sensitivity_topic_recurrence_runs.csv"
        alt_vgl = vgl.read_bytes()

        def anders():
            t = pd.read_csv(vgl)
            t.loc[1, "n_topics"] += 1
            t.to_csv(vgl, index=False)
        abbruch("andere Clusterungen als im Vergleichslauf", "andere Clusterungen", basis + ["--vergleich", VGL], anders, lambda: vgl.write_bytes(alt_vgl))
        lauf_datei = d2 / "clusterung_lauf.npz"
        alt_lauf = lauf_datei.read_bytes()

        def verfaelsche():
            werte, memb = alle[(2, "lauf")]
            neu = dict(werte)
            neu["zentroide"] = werte["zentroide"][::-1].copy()                 # Zentroide vertauscht: andere Paare als im Lauf
            s5._digest_schreiben(lauf_datei, neu, memb, 15)
        abbruch("Kennwerte des Laufs passen nicht zum Lauf", "Selbsttest gescheitert", basis, verfaelsche, lambda: lauf_datei.write_bytes(alt_lauf))

        def andere_art():
            werte, memb = alle[(2, "lauf")]
            m2 = memb.copy()
            m2[K] = m2[K].to_numpy()[:, ::-1]                                  # andere staerkste Konfigurationen: andere Matrix
            s5._digest_schreiben(lauf_datei, werte, m2, 15)
        abbruch("Zugehoerigkeiten des Laufs passen nicht zur Uebergangsmatrix", "Selbsttest gescheitert", basis, andere_art, lambda: lauf_datei.write_bytes(alt_lauf))
        mutual = R / "output_cross_phase_23" / "topic_matches_mutual.csv"
        alt_mutual = mutual.read_bytes()

        def anderer_wert():
            t = pd.read_csv(mutual)
            t.loc[0, "hybrid"] += 1e-6
            t.to_csv(mutual, index=False)
        abbruch("Hybridwert eines Paars weicht um ein Millionstel ab", "Selbsttest gescheitert", basis, anderer_wert, lambda: mutual.write_bytes(alt_mutual))

        def anderes_paar():
            t = pd.read_csv(mutual)
            art2 = dict(zip(alle[(3, "lauf")][0]["topics"].tolist(), alle[(3, "lauf")][1][K].idxmax(axis=1).tolist()))
            frei = [u for u in art2 if u not in set(t["phase2_topic"]) and art2[u] == art2[int(t.loc[0, "phase2_topic"])]]
            assert frei, "kein freies Topic mit derselben Konfiguration"
            t.loc[0, "phase2_topic"] = frei[0]                                 # anderer Partner, dieselbe Uebergangsmatrix
            t.to_csv(mutual, index=False)
        abbruch("ein Paar des Laufs hat einen anderen Partner bei gleicher Matrix", "Selbsttest gescheitert", basis, anderes_paar, lambda: mutual.write_bytes(alt_mutual))

        # aufgefuellte Plaetze sind keine Begriffe; Zusammenfassung zaehlt die Clusterungen ueber der Erwartung
        import step01b_cross_phase_matching as m1b_
        kurz = Path(tmp) / "kurz"
        kurz.mkdir()
        memb2 = pd.DataFrame([[0.6, 0.2, 0.1, 0.1, 0.4], [0.1, 0.7, 0.1, 0.1, 0.6]], columns=K + ["margin"], index=[0, 1])
        for name, begriffe in (("a", [["alpha", "beta", "gamma"], ["rot", "blau"]]), ("b", [["alpha", "beta", "delta", "eta"], ["rot", "gruen", "gelb"]])):
            s5._digest_schreiben(kurz / f"{name}.npz", {"topics": [0, 1], "begriffe": begriffe, "zentroide": np.eye(2), "n": [30, 40]}, memb2, 15)
        ca, cb = uc.lies_clusterung(kurz / "a.npz"), uc.lies_clusterung(kurz / "b.npz")
        mk = uc.paare(ca, cb, 0.6, m1b_).set_index(["phase1_topic", "phase2_topic"])
        ok(ca["begriffe"] == [{"alpha", "beta", "gamma"}, {"rot", "blau"}] and abs(mk.at[(0, 0), "jaccard"] - 2 / 5) < 1e-12
           and abs(mk.at[(1, 1), "jaccard"] - 1 / 4) < 1e-12 and abs(mk.at[(0, 0), "hybrid"] - (0.6 * 1.0 + 0.4 * 2 / 5)) < 1e-12,
           "U6 Topics mit weniger als 15 Begriffen: aufgefuellte Plaetze zaehlen nicht als Begriff")
        hz = {"n_pairs": 20, "expected_pairs_random_similarity": 15.0, "pairs_simulated_p97_5": 25.0}
        voll = lambda n_: {**{k_: 1.0 for k_ in ("n_same", "expected_same", "changed_share", "changed_share_expected", "n_ws_pairs", "ws_to_ws", "ws_to_emergent",
                                                  "ws_to_trend", "ws_to_complement", "share_ws_stay", "share_ws_to_emergent", "median_hybrid", "n_topics_phase1",
                                                  "n_topics_phase2")}, **hz, "n_pairs": n_}
        zs = uc.zusammenfassung(voll(20), [voll(10), voll(20), voll(30), voll(15)])
        ok(zs["n_clusterings_pairs_above_expected"] == 2 and zs["n_clusterings_pairs_above_simulated_range"] == 1
           and zs["n_pairs"] == {"median": 17.5, "min": 10.0, "max": 30.0, "run": 20, "run_within_range": True},
           "U6 Zusammenfassung: Clusterungen mit mehr Paaren als erwartet und als die Spanne bei Zufall")

        # U7 eigener Prozess, keine Begriffe
        aus7 = Path(tmp) / "aus7"
        r7 = subprocess.run([sys.executable, "-I", "-B", str(HIER / "uebergaenge_clusterungen.py"), "--feld", "u", "--lauf", LAUF, "--aus", str(aus7),
                             "--wurzel", str(w), "--tabelle", str(w / "phasen.json")], capture_output=True, text=True)
        gleich7 = r7.returncode == 0 and json.loads((aus7 / "uebergaenge_clusterungen_u.json").read_text(encoding="utf-8"))["pairs"] == erg["pairs"]
        ok(gleich7, "U7 eigener Prozess mit -I -B: dieselben Zahlen" + ("" if gleich7 else f" ({(r7.stderr or r7.stdout)[-300:]})"))
        alles = text + r7.stdout + (aus / "uebergaenge_clusterungen_u.json").read_text(encoding="utf-8") + (aus / "uebergaenge_clusterungen_u.csv").read_text(encoding="utf-8")
        ok("geheimwort" not in alles and "Selbsttest" in text and "Urteil (a)" in text, "U7 keine Begriffe in Ausgaben und Konsole; die Konsole nennt Selbsttest und Urteile")

    fehler = [t_ for b_, t_ in ERGEBNIS if not b_]
    print(f"\n{len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
