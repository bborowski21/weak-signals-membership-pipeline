#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Test of main_findings.py on invented tables: every number is calculated a second time with plain Python, and three kinds of broken
input have to stop the script.

  python3 -I -B auswertungen/test_main_findings.py
"""
import csv
import json
import math
import random
import statistics as st
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
IND = ["EO1", "EO2", "EO3", "EO4", "EO5", "PE1", "PE2", "PE3", "DS1", "DS2", "DS3", "DI1", "DI2", "DI3", "DI4", "IP1", "IP2", "IP3"]
DIM = {"EO": "Epistemische Offenheit", "PE": "Wahrnehmbarkeit", "DS": "Entwicklungsphase", "DI": "Diffusion", "IP": "Wirkungspotenzial"}
M = ["m_ws", "m_trend", "m_ec", "m_latent"]
NAME = dict(zip(M, ("Weak Signal", "Trend", "Emergent", "Settled")))
KEY = dict(zip(M, ("Weak Signal", "Trend", "Emergent", "Complement")))      # the name of the fourth configuration in result files
PLAN = {"clusterings": "C-1", "sensitivity": "H-1", "phases": [{"field": "invented", "phase": 1, "name": "Early", "folder": "run"}, {"field": "invented", "phase": 2, "name": "Late", "folder": "run"}]}
checks = errors = 0


def check(name, ok, more=""):
    global checks, errors
    checks += 1
    if not ok:
        errors += 1
        print("FEHLER:", name, more)


def near(a, b, tol=1e-9):
    return abs(a - b) <= tol


def write(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def invent(root, results, seed=5):
    """Two phases with 30 and 42 topics. Topics 0 to 5 are Weak Signals: 0 and 5 are robust, 1 to 4 miss one criterion each."""
    rng, W = random.Random(seed), {}
    rec, moved, mc = [], [], []
    for nr, n in ((1, 30), (2, 42)):
        out, sens = root / "run/prior" / f"output_phase{nr}", root / "run/prior/v26"
        lab = ["m_ws" if t < 6 or t % 5 == 0 else M[1 + t % 3] for t in range(n)]
        memb, margin = [], []
        for t in range(n):
            g = 0.05 if t == 1 or (t >= 6 and t % 4 == 1) else 0.10 + 0.3 * rng.random()
            v = {k: 0.3 - 0.05 * rng.random() for k in M}
            v[lab[t]] = max(v.values()) + g
            memb.append({"topic": t, **v})
            s = sorted(v.values())
            margin.append(s[-1] - s[-2])
        ind = [{"topic": t, **{i: rng.gauss(0, 1) for i in IND}} for t in range(n)]
        scores = [{"topic": t, **{v: rng.gauss(0, 1) for v in DIM.values()}} for t in range(n)]
        size = [{"topic": t, "n": rng.randint(25, 900)} for t in range(n)]
        names = ["ohne DS1", "ohne Ausgleich", "v3", "v4"]
        var = [{"topic": t, **{k: lab[t] if t in (0, 1, 3, 4, 5) or rng.random() < 0.8 else rng.choice(M) for k in names}} for t in range(n)]
        var[2]["v4"] = "m_trend"                                                          # topic 2 changes its label in one variant
        noise = [{"topic": t, "flip_prob_s0.1": rng.random() / 5, "flip_prob_s0.5": rng.random() / 2} for t in range(n)]
        write(out / "signal_memberships.csv", memb)
        write(out / "indicators_18.csv", ind)
        write(out / "dimension_scores.csv", scores)
        write(out / "zugehoerigkeiten.csv", size)
        write(out / "multiversum_dominant.csv", var)
        write(out / "perturbation_topics.csv", noise)
        c = sens / "C-1" / f"phase{nr}" / "sensitivitaet"
        shares = [0.5 + rng.random() / 3 for _ in range(20)]
        write(c / "sensitivity_topic_recurrence_runs.csv", [{"seed": i, "share_topics_recovered": x} for i, x in enumerate(shares)])
        cl = []
        for i in range(5):
            z = [{"topic": t, "dominant": rng.choice(M), **{f"wert_{e}": rng.gauss(0, 1) for e in IND[:5]}} for t in range(20)]
            z[0]["dominant"], z[1]["dominant"] = "m_ws", "m_ec"
            write(c / "clusterungen" / f"werte_{i + 1}.csv", z)
            cl.append(z)
        para = [{"param": p, "value": v, "share_topics_recovered": rng.random()} for p, v in (("umap_n_neighbors", 10), ("umap_n_neighbors", 30), ("hdbscan_min_cluster_size", 20), ("hdbscan_min_cluster_size", 30))]
        write(sens / "H-1" / f"phase{nr}" / "sensitivitaet" / "sensitivity_parameter_hparam.csv", para)
        r = []
        for t in range(n):
            back = rng.randint(17, 20) if t < 6 else rng.randint(5, 20)
            same = 15 if t == 3 else 17 if t < 6 else rng.randint(0, back)
            good = margin[t] >= 0.10 and all(var[t][k] == lab[t] for k in names) and same >= 16
            r.append({"feld": "invented", "phase": nr, "topic": t, "konfiguration": KEY[lab[t]], "wieder_entstanden": back, "davon_gleiche_konfiguration": same, "clusterungen": 20, "fehltreffer_der_suche": 0, "belastbar": int(good)})
        rec += r
        g = {}
        for s in (-1, 1):
            g[s] = [{"phase": nr, "shift_years": s, "topic": t, "recovered": t < 6 or rng.random() < 0.8, "same_configuration": (t < 6 and not (t == 4 and s == 1)) or rng.random() < 0.6} for t in range(n)]
            if s == 1:
                g[s][4]["same_configuration"] = False                                     # topic 4 loses its label when the boundary moves
            moved += g[s]
        m = {"phase": nr, "mean_share_same_configuration": rng.random(), "mean_share_same_clear": rng.random(), "mean_share_same_close": rng.random()}
        mc.append(m)
        W[nr] = dict(n=n, lab=lab, memb=memb, margin=margin, ind=ind, scores=scores, size=size, var=var, names=names, noise=noise, shares=shares, cl=cl, para=para, rec=r, moved=g, mc=m)
    write(root / "run/prior/monte_carlo_zusammenfassung.csv", mc)
    write(results / "wiederkehr_je_topic.csv", rec)
    write(results / "grenzverschiebung_invented_topics.csv", moved)
    return W


def openness(rows, places, head=""):
    z = {}
    for e in places:
        x = [r[head + e] for r in rows]
        m, s = st.fmean(x), st.pstdev(x)
        z[e] = [(v - m) / s for v in x]
    return [st.fmean(z[e][t] for e in places) for t in range(len(rows))]


def run(root, results, out, plan):
    p = root / "plan.json"
    p.write_text(json.dumps(plan), encoding="utf-8")
    return subprocess.run([sys.executable, "-I", "-B", str(HERE / "main_findings.py"), "--root", str(root), "--results", str(results), "--out", str(out), "--plan", str(p)], capture_output=True, text=True)


with tempfile.TemporaryDirectory() as tmp:
    root, results, out = Path(tmp) / "pipe", Path(tmp) / "tables", Path(tmp) / "out"
    W = invent(root, results)
    r = run(root, results, out, PLAN)
    check("the script runs", r.returncode == 0, r.stderr[-400:])
    F = {k: json.loads((out / f"{k}.json").read_text(encoding="utf-8")) for k in ("profiles", "openness", "stability", "robust")}
    check("four files, two phases each", all(list(v) == ["Early", "Late"] for v in F.values()))
    EO = IND[:5]
    for nr, name in ((1, "Early"), (2, "Late")):
        w = W[nr]
        n, lab = w["n"], w["lab"]
        T = range(n)
        # profiles
        P = F["profiles"][name]
        ip3 = [x["IP3"] for x in w["ind"]]
        zip3 = [(v - st.fmean(ip3)) / st.pstdev(ip3) for v in ip3]
        for k in M:
            g = [t for t in T if lab[t] == k]
            check(f"{name}: number of topics {NAME[k]}", P["topics"][NAME[k]] == len(g))
            for d, v in DIM.items():
                check(f"{name}: mean score {NAME[k]} {d}", near(P["scores"][NAME[k]][d], st.fmean(w["scores"][t][v] for t in g)))
            check(f"{name}: mean IP3 {NAME[k]}", near(P["scores"][NAME[k]]["IP3"], st.fmean(zip3[t] for t in g)))
            check(f"{name}: intervals {NAME[k]} hold the mean", all(a < P["scores"][NAME[k]][c] < b for c, (a, b) in P["intervals"][NAME[k]].items()))
        # openness
        O = F["openness"][name]
        y = openness(w["ind"], EO)
        ln = [math.log(x["n"]) for x in w["size"]]
        slope = sum((a - st.fmean(ln)) * (b - st.fmean(y)) for a, b in zip(ln, y)) / sum((a - st.fmean(ln)) ** 2 for a in ln)
        fair = [b - st.fmean(y) - slope * (a - st.fmean(ln)) for a, b in zip(ln, y)]
        group = lambda f: [t for t in T if f(t)]                                                                                  # noqa: E731
        dif = lambda v, a, b: st.fmean(v[t] for t in a) - st.fmean(v[t] for t in b)                                               # noqa: E731
        ws, em, rest = group(lambda t: lab[t] == "m_ws"), group(lambda t: lab[t] == "m_ec"), group(lambda t: lab[t] != "m_ws")
        want = {("against Emergent", "Main analysis"): dif(y, ws, em), ("against Emergent", "Adjusted for topic size"): dif(fair, ws, em), ("against all others", "Main analysis"): dif(y, ws, rest),
                ("against all others", "Adjusted for topic size"): dif(fair, ws, rest)}
        for t, v in (("Label without mean publication year (DS1)", "ohne DS1"), ("Label with the geometric mean", "ohne Ausgleich")):
            want[("against Emergent", t)] = dif(y, group(lambda i: w["var"][i][v] == "m_ws"), group(lambda i: w["var"][i][v] == "m_ec"))
        for t, e in (("Breadth (EO1, EO2)", EO[:2]), ("Semantic divergence (EO3)", EO[2:3]), ("Meaning (EO4, EO5)", EO[3:])):
            want[("parts against Emergent", t)] = dif(openness(w["ind"], e), ws, em)
        for (a, b), v in want.items():
            d, lo, hi = O[a][b]
            check(f"{name}: openness, {a}, {b}", near(d, v) and lo < d < hi, (d, v, lo, hi))
        for key, f in (("clusterings against Emergent", lambda z: z["dominant"] == "m_ec"), ("clusterings against all others", lambda z: z["dominant"] != "m_ws")):
            k = 0
            for c in w["cl"]:
                v = openness(c, EO, "wert_")
                k += dif(v, [i for i, z in enumerate(c) if z["dominant"] == "m_ws"], [i for i, z in enumerate(c) if f(z)]) < 0
            check(f"{name}: {key}", O[key] == [k, 5], (O[key], k))
        # stability
        S = F["stability"][name]
        a = sorted(w["shares"])
        check(f"{name}: recurrence over the clusterings", all(near(x, v) for x, v in zip(S["recurs"]["Other random seeds"], (a[0], (a[9] + a[10]) / 2, a[19]))))
        for s, t in ((-1, "Phase boundaries one year earlier"), (1, "Phase boundaries one year later")):
            check(f"{name}: recurrence, {t}", near(S["recurs"][t], sum(z["recovered"] for z in w["moved"][s]) / n))
        for z, t in zip(w["para"], ("10 neighbours instead of 15", "30 neighbours instead of 15", "Minimum cluster size 20 instead of 25", "Minimum cluster size 30 instead of 25")):
            check(f"{name}: recurrence, {t}", near(S["recurs"][t], z["share_topics_recovered"]))
        for g, f, c in (("all", lambda t: True, "configuration"), ("margin of at least 0.10", lambda t: w["margin"][t] >= 0.10, "clear"), ("margin below 0.10", lambda t: w["margin"][t] < 0.10, "close")):
            G, k = group(f), S["keeps its label"][g]
            same = [sum(w["var"][t][v] == lab[t] for t in G) / len(G) for v in w["names"]]
            v = {"topics": len(G), "Other random seeds": sum(w["rec"][t]["davon_gleiche_konfiguration"] for t in G) / sum(w["rec"][t]["wieder_entstanden"] for t in G), "Other definitions of the label": st.median(same),
                 "Random weights and parameters": w["mc"][f"mean_share_same_{c}"], "Measurement error of 10 per cent": 1 - st.fmean(w["noise"][t]["flip_prob_s0.1"] for t in G), "Measurement error of 50 per cent": 1 - st.fmean(w["noise"][t]["flip_prob_s0.5"] for t in G)}
            for s, t in ((-1, "Phase boundaries one year earlier"), (1, "Phase boundaries one year later")):
                z = [w["moved"][s][i] for i in G if w["moved"][s][i]["recovered"]]
                v[t] = sum(x["same_configuration"] for x in z) / len(z)
            check(f"{name}: label kept, {g}", set(v) == set(k) and all(near(k[x], v[x]) for x in v), {x: (k.get(x), v[x]) for x in v if not near(k.get(x, 9), v[x])})
        # robust topics
        R = F["robust"][name]
        want = {t for t in ws if w["rec"][t]["belastbar"] and all(w["moved"][s][t]["same_configuration"] and w["moved"][s][t]["recovered"] for s in (-1, 1))}
        got = [z["topic"] for z in R["topics"]]
        check(f"{name}: robust topics", set(got) == want and {0, 5} <= want and not want & {1, 2, 3, 4}, (got, want))
        check(f"{name}: order by membership", got == sorted(got, key=lambda t: -w["memb"][t]["m_ws"]))
        check(f"{name}: no terms and no names", all(set(z) <= {"field", "phase", "topic", "label", "scores", "membership", "margin", "variants", "clusterings", "boundary one year earlier", "boundary one year later", "robust"} for z in R["topics"]))
        check(f"{name}: median of the Weak Signal topics", near(R["median of the Weak Signal topics"]["PE"], st.median(w["scores"][t][DIM["PE"]] for t in ws)))
    b = {k: (out / f"{k}.json").read_bytes() for k in F}
    run(root, results, out, PLAN)
    check("a second call gives the same files", all((out / f"{k}.json").read_bytes() == v for k, v in b.items()))

    # broken input
    p = results / "wiederkehr_je_topic.csv"
    t = p.read_text(encoding="utf-8")
    for what, new in (("another label", t.replace("Weak Signal", "Trend", 1)), ("another verdict on a robust topic", "\n".join([z if i != 1 else z[:-1] + str(1 - int(z[-1])) for i, z in enumerate(t.split("\n"))])),
                      ("a missing topic", "\n".join(z for i, z in enumerate(t.split("\n")) if i != 3))):
        p.write_text(new, encoding="utf-8")
        x = run(root, results, Path(tmp) / "no", PLAN)
        check(f"stops at {what}", x.returncode != 0 and not (Path(tmp) / "no").exists() and "Traceback" not in x.stderr, x.stderr[-300:])
    p.write_text(t, encoding="utf-8")
print(f"{checks} Pruefungen, {errors} Fehler")
sys.exit(1 if errors else 0)
