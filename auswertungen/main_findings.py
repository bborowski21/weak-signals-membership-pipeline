#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Numbers behind the main findings of the paper (label rule 2.8), from the tables of finished runs. Nothing is fitted or clustered here.

Writes four files, the input of paper_figures_core.py:
  profiles.json   Mean score of every configuration on the four dimensions of the label and on the two quantities that the label leaves
                  out: epistemic openness and the diversity of Keywords Plus (IP3). Intervals from resampled topics.
  openness.json   Openness of Weak Signal topics minus that of Emergent topics and of all other topics: main analysis, at equal topic
                  size, with two other definitions of the label and for the parts of the measure, each with a 95 per cent interval.
                  For the main analysis and the parts also the number of further clusterings in which the difference is negative.
  stability.json  Share of the topics that recur (Jaccard index of at least 0.75) under other random seeds, moved phase boundaries and
                  other settings of the topic model; share that keep their label in seven checks, split by the margin of the label.
  robust.json     The Weak Signal topics that meet every criterion of a robust topic and keep their label when the boundaries of the phases
                  move by one year either way. Numbers of the topics only, no names and no terms.

Definitions
  openness        mean of the standardised indicators EO1 to EO5 (mean 0 and standard deviation 1 over the topics of the phase); an
                  indicator counts if its standard deviation exceeds 0.01
  equal size      residuals of a least-squares regression of openness on the logarithm of the number of publications of the topic
  interval        central 95 per cent of 10,000 differences; topics are drawn with replacement within each of the two groups
  other labels    variants that the run stored in multiversum_dominant.csv: without the mean publication year (DS1), and with the geometric
                  mean instead of the arithmetic one, so that a high value cannot make up for a low one
  robust topic    margin of at least 0.10, the same label in all variants, at least 16 of 20 further clusterings in which the topic recurs with
                  its label, and not set aside as a topic outside the field

Input: the folders of the runs, the tables wiederkehr_je_topic.csv (wiederkehr_auswertung.py) and grenzverschiebung_<field>_topics.csv
(grenzverschiebung.py), and a plan that names phases, folders and run ids. The plan of the paper is main_findings_paper.json.

  python3 -I -B auswertungen/main_findings.py --results <folder with the two kinds of tables> --out <folder> [--plan <file>] [--root <pipeline folder>]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
M = ["m_ws", "m_trend", "m_ec", "m_latent"]
NAME = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Settled"}
RUN_NAME = {"Weak Signal": "Weak Signal", "Trend": "Trend", "Emergent": "Emergent", "Complement": "Settled", "Settled": "Settled"}   # the key in result files
DIM = {"EO": "Epistemische Offenheit", "PE": "Wahrnehmbarkeit", "DS": "Entwicklungsphase", "DI": "Diffusion", "IP": "Wirkungspotenzial"}
EO = ["EO1", "EO2", "EO3", "EO4", "EO5"]
PARTS = {"Breadth (EO1, EO2)": ["EO1", "EO2"], "Semantic divergence (EO3)": ["EO3"], "Meaning (EO4, EO5)": ["EO4", "EO5"]}
OTHER_LABELS = {"Label without mean publication year (DS1)": "ohne DS1", "Label with the geometric mean": "ohne Ausgleich"}
CLEAR, OFTEN, DRAWS = 0.10, 16, 10000
SETTINGS = {"10 neighbours instead of 15": ("umap_n_neighbors", 10), "30 neighbours instead of 15": ("umap_n_neighbors", 30),
            "Minimum cluster size 20 instead of 25": ("hdbscan_min_cluster_size", 20), "Minimum cluster size 30 instead of 25": ("hdbscan_min_cluster_size", 30)}
SHIFTS = {-1: "Phase boundaries one year earlier", 1: "Phase boundaries one year later"}


def true(s):
    return s.astype(str).str.lower().isin(("true", "1", "1.0"))


class Phase:
    """Tables of one phase, indexed by the number of the topic."""

    def __init__(self, plan, entry, root, results):
        self.field, self.nr, self.name = entry["field"], int(entry["phase"]), entry["name"]
        prior = root / entry["folder"] / "prior"
        out = prior / f"output_phase{self.nr}"
        sens = lambda run: prior / "v26" / run / f"phase{self.nr}" / "sensitivitaet"                                            # noqa: E731
        read = lambda p: pd.read_csv(p).set_index("topic").sort_index()                                                        # noqa: E731
        self.memb, self.ind = read(out / "signal_memberships.csv")[M], read(out / "indicators_18.csv")
        self.scores = read(out / "dimension_scores.csv")
        self.size = read(out / "zugehoerigkeiten.csv")["n"]
        self.variants = read(out / "multiversum_dominant.csv")
        self.noise = read(out / "perturbation_topics.csv")
        self.runs = pd.read_csv(sens(plan["clusterings"]) / "sensitivity_topic_recurrence_runs.csv")
        self.other = pd.read_csv(sens(plan["sensitivity"]) / "sensitivity_parameter_hparam.csv")
        self.clusterings = [pd.read_csv(p).set_index("topic") for p in sorted((sens(plan["clusterings"]) / "clusterungen").glob("werte_[0-9]*.csv"), key=lambda p: int(p.stem[6:]))]
        mc = pd.read_csv(prior / "monte_carlo_zusammenfassung.csv")
        self.monte_carlo = mc[mc["phase"] == self.nr].iloc[0]
        t = pd.read_csv(results / "wiederkehr_je_topic.csv")
        self.recurrence = t[(t["feld"] == self.field) & (t["phase"] == self.nr)].set_index("topic").sort_index()
        g = pd.read_csv(results / f"grenzverschiebung_{self.field}_topics.csv")
        g = g[g["phase"] == self.nr]
        self.moved = {s: g[g["shift_years"] == s].set_index("topic").sort_index() for s in SHIFTS}
        tables = [self.ind, self.scores, self.size, self.variants, self.noise, self.recurrence, *self.moved.values()]
        if any(not t.index.equals(self.memb.index) for t in tables):
            raise SystemExit(f"{self.name}: the tables do not hold the same topics")
        self.label = self.memb.idxmax(axis=1)
        if not (self.recurrence["konfiguration"].map(RUN_NAME) == self.label.map(NAME)).all():
            raise SystemExit(f"{self.name}: wiederkehr_je_topic.csv rests on other labels than the run")
        m = np.sort(self.memb.to_numpy(), axis=1)
        self.margin = pd.Series(m[:, -1] - m[:, -2], index=self.memb.index)
        self.open = openness(self.ind)


def openness(values, places=EO):
    X = values[places]
    X = X.loc[:, X.std() > 0.01]
    return ((X - X.mean()) / X.std(ddof=0)).mean(axis=1)


def equal_size(y, n):
    A = np.column_stack([np.ones(len(y)), np.log(n.to_numpy(float))])
    return y - A @ np.linalg.lstsq(A, y.to_numpy(float), rcond=None)[0]


def difference(y, a, b, seed):
    """Mean of group a minus mean of group b, with its interval."""
    x, z, r = y[a].to_numpy(), y[b].to_numpy(), np.random.default_rng(seed)
    d = x[r.integers(0, len(x), (DRAWS, len(x)))].mean(axis=1) - z[r.integers(0, len(z), (DRAWS, len(z)))].mean(axis=1)
    return [float(x.mean() - z.mean()), *[float(v) for v in np.percentile(d, [2.5, 97.5])]]


# The seeds are those of the evaluation that the paper reports; with them the script returns its intervals digit for digit.

def profiles(p, j):
    x = p.ind["IP3"]
    d = pd.DataFrame({k: p.scores[v] for k, v in DIM.items()}).assign(IP3=(x - x.mean()) / x.std(ddof=0))
    w = {"topics": {NAME[k]: int((p.label == k).sum()) for k in M}, "scores": {}, "intervals": {}}
    for i, k in enumerate(("m_ws", "m_ec", "m_trend", "m_latent")):
        y = d[p.label == k]
        draw = np.random.default_rng(20270120 + 10 * i + j).integers(0, len(y), (DRAWS, len(y)))
        w["scores"][NAME[k]] = {c: float(y[c].mean()) for c in d}
        w["intervals"][NAME[k]] = {c: [float(v) for v in np.percentile(y[c].to_numpy()[draw].mean(axis=1), [2.5, 97.5])] for c in d}
    return w


def clusterings(p, places, against):
    """In how many further clusterings Weak Signal topics are less open; their labels and values come from the clustering itself."""
    d = []
    for t in p.clusterings:
        y, ws = openness(t[[f"wert_{s}" for s in EO]].rename(columns=lambda c: c[5:]), places), t["dominant"] == "m_ws"
        rest = t["dominant"] == "m_ec" if against == "Emergent" else ~ws
        if ws.any() and rest.any():
            d.append(float(y[ws].mean() - y[rest].mean()))
    return [sum(x < 0 for x in d), len(d)]


def openness_block(p, j):
    ws, em, fair = p.label == "m_ws", p.label == "m_ec", equal_size(p.open, p.size)
    w = {"means": {NAME[k]: [float(p.open[p.label == k].mean()), int((p.label == k).sum())] for k in M},
         "against Emergent": {"Main analysis": difference(p.open, ws, em, 20261229 + j), "Adjusted for topic size": difference(fair, ws, em, 20261329 + j)}}
    for name, v in OTHER_LABELS.items():
        w["against Emergent"][name] = difference(p.open, p.variants[v] == "m_ws", p.variants[v] == "m_ec", 20270102 + j)
    w["clusterings against Emergent"] = clusterings(p, EO, "Emergent")
    w["against all others"] = {"Main analysis": difference(p.open, ws, ~ws, 20270104 + 100 * j), "Adjusted for topic size": difference(fair, ws, ~ws, 20275104 + 100 * j)}
    w["clusterings against all others"] = clusterings(p, EO, "all others")
    w["parts against Emergent"] = {k: difference(openness(p.ind, s), ws, em, 20270110 + 10 * i + j) for i, (k, s) in enumerate(PARTS.items())}
    w["clusterings of the parts"] = {k: clusterings(p, s, "Emergent") for k, s in PARTS.items()}
    return w


def stability(p):
    a = p.runs["share_topics_recovered"]
    recurs = {"Other random seeds": [float(a.min()), float(a.median()), float(a.max())], **{t: float(true(p.moved[s]["recovered"]).mean()) for s, t in SHIFTS.items()}}
    for t, (param, value) in SETTINGS.items():
        h = p.other[(p.other["param"] == param) & (p.other["value"] == value)]
        recurs[t] = float(h["share_topics_recovered"].iloc[0])
    clear, same, keeps, r = p.margin >= CLEAR, p.variants.eq(p.label, axis=0), {}, p.recurrence
    for name, g, mc in (("all", clear | True, "mean_share_same_configuration"), ("margin of at least 0.10", clear, "mean_share_same_clear"), ("margin below 0.10", ~clear, "mean_share_same_close")):
        k = {"topics": int(g.sum()), "Other random seeds": float(r.loc[g, "davon_gleiche_konfiguration"].sum() / r.loc[g, "wieder_entstanden"].sum())}
        for s, t in SHIFTS.items():
            back = true(p.moved[s]["recovered"]) & g
            k[t] = float((true(p.moved[s]["same_configuration"]) & back).sum() / back.sum())
        k["Other definitions of the label"] = float(same.loc[g].mean().median())
        k["Random weights and parameters"] = float(p.monte_carlo[mc])
        for s in (0.1, 0.5):
            k[f"Measurement error of {100 * s:.0f} per cent"] = float(1 - p.noise.loc[g, f"flip_prob_s{s}"].mean())
        keeps[name] = k
    v = same.mean()
    return {"recurs": recurs, "keeps its label": keeps, "variants": {"range over the variants, all topics": [float(v.min()), float(v.max())], "number": int(same.shape[1])}}


def robust(p):
    """Weak Signal topics that meet every criterion, highest membership first."""
    x, r = p.ind["IP3"], p.recurrence
    d = pd.DataFrame({k: p.scores[v] for k, v in DIM.items()}).assign(IP3=(x - x.mean()) / x.std(ddof=0))
    ws, same = p.label == "m_ws", p.variants.eq(p.label, axis=0)
    clear, all_variants, often = p.margin >= CLEAR, same.all(axis=1), r["davon_gleiche_konfiguration"] >= OFTEN
    meets = clear & all_variants & often & (r["fehltreffer_der_suche"] != 1)
    if not (meets == (r["belastbar"] == 1)).all():
        raise SystemExit(f"{p.name}: the criteria give other robust topics than wiederkehr_je_topic.csv")
    kept = {s: true(p.moved[s]["same_configuration"]) & true(p.moved[s]["recovered"]) for s in SHIFTS}
    topics = [{"field": p.field, "phase": p.nr, "topic": int(t), "label": NAME[p.label[t]], "scores": {c: float(d.loc[t, c]) for c in d}, "membership": float(p.memb.loc[t, "m_ws"]),
               "margin": [float(p.margin[t]), bool(clear[t])], "variants": [int(same.loc[t].sum()), int(same.shape[1]), bool(all_variants[t])],
               "clusterings": [int(r.loc[t, "davon_gleiche_konfiguration"]), int(r.loc[t, "clusterungen"]), bool(often[t])],
               "boundary one year earlier": bool(kept[-1][t]), "boundary one year later": bool(kept[1][t]), "robust": bool(meets[t])} for t in p.memb.index[ws & meets & kept[-1] & kept[1]]]
    return {"median of the Weak Signal topics": {c: float(d.loc[ws, c].median()) for c in d}, "Weak Signal topics": int(ws.sum()), "topics": sorted(topics, key=lambda z: -z["membership"])}


def main():
    ap = argparse.ArgumentParser(description="Numbers behind the main findings of the paper")
    ap.add_argument("--results", required=True, help="folder with wiederkehr_je_topic.csv and grenzverschiebung_<field>_topics.csv")
    ap.add_argument("--out", required=True)
    ap.add_argument("--plan", default=str(HERE / "main_findings_paper.json"))
    ap.add_argument("--root", default=str(HERE.parent), help="folder that holds the folders of the runs; default: the pipeline folder")
    a = ap.parse_args()
    plan = json.loads(Path(a.plan).read_text(encoding="utf-8"))
    P = [Phase(plan, e, Path(a.root), Path(a.results)) for e in plan["phases"]]
    files = {"profiles": {p.name: profiles(p, j) for j, p in enumerate(P)}, "openness": {p.name: openness_block(p, j) for j, p in enumerate(P)},
             "stability": {p.name: stability(p) for p in P}, "robust": {p.name: robust(p) for p in P}}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for k, v in files.items():
        (out / f"{k}.json").write_text(json.dumps(v, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for p in P:
        o, s = files["openness"][p.name], files["stability"][p.name]
        d, k = o["against Emergent"]["Main analysis"], o["clusterings against Emergent"]
        print(f"{p.name}: {len(p.memb)} topics, {o['means']['Weak Signal'][1]} Weak Signal; openness minus Emergent {d[0]:.2f} ({d[1]:.2f} to {d[2]:.2f}), negative in {k[0]} of {k[1]} clusterings; "
              f"recurring topics that keep their label {100 * s['keeps its label']['all']['Other random seeds']:.0f} per cent; {len(files['robust'][p.name]['topics'])} robust Weak Signal topics")
    print(f"written: {', '.join(k + '.json' for k in files)} in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
