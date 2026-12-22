# -*- coding: utf-8 -*-
"""build_supplement.py

Erzeugt die Datendateien des Supplements zum Manuskript (Indikatorkorrelationen,
Dimensionswerte, Memberships, Indikatorwerte je Topic).
Enthalten sind ausschliesslich abgeleitete Groessen (Indikatorwerte, Dimensionsscores,
Memberships, Margins, die drei fuehrenden Begriffe je Topic); keine Rohdaten und keine
bibliographischen Angaben aus Web of Science.

Aufruf im Pipeline-Ordner:  python3 build_supplement.py [--out supplement_rp] [--run-dir LAUFORDNER]
Schreibt:
  indicator_correlations_phase<Nr>.csv              (Indikatoren mal Indikatoren, Pearson r; je Phase)
  topic_dimension_scores.csv                        (Topic, Phase, 5 Dimensionen, Konfiguration, Margin)
  topic_memberships.csv                             (Topic, Phase, 4 Memberships, Margin, Margin-Klasse)
  topic_indicators.csv                              (Topic, Phase, Indikatoren)
  factor_analysis_suitability.csv                   (KMO und Bartlett-Test je Phase; nur nach den neuen Rechenregeln)
  topic_citation_indicators_without_<Jahr>.csv      (Topic, Phase, DI4 und IP2 mit und ohne das laufende Jahr; ebenso)
  README_supplement.md
Die Dateinamen tragen seit v2.4 keine S-Nummern mehr; die S-Nummern des Supplements
bezeichnen dort Tabellen und Abbildungen.
Pipeline V2.7: Der Indikatorsatz kommt aus config (die 18 Plaetze von V2.6). Phasen und Jahre setzt der Treiber
(PHASES, PHASE_YEARS), auch fuer Felder mit mehr als zwei Phasen.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config
from config import BASE_DIR, DIM_NAMES, INDICATOR_DIMENSIONS
import indikatoren
import rp_style as rp

MEMB = ["m_ws", "m_trend", "m_ec", "m_latent"]
# 30.09.: Spalte configuration traegt die Namen des Manuskripts (Entscheidung vom 06.09.), nicht mehr
# "Weak signal", "Emerging concept", "Latent/mixed". 12.10.: Die zweite Konfiguration heisst im Manuskript
# "Emergent", ihr Formelzeichen m_emergent; intern bleibt die Spalte m_ec. 7.12.: Die vierte Konfiguration
# heisst im Manuskript "Complement" (vorher "Latent"); intern bleibt die Spalte m_latent.
MEMB_LABEL = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Complement"}
# 17.12. (Ben): In den Datendateien des Supplements heisst die Spalte der vierten Konfiguration m_complement.
OUT_COL = {"m_ec": "m_emergent", "m_latent": "m_complement"}   # Spaltennamen der Datendateien wie im Manuskript
PHASES = {1: BASE_DIR / "output_phase1", 2: BASE_DIR / "output_phase2"}
PHASE_YEARS = {1: "2000-2015", 2: "2016-2025"}
IND_ORDER = [i for d in DIM_NAMES for i in INDICATOR_DIMENSIONS[d]]
DIM_EN_COL = {d: rp.DIM_EN[d][0].lower().replace(" ", "_") for d in DIM_NAMES}


def margin_class(m):
    return np.where(m < 0.05, "<0.05", np.where(m < 0.10, "0.05-0.10", ">=0.10"))


def keywords(d: Path, n: int = 3) -> dict:
    kw = indikatoren.begriffe(d)
    return {t: ", ".join(g.sort_values("score", ascending=False)["keyword"].head(n)) for t, g in kw.groupby("topic")}


def eignung_efa(out: Path) -> str:
    """KMO und Bartlett-Test je Phase aus efa_summary.json (Schritt 3). Nur nach den neuen Rechenregeln (config.EFA_KMO_MIN):
    Dort zeigt das Paper Ladungen erst ab der Schwelle. Rueckgabe: Zeile fuer die Tabelle im README, sonst leer."""
    zeilen = []
    for ph, d in PHASES.items():
        f = d / "efa_summary.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        if "loadings_reported" not in s:
            continue
        rund = lambda w, k: None if w is None else round(float(w), k)
        zeilen.append({"phase": ph, "period": PHASE_YEARS[ph], "topics": s["n_topics"], "indicators": s["n_valid_indicators"],
                       "kmo": rund(s["kmo"], 3), "bartlett_chi2": rund(s["bartlett_chi2"], 1),
                       "bartlett_p": rund(s["bartlett_p"], 6), "kmo_threshold": s["kmo_min"],
                       "loadings_reported": "yes" if s["loadings_reported"] else "no",
                       "factors": s.get("n_reference") if s["loadings_reported"] else None})
    if not zeilen:
        return ""
    t = pd.DataFrame(zeilen).astype({"factors": "Int64"})
    t.to_csv(out / "factor_analysis_suitability.csv", index=False)
    return (f"| `factor_analysis_suitability.csv` | Kaiser-Meyer-Olkin measure and Bartlett test of the indicator correlations per "
            f"phase; factor loadings are reported from a KMO of {config.EFA_KMO_MIN} | {len(t)} |\n")


def zitationen_ohne_jahr(out: Path) -> tuple:
    """Die zwei Zitationsindikatoren mit und ohne die Publikationen des laufenden Jahres je Topic
    (sensitivity_latency_topics.csv, Sensitivitaet). Rueckgabe: Zeile fuer die Tabelle im README und ein Absatz, sonst leer."""
    teile, saetze = [], []
    for ph, d in PHASES.items():
        f, g = d / "sensitivity_latency_topics.csv", d / "sensitivity_latency_indicators.csv"
        if not f.is_file() or not g.is_file():
            continue
        t, z = pd.read_csv(f), pd.read_csv(g)
        t["configuration"] = t.pop("argmax_baseline").map(MEMB_LABEL)
        t["configuration_without"] = t.pop("argmax_without").map(MEMB_LABEL)
        t["configuration_changed"] = np.where(t.pop("changed"), "yes", "no")
        zahl = [c for c in t.columns if t[c].dtype.kind == "f"]
        t[zahl] = t[zahl].round(6)
        t.insert(1, "phase", ph)
        t.insert(2, "period", PHASE_YEARS[ph])
        teile.append(t)
        beide, je = z.iloc[-1], z[z["rho_indicator"].notna()]
        saetze.append(f"Phase {ph}: {int(beide['n_excluded'])} of {int(beide['n_publications'])} publications left out, rank "
                      "correlation " + ", ".join(f"{r.indicators} {r.rho_indicator:.2f}" for r in je.itertuples())
                      + f", dominant configuration changed for {int(beide['n_configuration_changed'])} of {len(t)} topics")
    if not teile:
        return "", ""
    name = f"topic_citation_indicators_without_{config.CURRENT_YEAR}.csv"
    alle = pd.concat(teile)
    alle.to_csv(out / name, index=False)
    zeile = (f"| `{name}` | The two citation indicators per topic with and without the publications of {config.CURRENT_YEAR}, which "
             f"had hardly been cited at the time of extraction, with the dominant configuration under both | {len(alle)} |\n")
    return zeile, (f"\nCitation indicators without {config.CURRENT_YEAR} (`{name}`; the suffix `_without` marks the values without that "
                   "year). " + "; ".join(saetze) + ".\n")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="supplement_rp")
    ap.add_argument("--run-dir", default=None,
                    help="Laufordner mit output_phase1/2 (Standard: Pipeline-Ordner)")
    a = ap.parse_args()
    if a.run_dir:
        run = Path(a.run_dir).resolve()
        PHASES[1], PHASES[2] = run / "output_phase1", run / "output_phase2"
    out = Path(a.out).resolve()
    out.mkdir(parents=True, exist_ok=True)

    dims, membs, inds = [], [], []
    for ph, d in PHASES.items():
        mem = pd.read_csv(d / "signal_memberships.csv", index_col=0)
        dim = pd.read_csv(d / "dimension_scores.csv", index_col=0)
        ind = indikatoren.lade(d)[IND_ORDER]
        kws = keywords(d)
        conf = mem[MEMB].idxmax(axis=1).map(MEMB_LABEL)
        cls = margin_class(mem["margin"].values)

        corr = ind.corr().round(4)
        corr.index.name = "indicator"
        corr.to_csv(out / f"indicator_correlations_phase{ph}.csv")

        base = pd.DataFrame({"topic": mem.index, "phase": ph, "period": PHASE_YEARS[ph],
                             "keywords_top3": [kws.get(t, "") for t in mem.index],
                             "configuration": conf.values, "margin": mem["margin"].round(4).values,
                             "margin_class": cls})
        dims.append(pd.concat([base, dim.rename(columns=DIM_EN_COL).round(4).reset_index(drop=True)], axis=1))
        membs.append(pd.concat([base, mem[MEMB].rename(columns=OUT_COL).round(4).reset_index(drop=True)], axis=1))
        inds.append(pd.concat([base[["topic", "phase", "period", "keywords_top3"]],
                               ind.round(6).reset_index(drop=True)], axis=1))

    pd.concat(dims).to_csv(out / "topic_dimension_scores.csv", index=False)
    pd.concat(membs).to_csv(out / "topic_memberships.csv", index=False)
    pd.concat(inds).to_csv(out / "topic_indicators.csv", index=False)

    nummern = list(PHASES)
    anzahl = {ph: len(x) for ph, x in zip(nummern, dims)}
    gesamt = sum(anzahl.values())
    k = len(IND_ORDER)
    phasen_wort = "both phases" if len(nummern) == 2 else "all phases"
    zeilen_korr = "\n".join(f"| `indicator_correlations_phase{ph}.csv` | Pearson correlations between the {k} indicators, "
                            f"Phase {ph} ({PHASE_YEARS[ph]}) | {k} |" for ph in nummern)
    satz_topics = ", ".join(f"Phase {ph} contains {anzahl[ph]} topics" for ph in nummern)
    zeile_efa = eignung_efa(out)
    zeile_zit, absatz_zit = zitationen_ohne_jahr(out)
    (out / "README_supplement.md").write_text(f"""# Supplementary data

All files contain derived quantities only: indicator values computed from the topic model,
dimension scores, membership values and margins. No bibliographic records, no raw data.

| File | Content | Rows |
|---|---|---|
{zeilen_korr}
| `topic_dimension_scores.csv` | Dimension scores (means of z-standardised indicators) per topic, {phasen_wort}, with dominant configuration and margin | {gesamt} |
| `topic_memberships.csv` | The four membership values per topic, {phasen_wort}, with margin and margin class | {gesamt} |
| `topic_indicators.csv` | The {k} indicator values per topic, {phasen_wort} | {gesamt} |
{zeile_efa}{zeile_zit}
Columns common to the three topic-level files: `topic` (identifier within the phase), `phase`, `period`,
`keywords_top3` (the three leading terms of the topic as in Supplementary Table S3: the highest-weighted terms of
its concatenated titles and abstracts under a TF-IDF weighting fitted on the publications).
The dimension-score and membership files additionally carry `configuration` (argmax of the four memberships), `margin`
(difference between the highest and the second-highest membership) and `margin_class`
(< 0.05, 0.05 to 0.10, >= 0.10).

These tables underlie the results reported in Section 4 of the manuscript and the corresponding supplementary figures.
{satz_topics}.
{absatz_zit}""", encoding="utf-8")

    print(f"geschrieben nach {out}:")
    for f in sorted(out.iterdir()):
        print(f"  {f.name} ({f.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
