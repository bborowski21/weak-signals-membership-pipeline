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
  README_supplement.md
Die Dateinamen tragen seit v2.4 keine S-Nummern mehr; die S-Nummern des Supplements
bezeichnen dort Tabellen und Abbildungen.
Pipeline V2.7: Der Indikatorsatz kommt aus config (die 18 Plaetze von V2.6). Phasen und Jahre setzt der Treiber
(PHASES, PHASE_YEARS), auch fuer Felder mit mehr als zwei Phasen.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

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
    kw = pd.read_csv(d / "topic_keywords.csv")
    return {t: ", ".join(g.sort_values("score", ascending=False)["keyword"].head(n)) for t, g in kw.groupby("topic")}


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
    (out / "README_supplement.md").write_text(f"""# Supplementary data

All files contain derived quantities only: indicator values computed from the topic model,
dimension scores, membership values and margins. No bibliographic records, no raw data.

| File | Content | Rows |
|---|---|---|
{zeilen_korr}
| `topic_dimension_scores.csv` | Dimension scores (means of z-standardised indicators) per topic, {phasen_wort}, with dominant configuration and margin | {gesamt} |
| `topic_memberships.csv` | The four membership values per topic, {phasen_wort}, with margin and margin class | {gesamt} |
| `topic_indicators.csv` | The {k} indicator values per topic, {phasen_wort} | {gesamt} |

Columns common to the three topic-level files: `topic` (identifier within the phase), `phase`, `period`,
`keywords_top3` (the three leading terms of the topic as in Supplementary Table S3: the highest-weighted terms of
its concatenated titles and abstracts under a TF-IDF weighting fitted on the publications).
The dimension-score and membership files additionally carry `configuration` (argmax of the four memberships), `margin`
(difference between the highest and the second-highest membership) and `margin_class`
(< 0.05, 0.05 to 0.10, >= 0.10).

These tables underlie the results reported in Section 4 of the manuscript and the corresponding supplementary figures.
{satz_topics}.
""", encoding="utf-8")

    print(f"geschrieben nach {out}:")
    for f in sorted(out.iterdir()):
        print(f"  {f.name} ({f.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
