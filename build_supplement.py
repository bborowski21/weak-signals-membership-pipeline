# -*- coding: utf-8 -*-
"""build_supplement.py

Erzeugt die Datendateien des Supplements zum Manuskript (Indikatorkorrelationen,
Dimensionswerte, Memberships, Indikatorwerte je Topic).
Enthalten sind ausschliesslich abgeleitete Groessen (Indikatorwerte, Zahl der Publikationen je Topic,
Dimensionsscores, Memberships, Margins); keine Rohdaten und keine bibliographischen Angaben aus Web of Science.
Die fuehrenden Begriffe je Topic stehen nur mit --begriffe darin (seit dem 29.12.2026). Sie stammen aus Titeln und
Abstracts; das Supplement nennt sie als nicht enthalten, solange sie nicht freigegeben sind. Ohne den Schalter liest
das Skript topic_keywords.csv nicht.

Aufruf im Pipeline-Ordner:  python3 build_supplement.py [--out supplement_rp] [--run-dir LAUFORDNER] [--begriffe]
Schreibt:
  indicator_correlations_phase<Nr>.csv              (Indikatoren mal Indikatoren, Pearson r; je Phase)
  topic_dimension_scores.csv                        (Topic, Phase, 5 Dimensionen, Konfiguration, Margin)
  topic_memberships.csv                             (Topic, Phase, 4 Memberships, Margin, Margin-Klasse)
  topic_indicators.csv                              (Topic, Phase, Zahl der Publikationen, Indikatoren)
  factor_analysis_suitability.csv                   (KMO und Bartlett-Test je Phase; nur nach den neuen Rechenregeln)
  topic_citation_indicators_without_<Jahr>.csv      (Topic, Phase, DI4 und IP2 mit und ohne das laufende Jahr; ebenso)
  indicator_breadth_correlations.csv                (Indikatoren gegen die Breite der Referenzen und der zitierenden Arbeiten; ebenso)
  README_supplement.md                              (jede Datei und jede Spalte, auf Englisch)
  check_data_files.py                               (Kopie; rechnet Werte, Zugehoerigkeiten und Margin aus den Indikatoren nach)
Laeufe vor V2.7 haben keine zugehoerigkeiten.csv: dann ohne Zahl der Publikationen und ohne Pruefskript.
Die Dateinamen tragen seit v2.4 keine S-Nummern mehr; die S-Nummern des Supplements
bezeichnen dort Tabellen und Abbildungen.
Pipeline V2.7: Der Indikatorsatz kommt aus config (die 18 Plaetze von V2.6). Phasen und Jahre setzt der Treiber
(PHASES, PHASE_YEARS), auch fuer Felder mit mehr als zwei Phasen.
Pipeline V2.8: which indicators enter a membership depends on config.LABEL_RULE. The README names them, and the copy of
check_data_files.py is set to the same rule.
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
import schicht18

MEMB = ["m_ws", "m_trend", "m_ec", "m_latent"]
# 30.09.: Spalte configuration traegt die Namen des Manuskripts (Entscheidung vom 06.09.), nicht mehr
# "Weak signal", "Emerging concept", "Latent/mixed". 12.10.: Die zweite Konfiguration heisst im Manuskript
# "Emergent", ihr Formelzeichen m_emergent; intern bleibt die Spalte m_ec. 7.12.: Die vierte Konfiguration
# heisst im Manuskript "Settled" (bis 29.12.2026 "Complement", davor "Latent"); intern bleibt die Spalte m_latent.
MEMB_LABEL = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Settled"}
# In den Datendateien des Supplements heisst die Spalte der vierten Konfiguration m_settled (bis 29.12.2026 m_complement).
OUT_COL = {"m_ec": "m_emergent", "m_latent": "m_settled"}   # Spaltennamen der Datendateien wie im Manuskript
PHASES = {1: BASE_DIR / "output_phase1", 2: BASE_DIR / "output_phase2"}
PHASE_YEARS = {1: "2000-2015", 2: "2016-2025"}
FELD = ""                                        # Kurzname des Felds fuer die Ueberschrift des README; setzt der Treiber (QC, PIC)
IND_ORDER = indikatoren.namen()
DIM_EN_COL = {d: rp.DIM_EN[d][0].lower().replace(" ", "_") for d in DIM_NAMES}
PRUEFSKRIPT = Path(__file__).resolve().parent / "check_data_files.py"
# Texte des README: Namen und Beschreibungen der Indikatoren wie in der Tabelle der Indikatoren im Manuskript
FELD_EN = {"QC": "quantum computing (QC)", "PIC": "photonic integrated circuits (PIC)"}
DIM_HOCH = {"EO": "epistemically open", "PE": "hard to perceive", "DS": "early in its development", "DI": "little diffused",
            "IP": "high impact potential"}
OHNE_DIM_HOCH = {"IP3": "diverse Keywords Plus (IP3 belongs to no dimension)"}
IND_EN = {
    "EO1": ("Vocabulary diversity", "diversity of the phrases across the publications (Rényi entropy of order 2)",
            "entropy, natural logarithm; 0 if all phrases were the same"),
    "EO2": ("Disciplinary spread", "diversity of the subject categories of the journals (Rényi entropy of order 2)",
            "entropy divided by the logarithm of the number of categories in the corpus; 0 to about 1"),
    "EO3": ("Semantic divergence", "how far the similarity between the publications lies below the expected one (cosine of embeddings)",
            "difference between two mean similarities; negative if the publications are more similar than expected"),
    "EO4": ("Cautious claims", "low certainty of the reported findings and frequency of hedges",
            "mean of two standardised measures; 0 is the average of the phase"),
    "EO5": ("Contextual diversity of words", "variety of the contexts in which the words of the topic occur elsewhere (cosine of embeddings)",
            "minus the natural logarithm of a mean similarity"),
    "PE1": ("Share of the literature", "mean annual share among the assigned publications (inverted rank)",
            "0 to 1; 0 is the topic with the largest share"),
    "PE2": ("Unassigned neighbourhood", "share of unassigned publications among the nearest neighbours of the topic",
            "0 to 1"),
    "PE3": ("Peripheral journals", "share of the publications in journals with few publications in the corpus",
            "0 to 1"),
    "DS1": ("Mean publication year", "mean over the publications of the topic",
            "0 is the first and 1 the last year of the phase"),
    "DS2": ("Recently coined terms", "share of phrases first used in the phase at most two years before the publication",
            "difference from the mean of all publications of the same year"),
    "DS3": ("Absence of reviews", "share of the publications that are not reviews",
            "0 to 1, smoothed towards the share of the phase"),
    "DI1": ("Connectedness of authorship", "few separate groups of co-authors among sampled publications",
            "0 to 1; 1 if all sampled publications are connected through their authors"),
    "DI2": ("Institutional concentration", "probability that two publications name the same institution",
            "probability"),
    "DI3": ("Country concentration", "concentration of the countries in the addresses of the authors (Herfindahl-Hirschman index)",
            "0 to 1"),
    "DI4": ("Citation inequality", "inequality of the year-normalised citations across the publications (Gini coefficient)",
            "0 to 1"),
    "IP1": ("Growth of share", "annual growth rate of the share of the topic",
            "(g + 0.5) / 1.5 for a growth rate g per year, limited to -0.5 to 1; a constant share gives 0.333"),
    "IP2": ("Citation trend across cohorts", "association between publication year and citation percentile (Kendall's tau-b)",
            "-1 to 1; 0 is no association"),
    "IP3": ("Diversity of Keywords Plus", "diversity of the index terms derived from the titles of the cited references (Rényi entropy of order 2)",
            "entropy, natural logarithm; 0 if all index terms were the same"),
}


def margin_class(m):
    return np.where(m < 0.05, "<0.05", np.where(m < 0.10, "0.05-0.10", ">=0.10"))


def keywords(d: Path, n: int = 3) -> dict:
    kw = indikatoren.begriffe(d)
    return {t: ", ".join(g.sort_values("score", ascending=False)["keyword"].head(n)) for t, g in kw.groupby("topic")}


def publikationen(ph, d: Path, topics):
    """Zahl der Publikationen je Topic in der Reihenfolge von topics (Spalte n in zugehoerigkeiten.csv aus Schritt 2). None fuer
    Laeufe vor V2.7, in denen die Datei fehlt."""
    f = d / "zugehoerigkeiten.csv"
    if not f.is_file():
        return None
    n = pd.read_csv(f, usecols=["topic", "n"]).set_index("topic")["n"]
    if not (n.index.is_unique and set(n.index) == set(topics)):
        raise SystemExit(f"Phase {ph}: signal_memberships.csv und zugehoerigkeiten.csv nennen nicht dieselben Topics; nichts geschrieben")
    if not ((n > 0) & (n == n.round())).all():
        raise SystemExit(f"Phase {ph}: zugehoerigkeiten.csv enthaelt keine gueltige Zahl von Publikationen je Topic; nichts geschrieben")
    return n.loc[list(topics)].astype(int).to_numpy()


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
        t[zahl] = t[zahl].round(9)
        t.insert(1, "phase", ph)
        t.insert(2, "period", PHASE_YEARS[ph])
        teile.append(t)
        beide, je = z.iloc[-1], z[z["rho_indicator"].notna()]
        saetze.append(f"Phase {ph} ({PHASE_YEARS[ph]}): {int(beide['n_excluded']):,} of {int(beide['n_publications']):,} publications are left out. The rank correlation "
                      "between the values with and without them is " + " and ".join(f"{r.rho_indicator:.2f} for {r.indicators}" for r in je.itertuples())
                      + f". The dominant configuration changes for {int(beide['n_configuration_changed'])} of {len(t)} topics.")
    if not teile:
        return "", ""
    name = f"topic_citation_indicators_without_{config.CURRENT_YEAR}.csv"
    alle = pd.concat(teile)
    alle.to_csv(out / name, index=False)
    zeile = (f"| `{name}` | The two citation indicators per topic with and without the publications of {config.CURRENT_YEAR}, which "
             f"had hardly been cited at the time of extraction, with the dominant configuration under both | {len(alle)} |\n")
    return zeile, f"\n**Citation indicators without {config.CURRENT_YEAR}** (`{name}`). " + " ".join(saetze) + "\n"


def breitenmasse(out: Path) -> str:
    """Rangkorrelation jedes Indikators mit den zwei Breitenmassen je Phase, mit Intervall (external_validation_corr_bootstrap.csv aus
    Schritt 3b, nur nach den neuen Rechenregeln). Rueckgabe: Zeile fuer die Tabelle im README, sonst leer."""
    teile = []
    for ph, d in PHASES.items():
        f = d / "external_validation_corr_bootstrap.csv"
        if not f.is_file():
            continue
        t = pd.read_csv(f)
        t = t.assign(breadth_of=t["external"].map({"RTW": "references", "CTW": "citing literature"}), phase=ph, period=PHASE_YEARS[ph])
        if t["breadth_of"].isna().any() or sorted(t["indicator"]) != sorted(2 * IND_ORDER):
            raise SystemExit(f"Phase {ph}: {f.name} nennt nicht die {len(IND_ORDER)} Indikatoren mal zwei Breitenmasse; Schritt 3b dieser Phase neu rechnen")
        teile.append(t[["phase", "period", "breadth_of", "indicator", "spearman_rho", "ci_low", "ci_high", "n_topics"]].round(4))
    if not teile:
        return ""
    alle = pd.concat(teile)
    alle.to_csv(out / "indicator_breadth_correlations.csv", index=False)
    return ("| `indicator_breadth_correlations.csv` | Spearman correlations of every indicator with the breadth of the references and of the "
            "citing literature (median over the publications of a topic), per phase, with 95 per cent intervals from a bootstrap over the "
            f"topics | {len(alle)} |\n")


def nach_topic(ph, mem, dim, ind) -> tuple:
    """Die drei Tabellen einer Phase in der Reihenfolge der Topics von mem, verbunden ueber die Nummer des Topics. Nennen sie nicht
    dieselben Topics, haelt das Skript an, statt Zeilen nach ihrer Position zu verbinden (Pruefbericht vom 21.12.2026, Nr. 38)."""
    for name, x in (("dimension_scores.csv", dim), (config.INDICATOR_FILE, ind)):
        if not (mem.index.is_unique and x.index.is_unique and set(mem.index) == set(x.index)):
            raise SystemExit(f"Phase {ph}: signal_memberships.csv und {name} nennen nicht dieselben Topics; nichts geschrieben")
    return dim.loc[mem.index], ind.loc[mem.index]


def ersetzte_werte() -> str:
    """Absatz fuer das README: je Phase die Indikatoren, die in keine Zugehoerigkeit eingehen, und die Werte, die durch den Median
    der Phase ersetzt sind (schritt2_18_ergebnis.json aus Schritt 2). Leer, wenn es beides nicht gibt oder die Datei fehlt
    (Laeufe vor V2.7)."""
    saetze = []
    for ph, d in PHASES.items():
        f = d / "schritt2_18_ergebnis.json"
        e = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        aus = e.get("ausgefallene_plaetze") or {}
        ersetzt = {p: n for p, n in (e.get("ersetzt_durch_median") or {}).items() if p not in aus and n}
        teile = [", ".join(aus) + " left out"] if aus else []
        if ersetzt:
            teile.append(", ".join(f"{p} filled in for {n}" for p, n in ersetzt.items()) + f" of {e['topics']} topics")
        if teile:
            saetze.append(f"Phase {ph} ({PHASE_YEARS[ph]}): " + "; ".join(teile) + ".")
    return ("\n**Indicators left out or filled in.** An indicator does not enter the scores and memberships of a phase if it could not be computed there or "
            "hardly varies (standard deviation of at most 0.01). `topic_indicators.csv` keeps its column. A missing value is filled in with the median of the phase. "
            + " ".join(saetze) + "\n") if saetze else ""


def zum_etikett() -> str:
    """Paragraph of the README: which indicators decide the dominant configuration under the label rule in force."""
    drin = schicht18.plaetze_des_etiketts()
    if len(drin) == len(IND_ORDER):
        return ""
    zahl = {12: "Twelve"}.get(len(drin), str(len(drin)))
    return (f"\n**Indicators behind the dominant configuration.** {zahl} of the {len(IND_ORDER)} indicators enter a membership: {', '.join(drin)}. "
            "The others are reported for every topic but do not decide its configuration: " + ", ".join(i for i in IND_ORDER if i not in drin) + ".\n")


def pruefskript(ziel: Path) -> None:
    """Copy of check_data_files.py for the data files, with its constant LABEL set to the label rule in force."""
    zeilen = PRUEFSKRIPT.read_text(encoding="utf-8").splitlines(keepends=True)
    stellen = [i for i, z in enumerate(zeilen) if z.startswith("LABEL = ")]
    if len(stellen) != 1:
        raise SystemExit("check_data_files.py sets LABEL not exactly once; nothing written")
    zeilen[stellen[0]] = f'LABEL = "{config.LABEL_RULE}"\n'
    ziel.write_text("".join(zeilen), encoding="utf-8")


def tabelle(zeilen, kopf=("Column", "Meaning")) -> str:
    """Markdown-Tabelle aus Zeilen (Tupel von Texten)."""
    return "\n".join(["| " + " | ".join(kopf) + " |", "|" + "---|" * len(kopf)] + ["| " + " | ".join(str(x) for x in z) + " |" for z in zeilen]) + "\n"


def spalten(out: Path, publ: bool, begriffe: bool) -> str:
    """Abschnitt des README, der jede Spalte jeder geschriebenen Datei erklaert (test_datendateien.py prueft die Vollstaendigkeit)."""
    code = {d: rp.DIM_EN[d][1] for d in DIM_NAMES}
    art = [("`configuration`", "Dominant configuration: the one with the highest membership (Weak Signal, Emergent, Trend or Settled)"),
           ("`margin`", "Difference between the highest and the second-highest membership"),
           ("`margin_class`", "Range in which the margin lies: `<0.05`, `0.05-0.10` (0.05 to below 0.10) or `>=0.10`")]
    teile = ["### All files with one row per topic\n",
             tabelle([("`topic`", "Number of the topic within its phase, as in the supplementary material (T12 there is topic 12 of its phase)"),
                      ("`phase`", "Number of the phase"), ("`period`", "First and last year of the phase")]
                     + ([("`keywords_top3`", "The three leading terms of the topic: the highest-weighted terms of its concatenated titles and abstracts "
                          "under a TF-IDF weighting fitted on the publications")] if begriffe else [])),
             "### `topic_indicators.csv`\n",
             "Every indicator is oriented so that a higher value points in the direction given in the last column. The values are not yet standardised; the third column gives their scale.\n",
             tabelle(([("`publications`", "Number of publications assigned to the topic", "count", "")] if publ else [])
                     + [(f"`{i}`", f"{IND_EN[i][0]}: {IND_EN[i][1]}", IND_EN[i][2], DIM_HOCH[code[d]]) for d in DIM_NAMES for i in INDICATOR_DIMENSIONS[d]]
                     + [(f"`{i}`", f"{IND_EN[i][0]}: {IND_EN[i][1]}", IND_EN[i][2], OHNE_DIM_HOCH[i]) for i in config.INDICATORS_WITHOUT_DIMENSION],
                     ("Column", "Meaning", "Scale", "High value")),
             "### `topic_dimension_scores.csv`\n",
             "A score is the mean of the standardised indicators of its dimension; zero is the mean of all topics of the phase. The standard deviation used here "
             "divides by the number of topics, not by that number minus one.\n",
             tabelle(art + [(f"`{DIM_EN_COL[d]}`", f"Score of the dimension {rp.DIM_EN_NEUTRAL[d].lower()} ({code[d]}); high: {DIM_HOCH[code[d]]}") for d in DIM_NAMES]),
             "### `topic_memberships.csv`\n",
             tabelle(art + [(f"`{OUT_COL.get(m, m)}`", f"Membership in the configuration {MEMB_LABEL[m]}, between 0 and 1; the four memberships need not add up to 1") for m in MEMB]),
             "### `indicator_correlations_phase<N>.csv`\n",
             "The matrix is symmetric.\n",
             tabelle([("`indicator`", "Code of the indicator in the row"), (f"`{IND_ORDER[0]}` to `{IND_ORDER[-1]}`", "Pearson correlation with the indicator in the column, over the topics of the phase")])]
    if (out / "factor_analysis_suitability.csv").is_file():
        teile += ["### `factor_analysis_suitability.csv`\n",
                  tabelle([("`phase`, `period`", "As above"), ("`topics`", "Number of topics"), ("`indicators`", "Number of indicators used"), ("`kmo`", "Kaiser-Meyer-Olkin measure of sampling adequacy"),
                           ("`bartlett_chi2`", "Test statistic of Bartlett's test of sphericity"), ("`bartlett_p`", "Its p value; 0.0 stands for a value below 0.000001"),
                           ("`kmo_threshold`", "Kaiser-Meyer-Olkin measure from which factor loadings are reported"), ("`loadings_reported`", "`yes` if the phase reaches it, otherwise `no`"),
                           ("`factors`", "Number of factors by parallel analysis; empty if no loadings are reported")])]
    zit = sorted(out.glob("topic_citation_indicators_without_*.csv"))
    if zit:
        jahr = zit[0].stem.rsplit("_", 1)[1]
        teile += [f"### `{zit[0].name}`\n",
                  f"The suffix `_without` marks the values without the publications of {jahr}.\n",
                  tabelle([("`DI4`, `DI4_without`", "Citation inequality"), ("`IP2`, `IP2_without`", "Citation trend across cohorts"), ("`margin`, `margin_without`", "Margin"),
                           ("`configuration`, `configuration_without`", "Dominant configuration"), ("`configuration_changed`", "`yes` if the two configurations differ, otherwise `no`")])]
    if (out / "indicator_breadth_correlations.csv").is_file():
        teile += ["### `indicator_breadth_correlations.csv`\n",
                  "The breadth of the references is the number of different Web of Science subject categories among the references of a publication, the breadth of the citing "
                  "literature the same number among the publications that cite it. For a topic, the median over its publications counts.\n",
                  tabelle([("`phase`, `period`", "As above"), ("`breadth_of`", "`references` or `citing literature`"), ("`indicator`", "Code of the indicator"),
                           ("`spearman_rho`", "Rank correlation of the indicator with the breadth, over the topics of the phase"),
                           ("`ci_low`, `ci_high`", "95 per cent interval from a bootstrap over the topics"), ("`n_topics`", "Number of topics with both values")])]
    return "\n".join(teile)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="supplement_rp")
    ap.add_argument("--run-dir", default=None,
                    help="Laufordner mit output_phase1/2 (Standard: Pipeline-Ordner)")
    ap.add_argument("--begriffe", action="store_true",
                    help="die drei fuehrenden Begriffe je Topic mit ausgeben (Spalte keywords_top3); nur, wenn sie freigegeben sind")
    a = ap.parse_args()
    if a.run_dir:
        run = Path(a.run_dir).resolve()
        PHASES[1], PHASES[2] = run / "output_phase1", run / "output_phase2"
    out = Path(a.out).resolve()

    geladen, publ = {}, {}                       # erst alle Phasen lesen und pruefen, dann schreiben
    for ph, d in PHASES.items():
        mem = pd.read_csv(d / "signal_memberships.csv", index_col=0)
        geladen[ph] = (mem, *nach_topic(ph, mem, pd.read_csv(d / "dimension_scores.csv", index_col=0), indikatoren.lade(d)[IND_ORDER]))
        publ[ph] = publikationen(ph, d, mem.index)
    mit_zahl = all(x is not None for x in publ.values())
    if not mit_zahl:
        print("ohne Zahl der Publikationen je Topic und ohne check_data_files.py: zugehoerigkeiten.csv fehlt (Lauf vor V2.7)")
    out.mkdir(parents=True, exist_ok=True)

    dims, membs, inds = [], [], []
    for ph, d in PHASES.items():
        mem, dim, ind = geladen[ph]
        conf = mem[MEMB].idxmax(axis=1).map(MEMB_LABEL)
        cls = margin_class(mem["margin"].values)

        corr = ind.corr().round(4)
        corr.index.name = "indicator"
        corr.to_csv(out / f"indicator_correlations_phase{ph}.csv")

        kopf = pd.DataFrame({"topic": mem.index, "phase": ph, "period": PHASE_YEARS[ph]})
        if a.begriffe:
            kws = keywords(d)
            kopf["keywords_top3"] = [kws.get(t, "") for t in mem.index]
        base = kopf.assign(configuration=conf.values, margin=mem["margin"].round(4).values, margin_class=cls)
        dims.append(pd.concat([base, dim.rename(columns=DIM_EN_COL).round(4).reset_index(drop=True)], axis=1))
        membs.append(pd.concat([base, mem[MEMB].rename(columns=OUT_COL).round(4).reset_index(drop=True)], axis=1))
        if mit_zahl:
            kopf = kopf.assign(publications=publ[ph])
        inds.append(pd.concat([kopf, ind.round(9).reset_index(drop=True)], axis=1))   # nine decimals: with six, a near tie in PIC tips in one variant

    pd.concat(dims).to_csv(out / "topic_dimension_scores.csv", index=False)
    pd.concat(membs).to_csv(out / "topic_memberships.csv", index=False)
    pd.concat(inds).to_csv(out / "topic_indicators.csv", index=False)
    if mit_zahl:
        pruefskript(out / PRUEFSKRIPT.name)
    elif (out / PRUEFSKRIPT.name).exists():
        (out / PRUEFSKRIPT.name).unlink()

    nummern = list(PHASES)
    anzahl = {ph: len(x) for ph, x in zip(nummern, dims)}
    gesamt = sum(anzahl.values())
    k = len(IND_ORDER)
    korr = (f"| `indicator_correlations_phase{nummern[0]}.csv`" + (f" to `indicator_correlations_phase{nummern[-1]}.csv`" if len(nummern) > 1 else "")
            + f" | Pearson correlations between the {k} indicators, one file per phase | {k} |\n")
    zeilen = (f"| `topic_indicators.csv` | The {k} indicator values" + (" and the number of publications" if mit_zahl else "") + f" of every topic | {gesamt} |\n"
              f"| `topic_dimension_scores.csv` | The five dimension scores, the dominant configuration and the margin of every topic | {gesamt} |\n"
              f"| `topic_memberships.csv` | The four memberships and the margin of every topic | {gesamt} |\n" + korr + eignung_efa(out))
    zeile_zit, absatz_zit = zitationen_ohne_jahr(out)
    zeilen += zeile_zit + breitenmasse(out)
    if mit_zahl:
        zeilen += ("| `check_data_files.py` | Script that recomputes the dimension scores, memberships and margins from the indicator values and compares them with "
                   "the files | |\n")
    phasen = tabelle([(ph, PHASE_YEARS[ph], anzahl[ph]) + ((int(publ[ph].sum()),) if mit_zahl else ()) for ph in nummern],
                     ("Phase", "Years", "Topics") + (("Publications assigned to a topic",) if mit_zahl else ()))
    pruefen = ("\n## Checking the files\n\n`python3 check_data_files.py` recomputes the dimension scores, the memberships and the margins from the indicator values and "
               "compares them with the files. It needs no further packages; the full calculation is described at the top of the script. With `--variants`, it also "
               f"recomputes the {len(schicht18.varianten())} variants of the memberships. Indicator values are given with nine decimals, scores, memberships and margins with four; the "
               "recomputed values therefore agree within 0.0001.\n") if mit_zahl else ""
    notizen = zum_etikett() + ersetzte_werte() + absatz_zit
    notizen = "\n## Notes\n" + notizen if notizen else ""
    titel = f"Data files: {FELD_EN.get(FELD, FELD)}" if FELD else "Data files"
    begriffe_satz = "" if a.begriffe else " The leading terms of the topics are not included either."
    (out / "README_supplement.md").write_text(f"""# {titel}

These files accompany the paper and its supplementary material. They contain derived quantities only. They contain no
records, titles, abstracts or other bibliographic data, and they leave out the text embeddings and the fitted topic
models, because parts of the licensed texts could be reconstructed from them.{begriffe_satz}

The tables are comma-separated text files (UTF-8, decimal point) with the column names in the first row.

## Files

| File | Content | Rows |
|---|---|---|
{zeilen}
## Phases

{phasen}
## Columns

{spalten(out, mit_zahl, a.begriffe)}{pruefen}{notizen}""", encoding="utf-8")

    print(f"geschrieben nach {out}:")
    for f in sorted(out.iterdir()):
        print(f"  {f.name} ({f.stat().st_size / 1024:.0f} kB)")


if __name__ == "__main__":
    main()
