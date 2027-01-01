# Weak-signal membership pipeline

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.20283613.svg)](https://doi.org/10.5281/zenodo.20283613)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)](https://www.python.org/downloads/)

Analysis code for measuring weak signals in the scientific literature. The pipeline takes the publications of a research field, groups them into topics, and measures every topic with eighteen indicators on five dimensions: perceptibility, diffusion, developmental stage, epistemic openness and impact potential. From these it derives, for every topic, a membership between 0 and 1 in four configurations: Weak Signal, Emergent, Trend and Settled. The margin between the two highest memberships shows how clearly one configuration prevails.

The results describe topics within a given period. They do not predict which topics will grow.

## Versions

| Used in | Version | Indicators | DOI |
|---|---|---|---|
| Paper (in preparation) | `v2.8.0` | 18, twelve of them in the label | see the Zenodo record |
| Earlier draft of the paper | `v2.7.0` | 18, all of them in the label | see the Zenodo record |
| Earlier analysis for the paper | `v2.5.2` | 16 | [10.5281/zenodo.23325501](https://doi.org/10.5281/zenodo.23325501) |
| Master's thesis | `v2.2` | 16 | see the Zenodo record |

All versions share the concept DOI [10.5281/zenodo.20283613](https://doi.org/10.5281/zenodo.20283613), which always leads to the newest one. The README of each version describes its own state; `CHANGELOG.md` lists the changes (in German).

Up to `v2.7.0` the fourth configuration was called Complement. Result files of the runs keep this key.

## The label

Every topic is measured with all eighteen indicators. Since `v2.8.0` only twelve of them decide which configuration dominates: the indicators of perceptibility, developmental stage and diffusion, and two of the three indicators of impact potential (IP1, IP2). Epistemic openness (EO1 to EO5) is measured and reported but does not enter the label, because the paper asks whether weak signals are open to interpretation. The diversity of Keywords Plus (IP3) stays out as well: it correlates with openness. It belongs to no dimension and is reported on its own.

`LABEL_RULE` in `config.py` sets the rule: `"2.8"` is the one above, `"2.7"` the label of `v2.7.0` from all eighteen indicators, reproduced digit for digit. The rule was changed after the results of `v2.7.0` were known. Both versions of the label are computed in every run; the older one is among the 20 variants.

## What the repository contains

It contains the code, the configuration, the table of fields and phases, the tests, and an invented example that runs without any licensed data.

It does not contain publication records. They come from the Web of Science and may not be passed on. Results per topic are not part of the repository either.

## Try it with invented data

The example invents two fields with artificial words, authors and references: `bsp_vier` with four phases and `bsp_eins` with a single phase. Small stand-ins replace the language models, so no model has to be downloaded and a few packages are enough.

```bash
python3.12 -m venv .venv && source .venv/bin/activate
pip install numpy pandas scipy scikit-learn umap-learn hdbscan factor_analyzer "matplotlib<3.11" seaborn pillow tabulate
python -B phasenschalter/beispiel.py ../example --ersatz
cp -r ../example/ersatz/Modelle ..
```

`beispiel.py` prints one command per field. Each command runs the whole chain, from the exported records to the data files of the supplement, writes to `output_bsp_vier/` or `output_bsp_eins/` and ends with `FERTIG` (finished). On two processor cores the field with one phase takes about four minutes, the field with four phases about a quarter of an hour. The results say nothing about research; they show that the chain works and what it writes.

## Run it on your own field

Install the full environment first: `pip install -r requirements.txt`, or `requirements.lock.txt` for the exact versions behind the paper.

1. **Records.** Put the exports of the field into one folder (see [Input](#input)).
2. **Phases.** `phasenschalter/phasenwahl.py` counts the publications per year and finds the years in which their growth rate changes. Enter the field and its phases in `phasenschalter/phasen.json`.
3. **Language models.** `all-MiniLM-L6-v2` is downloaded on the first run, in the revision fixed in `config.py`. The model for the certainty of sentences, `pedropei/sentence-level-certainty` from the Hugging Face Hub, has to lie in `../Modelle/sentence-level-certainty/` next to this folder.
4. **Run.** One command per field:

```bash
python -I -B phasenschalter/felder_lauf.py --feld <field> --lauf <run id> --kati <folder with the exports>
```

The driver records the settings, inputs and checksums of every step. A second call skips the steps that are already done, and stops if data or phases have changed.

### Stages of a run

| Stage | What it does | Main scripts |
|---|---|---|
| `daten` | reads the exports, cleans the texts, assigns the publications to phases | `prepare_kati_data.py`, `clean_pipeline_data.py` |
| `einheiten` | forms topics per phase (sentence embeddings, UMAP, HDBSCAN), links topics of consecutive phases, computes reference coherence and topic quality | `step01_topic_modeling.py`, `step01b_cross_phase_matching.py`, `step02b_run_with_kati.py`, `step03c_topic_quality.py` |
| `saat` | copies the topics into the results folder and verifies their checksums | `phasenschalter/felder_lauf.py` |
| `schritt2` | computes the eighteen indicators, the five dimension scores, the four memberships and their 20 variants | `phasenschalter/schritt2_18.py` |
| `ergebnis` | writes one table per phase for indicators, dimensions and memberships | `ergebnis18.py` |
| `efa` | exploratory factor analysis of the indicators | `step03_efa_pca.py` |
| `validierung` | relates the indicators to two measures of disciplinary breadth | `step03b_external_validation.py` |
| `abbildungen` | figures per phase | `step04_visualizations.py` |
| `kreuz` | configurations of linked topics in consecutive phases | `step06_cross_phase_transitions.py` |
| `robustheit` | noise, two null models, standardisation, Monte Carlo runs | `perturbation_experiment.py`, `nullmodel_experiment.py`, `nullmodel_class_shares.py`, `standardisation_variants.py`, `monte_carlo_baender.py` |
| `sensitivitaet` | parameters, random seeds, incomplete last year | `step05_sensitivity.py` |
| `manuskript` | figures per pair of phases | `paper_figures_rp.py` |
| `supplement` | data files, with a script that recomputes them from the indicator values | `build_supplement.py`, `check_data_files.py` |

`--nur <stages>` runs selected stages.

## The runs behind the paper

All runs use the two fields quantum computing (`quantum`, four phases from 1991 to 2026) and photonic integrated circuits (`pic`, one phase from 2001 to 2026).

The topics and the values of the eighteen indicators come from the runs of December 2026 with `v2.7.0` (second table). `v2.8` takes them over unchanged and computes everything that depends on the label again. The names of the output folders keep the run ids of December; the new runs lie in `prior/v26/<run id>/` within them.

| Run | Content | Script |
|---|---|---|
| H-20270101 | label, margin, 20 variants, noise, null models, Monte Carlo runs, transitions and sensitivity of both fields | `phasenschalter/felder_lauf.py` (`--satzwerte-von H-20261222`) |
| Z-20270101 | relations between the dimensions that move the shares of the configurations | `auswertungen/zerlege_nullmodell.py` |
| C-20270101 | 20 further clusterings per phase: recurrence of the topics, transitions between phases, robust topics; the indicator values of every clustering are kept | `phasenschalter/schritt2_18.py` (`--sens-nur wiederkehr,uebergaenge`), `auswertungen/wiederkehr_auswertung.py`, `uebergaenge_clusterungen.py` |
| G-20270101 | all phase boundaries one year earlier or later | `phasenschalter/felder_lauf.py`, `grenzverschiebung.py` |
| K-20270101 | photonic integrated circuits without the publications that also belong to quantum computing | `phasenschalter/felder_lauf.py`, `auswertungen/kontrolle.py` |
| F-20270101, F-20270101-C | fixed windows of five years in quantum computing, with 20 further clusterings per window | `phasenschalter/felder_lauf.py`, `phasenschalter/schritt2_18.py`, `uebergaenge_clusterungen.py` |

Runs of December 2026 with `v2.7.0`:

| Run | Content | Script |
|---|---|---|
| H-20261222 | main analysis of both fields | `phasenschalter/felder_lauf.py` |
| K-20261222 | control analysis: photonic integrated circuits without the publications that also belong to quantum computing | `phasenschalter/uebernahme.py`, `phasenschalter/felder_lauf.py`, `auswertungen/kontrolle.py` |
| C-20261222 | topics formed again with 20 other random seeds; robust topics | `phasenschalter/schritt2_18.py` (`--sens-nur wiederkehr`), `auswertungen/wiederkehr_auswertung.py`, `auswertungen/zufall_weglassen.py` |
| G-20261223 | all phase boundaries one year earlier or later | `phasenschalter/felder_lauf.py`, `grenzverschiebung.py` |
| U-20261223 | transitions between phases across the 20 clusterings; reliability on halves of the publications | `phasenschalter/schritt2_18.py` (`--sens-nur uebergaenge,halbierung,ds2_feld`), `uebergaenge_clusterungen.py` |
| Z-20261226 | relations between the dimensions that move the shares of the configurations | `auswertungen/zerlege_nullmodell.py` |
| V-20261228 | transitions between phases under shifted boundaries | `auswertungen/zaehle_uebergaenge_verschoben.py` |

`auswertungen/main_findings.py` computes the numbers behind the main findings from the tables of runs H-20270101, C-20270101 and G-20270101: the profiles of the configurations, openness, the stability of topics and labels, and the robust Weak Signal topics.

Figures 2 to 5 of the paper come from `paper_figures_core.py`, which draws these numbers. The figures of the supplement come from `paper_figures_felder.py`, which draws both fields side by side, and from `paper_figures_rp.py`. Every script explains its input, output and options in its header.

## Input

The pipeline reads one folder per field with these CSV files. `<name>` is the name of the field in the table of phases.

| File | Columns |
|---|---|
| `QC_<name>_01.csv` | `UID`, `title`, `year`, `abstract`, `docTypeList`, `timescited`, `doi` |
| `QC_<name> journals.csv` | `UID`, `journal` |
| `QC_<name>_auto KW.csv` | `uid`, `autotagList` (Keywords Plus) |
| `QC_<name>_manual KW.csv` | `uid`, `manualtagList` (author keywords) |
| `QC_<name> WoS Categories.csv` | `uid`, `topicNameL`, `RTW`, `CTW` (subject categories; breadth of the references and of the citing literature) |
| `QC_<name> Adress Org.csv` | `uid`, `orgList`, `adrList` |
| `QC_<name> Countries.csv` | `uid`, `countryList`, `countryCount` |
| `QC_<name> Authors ORCID.csv` | `uid`, `author`, `orcid` |
| `QC_<name> References.csv` | `UID`, `UID_ref` |
| `QC_<name> Citation Topics.csv` | `UID`, `cTopicLabel`, `type` (optional) |

Lists within a cell are separated by `|`. The example writes exactly these files.

## Main settings

| Setting | Value | Where |
|---|---|---|
| Sentence embeddings | `all-MiniLM-L6-v2`, fixed revision | `config.py` |
| UMAP | 15 dimensions, 15 neighbours, cosine distance, seed 42 | `config.py`, `step01_topic_modeling.py` |
| HDBSCAN | at least 25 publications per topic, `min_samples` 8 | `config.py` |
| Linking of topics | similarity of the embeddings (weight 0.6) and overlap of the 15 leading terms (weight 0.4), mutually best matches | `step01b_cross_phase_matching.py` |
| Label | `LABEL_RULE` "2.8": twelve indicators | `config.py` |
| Memberships | sigmoid with slope 1, weight 0.5 for impact potential in Trend | `config.py`, `schicht18.py` |
| Fields and phases | one entry per field | `phasenschalter/phasen.json` |

## Tests

The tests use invented data only. For example:

```bash
python -I -B test_schicht18.py                       # memberships, both label rules
python -I -B phasenschalter/test_schritt2_18.py      # indicators and memberships of step 2
python -I -B phasenschalter/test_phasenwahl.py       # choice of phases
python -I -B phasenschalter/test_kette.py            # whole chain on the invented fields
python -I -B test_datendateien.py                    # data files of the supplement and their check script
python -I -B auswertungen/test_main_findings.py      # numbers behind the main findings
python -I -B test_paper_figures_core.py              # Figures 2 to 5 of the paper
```

All tests follow the pattern `test_*.py`; `phasenschalter/LIESMICH.md` lists the calls. `phasenschalter/eingebaute_fehler.py` builds errors into two modules and checks that the tests notice every one of them.

## Environment

`requirements.lock.txt` holds the exact versions of the runs behind the paper (Python 3.12.7 on macOS, arm64), `requirements.txt` the ranges. UMAP and HDBSCAN can give slightly different topics on other systems. The 20 clusterings with other random seeds (run C-20270101) give an idea of how much such differences matter.

## Structure

| Folder | Content |
|---|---|
| main folder | steps of the pipeline, figures, robustness checks, tests |
| `phasenschalter/` | driver, table of fields and phases, step 2 with the eighteen indicators, choice of phases, example |
| `auswertungen/` | evaluations on finished runs |
| `v26_entwicklung/`, `v26_explorativ/`, `v26_zweitumsetzung/` | development of the eighteen indicators and its independent second implementation |
| `berichteter_lauf/`, `archiv_v25/` | records and older scripts of the earlier analysis with sixteen indicators |

File names of results, their columns, the figures and this README are in English. Messages, older comments and the detailed documentation (`LIESMICH_V2.7.md`, `phasenschalter/LIESMICH.md`) are in German, comments written since `v2.8.0` in English.

## Citation

```bibtex
@misc{borowski_weak_2027,
  author    = {Borowski, Ben-Nicholas},
  title     = {Weak-signal membership pipeline: topic model, eighteen indicators
               and four configurational memberships},
  version   = {v2.8.0},
  year      = {2027},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.20283613},
  url       = {https://doi.org/10.5281/zenodo.20283613}
}
```

This is the concept DOI. The DOI of the version is on the Zenodo record.

## Licence

MIT, see `LICENSE`. The language models are not part of the repository and have their own licences.
