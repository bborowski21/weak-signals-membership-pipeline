# Evaluations on finished runs

These scripts read the result files of finished runs and write numbers only. Each script explains its input, its output and its rules in the header (most of them in German). The versions used in December 2026 with `v2.7.0` are in the release of that version.

| Script | Question | Runs (December 2026, January 2027) |
|---|---|---|
| `main_findings.py` | What are the numbers behind the main findings of the paper: profiles of the configurations, openness, stability of topics and labels, robust Weak Signal topics? The plan `main_findings_paper.json` names the phases and runs. | H-20270101, C-20270101, G-20270101 |
| `wiederkehr_auswertung.py` | How often does each topic recur when the topics are formed again with 20 other random seeds, and which topics are robust? | C-20261222, C-20270101 |
| `kontrolle.py` | What changes in photonic integrated circuits (PIC) when the publications shared with quantum computing (QC) are left out? | K-20261222, K-20270101 |
| `zufall_weglassen.py` | How much would the topics of PIC change if the same number of randomly chosen publications were left out? | C-20261222 |
| `zerlege_nullmodell.py` | Which relations between the five dimensions move the shares of the four configurations away from the null model? Under the label rule of `v2.8.0` only the four dimensions in the label are paired. | Z-20261226, Z-20270101 |
| `zaehle_uebergaenge_verschoben.py` | Do the statements on transitions between phases hold when all phase boundaries lie one year earlier or later? Its self-test holds the numbers of `v2.7.0`, so it runs on that version only. | V-20261228 |

The transitions across the 20 clusterings (`uebergaenge_clusterungen.py`, runs U-20261223 and C-20270101) and the recurrence of topics under shifted boundaries (`grenzverschiebung.py`, runs G-20261223 and G-20270101) are in the main folder.

Three tests use invented data only (run them from the main folder):

```bash
python -I -B auswertungen/test_main_findings.py
python -I -B auswertungen/test_kontrolle.py .
python -I -B auswertungen/test_zerlege_nullmodell.py --wurzel . --reps 300 [--regel 2.7]
```
