# Evaluations on finished runs

These scripts read the result files of finished runs and write numbers only. They are kept as they were used, so that their checksums match the records of the runs. Each script explains its input, its output and its rules in the header (in German).

| Script | Question | Run |
|---|---|---|
| `wiederkehr_auswertung.py` | How often does each topic recur when the topics are formed again with 20 other random seeds, and which topics are robust? | C-20261222 |
| `kontrolle.py` | What changes in photonic integrated circuits (PIC) when the publications shared with quantum computing (QC) are left out? | K-20261222 |
| `zufall_weglassen.py` | How much would the topics of PIC change if the same number of randomly chosen publications were left out? | C-20261222 |
| `zerlege_nullmodell.py` | Which relations between the five dimensions move the shares of the four configurations away from the null model? | Z-20261226 |
| `zaehle_uebergaenge_verschoben.py` | Do the statements on transitions between phases hold when all phase boundaries lie one year earlier or later? | V-20261228 |

The transitions across the 20 clusterings (`uebergaenge_clusterungen.py`, run U-20261223) and the recurrence of topics under shifted boundaries (`grenzverschiebung.py`, run G-20261223) are in the main folder.

Two tests use invented data only (run them from the main folder):

```bash
python -I -B auswertungen/test_kontrolle.py .
python -I -B auswertungen/test_zerlege_nullmodell.py --wurzel . --reps 300
```
