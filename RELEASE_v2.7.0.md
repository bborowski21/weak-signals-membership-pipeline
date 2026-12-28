Analysis code for a paper in preparation. It measures topics of the scientific literature with eighteen indicators on five dimensions and derives graded memberships in the configurations Weak Signal, Emergent, Trend and Complement.

**New since v2.5.2**

- Eighteen indicators instead of sixteen. Seven are unchanged, eleven are new.
- Any number of fields and phases. One command runs a field from the exported records to the data files, and records the settings and checksums of every step.
- The phases of a field follow from the breaks in the growth rate of its publications (`phasenschalter/phasenwahl.py`).
- More robustness checks: repeated clusterings, shifted phase boundaries, Monte Carlo runs, transitions between phases compared with chance.
- An invented example runs the whole chain without licensed data and without language models.
- The README is now in English.

**Which version to cite**

- For the paper: v2.7.0.
- For the earlier analysis with sixteen indicators: v2.5.2.
- For the master's thesis: v2.2.

The publication records come from the Web of Science. They are licensed and not part of the archive. `CHANGELOG.md` lists all changes (in German).
