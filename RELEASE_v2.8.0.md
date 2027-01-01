Analysis code for a paper in preparation. It measures topics of the scientific literature with eighteen indicators and derives graded memberships in the configurations Weak Signal, Emergent, Trend and Settled.

**New since v2.7.0**

- Twelve of the eighteen indicators decide the configuration of a topic. Epistemic openness (EO1 to EO5) is measured but left out, because the paper asks whether weak signals are open to interpretation. The diversity of Keywords Plus (IP3) is left out as well.
- The rule was changed after the results of v2.7.0 were known. `LABEL_RULE = "2.7"` in `config.py` reproduces the earlier label digit for digit, and every run reports it among the 20 variants.
- The fourth configuration is now called Settled (previously Complement).
- `auswertungen/main_findings.py` computes the numbers behind the main findings, `paper_figures_core.py` draws them (Figures 2 to 5 of the paper).
- Every further clustering keeps the indicator values of its topics, so that another label can be counted without a new run.

Topics and indicator values are those of v2.7.0.

**Which version to cite**

- For the paper: v2.8.0.
- For the earlier label from all eighteen indicators: v2.7.0.
- For the earlier analysis with sixteen indicators: v2.5.2.
- For the master's thesis: v2.2.

The publication records come from the Web of Science. They are licensed and not part of the archive. Results per topic are not part of it either. `CHANGELOG.md` lists all changes (in German).
