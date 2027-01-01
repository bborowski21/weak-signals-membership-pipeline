# -*- coding: utf-8 -*-
"""Nullmodell (Validierungsoption D): Bilden die vier Konfigurationen Struktur ab oder die Konstruktion?

Frage: Die Memberships entstehen aus Sigmoiden von Dimensionsmitteln. Waere die beobachtete
Verteilung der Profile (insbesondere der Anteil eindeutiger Profile mit Margin >= 0,10) auch dann
zu erwarten, wenn zwischen den Indikatoren keinerlei Kovarianz bestuende? Das Nullmodell zerstoert
gezielt Struktur und laesst alles andere unveraendert.

Zwei Nullmodelle, beide erhalten die Randverteilung jedes Indikators exakt:
  N1 "independent"  Jede Indikatorspalte (ab V2.7 die 18 Plaetze) wird unabhaengig ueber die Topics permutiert.
                    Zerstoert jede Kovarianz, auch innerhalb einer Dimension.
                    Test: Gibt es ueberhaupt Struktur, die das Framework aufgreift?
  N2 "block"        Alle Indikatoren einer Dimension werden mit derselben Permutation verschoben (an indicator without a
                    dimension, IP3 under label rule 2.8, gets a permutation of its own).
                    Erhaelt die Kovarianz innerhalb jeder Dimension, zerstoert die Ausrichtung
                    zwischen den Dimensionen. Test: Traegt das Konfigurationsmuster ueber die
                    einzelnen Dimensionen hinaus Information?

Rechnung: Zugehoerigkeiten mit der Schicht von V2.6 (schicht18.memberships). Die Menge der gueltigen Plaetze wird an
der unveraenderten Matrix der Phase bestimmt; die Strukturmasse (Interkorrelationen) rechnen nur mit diesen Plaetzen.
Kennzahlen je Replikat: Anteil Margin >= 0,10 (eindeutige Profile), Anteil < 0,05, Median und
Mittel der Margin, Mittel des hoechsten Memberships, Anteil je Konfiguration, mittlere
Interkorrelation der Kerndimensionen. Der p-Wert ist der Anteil der Replikate, deren Statistik
den realen Wert erreicht oder uebertrifft (einseitig, exakt in der Richtung der Hypothese).
Nach den neuen Rechenregeln (config.NULLMODELL_P = "mit_beobachtung") zaehlt der beobachtete Wert
mit: p = (1 + Zahl solcher Replikate) / (1 + Zahl der Replikate); mit 1.000 Replikaten ist der
kleinste Wert 0,001. Die Zusammenfassung nennt dann die Zahl der Tests je Phase (zwei Nullmodelle
mal fuenf Kennzahlen).

Aufruf (im Pipeline-Ordner, nach run_all_phases):
    python3 nullmodel_experiment.py [--root PFAD] [--code PFAD] [--reps 1000] [--seed 20260904]
         --phasen 1,2,3  Nummern der Phasen (Standard 1,2)
Liest  : output_phase<N>/indicators_18.csv (config.INDICATOR_FILE), signal_memberships.csv
Schreibt: output_phase{1,2}/nullmodel_summary.csv, nullmodel_replicates.csv;
          nullmodel_summary_both_phases.csv; figures_paper/nullmodel_margin.png/.pdf
Keine Rohdaten (WoS/KATI) beteiligt; nur abgeleitete Indikatorwerte.
"""
import argparse
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

MEMB = ["m_ws", "m_trend", "m_ec", "m_latent"]
LABEL = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Complement"}
MODELS = ["independent", "block"]
P_KENNZAHLEN = ("p_share_clear", "p_median_margin", "p_share_ambiguous", "p_within_dim_r", "p_r_ws_ec")


def p_wert(treffer, mit_beobachtung: bool) -> float:
    """Einseitiger p-Wert aus einem Feld von Wahrheitswerten (Replikat erreicht den realen Wert): der Anteil, oder mit dem
    beobachteten Wert im Zaehler und im Nenner (Permutationstest, kann nie 0 sein)."""
    treffer = np.asarray(treffer, dtype=bool)
    if mit_beobachtung:
        return float((1 + int(treffer.sum())) / (1 + treffer.size))
    return float(treffer.mean())


def coherence(ind: pd.DataFrame, groups: list) -> tuple:
    """Mittlere Interkorrelation innerhalb der Dimensionen und zwischen ihnen (Strukturmass)."""
    c = np.corrcoef(ind.values, rowvar=False)
    within, between = [], []
    gid = np.full(c.shape[0], -1)
    for g, cols in enumerate(groups):
        for j in cols:
            gid[j] = g
    for i in range(c.shape[0]):
        for j in range(i + 1, c.shape[1]):
            (within if gid[i] == gid[j] else between).append(abs(c[i, j]))
    return float(np.mean(within)), float(np.mean(between))


def stats(memb: pd.DataFrame, ind: pd.DataFrame, groups: list) -> dict:
    m = memb["margin"].values
    arg = memb[MEMB].values.argmax(axis=1)
    top = memb[MEMB].values.max(axis=1)
    w, b = coherence(ind, groups)
    mm = np.corrcoef(memb[MEMB].values, rowvar=False)
    out = {"share_clear": float((m >= 0.10).mean()),
           "share_ambiguous": float((m < 0.05).mean()),
           "median_margin": float(np.median(m)),
           "mean_margin": float(m.mean()),
           "mean_top_membership": float(top.mean()),
           "mean_within_dim_r": w,                       # Kohaerenz der Dimensionen
           "mean_between_dim_r": b,
           "r_ws_ec": float(mm[0, 2]),                   # Verschraenkung der beiden Kernkonfigurationen
           "mean_abs_r_memberships": float(np.mean([abs(mm[i, j]) for i in range(4) for j in range(i + 1, 4)]))}
    for i, k in enumerate(MEMB):
        out[f"share_{k}"] = float((arg == i).mean())
    return out


def permute(ind: pd.DataFrame, model: str, groups: list, rng) -> pd.DataFrame:
    v = ind.values.copy()
    n = v.shape[0]
    if model == "independent":
        for j in range(v.shape[1]):
            v[:, j] = v[rng.permutation(n), j]
    else:                                   # block: eine Permutation je Dimension
        for cols in groups:
            p = rng.permutation(n)
            v[:, cols] = v[p][:, cols]
    return pd.DataFrame(v, index=ind.index, columns=ind.columns)


def run_phase(root: Path, phase: int, reps: int, seed: int):
    import config
    import indikatoren
    import schicht18

    mit = getattr(config, "NULLMODELL_P", "anteil") == "mit_beobachtung"
    out_dir = root / f"output_phase{phase}"
    ind = indikatoren.lade(out_dir)
    ref = pd.read_csv(out_dir / "signal_memberships.csv", index_col=0)
    gueltig = schicht18.gueltige(ind)                 # gueltige Plaetze der Phase, gelten fuer alle Replikate
    base = schicht18.memberships(ind, gueltig)
    assert np.abs(base[MEMB].values - ref.loc[base.index, MEMB].values).max() < 1e-6, "Baseline weicht ab"
    cols = list(ind.columns)
    gruppen = indikatoren.gruppen()                   # the five dimensions, then indicators without a dimension
    groups = [[cols.index(c) for c in inds if c in cols] for inds in gruppen]
    # Strukturmasse nur ueber die gueltigen Plaetze (permutiert werden alle Spalten)
    cols_g = [c for c in cols if c in gueltig]
    groups_g = [[cols_g.index(c) for c in inds if c in cols_g] for inds in gruppen]
    real = stats(base, ind[cols_g], groups_g)

    rows, summary = [], []
    for model in MODELS:
        rng = np.random.default_rng(seed + phase * 10 + MODELS.index(model))
        rec = []
        for r in range(reps):
            perm = permute(ind, model, groups, rng)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                memb = schicht18.memberships(perm, gueltig)
            s = stats(memb, perm[cols_g], groups_g)
            s.update({"phase": phase, "model": model, "rep": r})
            rec.append(s)
        rec = pd.DataFrame(rec)
        rows.append(rec)
        row = {"phase": phase, "model": model, "reps": reps, "n_topics": len(ind)}
        for k in ("share_clear", "share_ambiguous", "median_margin", "mean_margin", "mean_top_membership",
                  "mean_within_dim_r", "mean_between_dim_r", "r_ws_ec", "mean_abs_r_memberships"):
            row[f"real_{k}"] = real[k]
            row[f"null_{k}_mean"] = rec[k].mean()
            row[f"null_{k}_p2.5"] = np.percentile(rec[k], 2.5)
            row[f"null_{k}_p97.5"] = np.percentile(rec[k], 97.5)
        # einseitige p-Werte in Richtung der Hypothese
        row["p_share_clear"] = p_wert(rec["share_clear"].values >= real["share_clear"], mit)
        row["p_median_margin"] = p_wert(rec["median_margin"].values >= real["median_margin"], mit)
        row["p_share_ambiguous"] = p_wert(rec["share_ambiguous"].values <= real["share_ambiguous"], mit)
        row["p_within_dim_r"] = p_wert(rec["mean_within_dim_r"].values >= real["mean_within_dim_r"], mit)
        row["p_r_ws_ec"] = p_wert(rec["r_ws_ec"].values >= real["r_ws_ec"], mit)
        if mit:
            row["p_rule"] = "(1 + count) / (1 + replicates)"
            row["n_tests_phase"] = len(MODELS) * len(P_KENNZAHLEN)
        for k in MEMB:
            row[f"real_share_{k}"] = real[f"share_{k}"]
            row[f"null_share_{k}_mean"] = rec[f"share_{k}"].mean()
        summary.append(row)
        print(f"P{phase} {model:12s}: eindeutig real {100 * real['share_clear']:.1f} % vs. null "
              f"{100 * rec['share_clear'].mean():.1f} % [{100 * np.percentile(rec['share_clear'], 2.5):.1f}, "
              f"{100 * np.percentile(rec['share_clear'], 97.5):.1f}] | p = {row['p_share_clear']:.3f} | "
              f"Median Margin real {real['median_margin']:.3f} vs. null {rec['median_margin'].mean():.3f} | "
              f"r(dim intern) real {real['mean_within_dim_r']:.3f} vs. null {rec['mean_within_dim_r'].mean():.3f} (p = {row['p_within_dim_r']:.3f}) | "
              f"r(m_ws, m_ec) real {real['r_ws_ec']:.3f} vs. null {rec['r_ws_ec'].mean():.3f}")
    summ = pd.DataFrame(summary)
    summ.to_csv(out_dir / "nullmodel_summary.csv", index=False)
    pd.concat(rows).to_csv(out_dir / "nullmodel_replicates.csv", index=False)
    return summ, pd.concat(rows), real


def make_figure(root: Path, results: dict):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig_dir = root / "figures_paper"
    fig_dir.mkdir(exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.spines.top": False,
                         "axes.spines.right": False, "axes.linewidth": 0.6})
    n_ph = len(results)                                # je Phase ein Feld; zwei Phasen wie bisher 7,5 Zoll breit
    fig, axes = plt.subplots(1, n_ph, figsize=(3.75 * n_ph, 2.6), sharey=True, squeeze=False)
    axes = axes[0]
    colors = {"independent": "#c6d7ea", "block": "#5b8ec4"}
    for ax, (phase, (summ, rec, real)) in zip(axes, sorted(results.items())):
        for model in MODELS:
            v = 100 * rec[rec.model == model]["share_clear"].values
            ax.hist(v, bins=30, color=colors[model], edgecolor="white", linewidth=0.3,
                    label=f"null model: {model}", alpha=0.9)
        ax.axvline(100 * real["share_clear"], color="#bb4717", lw=1.4,
                   label=f"observed ({100 * real['share_clear']:.0f} %)")
        ax.set_xlabel("Share of topics with margin $\\geq$ 0.10 (%)")
        ax.set_title(f"Phase {phase} (n = {summ.iloc[0]['n_topics']:.0f} topics)", fontsize=8, loc="left")
        ax.grid(axis="y", color="#eef1f4", lw=0.5)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Replicates")
    axes[0].legend(frameon=False, fontsize=7, loc="upper center")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"nullmodel_margin.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)

    # Zweite Abbildung: die beiden Strukturmasse, beobachtet gegen Nullverteilung
    fig, axes = plt.subplots(1, 2, figsize=(7.5, 1.9 + 0.45 * max(0, n_ph - 2)))   # je weitere Phase eine Zeile
    specs = [("mean_within_dim_r", "Mean correlation within dimensions", "independent"),
             ("r_ws_ec", "Correlation between $m_{ws}$ and $m_{ec}$", "independent")]
    for ax, (key, label, model) in zip(axes, specs):
        ys, labels = [], []
        for k, (phase, (summ, rec, real)) in enumerate(sorted(results.items())):
            v = rec[rec.model == model][key].values
            lo, hi = np.percentile(v, [2.5, 97.5])
            ax.plot([lo, hi], [k, k], color="#5b8ec4", lw=5, solid_capstyle="butt",
                    label="null model, 95 % of replicates" if k == 0 else None)
            ax.plot(v.mean(), k, "o", color="#07519d", ms=4,
                    label="null model, mean" if k == 0 else None)
            ax.plot(real[key], k, "D", color="#bb4717", ms=6,
                    label="observed" if k == 0 else None)
            ys.append(k); labels.append(f"Phase {phase}")
        ax.set_yticks(ys); ax.set_yticklabels(labels); ax.set_ylim(-0.5, len(ys) - 0.5)
        ax.set_xlim(0, max(0.6, ax.get_xlim()[1]))
        ax.set_xlabel(label)
        ax.grid(axis="x", color="#eef1f4", lw=0.5); ax.set_axisbelow(True)
    axes[0].legend(frameon=False, fontsize=7, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=3, columnspacing=1.0, handletextpad=0.4)
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(fig_dir / f"nullmodel_structure.{ext}", dpi=300 if ext == "png" else None, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--code", default=None)
    ap.add_argument("--reps", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=20260904)
    ap.add_argument("--figures-only", action="store_true")
    ap.add_argument("--phasen", default="1,2", help="Nummern der Phasen, durch Komma getrennt")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    sys.path.insert(0, str(Path(a.code).resolve() if a.code else root))
    phasen = [int(x) for x in a.phasen.split(",")]
    if a.figures_only:
        results = {}
        for ph in phasen:
            d = root / f"output_phase{ph}"
            summ = pd.read_csv(d / "nullmodel_summary.csv")
            rec = pd.read_csv(d / "nullmodel_replicates.csv")
            real = {c[len("real_"):]: summ.iloc[0][c] for c in summ.columns if c.startswith("real_")}
            results[ph] = (summ, rec, real)
    else:
        results = {ph: run_phase(root, ph, a.reps, a.seed) for ph in phasen}
    make_figure(root, results)
    if not a.figures_only:
        pd.concat([r[0] for r in results.values()]).to_csv(root / "nullmodel_summary_both_phases.csv", index=False)
    print("fertig:", root / "nullmodel_summary_both_phases.csv")


if __name__ == "__main__":
    main()
