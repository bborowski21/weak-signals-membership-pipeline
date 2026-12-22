
from __future__ import annotations

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.path import Path
import seaborn as sns
import warnings

warnings.filterwarnings("ignore")

from config import (
    BASE_DIR, SIGNAL_COLORS, SIGNAL_NAMES, DIM_COLORS, DIM_NAMES,
    DIM_SHORT_CODES, DIM_SHORT_LIST, FIG_DPI,
)



P1_DIR = BASE_DIR / "output_phase1"
P2_DIR = BASE_DIR / "output_phase2"
CROSS_DIR = BASE_DIR / "output_cross_phase"

# Das verglichene Paar benachbarter Phasen. Der Treiber (phasenschalter/felder_lauf.py) setzt je Paar
# die Ordner, die Phasennummern und die Jahre aus der Phasentabelle; ohne Treiber gilt das Paar (1, 2).
P1_NR, P2_NR = 1, 2
P1_JAHRE, P2_JAHRE = (2000, 2015), (2016, 2025)
# Im Streudiagramm hervorgehobene Topics der spaeteren Phase, {Topic: Beschriftung}. Die Auswahl haengt
# am Lauf (Topic-Nummern) und wird vom Aufrufer gesetzt.
ANNOT_P2 = {}



MEMBERSHIP_COLUMNS = ["m_ws", "m_trend", "m_ec", "m_latent"]
# Namen der Konfigurationen aus config.SIGNAL_NAMES (ab V2.7: Emergent und Complement)
MEMBERSHIP_LABELS = dict(SIGNAL_NAMES)
SIGNAL_ORDER = [MEMBERSHIP_LABELS[c] for c in ("m_ws", "m_ec", "m_trend", "m_latent")]



def _derive_argmax(memberships: pd.DataFrame) -> pd.DataFrame:
    df = memberships.copy()
    argmax_col = df[MEMBERSHIP_COLUMNS].idxmax(axis=1)
    df["signal_type"] = argmax_col.map(MEMBERSHIP_LABELS)
    return df


def _load_phase(phase_dir, label: str) -> pd.DataFrame:
    mem_path = phase_dir / "signal_memberships.csv"
    dim_path = phase_dir / "dimension_scores.csv"
    if not mem_path.exists():
        raise FileNotFoundError(f"Phase {label}: {mem_path} fehlt.")

    mem = pd.read_csv(mem_path)
    mem = _derive_argmax(mem)

    if dim_path.exists():
        dim = pd.read_csv(dim_path)
        for dim_name in DIM_NAMES:
            if dim_name not in dim.columns:
                dim[dim_name] = np.nan
        keep_cols = ["topic"] + DIM_NAMES
        dim = dim[keep_cols]
        df = mem.merge(dim, on="topic", how="left")
    else:
        for dim_name in DIM_NAMES:
            mem[dim_name] = np.nan
        df = mem

    df = df.set_index("topic")
    df.attrs["phase_label"] = label
    return df


def _load_matches(prefer_mutual: bool = True) -> pd.DataFrame:
    mutual = CROSS_DIR / "topic_matches_mutual.csv"
    best_p1 = CROSS_DIR / "topic_matches_best_p1_to_p2.csv"
    if prefer_mutual and mutual.exists():
        return pd.read_csv(mutual)
    if best_p1.exists():
        return pd.read_csv(best_p1)
    raise FileNotFoundError(
        f"Keine Match-Datei in {CROSS_DIR}. Erforderlich: "
        f"topic_matches_mutual.csv oder topic_matches_best_p1_to_p2.csv."
    )



def _label_zweizeilig(nr, jahre) -> str:
    return f"Phase {nr}\n{jahre[0]}\u2013{jahre[1]}"


def _label_einzeilig(nr, jahre) -> str:
    return f"Phase {nr} ({jahre[0]}\u2013{jahre[1]})"


def _ribbon_path(x0, y0_top, y0_bot, x1, y1_top, y1_bot, c=0.5):
    """Geschlossener Pfad eines S-foermigen Bandes (kubische Bezier)."""
    cx0 = x0 + c * (x1 - x0)
    cx1 = x1 - c * (x1 - x0)
    verts = [
        (x0, y0_top),
        (cx0, y0_top), (cx1, y1_top), (x1, y1_top),
        (x1, y1_bot),
        (cx1, y1_bot), (cx0, y0_bot), (x0, y0_bot),
        (x0, y0_top),
    ]
    codes = [
        Path.MOVETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.LINETO,
        Path.CURVE4, Path.CURVE4, Path.CURVE4,
        Path.CLOSEPOLY,
    ]
    return Path(verts, codes)


def plot_migration_sankey(df_p1: pd.DataFrame, df_p2: pd.DataFrame,
                          matches: pd.DataFrame, output_path) -> dict:
    """Publikationsfassung des Migrations-Sankeys.

    Designentscheidungen (gegenueber der Altfassung):
    - Ein Band je Klassenpaar (aggregiert) statt zwei Baendern je Paar;
      die klar/knapp-Zaehlung (Margin < 0.10) bleibt im Rueckgabewert
      und im stdout-Bericht erhalten, wird aber nicht mehr gehatcht.
    - Kein Alpha-Encoding nach Match-Cosine: auf der SBERT-Skala liegen
      alle Cosines eng beieinander, das Encoding traegt nichts.
    - Quellseitige Stapelung nach Zielklasse, zielseitige nach Quellklasse
      (zwei getrennte Passes) -> minimale Kreuzungen ohne Interleaving.
    - Knotenhoehe entspricht exakt der Summe der Bandhoehen.
    - Beschriftung englisch, kein eingebetteter Titel (gehoert in die
      Bildunterschrift des Papers); n an Knoten und an Baendern >= 3.
    - Speichert PNG (FIG_DPI) und PDF (Vektor).
    """
    m = matches.copy()
    m["p1_class"] = m["phase1_topic"].map(df_p1["signal_type"])
    m["p2_class"] = m["phase2_topic"].map(df_p2["signal_type"])
    m["margin_p1"] = m["phase1_topic"].map(df_p1["margin"])
    m["margin_p2"] = m["phase2_topic"].map(df_p2["margin"])
    m["is_knapp"] = (
        (m["margin_p1"].fillna(0.0) < 0.10)
        | (m["margin_p2"].fillna(0.0) < 0.10)
    )
    m = m.dropna(subset=["p1_class", "p2_class"])

    cell = (
        m.groupby(["p1_class", "p2_class"])
         .agg(count=("phase1_topic", "size"),
              n_knapp=("is_knapp", "sum"),
              mean_cos=("cosine", "mean"))
         .reset_index()
    )
    cell["n_clear"] = cell["count"] - cell["n_knapp"]

    cls = SIGNAL_ORDER
    idx = {c: i for i, c in enumerate(cls)}
    cell["i"] = cell["p1_class"].map(idx)
    cell["j"] = cell["p2_class"].map(idx)

    p1_totals = m.groupby("p1_class").size().reindex(cls, fill_value=0)
    p2_totals = m.groupby("p2_class").size().reindex(cls, fill_value=0)
    total = max(int(p1_totals.sum()), int(p2_totals.sum()), 1)

    gap = 0.035
    usable = 1.0 - gap * (len(cls) - 1)
    h1 = (p1_totals / total).values * usable
    h2 = (p2_totals / total).values * usable

    def _stack(heights):
        out, cursor = [], 1.0
        for h in heights:
            out.append((cursor, cursor - h))
            cursor -= h + gap
        return out

    p1_stack = _stack(h1)
    p2_stack = _stack(h2)

    # Bandpositionen: Quellseite nach Zielklasse geordnet, Zielseite nach
    # Quellklasse geordnet -> zwei getrennte Passes, minimale Kreuzungen.
    unit = usable / total
    src_pos, cur = {}, [t for (t, _) in p1_stack]
    for _, r in cell.sort_values(["i", "j"]).iterrows():
        h = r["count"] * unit
        i = int(r["i"])
        src_pos[(r["i"], r["j"])] = (cur[i], cur[i] - h)
        cur[i] -= h
    tgt_pos, cur = {}, [t for (t, _) in p2_stack]
    for _, r in cell.sort_values(["j", "i"]).iterrows():
        h = r["count"] * unit
        j = int(r["j"])
        tgt_pos[(r["i"], r["j"])] = (cur[j], cur[j] - h)
        cur[j] -= h

    fig, ax = plt.subplots(1, 1, figsize=(13.2, 7.0))
    x_left, x_right, box_w = 0.115, 0.885, 0.030

    # Baender: grosse zuerst, kleine zuletzt (bleiben sichtbar)
    for _, r in cell.sort_values("count", ascending=False).iterrows():
        key = (r["i"], r["j"])
        y0t, y0b = src_pos[key]
        y1t, y1b = tgt_pos[key]
        color = SIGNAL_COLORS.get(r["p1_class"], "#999999")
        patch = mpatches.PathPatch(
            _ribbon_path(x_left, y0t, y0b, x_right, y1t, y1b),
            facecolor=color, alpha=0.62, edgecolor="white",
            linewidth=0.7, zorder=2,
        )
        ax.add_patch(patch)

    # Band-Beschriftung (n) an beiden Enden, nur wenn hoch genug
    for _, r in cell.iterrows():
        if r["count"] >= 3:
            y0t, y0b = src_pos[(r["i"], r["j"])]
            ax.text(x_left + 0.012, (y0t + y0b) / 2.0, str(int(r["count"])),
                    ha="left", va="center", fontsize=9.5,
                    color="#333333", zorder=4)
            y1t, y1b = tgt_pos[(r["i"], r["j"])]
            ax.text(x_right - 0.012, (y1t + y1b) / 2.0, str(int(r["count"])),
                    ha="right", va="center", fontsize=9.5,
                    color="#333333", zorder=4)

    # Knoten + Labels
    for side, stack, totals, x, ha, dx in (
        ("p1", p1_stack, p1_totals, x_left - box_w, "right", -0.012),
        ("p2", p2_stack, p2_totals, x_right, "left", box_w + 0.012),
    ):
        for k, (top, bot) in enumerate(stack):
            name = cls[k]
            color = SIGNAL_COLORS.get(name, "#999999")
            ax.add_patch(mpatches.Rectangle(
                (x, bot), box_w, top - bot,
                facecolor=color, edgecolor="none", zorder=3,
            ))
            n = int(totals.iloc[k])
            ax.text(x + dx, (top + bot) / 2.0,
                    f"{name}\n$n$ = {n}", ha=ha, va="center",
                    fontsize=11, fontweight="bold", color="#222222",
                    linespacing=1.25)

    ax.text(x_left - box_w / 2.0, 1.045, _label_zweizeilig(P1_NR, P1_JAHRE), ha="center",
            va="bottom", fontsize=11.5, fontweight="bold", color="#222222")
    ax.text(x_right + box_w / 2.0, 1.045, _label_zweizeilig(P2_NR, P2_JAHRE), ha="center",
            va="bottom", fontsize=11.5, fontweight="bold", color="#222222")

    ax.set_xlim(0, 1)
    ax.set_ylim(-0.015, 1.135)
    ax.axis("off")
    fig.subplots_adjust(left=0.005, right=0.995, top=0.995, bottom=0.005)

    out = str(output_path)
    plt.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    pdf = out[:-4] + ".pdf" if out.lower().endswith(".png") else out + ".pdf"
    plt.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  Sankey gespeichert: {output_path} (+ PDF)")

    n_total_knapp = int(m["is_knapp"].sum())
    n_total_clear = int(len(m) - n_total_knapp)
    print(f"  Matches: {len(m)} | klar (Margin >= 0.10 beidseitig): "
          f"{n_total_clear} | knapp (Margin < 0.10 in P{P1_NR} oder P{P2_NR}): "
          f"{n_total_knapp}")
    return {
        "n_matches": int(len(m)),
        "n_clear": n_total_clear,
        "n_knapp": n_total_knapp,
        "cells": cell.drop(columns=["i", "j"]).to_dict(orient="records"),
    }


def plot_membership_shift_heatmap(df_p1: pd.DataFrame, df_p2: pd.DataFrame,
                                  matches: pd.DataFrame, output_path) -> dict:
    m = matches.copy()
    m["p1_class"] = m["phase1_topic"].map(df_p1["signal_type"])
    m["p2_class"] = m["phase2_topic"].map(df_p2["signal_type"])
    m["m_ws_p1"] = m["phase1_topic"].map(df_p1["m_ws"])
    m["m_ws_p2"] = m["phase2_topic"].map(df_p2["m_ws"])
    m["delta_m_ws"] = m["m_ws_p2"] - m["m_ws_p1"]
    m = m.dropna(subset=["p1_class", "p2_class", "delta_m_ws"])

    cls = SIGNAL_ORDER
    mean_mat = np.full((len(cls), len(cls)), np.nan)
    count_mat = np.zeros((len(cls), len(cls)), dtype=int)

    for i, c1 in enumerate(cls):
        for j, c2 in enumerate(cls):
            sub = m[(m["p1_class"] == c1) & (m["p2_class"] == c2)]
            if len(sub) > 0:
                mean_mat[i, j] = sub["delta_m_ws"].mean()
                count_mat[i, j] = len(sub)

    annot = np.empty(mean_mat.shape, dtype=object)
    for i in range(len(cls)):
        for j in range(len(cls)):
            if count_mat[i, j] == 0:
                annot[i, j] = ""
            else:
                annot[i, j] = f"{mean_mat[i, j]:+.3f}\n(n={count_mat[i, j]})"

    fig, ax = plt.subplots(1, 1, figsize=(10, 8))
    vmax = np.nanmax(np.abs(mean_mat)) if np.isfinite(np.nanmax(np.abs(mean_mat))) else 0.5
    vmax = max(vmax, 0.1)
    sns.heatmap(
        mean_mat, annot=annot, fmt="",
        cmap="RdBu_r", center=0.0, vmin=-vmax, vmax=vmax,
        xticklabels=cls, yticklabels=cls,
        cbar_kws={"label": f"Mittlere $\\Delta m_{{ws}}$ (P{P2_NR} − P{P1_NR})"},
        linewidths=0.5, linecolor="white",
        ax=ax,
    )
    ax.set_xlabel(f"Phase {P2_NR}: Argmax-Klasse", fontsize=11)
    ax.set_ylabel(f"Phase {P1_NR}: Argmax-Klasse", fontsize=11)
    ax.set_title(
        "Membership-Verschiebung der Weak-Signal-Dimension\n"
        f"ueber Argmax-Migrationspfade (Delta m_ws, P{P2_NR} − P{P1_NR})",
        fontsize=13, pad=12,
    )
    for tlab, c in zip(ax.get_xticklabels(), cls):
        tlab.set_color(SIGNAL_COLORS.get(c, "#333333"))
        tlab.set_fontweight("bold")
    for tlab, c in zip(ax.get_yticklabels(), cls):
        tlab.set_color(SIGNAL_COLORS.get(c, "#333333"))
        tlab.set_fontweight("bold")

    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Shift-Heatmap gespeichert: {output_path}")
    return {
        "n_matches": int(len(m)),
        "mean_delta_m_ws": float(np.nanmean(mean_mat)),
    }



def plot_structure_compare_radar(df_p1: pd.DataFrame, df_p2: pd.DataFrame,
                                 output_path, q: float = 0.90) -> dict:
    def _profile(df, dims, q):
        out = {}
        for d in dims:
            if d in df.columns and df[d].notna().any():
                out[d] = (float(df[d].quantile(q)),
                          float(df[d].median()))
            else:
                out[d] = (np.nan, np.nan)
        return out

    s_p1 = _profile(df_p1, DIM_NAMES, q)
    s_p2 = _profile(df_p2, DIM_NAMES, q)

    angles = np.linspace(0, 2 * np.pi, len(DIM_NAMES), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(1, 1, figsize=(10, 10), subplot_kw=dict(polar=True))

    vals_p1_q = [s_p1[d][0] for d in DIM_NAMES]; vals_p1_q += vals_p1_q[:1]
    vals_p1_m = [s_p1[d][1] for d in DIM_NAMES]; vals_p1_m += vals_p1_m[:1]
    ax.plot(angles, vals_p1_q, "o-", color="#34495E", linewidth=2.2,
            label=f"Phase {P1_NR}, q={int(q*100)} (n={len(df_p1)})")
    ax.fill(angles, vals_p1_q, alpha=0.10, color="#34495E")
    ax.plot(angles, vals_p1_m, ":", color="#34495E", linewidth=1.2, alpha=0.7,
            label=f"Phase {P1_NR}, Median")

    vals_p2_q = [s_p2[d][0] for d in DIM_NAMES]; vals_p2_q += vals_p2_q[:1]
    vals_p2_m = [s_p2[d][1] for d in DIM_NAMES]; vals_p2_m += vals_p2_m[:1]
    ax.plot(angles, vals_p2_q, "s-", color="#E67E22", linewidth=2.2,
            label=f"Phase {P2_NR}, q={int(q*100)} (n={len(df_p2)})")
    ax.fill(angles, vals_p2_q, alpha=0.10, color="#E67E22")
    ax.plot(angles, vals_p2_m, ":", color="#E67E22", linewidth=1.2, alpha=0.7,
            label=f"Phase {P2_NR}, Median")

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(DIM_SHORT_LIST, fontsize=13)
    for tlab, dim in zip(ax.get_xticklabels(), DIM_NAMES):
        tlab.set_color(DIM_COLORS[dim])
        tlab.set_fontweight("bold")

    ax.set_title(
        "Strukturvergleich (matching-frei)\n"
        f"Profile pro Phase: q{int(q*100)}-Quantil (Spitzenstruktur) und Median",
        fontsize=15, pad=24,
    )
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.06), ncol=2,
              fontsize=10, frameon=False)
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(output_path, dpi=FIG_DPI, bbox_inches="tight")
    plt.close()
    print(f"  Strukturvergleich-Radar gespeichert: {output_path}")

    delta_q = {
        d: float(s_p2[d][0] - s_p1[d][0])
        if not (np.isnan(s_p1[d][0]) or np.isnan(s_p2[d][0])) else np.nan
        for d in DIM_NAMES
    }
    return {"q": q, "delta_q_quantile": delta_q}



def _load_reference_overlap(phase_dir, ph: int) -> pd.Series:
    """Laedt rho_t (ratio_vs_global) je Topic; leere Serie, falls nicht vorhanden."""
    path = phase_dir / f"reference_overlap_p{ph}.csv"
    if not path.exists():
        return pd.Series(dtype=float)
    return pd.read_csv(path).set_index("topic")["ratio_vs_global"]


def plot_ws_membership_scatter(df_p1: pd.DataFrame, df_p2: pd.DataFrame,
                               ro1: pd.Series, ro2: pd.Series,
                               output_path) -> dict:
    """Streudiagramm aller WS-dominanten Topics beider Phasen aus
    Weak-Signal-Membership (m_ws) und Referenzkohaerenz (rho_t, log-Skala).

    Macht sichtbar, dass die WS-Klasse weit ueberwiegend referenz-kohaerent ist
    und nur wenige Topics unter die Korpus-Baseline (rho_t = 1) fallen.
    Topics ohne Referenzen haben keinen Punkt; dann nennt die Legende die Zahl
    der Topics mit Wert (Pruefbericht vom 21.12.2026, Nr. 4).
    Speichert PNG (FIG_DPI) und PDF.
    """
    def hoehe(ro, t):
        v = float(ro.get(t, np.nan))
        return max(v, FLOOR) if v == v else np.nan

    FLOOR = 0.25  # Anzeigeboden fuer rho_t -> 0 auf der Log-Skala
    PHASE_COLORS = {1: "#2C3E50", 2: "#E67E22"}
    PHASE_LABELS = {1: _label_einzeilig(P1_NR, P1_JAHRE), 2: _label_einzeilig(P2_NR, P2_JAHRE)}

    fig, ax = plt.subplots(figsize=(9.2, 6.2))
    ax.axhspan(FLOOR * 0.88, 1.0, color="#E74C3C", alpha=0.07, zorder=0)

    counts = {}
    for ph, df, ro, col in [(1, df_p1, ro1, PHASE_COLORS[1]),
                            (2, df_p2, ro2, PHASE_COLORS[2])]:
        ws = df[df["signal_type"] == "Weak Signal"]
        counts[ph] = len(ws)
        x = ws["m_ws"].values
        y = np.array([hoehe(ro, t) for t in ws.index])
        mit = int(np.isfinite(y).sum())
        zahl = f"n={len(ws)}" if mit == len(ws) else f"n={mit} von {len(ws)} mit Referenzen"
        ax.scatter(x, y, c=col, s=58, alpha=0.78, edgecolors="white",
                   linewidths=0.6, zorder=3,
                   label=f"{PHASE_LABELS[ph]}  ({zahl})")
        if ph == 2:
            for t, lab in ANNOT_P2.items():
                if t in ws.index and np.isfinite(hoehe(ro, t)):
                    yt = hoehe(ro, t)
                    ax.annotate(lab, (ws.loc[t, "m_ws"], yt),
                                textcoords="offset points", xytext=(6, 4),
                                fontsize=9, fontweight="bold", color=col, zorder=4)

    ax.axhline(1.0, color="#555555", ls="--", lw=1.2, alpha=0.85, zorder=2)
    ax.text(0.503, 1.10, r"$\rho_t = 1$  (Korpus-Baseline; darunter referenz-heterogen)",
            fontsize=9, color="#555555")
    ax.set_yscale("log")
    ax.set_xlabel("Weak-Signal-Membership  $m_{\\mathrm{ws}}$", fontsize=12)
    ax.set_ylabel("Referenzkohärenz  $\\rho_t$  (log-Skala)", fontsize=12)
    ax.set_title("WS-dominante Topics: Membership-Stärke vs. Referenzkohärenz",
                 fontsize=13, fontweight="bold")
    ax.set_xlim(0.49, 0.97)
    ax.legend(loc="upper right", framealpha=0.92, fontsize=10)
    ax.grid(True, which="both", alpha=0.22)
    fig.tight_layout()

    out = str(output_path)
    plt.savefig(out, dpi=FIG_DPI, bbox_inches="tight")
    pdf = out[:-4] + ".pdf" if out.lower().endswith(".png") else out + ".pdf"
    plt.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    print(f"  WS-Scatter gespeichert: {output_path} (+ PDF)")
    return {"n_ws_p1": counts[1], "n_ws_p2": counts[2],
            "n_below_baseline_p2": int(sum(ro2.get(t, 1.0) < 1.0
                                       for t in df_p2[df_p2['signal_type'] == 'Weak Signal'].index))}


def run() -> dict:
    print("\n" + "=" * 70)
    print("CROSS-PHASE VISUALISIERUNGEN (Pipeline V2)")
    print("=" * 70)

    if not P1_DIR.exists() or not P2_DIR.exists():
        raise FileNotFoundError(
            f"Phasen-Outputs fehlen: {P1_DIR} oder {P2_DIR}."
        )
    if not CROSS_DIR.exists():
        raise FileNotFoundError(
            f"Cross-Phase-Output {CROSS_DIR} fehlt. "
            f"Bitte zuerst step01b_cross_phase_matching.py ausfuehren."
        )

    print(f"  P1-Output    : {P1_DIR}")
    print(f"  P2-Output    : {P2_DIR}")
    print(f"  Cross-Output : {CROSS_DIR}")

    df_p1 = _load_phase(P1_DIR, f"Phase {P1_NR}")
    df_p2 = _load_phase(P2_DIR, f"Phase {P2_NR}")
    matches = _load_matches(prefer_mutual=True)
    print(f"  Topics P1    : {len(df_p1)}")
    print(f"  Topics P2    : {len(df_p2)}")
    print(f"  Match-Paare  : {len(matches)}")

    out_sankey  = CROSS_DIR / "migration_sankey.png"
    out_heat    = CROSS_DIR / "membership_shift_heatmap.png"
    out_radar   = CROSS_DIR / "structure_compare_radar.png"

    print("\n1. Membership-Migrations-Sankey...")
    info_sankey = plot_migration_sankey(df_p1, df_p2, matches, out_sankey)

    print("2. Membership-Verschiebungs-Heatmap...")
    info_heat = plot_membership_shift_heatmap(df_p1, df_p2, matches, out_heat)

    print("3. Strukturvergleich-Radar (matching-frei)...")
    info_radar = plot_structure_compare_radar(df_p1, df_p2, out_radar)

    print("4. WS-Membership-Streudiagramm (m_ws x rho_t)...")
    ro1 = _load_reference_overlap(P1_DIR, P1_NR)
    ro2 = _load_reference_overlap(P2_DIR, P2_NR)
    out_scatter = CROSS_DIR / "ws_membership_scatter.png"
    info_scatter = plot_ws_membership_scatter(df_p1, df_p2, ro1, ro2, out_scatter)

    print("\n" + "=" * 70)
    print("FERTIG: Cross-Phase-Visualisierungen")
    print(f"  Ausgaben in: {CROSS_DIR}")
    print("=" * 70)

    return {
        "sankey": info_sankey,
        "shift_heatmap": info_heat,
        "structure_radar": info_radar,
        "ws_scatter": info_scatter,
    }


if __name__ == "__main__":
    run()
