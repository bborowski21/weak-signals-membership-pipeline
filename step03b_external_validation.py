"""Schritt 3b: externe Validierung der Indikatoren an RTW und CTW (Web of Science) je Topic.

Je Topic der Median der RTW- und CTW-Werte seiner Publikationen, Spearman-Korrelation mit jedem Indikator und ein Muster
je externer Groesse: "supported", wenn alle erwarteten konvergenten Korrelationen die Schwelle erreichen und keine
diskriminante sie ueberschreitet, "partial", wenn mindestens eine konvergente sie erreicht, sonst "rejected".

Nach den neuen Rechenregeln (config.EXTVAL_MIN_TOPICS; Pruefbericht vom 21.12.2026, Nr. 25):
  "not computable"    sobald fuer einen erwarteten Platz (konvergent oder diskriminant) keine Korrelation berechenbar ist
  "not determinable"  mit weniger Topics als config.EXTVAL_MIN_TOPICS; bei so wenigen Topics entscheidet vor allem der
                      Zufall ueber das Muster. Die Korrelationen stehen weiter in external_validation_corr.csv.
Dazu external_validation_corr_bootstrap.csv: je Korrelation ein Intervall aus einem Bootstrap ueber Topics
(config.EXTVAL_BOOTSTRAP Ziehungen, Perzentile 2,5 und 97,5). Die Zusammenfassung ist dann gueltiges JSON ohne NaN und
nennt die Zahl der Korrelationen je Phase.
"""
from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

try:
    from config import (
        OUTPUT_DIR, DATA_PATH,
        EXTERNAL_VALIDATION_AGGREGATION,
        EXTVAL_CONVERGENT_MIN, EXTVAL_DISCRIMINANT_MAX,
    )
except ImportError:
    OUTPUT_DIR = Path(__file__).parent / "output"
    DATA_PATH = None
    EXTERNAL_VALIDATION_AGGREGATION = "median"
    EXTVAL_CONVERGENT_MIN = 0.50
    EXTVAL_DISCRIMINANT_MAX = 0.30



import config
import indikatoren

# Erwartetes Muster je Indikator: config.EXTVAL_EXPECTED_PROFILE (ab V2.7 je Platz)
EXPECTED_PROFILE = config.EXTVAL_EXPECTED_PROFILE



def _load_paper_level_rtw_ctw(data_path: Path) -> pd.DataFrame:
    df = pd.read_csv(data_path)
    keep = [c for c in ["UID", "Title", "Year", "RTW", "CTW"] if c in df.columns]
    if "RTW" not in keep or "CTW" not in keep:
        raise ValueError(
            "Eingangs-CSV enthält weder RTW noch CTW — externe Validierung "
            "nicht möglich. Bitte prepare_kati_data.py mit aktueller "
            "WoS-Categories-Tranche neu ausführen."
        )
    df = df[keep].copy()
    df["RTW"] = pd.to_numeric(df["RTW"], errors="coerce")
    df["CTW"] = pd.to_numeric(df["CTW"], errors="coerce")
    return df


def _load_topic_assignments(output_dir: Path) -> pd.DataFrame:
    path = output_dir / "topic_assignments.csv"
    if not path.exists():
        raise FileNotFoundError(
            f"topic_assignments.csv nicht gefunden in {output_dir}. "
            "Schritt 1 (step01_topic_modeling.py) muss vorher gelaufen sein."
        )
    return pd.read_csv(path)


def _load_indicator_matrix(output_dir: Path) -> pd.DataFrame:
    path = indikatoren.pfad(output_dir)
    if not path.exists():
        raise FileNotFoundError(
            f"{path.name} nicht gefunden in {output_dir}. "
            "Schritt 2 und die Stufe ergebnis muessen vorher gelaufen sein."
        )
    return indikatoren.lade(output_dir)


def _aggregate_by_topic(paper_df: pd.DataFrame,
                         agg: str = "median") -> pd.DataFrame:
    grp = paper_df[paper_df["topic"] >= 0].groupby("topic")
    if agg == "mean":
        topic_df = grp[["RTW", "CTW"]].mean()
    else:
        topic_df = grp[["RTW", "CTW"]].median()
    topic_df["n_papers_with_rtw"] = grp["RTW"].apply(lambda s: s.notna().sum())
    topic_df["n_papers_with_ctw"] = grp["CTW"].apply(lambda s: s.notna().sum())
    topic_df["n_papers_total"]    = grp.size()
    return topic_df


def _spearman_corr(s1: pd.Series, s2: pd.Series) -> tuple[float, float, int]:
    df = pd.concat([s1, s2], axis=1).dropna()
    if len(df) < 5:
        return float("nan"), float("nan"), len(df)
    rho, p = spearmanr(df.iloc[:, 0], df.iloc[:, 1])
    return float(rho), float(p), int(len(df))


def _classify_correlation(rho: float, expected: str) -> str:
    if np.isnan(rho):
        return "NA"
    if expected == "convergent":
        return "OK" if rho >= EXTVAL_CONVERGENT_MIN else "FAIL_CONVERGENT"
    if expected == "discriminant":
        return "OK" if abs(rho) <= EXTVAL_DISCRIMINANT_MAX else "FAIL_DISCRIMINANT"
    return "INFO"



def compute_correlations(topic_external: pd.DataFrame,
                          indicator_df: pd.DataFrame) -> pd.DataFrame:
    joined = topic_external[["RTW", "CTW"]].join(indicator_df, how="inner")
    records = []
    for ext_col in ["RTW", "CTW"]:
        for ind_col in indicator_df.columns:
            rho, p, n = _spearman_corr(joined[ext_col], joined[ind_col])
            expected = EXPECTED_PROFILE.get(ext_col, {}).get(ind_col, "neutral")
            records.append({
                "external": ext_col,
                "indicator": ind_col,
                "spearman_rho": rho,
                "p_value": p,
                "n_topics": n,
                "expected": expected,
                "verdict": _classify_correlation(rho, expected),
            })
    return pd.DataFrame(records)



def bootstrap_intervalle(topic_external: pd.DataFrame, indicator_df: pd.DataFrame, ziehungen: int, seed: int) -> pd.DataFrame:
    """Je Korrelation aus compute_correlations ein Intervall aus einem Bootstrap ueber Topics: Topics mit Zuruecklegen
    gezogen, Spearman je Ziehung, Perzentile 2,5 und 97,5. Je externer Groesse zaehlen die Topics mit einem Wert. Mit
    weniger als fuenf solchen Topics oder weniger als 99 Prozent bestimmbaren Ziehungen (etwa bei einem Platz ohne Streuung)
    bleibt das Intervall leer."""
    from scipy.stats import rankdata
    joined = topic_external[["RTW", "CTW"]].join(indicator_df, how="inner")
    records = []
    for e_nr, ext_col in enumerate(["RTW", "CTW"]):
        teil = joined[joined[ext_col].notna()]
        n = len(teil)
        y = teil[ext_col].to_numpy(float)
        X = teil[list(indicator_df.columns)].to_numpy(float)
        rho = np.full((ziehungen, X.shape[1]), np.nan)
        if n >= 5:
            rng = np.random.default_rng([int(seed), e_nr])
            for b in range(ziehungen):
                idx = rng.integers(0, n, n)
                ry, rX = rankdata(y[idx]), rankdata(X[idx], axis=0)
                ry, rX = ry - ry.mean(), rX - rX.mean(axis=0)
                nenner = np.sqrt((ry ** 2).sum() * (rX ** 2).sum(axis=0))
                with np.errstate(divide="ignore", invalid="ignore"):
                    rho[b] = np.where(nenner > 0, (ry[:, None] * rX).sum(axis=0) / nenner, np.nan)
        for j, ind_col in enumerate(indicator_df.columns):
            r, _, n_paare = _spearman_corr(joined[ext_col], joined[ind_col])
            endlich = np.isfinite(rho[:, j])
            anteil = float(endlich.mean()) if ziehungen else 0.0
            bestimmbar = n_paare >= 5 and anteil >= 0.99 and not np.isnan(r)
            lo, hi = (np.percentile(rho[endlich, j], [2.5, 97.5]) if bestimmbar else (np.nan, np.nan))
            records.append({"external": ext_col, "indicator": ind_col,
                            "expected": EXPECTED_PROFILE.get(ext_col, {}).get(ind_col, "neutral"),
                            "spearman_rho": r, "ci_low": float(lo), "ci_high": float(hi), "n_topics": n_paare,
                            "n_draws": int(ziehungen), "share_finite_draws": anteil,
                            "note": "" if bestimmbar else "interval not determinable"})
    return pd.DataFrame(records)


def compute_mtmm_diagnostics(corr_df: pd.DataFrame, n_topics: int = None, min_topics: int = None) -> pd.DataFrame:
    """Muster je externer Groesse. Mit min_topics (neue Rechenregeln) kommen zwei Urteile dazu: "not computable", sobald
    ein erwarteter Platz keine Korrelation hat, und "not determinable" mit weniger als min_topics Topics."""
    records = []
    for ext in ["RTW", "CTW"]:
        sub = corr_df[corr_df["external"] == ext]
        conv = sub[sub["expected"] == "convergent"]
        disc = sub[sub["expected"] == "discriminant"]

        mean_conv = float(conv["spearman_rho"].mean()) if len(conv) else float("nan")
        mean_disc = float(disc["spearman_rho"].abs().mean()) if len(disc) else float("nan")
        violations = int((sub["verdict"].astype(str).str.startswith("FAIL")).sum())

        any_conv_ok = (conv["verdict"] == "OK").any()
        all_conv_ok = (conv["verdict"] == "OK").all()
        any_disc_fail = (disc["verdict"] == "FAIL_DISCRIMINANT").any()

        if all_conv_ok and not any_disc_fail:
            verdict = "supported"
        elif any_conv_ok:
            verdict = "partial"
        else:
            verdict = "rejected"

        zeile = {
            "external": ext,
            "mean_convergent_rho": mean_conv,
            "mean_abs_discriminant_rho": mean_disc,
            "n_violations": violations,
            "validity_pattern": verdict,
        }
        if min_topics is not None:
            erwartet = pd.concat([conv, disc])
            ohne = int(erwartet["spearman_rho"].isna().sum())
            if ohne or not len(erwartet):
                zeile["validity_pattern"] = "not computable"
            elif n_topics is None or n_topics < min_topics:
                zeile["validity_pattern"] = "not determinable"
            zeile.update({"pattern_by_thresholds": verdict if not ohne and len(erwartet) else "",
                          "n_expected_without_rho": ohne, "n_topics": n_topics, "min_topics": int(min_topics)})
        records.append(zeile)
    return pd.DataFrame(records)


def _ohne_nan(x):
    """NaN und unendliche Werte als None, damit die Zusammenfassung gueltiges JSON ist."""
    if isinstance(x, dict):
        return {k: _ohne_nan(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_ohne_nan(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(x) if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    return x



def write_report(output_dir: Path,
                  topic_external: pd.DataFrame,
                  corr_df: pd.DataFrame,
                  mtmm_df: pd.DataFrame) -> None:
    md = ["# Externe Validierung der Indikator-Konstrukte (Schritt 3b)\n"]
    md.append(
        "Die topic-level RTW/CTW-Mediane werden Spearman-korreliert "
        f"gegen die intern berechneten {corr_df['indicator'].nunique()} Indikatoren. Die Beurteilung "
        f"erfolgt MTMM-basiert (ρ ≥ {EXTVAL_CONVERGENT_MIN:.2f} → konvergent; "
        f"|ρ| ≤ {EXTVAL_DISCRIMINANT_MAX:.2f} → diskriminant).\n"
    )

    md.append("## 1. Topic-level Aggregation\n")
    md.append(f"Aggregation: **{EXTERNAL_VALIDATION_AGGREGATION}** über die "
              "paper-level RTW/CTW-Werte.\n")
    md.append(f"Topics gesamt: **{len(topic_external)}**.\n")
    md.append(topic_external.head(20).round(3).to_markdown() + "\n")

    md.append("## 2. Spearman-ρ — Indikatoren × {RTW, CTW}\n")
    md.append(corr_df.round(3).to_markdown(index=False) + "\n")

    md.append("## 3. MTMM-Diagnostik\n")
    md.append(mtmm_df.round(3).to_markdown(index=False) + "\n")

    md.append("## 4. Interpretation\n")
    for _, row in mtmm_df.iterrows():
        md.append(
            f"- **{row['external']}**: Validierungsmuster "
            f"`{row['validity_pattern']}` (mean ρ_convergent = "
            f"{row['mean_convergent_rho']:.2f}; mean |ρ|_discriminant = "
            f"{row['mean_abs_discriminant_rho']:.2f}; "
            f"{row['n_violations']} Verletzungen)."
        )
    md.append("")
    if "min_topics" in mtmm_df.columns:
        md.append(
            f"Nach den neuen Rechenregeln: `not computable`, sobald für einen erwarteten Platz keine Korrelation berechenbar "
            f"ist; `not determinable` mit weniger als {int(mtmm_df['min_topics'].iloc[0])} Topics, weil das Muster bei so "
            f"wenigen Topics vor allem am Zufall hängt (die Spalte pattern_by_thresholds nennt dann, was die Schwellen "
            f"allein ergäben). Die Tabelle enthält {len(corr_df)} Korrelationen; ihre Intervalle aus einem Bootstrap über "
            f"Topics stehen in external_validation_corr_bootstrap.csv.\n"
        )

    report_path = output_dir / "external_validation_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"  [step03b] Bericht gespeichert: {report_path}")



def run(data_path: Path = None,
        output_dir: Path = None,
        agg: str = None) -> dict:
    data_path = Path(data_path or DATA_PATH)
    output_dir = Path(output_dir or OUTPUT_DIR)
    agg = agg or EXTERNAL_VALIDATION_AGGREGATION
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("SCHRITT 3b: Externe Validierung (RTW/CTW)")
    print("=" * 60)

    paper_external = _load_paper_level_rtw_ctw(data_path)
    assignments = _load_topic_assignments(output_dir)

    join_key = None
    for k in ["UID", "DOI", "Title"]:
        if k in paper_external.columns and k in assignments.columns:
            join_key = k
            break
    if join_key is None:
        raise ValueError(
            "Kein gemeinsamer Identifier (UID/DOI/Title) zwischen "
            "Eingangs-CSV und topic_assignments.csv gefunden."
        )
    print(f"  Join-Key: {join_key}")

    paper_df = assignments[[join_key, "topic"]].merge(
        paper_external, on=join_key, how="left"
    )
    paper_df.to_csv(output_dir / "external_validation_paper.csv", index=False)
    print(f"  Paper-Ebene: {len(paper_df)} Records "
          f"({paper_df['RTW'].notna().sum()} mit RTW, "
          f"{paper_df['CTW'].notna().sum()} mit CTW)")

    topic_external = _aggregate_by_topic(paper_df, agg=agg)
    topic_external.to_csv(output_dir / "external_validation_topic.csv")
    print(f"  Topic-Ebene: {len(topic_external)} Topics aggregiert ({agg})")

    indicator_df = _load_indicator_matrix(output_dir)
    corr_df = compute_correlations(topic_external, indicator_df)
    corr_df.to_csv(output_dir / "external_validation_corr.csv", index=False)
    print(f"  Spearman-ρ-Tabelle: {len(corr_df)} Paare berechnet")

    min_topics = getattr(config, "EXTVAL_MIN_TOPICS", None)
    mtmm_df = compute_mtmm_diagnostics(corr_df, n_topics=int(len(topic_external)), min_topics=min_topics)
    mtmm_df.to_csv(output_dir / "external_validation_mtmm.csv", index=False)
    if min_topics is not None:
        boot = bootstrap_intervalle(topic_external, indicator_df, int(getattr(config, "EXTVAL_BOOTSTRAP", 2000)),
                                    int(getattr(config, "EXTVAL_BOOTSTRAP_SEED", 7)))
        boot.to_csv(output_dir / "external_validation_corr_bootstrap.csv", index=False)
        print(f"  Intervalle der Korrelationen: {len(boot)} Zeilen, {int(boot['note'].eq('').sum())} bestimmbar")
    for _, row in mtmm_df.iterrows():
        print(f"  {row['external']}: "
              f"mean ρ_conv={row['mean_convergent_rho']:.2f}, "
              f"mean |ρ|_disc={row['mean_abs_discriminant_rho']:.2f}, "
              f"verdict={row['validity_pattern']}")

    write_report(output_dir, topic_external, corr_df, mtmm_df)

    summary = {
        "n_topics": int(len(topic_external)),
        "n_papers": int(len(paper_df)),
        "aggregation": agg,
        "mtmm": mtmm_df.to_dict(orient="records"),
    }
    if min_topics is not None:
        summary.update({"min_topics": int(min_topics), "n_correlations": int(len(corr_df)),
                        "bootstrap": {"draws": int(getattr(config, "EXTVAL_BOOTSTRAP", 2000)),
                                      "seed": int(getattr(config, "EXTVAL_BOOTSTRAP_SEED", 7))}})
        (output_dir / "external_validation_summary.json").write_text(
            json.dumps(_ohne_nan(summary), indent=2, allow_nan=False), encoding="utf-8"
        )
    else:
        (output_dir / "external_validation_summary.json").write_text(
            json.dumps(summary, indent=2), encoding="utf-8"
        )

    print("\n" + "=" * 60)
    print("Fertig (Schritt 3b).")
    print("=" * 60)

    return {
        "topic_external": topic_external,
        "corr": corr_df,
        "mtmm": mtmm_df,
    }


if __name__ == "__main__":
    run()
