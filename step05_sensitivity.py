"""Sensitivitaetsanalysen je Phase (Pipeline V2.7, Stand 17.12.2026).

Die Analysen arbeiten mit einem Rechner, der den Datenweg und die Neuberechnung der Indikatoren stellt
(phasenschalter/rechner18.py: die 18 Fassungen von V2.6 im Modus rechnung des Phasenschalters). Einstieg: analysen().
Geblieben sind (Bens Entscheidungen vom 17.12.2026, Publikation/Analysen/Pipeline_V2.7/Zuordnung_Sensitivitaet_18.md):
Prior der Review-Abwesenheit (DS3), Einstellungen der Einheitenbildung, alternative Datenfelder (EO2, IP3), Startwerte von
UMAP, Indexierungslatenz, Wachstum am rechten Rand (IP1); dazu je Paar benachbarter Phasen das Gewicht im Abgleich
(step05c_cross_phase_sensitivity). Entfallen sind die Parameter der Zugehoerigkeiten und das Weglassen einzelner
Indikatoren (beides im Multiversum von Schritt 2) sowie die Zaehlung alternativer Phasengrenzen.

Since V2.8 the analyses wiederkehr and uebergaenge share their clusterings (class Clusterungen): each UMAP seed is computed
once, and the 18 indicator values per topic are kept for every clustering, so that another label can be counted later without
a new run.
"""

import pandas as pd
import numpy as np
import pickle
from pathlib import Path

from sklearn.metrics import adjusted_rand_score, v_measure_score
from scipy.stats import spearmanr

import config

try:
    from config import (
        OUTPUT_DIR,
        SENSITIVITY_ALPHA_GRID,
        SENSITIVITY_HYBRID_ALPHA_GRID,
        SENSITIVITY_MIN_CLUSTER_GRID,
        SENSITIVITY_MIN_SAMPLES_GRID,
        SENSITIVITY_MIN_TOPIC_SIZE_GRID,
        SENSITIVITY_N_NEIGHBORS_GRID,
        SENSITIVITY_SIGMOID_K_GRID,
        SENSITIVITY_LAMBDA_GRID,
        SENSITIVITY_SEEDS,
        SENSITIVITY_PHASE_SPLITS,
        SENSITIVITY_INDEXING_CUTOFF_MONTHS,
        MEMBERSHIP_SIGMOID_K,
        MEMBERSHIP_LAMBDA_WP,
        HDBSCAN_MIN_CLUSTER_SIZE,
        HDBSCAN_MIN_SAMPLES,
        REVIEW_ABSENCE_ALPHA,
        INDICATOR_DIMENSIONS,
    )
except ImportError:
    OUTPUT_DIR = Path(__file__).parent / "output"
    SENSITIVITY_ALPHA_GRID = [2, 5, 10]
    SENSITIVITY_HYBRID_ALPHA_GRID = [0.4, 0.6, 0.8]
    SENSITIVITY_MIN_CLUSTER_GRID = [15, 20, 25, 30, 40]
    SENSITIVITY_MIN_SAMPLES_GRID = [5, 8, 12]
    SENSITIVITY_MIN_TOPIC_SIZE_GRID = [5, 10, 15, 20]
    SENSITIVITY_N_NEIGHBORS_GRID = [10, 15, 30]
    SENSITIVITY_SIGMOID_K_GRID = [0.5, 1.0, 2.0]
    SENSITIVITY_LAMBDA_GRID = [0.3, 0.5, 0.7]
    SENSITIVITY_SEEDS = [0, 1, 7, 42, 2026]
    SENSITIVITY_PHASE_SPLITS = [2014, 2015, 2016, 2017, 2018, 2019, 2020]
    SENSITIVITY_INDEXING_CUTOFF_MONTHS = 12
    MEMBERSHIP_SIGMOID_K = 1.0
    MEMBERSHIP_LAMBDA_WP = 0.5
    HDBSCAN_MIN_CLUSTER_SIZE = 25
    HDBSCAN_MIN_SAMPLES = 8
    REVIEW_ABSENCE_ALPHA = 5



MEMBERSHIP_COLS = ["m_ws", "m_trend", "m_ec", "m_latent"]
ANALYSEN = ("alpha", "einheiten", "felder", "startwerte", "latenz", "rechtsrand")
# nur, wenn nur sie nennt: wiederkehr und uebergaenge rechnen je Startwert alle Indikatoren neu, halbierung und ds2_feld
# brauchen einen Rechner mit teilwerte() und ds2_feldweit() (Rechnungen R2 und R3 vom 23.12.2026)
ANALYSEN_AUF_WUNSCH = ("wiederkehr", "uebergaenge", "halbierung", "ds2_feld")
HALBIERUNG_TEILUNGEN = 50              # wie K2 der Entwicklung (backtest_phase1.teil_split)
HALBIERUNG_PLAETZE = ("IP1", "PE1")
HALBIERUNG_GUT, HALBIERUNG_BEDINGT = 0.75, 0.5   # Baender von K2 fuer den Wert nach Spearman-Brown
HALBIERUNG_BAND_AB = 30                # darunter stehen die Werte ohne Einstufung
LATENZ_BETROFFEN = "DI4, IP2"          # Plaetze mit Zitationen (in v2.5.2: "DI4, WP2")
# kleines Raster fuer Proben: je Parameter ein Wert, ein Startwert
RASTER_KLEIN = {"alpha": [2], "min_cluster": [15], "min_topic": SENSITIVITY_MIN_TOPIC_SIZE_GRID[1:2], "n_neighbors": [10],
                "min_samples": [5], "seeds": [0], "wiederkehr": config.WIEDERKEHR_STARTWERTE[:2], "halbierung": 3}
STARTWERT_LAUF = 42                    # Startwert von UMAP in Schritt 1


def _spearman_per_membership(base_memb: pd.DataFrame,
                              new_memb: pd.DataFrame) -> dict:
    common = base_memb.index.intersection(new_memb.index)
    if len(common) < 3:
        nan_dict = {f"rho_{c}": np.nan for c in MEMBERSHIP_COLS}
        nan_dict.update({"rho_mean": np.nan, "rho_min": np.nan,
                         "n_common": len(common)})
        return nan_dict

    rhos = {}
    for col in MEMBERSHIP_COLS:
        rho, _ = spearmanr(base_memb.loc[common, col],
                           new_memb.loc[common, col],
                           nan_policy="omit")
        rhos[f"rho_{col}"] = float(rho) if not np.isnan(rho) else np.nan

    vals = [v for v in rhos.values() if not np.isnan(v)]
    rhos["rho_mean"] = float(np.mean(vals)) if vals else np.nan
    rhos["rho_min"] = float(np.min(vals)) if vals else np.nan
    rhos["n_common"] = int(len(common))
    return rhos


def _margin_shift(base_memb: pd.DataFrame,
                    new_memb: pd.DataFrame) -> dict:
    common = base_memb.index.intersection(new_memb.index)
    if len(common) < 3 or "margin" not in base_memb.columns \
            or "margin" not in new_memb.columns:
        return {"delta_median_margin": np.nan,
                "delta_share_unklar": np.nan,
                "rho_margin": np.nan}

    bm = base_memb.loc[common, "margin"]
    nm = new_memb.loc[common, "margin"]
    rho, _ = spearmanr(bm, nm, nan_policy="omit")

    return {
        "delta_median_margin": float(nm.median() - bm.median()),
        "delta_share_unklar": float(((nm < 0.10).mean()) - ((bm < 0.10).mean())),
        "rho_margin": float(rho) if not np.isnan(rho) else np.nan,
    }


def _jaccard_sets(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    union = a | b
    return len(a & b) / len(union) if union else 0.0


def growth_rate_rightedge(output_dir: Path, rechner) -> pd.DataFrame:
    """WP1-Rechtsrand-Bias-Diagnostik (Kap. 3): CAGR-Referenz (step01) gegen
    OLS-Steigung und Half-Split-Median (step01c), jeweils voll vs. mit
    entferntem Endjahr, plus Durchgriff auf die Membership-Klassifikation
    unter de-biased WP1.

    Schreibt growth_rate_comparison.csv und wp1_membership_stability.csv und
    gibt eine einzeilige Kennzahl-Zusammenfassung fuer den Bericht zurueck.
    Die Pipeline rechnet immer mit der CAGR ueber alle Jahre der Phase. Die
    Spalte decision nennt nur, ob das Endjahr vollstaendig erfasst ist; einen
    Wechsel auf die Halbfenster gibt es nicht (Pruefbericht vom 21.12.2026, Nr. 26).
    """
    baseline_memberships, indicator_df = rechner.basis(), rechner.indikatoren()
    df, labels = rechner.df, rechner.labels
    from step01c_tem_robustness import (
        compute_topic_proportions, linear_growth_rate, half_split_growth_rate,
        detect_partial_years,
    )

    def _cagr(years: np.ndarray, props: np.ndarray) -> float:
        # = step01 compute_tem_metrics: erste/letzte Nicht-Null-Proportion
        s = pd.Series(props, index=years).sort_index()
        nz = s[s > 0]
        if len(nz) < 2:
            return 0.0
        ps, pe = nz.iloc[0], nz.iloc[-1]
        ny = nz.index[-1] - nz.index[0]
        return (pe / ps) ** (1 / ny) - 1 if ny > 0 and ps > 0 else 0.0

    dfa = df.copy()
    dfa["topic"] = labels
    dfa = dfa[dfa["topic"] >= 0]
    end_year = int(dfa["Year"].dropna().astype(int).max())

    # Das Endjahr ist unvollstaendig, wenn es das Jahr der Lieferung ist (config.CURRENT_YEAR) oder der Detektor aus step01c
    # anschlaegt. Der Detektor allein genuegt nicht: Er meldet erst Jahre unter 60 Prozent des Medians der drei Jahre davor, ein
    # knapp unvollstaendiges Jahr am Ende eines wachsenden Felds bleibt ihm verborgen (Pruefbericht vom 21.12.2026, Nr. 26).
    year_counts = dfa["Year"].dropna().astype(int).value_counts().sort_index()
    partial_end = (end_year >= config.CURRENT_YEAR
                   or any(int(p[0]) == end_year for p in detect_partial_years(year_counts)))

    prop_full = compute_topic_proportions(dfa, end_year=end_year)
    prop_trim = compute_topic_proportions(dfa, end_year=end_year - 1)
    trim_by_topic = {t: g for t, g in prop_trim.groupby("topic")}

    rows = []
    for t, g in prop_full.groupby("topic"):
        yf, pf = g["Year"].to_numpy(), g["proportion"].to_numpy()
        gt = trim_by_topic.get(t)
        if gt is not None:
            yt, pt = gt["Year"].to_numpy(), gt["proportion"].to_numpy()
        else:
            yt, pt = yf[:-1], pf[:-1]
        rows.append(dict(
            topic=int(t),
            growth_rate_cagr_full=_cagr(yf, pf),
            growth_rate_cagr_trim=_cagr(yt, pt),
            growth_rate_ols_full=linear_growth_rate(yf, pf),
            growth_rate_ols_trim=linear_growth_rate(yt, pt),
            growth_rate_halfsplit=half_split_growth_rate(yf, pf),
        ))
    R = pd.DataFrame(rows).set_index("topic").sort_index()
    R["growth_rate_delta"] = R["growth_rate_cagr_trim"] - R["growth_rate_cagr_full"]
    R.round(6).to_csv(output_dir / "growth_rate_comparison.csv")

    rho_ols_hs = float(spearmanr(R["growth_rate_ols_full"],
                                 R["growth_rate_halfsplit"])[0])
    rho_cagr = float(spearmanr(R["growth_rate_cagr_full"],
                               R["growth_rate_cagr_trim"])[0])

    # Durchgriff: Memberships mit de-biased (getrimmtem) Wachstumsindikator
    ind_trim = indicator_df.copy()
    common = R.index.intersection(ind_trim.index)
    # IP1 wie in step02_indicators.compute_growth_rate: (g + 0,5) / 1,5, auf [0, 1] gekappt
    ind_trim.loc[common, rechner.spalte_wachstum] = np.clip(
        (R.loc[common, "growth_rate_cagr_trim"] + 0.5) / 1.5, 0, 1)
    memb_trim = rechner.zugehoerigkeiten(ind_trim)

    a_base = baseline_memberships[MEMBERSHIP_COLS].idxmax(axis=1)
    a_trim = memb_trim[MEMBERSHIP_COLS].idxmax(axis=1)
    idx = a_base.index.intersection(a_trim.index)
    changed = a_base.loc[idx] != a_trim.loc[idx]
    pd.DataFrame({"argmax_baseline": a_base.loc[idx],
                  "argmax_detrend": a_trim.loc[idx],
                  "changed": changed}).to_csv(
        output_dir / "wp1_membership_stability.csv")

    decision = ("CAGR ueber alle Jahre; Endjahr unvollstaendig, Werte ohne das Endjahr zum Vergleich" if partial_end
                else "CAGR ueber alle Jahre; Endjahr vollstaendig")

    d = R["growth_rate_delta"]
    return pd.DataFrame([{
        "end_year": end_year,
        "partial_end_year": "ja" if partial_end else "nein",
        "n_topics": int(len(R)),
        "rho_ols_vs_halfsplit": round(rho_ols_hs, 3),
        "rho_cagr_full_vs_trim": round(rho_cagr, 3),
        "median_shift_trim_minus_full": round(float(d.median()), 4),
        "mean_abs_delta": round(float(d.abs().mean()), 4),
        "topics_biased_down": int((d > 0).sum()),
        "argmax_stable_pct": round(float((~changed).mean()) * 100, 1),
        "ws_baseline": int((a_base == "m_ws").sum()),
        "ws_detrend": int((a_trim == "m_ws").sum()),
        "decision": decision,
    }])


def parameter_sensitivity_alpha(rechner, alpha_grid=SENSITIVITY_ALPHA_GRID) -> pd.DataFrame:
    """Prior der Review-Abwesenheit: der Indikator mit anderem alpha und die Wirkung auf die Zugehoerigkeiten.

    Nennt der Rechner die gueltigen Plaetze (gueltige_plaetze(), Rechner der 18 Fassungen), steht in indicator_valid, ob der
    Indikator in der Phase in die Zugehoerigkeiten eingeht. Geht er nicht ein, aendert der Prior keine Zugehoerigkeit; die
    Korrelationen der Zugehoerigkeiten bleiben dann leer, statt 1 zu zeigen (Pruefbericht vom 21.12.2026, Nr. 46)."""
    baseline_memberships, indicator_df = rechner.basis(), rechner.indikatoren()
    spalte = rechner.spalte_review
    plaetze = getattr(rechner, "gueltige_plaetze", None)
    zaehlt = None if plaetze is None else bool(spalte in plaetze())
    records = []
    topic_ids = sorted(indicator_df.index.tolist())
    ref_ep3 = indicator_df[spalte].reindex(topic_ids)

    for alpha in alpha_grid:
        ep3_series = rechner.review_absence(alpha).reindex(topic_ids)

        ind_df_new = indicator_df.copy()
        ind_df_new[spalte] = ep3_series.values

        memb_new = rechner.zugehoerigkeiten(ind_df_new)

        rhos = _spearman_per_membership(baseline_memberships, memb_new)
        mshift = _margin_shift(baseline_memberships, memb_new)
        rho_ep3, pval_ep3 = spearmanr(ref_ep3.values, ep3_series.values,
                                       nan_policy="omit")
        if zaehlt is False:
            rhos, mshift = {k: np.nan for k in rhos}, {k: np.nan for k in mshift}
        records.append({
            "param": "review_absence_alpha",
            "value": alpha,
            **rhos,
            **mshift,
            "spearman_rho_ep3": float(rho_ep3) if not np.isnan(rho_ep3) else np.nan,
            "spearman_pvalue_ep3": float(pval_ep3) if not np.isnan(pval_ep3) else np.nan,
        })
        if zaehlt is not None:
            records[-1].update({"indicator_valid": "yes" if zaehlt else "no",
                                "sd_with_this_alpha": float(pd.Series(ep3_series.values, dtype=float).std()),
                                "note": "" if zaehlt else f"not applicable: {spalte} does not count in this phase"})
    return pd.DataFrame(records)



def _match_topics_by_overlap(baseline_labels: np.ndarray,
                              new_labels: np.ndarray) -> dict:
    base_tids = sorted(set(baseline_labels[baseline_labels >= 0]))
    new_tids = sorted(set(new_labels[new_labels >= 0]))
    mapping = {}
    base_sets = {t: set(np.where(baseline_labels == t)[0]) for t in base_tids}
    for nt in new_tids:
        new_set = set(np.where(new_labels == nt)[0])
        best, best_j = None, 0.0
        for bt, bset in base_sets.items():
            union = new_set | bset
            if not union:
                continue
            j = len(new_set & bset) / len(union)
            if j > best_j:
                best, best_j = bt, j
        if best is not None and best_j >= 0.05:
            mapping[nt] = best
    return mapping


def wiederfinden(baseline_labels: np.ndarray, new_labels: np.ndarray, kontrolle: bool) -> dict:
    """Wie gut gibt eine neue Zuordnung die Topics des Laufs wieder? Nur nach den neuen Rechenregeln
    (config.SENSITIVITAET_WIEDERFINDEN).
      control                 yes: die Einstellung des Laufs selbst, keine Variante
      share_assigned_both     Publikationen mit Topic in beiden Zuordnungen, Anteil an denen mit Topic im Lauf
      ari_assigned            ARI nur ueber diese Publikationen; das Rauschen zaehlt nicht mit
      n_topics_unmatched      Topics des Laufs, denen kein neues Topic zugeordnet ist (_match_topics_by_overlap)
      share_topics_recovered  Topics des Laufs, die mit einem neuen Topic eine Ueberlappung (Jaccard) ab
                              config.SENSITIVITAET_JACCARD_MIN haben, Anteil an allen
      median_jaccard          Median der besten Ueberlappung je Topic des Laufs"""
    a, b = np.asarray(baseline_labels), np.asarray(new_labels)
    ta, tb, beide = np.unique(a[a >= 0]), np.unique(b[b >= 0]), (a >= 0) & (b >= 0)
    beste = np.zeros(len(ta))
    if len(tb):
        schnitt = np.zeros((len(ta), len(tb)))
        np.add.at(schnitt, (np.searchsorted(ta, a[beide]), np.searchsorted(tb, b[beide])), 1)
        na = np.array([(a == t).sum() for t in ta], float)[:, None]
        nb = np.array([(b == t).sum() for t in tb], float)[None, :]
        beste = (schnitt / (na + nb - schnitt)).max(axis=1)
    ohne = set(ta.tolist()) - {int(t) for t in _match_topics_by_overlap(a, b).values()}
    return {"control": "yes" if kontrolle else "no",
            "share_assigned_both": float(beide.sum() / max((a >= 0).sum(), 1)),
            "ari_assigned": float(adjusted_rand_score(a[beide], b[beide])) if beide.sum() >= 2 else np.nan,
            "n_topics_unmatched": len(ohne),
            "share_topics_recovered": float((beste >= config.SENSITIVITAET_JACCARD_MIN).mean()) if len(ta) else np.nan,
            "median_jaccard": float(np.median(beste)) if len(ta) else np.nan}


def _spearman_membership_aligned(baseline_memberships: pd.DataFrame,
                                   new_memberships: pd.DataFrame,
                                   mapping: dict) -> dict:
    pairs_base, pairs_new = [], []
    for nt, bt in mapping.items():
        if bt not in baseline_memberships.index or nt not in new_memberships.index:
            continue
        pairs_base.append(baseline_memberships.loc[bt, MEMBERSHIP_COLS])
        pairs_new.append(new_memberships.loc[nt, MEMBERSHIP_COLS])
    if len(pairs_base) < 3:
        nan_dict = {f"rho_{c}": np.nan for c in MEMBERSHIP_COLS}
        nan_dict.update({"rho_mean": np.nan, "rho_min": np.nan,
                         "n_matched_pairs": len(pairs_base)})
        return nan_dict

    base_df = pd.DataFrame(pairs_base).reset_index(drop=True)
    new_df = pd.DataFrame(pairs_new).reset_index(drop=True)

    rhos = {}
    for col in MEMBERSHIP_COLS:
        rho, _ = spearmanr(base_df[col], new_df[col], nan_policy="omit")
        rhos[f"rho_{col}"] = float(rho) if not np.isnan(rho) else np.nan

    vals = [v for v in rhos.values() if not np.isnan(v)]
    rhos["rho_mean"] = float(np.mean(vals)) if vals else np.nan
    rhos["rho_min"] = float(np.min(vals)) if vals else np.nan
    rhos["n_matched_pairs"] = int(len(pairs_base))
    return rhos


def umap_reduktion(embeddings: np.ndarray, n_neighbors: int, seed: int, speicher: dict = None) -> np.ndarray:
    """UMAP wie in Schritt 1 mit n_neighbors und Startwert. Gleiche Einstellungen werden ueber den Zwischenspeicher nur
    einmal gerechnet (mit festem Startwert ist UMAP deterministisch)."""
    import umap
    from config import UMAP_N_COMPONENTS, UMAP_MIN_DIST, UMAP_METRIC
    key = (int(n_neighbors), int(seed))
    if speicher is not None and key in speicher:
        return speicher[key]
    reducer = umap.UMAP(n_components=UMAP_N_COMPONENTS,
                         n_neighbors=n_neighbors,
                         min_dist=UMAP_MIN_DIST,
                         metric=UMAP_METRIC, random_state=seed)
    reduced = reducer.fit_transform(embeddings)
    if speicher is not None:
        speicher[key] = reduced
    return reduced


def bertopic_hyperparameter_sensitivity(
        rechner,
        min_cluster_grid=SENSITIVITY_MIN_CLUSTER_GRID,
        min_samples_grid=SENSITIVITY_MIN_SAMPLES_GRID,
        min_topic_size_grid=SENSITIVITY_MIN_TOPIC_SIZE_GRID,
        n_neighbors_grid=SENSITIVITY_N_NEIGHBORS_GRID,
        reduktionen: dict = None) -> pd.DataFrame:
    """Einstellungen der Einheitenbildung: je Variante neue Topics, alle Indikatoren neu (rechner.neu), Rangkorrelation
    der Zugehoerigkeiten ueber die nach Ueberlappung zugeordneten Topics."""
    import hdbscan
    from config import UMAP_N_NEIGHBORS, HDBSCAN_CLUSTER_METHOD

    baseline_labels, baseline_memberships = rechner.labels, rechner.basis()
    embeddings_sbert = rechner.emb
    reduktionen = {} if reduktionen is None else reduktionen
    records = []

    def _rerun_units(min_cluster: int, n_neigh: int,
                      min_samples: int = HDBSCAN_MIN_SAMPLES) -> tuple:
        reduced = umap_reduktion(embeddings_sbert, n_neigh, 42, reduktionen)
        clusterer = hdbscan.HDBSCAN(min_cluster_size=min_cluster,
                                      min_samples=min_samples,
                                      cluster_selection_method=HDBSCAN_CLUSTER_METHOD)
        return clusterer.fit_predict(reduced), reduced

    def _apply_min_topic_size_filter(labels: np.ndarray,
                                       min_size: int) -> np.ndarray:
        filtered = labels.copy()
        tids, counts = np.unique(filtered[filtered >= 0], return_counts=True)
        to_drop = set(tids[counts < min_size].tolist())
        filtered[np.isin(filtered, list(to_drop))] = -1
        return filtered

    def _eval_cell(new_labels, reduced, param_name, value):
        mapping = _match_topics_by_overlap(baseline_labels, new_labels)
        if (new_labels >= 0).any():
            new_memb = rechner.neu(new_labels, reduced)
        else:                                   # keine einzige Einheit: nichts zu vergleichen
            new_memb = pd.DataFrame(columns=MEMBERSHIP_COLS)
        rhos = _spearman_membership_aligned(
            baseline_memberships, new_memb, mapping)
        mehr = {}
        if config.SENSITIVITAET_WIEDERFINDEN:
            kontrolle = {"hdbscan_min_cluster_size": value == HDBSCAN_MIN_CLUSTER_SIZE,
                         "bertopic_min_topic_size": value <= HDBSCAN_MIN_CLUSTER_SIZE,
                         "umap_n_neighbors": value == UMAP_N_NEIGHBORS, "hdbscan_min_samples": value == HDBSCAN_MIN_SAMPLES}
            mehr = wiederfinden(baseline_labels, new_labels, kontrolle[param_name])
        return {
            "param": param_name, "value": value,
            "n_topics": len(set(new_labels[new_labels >= 0])),
            "n_noise": int((new_labels == -1).sum()),
            **rhos, **mehr,
        }

    for mcs in min_cluster_grid:
        print(f"  [hparam] min_cluster_size={mcs} …", flush=True)
        new_labels, reduced = _rerun_units(min_cluster=mcs,
                                             n_neigh=UMAP_N_NEIGHBORS)
        records.append(_eval_cell(new_labels, reduced,
                                   "hdbscan_min_cluster_size", mcs))

    for mts in min_topic_size_grid:
        print(f"  [hparam] min_topic_size={mts} …", flush=True)
        new_labels = _apply_min_topic_size_filter(baseline_labels, mts)
        reduced = umap_reduktion(embeddings_sbert, UMAP_N_NEIGHBORS, 42, reduktionen)
        records.append(_eval_cell(new_labels, reduced,
                                   "bertopic_min_topic_size", mts))

    for nn in n_neighbors_grid:
        print(f"  [hparam] n_neighbors={nn} …", flush=True)
        new_labels, reduced = _rerun_units(
            min_cluster=HDBSCAN_MIN_CLUSTER_SIZE, n_neigh=nn)
        records.append(_eval_cell(new_labels, reduced,
                                   "umap_n_neighbors", nn))

    for ms in min_samples_grid:
        print(f"  [hparam] min_samples={ms} …", flush=True)
        new_labels, reduced = _rerun_units(
            min_cluster=HDBSCAN_MIN_CLUSTER_SIZE,
            n_neigh=UMAP_N_NEIGHBORS,
            min_samples=ms)
        records.append(_eval_cell(new_labels, reduced,
                                   "hdbscan_min_samples", ms))

    return pd.DataFrame(records)



def field_alternative_sensitivity(rechner) -> pd.DataFrame:
    """Alternative Datenfelder: Rangkorrelation eines Indikators mit dem Standardfeld und mit dem alternativen Feld
    (mit den 18 Fassungen: EO2 mit Research Areas statt WoS-Kategorien, IP3 mit Author Keywords statt Keywords Plus)."""
    return rechner.feld_alternativen()



def random_seed_stability(embeddings_sbert: np.ndarray,
                            baseline_labels: np.ndarray,
                            seeds=SENSITIVITY_SEEDS,
                            reduktionen: dict = None) -> pd.DataFrame:
    import hdbscan
    from config import UMAP_N_NEIGHBORS, HDBSCAN_CLUSTER_METHOD

    records = []
    for seed in seeds:
        reduced = umap_reduktion(embeddings_sbert, UMAP_N_NEIGHBORS, seed, reduktionen)
        clusterer = hdbscan.HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,
                                     min_samples=HDBSCAN_MIN_SAMPLES,
                                     cluster_selection_method=HDBSCAN_CLUSTER_METHOD)
        new_labels = clusterer.fit_predict(reduced)
        ari = adjusted_rand_score(baseline_labels, new_labels)
        vmea = v_measure_score(baseline_labels, new_labels)
        records.append({"seed": seed, "ari": ari, "v_measure": vmea,
                        "n_topics": len(set(new_labels[new_labels >= 0])),
                        "n_noise": int((new_labels == -1).sum()),
                        **(wiederfinden(baseline_labels, new_labels, seed == STARTWERT_LAUF)
                           if config.SENSITIVITAET_WIEDERFINDEN else {})})
    return pd.DataFrame(records)



class Clusterungen:
    """Further clusterings of a phase: one per UMAP seed, with the settings of the run and all indicators computed anew.
    wiederkehr() and uebergaenge() take them from here, so that each is computed once.

    With output_dir, every clustering leaves two files in output_dir/clusterungen/:
      werte_<seed>.csv      one row per topic: number of publications, the 18 indicator values, memberships, margin and
                            dominant configuration (rechner.tabelle); werte_lauf.csv holds the same for the run itself
      zuordnung_<seed>.npz  topic of every publication, in the order of the phase file (-1: no topic)
    A calculator without neu_mit_werten() (the fakes of the tests, for instance) gives memberships only; then no files."""

    def __init__(self, rechner, output_dir=None):
        self.rechner, self.speicher, self.ordner = rechner, {}, None
        if output_dir is not None and hasattr(rechner, "neu_mit_werten"):
            self.ordner = Path(output_dir) / "clusterungen"
            self.ordner.mkdir(parents=True, exist_ok=True)
            self._schreibe("lauf", rechner.labels, rechner.indikatoren(), rechner.gueltige_plaetze(), rechner.basis())

    def _schreibe(self, name, labels, X, gueltig, memb):
        self.rechner.tabelle(labels, X, gueltig, memb).to_csv(self.ordner / f"werte_{name}.csv")
        np.savez_compressed(self.ordner / f"zuordnung_{name}.npz", topic=np.asarray(labels, dtype=np.int32))

    def hole(self, seed):
        """Assignment of the publications and memberships of the new topics for a seed; memberships None without topics."""
        if seed not in self.speicher:
            import hdbscan
            from config import UMAP_N_NEIGHBORS, HDBSCAN_CLUSTER_METHOD
            red, memb = umap_reduktion(self.rechner.emb, UMAP_N_NEIGHBORS, seed), None
            b = hdbscan.HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE, min_samples=HDBSCAN_MIN_SAMPLES,
                                cluster_selection_method=HDBSCAN_CLUSTER_METHOD).fit_predict(red)
            if (b >= 0).any() and self.ordner is None:
                memb = self.rechner.neu(b, red)
            elif (b >= 0).any():
                X, gueltig, memb = self.rechner.neu_mit_werten(b, red)
                self._schreibe(seed, b, X, gueltig, memb)
            self.speicher[seed] = (b, memb)
        return self.speicher[seed]


def wiederkehr(rechner, seeds, melde=print, clusterungen=None) -> tuple:
    """Wie oft entsteht jedes Topic des Laufs mit anderen Startwerten von UMAP wieder, und mit welcher staerksten
    Konfiguration? Je Startwert neue Einheiten mit den Einstellungen des Laufs und alle Indikatoren neu (rechner.neu).
    Wieder entstanden ist ein Topic, wenn ein neues Topic mit ihm eine Ueberlappung (Jaccard) ab
    config.SENSITIVITAET_JACCARD_MIN hat; ueber 0,5 ist das hoechstens eines.

    Rueckgabe: Tabelle je Topic und Tabelle je Startwert.
      n_recovered            Zahl der Startwerte, mit denen das Topic wieder entsteht
      n_same_configuration   davon mit derselben staerksten Konfiguration wie im Lauf
      n_m_ws ... n_m_latent  davon mit dieser staerksten Konfiguration
      share_m_ws ...         je Startwert: Anteil der neuen Topics mit dieser staerksten Konfiguration"""
    clusterungen = Clusterungen(rechner) if clusterungen is None else clusterungen
    a, basis, seeds = np.asarray(rechner.labels), rechner.basis(), list(seeds)
    ta = np.unique(a[a >= 0])
    if ta.tolist() != list(basis.index):
        raise SystemExit("wiederkehr: Zuordnung und Zugehoerigkeiten nennen verschiedene Topics")
    na = np.array([(a == t).sum() for t in ta], float)
    art = basis[MEMBERSHIP_COLS].idxmax(axis=1).to_numpy()
    J = np.zeros((len(ta), len(seeds)))
    neu = np.full((len(ta), len(seeds)), "", dtype=object)
    laeufe = []
    for k, seed in enumerate(seeds):
        b, memb = clusterungen.hole(seed)
        z = {"seed": seed, "n_topics": len(set(b[b >= 0])), "n_noise": int((b == -1).sum()), "ari": float(adjusted_rand_score(a, b)),
             **{n: w for n, w in wiederfinden(a, b, False).items() if n != "control"}}
        if memb is not None:
            tb, beide = np.unique(b[b >= 0]), (a >= 0) & (b >= 0)
            neu_art = memb[MEMBERSHIP_COLS].idxmax(axis=1).reindex(tb).to_numpy()
            schnitt = np.zeros((len(ta), len(tb)))
            np.add.at(schnitt, (np.searchsorted(ta, a[beide]), np.searchsorted(tb, b[beide])), 1)
            nb = np.array([(b == t).sum() for t in tb], float)
            j = schnitt / (na[:, None] + nb[None, :] - schnitt)
            J[:, k] = j.max(axis=1)
            da = J[:, k] >= config.SENSITIVITAET_JACCARD_MIN
            neu[da, k] = neu_art[j.argmax(axis=1)[da]]
            z["share_recovered_same_configuration"] = float((neu[da, k] == art[da]).mean()) if da.any() else np.nan
            z.update({f"share_{c}": float((neu_art == c).mean()) for c in MEMBERSHIP_COLS})
            z["share_margin_below_0_10"] = float((memb["margin"] < 0.10).mean())
        laeufe.append(z)
        melde(f"  Startwert {seed}: {z['n_topics']} Topics, {100 * z['share_topics_recovered']:.0f} Prozent der Topics wieder entstanden")
    da = J >= config.SENSITIVITAET_JACCARD_MIN
    je = pd.DataFrame({"topic": ta, "configuration": art, "margin": basis["margin"].to_numpy(), "n_publications": na.astype(int),
                       "n_runs": len(seeds), "n_recovered": da.sum(axis=1), "n_same_configuration": (da & (neu == art[:, None])).sum(axis=1),
                       "median_jaccard": np.median(J, axis=1), "min_jaccard": J.min(axis=1),
                       **{f"n_{c}": (neu == c).sum(axis=1) for c in MEMBERSHIP_COLS}})
    return je, pd.DataFrame(laeufe)


def _digest_schreiben(pfad: Path, werte: dict, memb: pd.DataFrame, topk: int):
    """Kennwerte einer Clusterung fuer den Abgleich zweier Phasen: Topics, staerkste Konfiguration, Margin, Zahl der
    Dokumente, Begriffe und Zentroide. Ohne pickle, damit die Datei ueberall lesbar ist."""
    t = [int(x) for x in werte["topics"]]
    art = memb[MEMBERSHIP_COLS].idxmax(axis=1).reindex(t)
    begriffe = np.array([list(b[:topk]) + [""] * (topk - len(b[:topk])) for b in werte["begriffe"]], dtype=str).reshape(len(t), topk)
    np.savez_compressed(pfad, topics=np.asarray(t, dtype=np.int64), art=art.to_numpy().astype(str),
                        margin=memb["margin"].reindex(t).to_numpy(float), n=np.asarray(werte["n"], dtype=np.int64),
                        zentroide=np.asarray(werte["zentroide"], dtype=np.float64), begriffe=begriffe)


def uebergaenge(rechner, seeds, output_dir: Path, melde=print, clusterungen=None) -> pd.DataFrame:
    """Kennwerte fuer die Uebergaenge ueber mehrere Clusterungen (Rechnung R2): je Startwert von UMAP neue Einheiten mit
    den Einstellungen des Laufs wie in wiederkehr(), alle Indikatoren neu (rechner.neu), dazu Begriffe und Zentroide je
    Topic (rechner.abgleichswerte). Je Clusterung entsteht output_dir/uebergaenge/clusterung_<Startwert>.npz, fuer die
    Zuordnung des Laufs clusterung_lauf.npz. Verbunden und ausgezaehlt werden die Phasen in uebergaenge_clusterungen.py.
    Vorher ein Selbsttest: Die Begriffe fuer die Zuordnung des Laufs muessen topic_keywords.csv des Laufs wiedergeben, sonst
    Abbruch vor der ersten Clusterung.

    Rueckgabe: Tabelle je Clusterung mit der Zahl der Topics und den Anteilen der Konfigurationen."""
    from config import CTFIDF_TOP_N_WORDS

    clusterungen = Clusterungen(rechner) if clusterungen is None else clusterungen
    probe = rechner.abgleichswerte_selbsttest()
    if not probe["bestanden"]:
        raise SystemExit("uebergaenge: Die Begriffe fuer die Zuordnung des Laufs geben topic_keywords.csv des Laufs nicht wieder ("
                         + (probe.get("grund") or f"{probe.get('topics_abweichend')} von {probe.get('topics')} Topics weichen ab, "
                            f"zuerst {probe.get('erste_abweichende')}") + "); nichts gerechnet")
    melde(f"  Selbsttest: Begriffe des Laufs wiedergegeben, {probe['topics']} Topics")
    ziel = Path(output_dir) / "uebergaenge"
    ziel.mkdir(parents=True, exist_ok=True)
    a = np.asarray(rechner.labels)
    zeilen = []

    def eine(name, labels, memb):
        werte = rechner.abgleichswerte(labels)
        _digest_schreiben(ziel / f"clusterung_{name}.npz", werte, memb, CTFIDF_TOP_N_WORDS)
        art = memb[MEMBERSHIP_COLS].idxmax(axis=1)
        zeilen.append({"clustering": str(name), "n_topics": int(len(werte["topics"])), "n_noise": int((np.asarray(labels) == -1).sum()),
                       **{f"share_{c}": float((art == c).mean()) for c in MEMBERSHIP_COLS},
                       "share_margin_below_0_10": float((memb["margin"] < 0.10).mean())})

    eine("lauf", a, rechner.basis())
    for seed in seeds:
        b, memb = clusterungen.hole(seed)
        if memb is None:
            zeilen.append({"clustering": str(seed), "n_topics": 0, "n_noise": int(len(b))})
            melde(f"  Startwert {seed}: keine Topics, keine Kennwerte")
            continue
        eine(seed, b, memb)
        melde(f"  Startwert {seed}: {zeilen[-1]['n_topics']} Topics, Kennwerte geschrieben")
    return pd.DataFrame(zeilen)


def _rho_haelften(a: pd.Series, b: pd.Series) -> float:
    """Spearman zweier Haelften ueber die Topics wie in backtest_phase1.rho: nur mit mehr als zehn Topics mit Wert."""
    ok = a.notna() & b.notna()
    return float(spearmanr(a[ok], b[ok])[0]) if ok.sum() > 10 else float("nan")


def halbierung(rechner, teilungen=HALBIERUNG_TEILUNGEN, melde=print) -> tuple:
    """Zuverlaessigkeit von IP1 und PE1 auf zwei zufaelligen Haelften der Publikationen (Rechnung R3, Teil 2b 10.4), wie K2
    der Entwicklung (backtest_phase1.teil_split): je Topic die Publikationen zufaellig halbiert, alle Topics zugleich, die
    Publikationen ohne Topic in beiden Haelften, Startwert 1000 plus Nummer der Teilung. Je Teilung die Rangkorrelation der
    Haelften ueber die Topics; das Mittel wird nach Spearman-Brown hochgerechnet. Einstufung wie K2 (ab 0,75 good, ab 0,5
    conditional, darunter failed), unter 30 Topics ohne Einstufung.

    Rueckgabe: Tabelle je Platz und Tabelle je Teilung."""
    probe = rechner.teilwerte_selbsttest()
    if not probe["bestanden"]:
        raise SystemExit("halbierung: Die Teilwerte auf allen Dokumenten geben PE1 und IP1 des Laufs nicht wieder")
    labels = np.asarray(rechner.labels)
    rausch = np.where(labels < 0)[0]
    tids = sorted(set(labels[labels >= 0].tolist()))
    laeufe = []
    for r in range(int(teilungen)):
        rng = np.random.default_rng(1000 + r)
        a, b = [], []
        for t in tids:
            idx = rng.permutation(np.where(labels == t)[0])
            h = len(idx) // 2
            a.append(idx[:h])
            b.append(idx[h:])
        wa = rechner.teilwerte(np.concatenate([rausch] + a))
        wb = rechner.teilwerte(np.concatenate([rausch] + b))
        for platz in HALBIERUNG_PLAETZE:
            x, y = wa[platz].reindex(tids), wb[platz].reindex(tids)
            laeufe.append({"split": r, "indicator": platz, "rho": _rho_haelften(x, y), "n_topics": int((x.notna() & y.notna()).sum())})
        if (r + 1) % 10 == 0:
            melde(f"  Teilung {r + 1} von {int(teilungen)}")
    laeufe = pd.DataFrame(laeufe)
    zeilen = []
    for platz in HALBIERUNG_PLAETZE:
        rs = laeufe.loc[laeufe["indicator"] == platz, "rho"].dropna().to_numpy()
        z = {"indicator": platz, "n_topics": int(len(tids)), "n_splits": int(len(rs)), "splithalf_r": np.nan, "spearman_brown": np.nan,
             "r_min": np.nan, "r_max": np.nan, "band": "", "note": ""}
        if len(rs):
            r_h = float(rs.mean())
            sb = 2 * r_h / (1 + r_h) if r_h > -1 else float("nan")
            z.update({"splithalf_r": r_h, "spearman_brown": sb, "r_min": float(rs.min()), "r_max": float(rs.max())})
            if len(tids) >= HALBIERUNG_BAND_AB:
                z["band"] = "failed" if not sb == sb or sb < HALBIERUNG_BEDINGT else ("conditional" if sb < HALBIERUNG_GUT else "good")
            else:
                z["note"] = f"fewer than {HALBIERUNG_BAND_AB} topics: no band"
        else:
            z["note"] = "not computable: ten topics or fewer with a value"
        zeilen.append(z)
    return pd.DataFrame(zeilen), laeufe


def ds2_feld(rechner, output_dir: Path, melde=print) -> pd.DataFrame:
    """DS2 mit dem ersten Jahr jeder Phrase aus dem ganzen Feld (Rechnung R3, Pruefbericht Nr. 30): eine Zeile mit der
    Rangkorrelation beider Fassungen ueber die Topics, dem Anteil der als neu gezaehlten Phraseneintraege, die im Feld
    aelter sind, und der Zahl der Topics, deren staerkste Konfiguration wechselt. Je Topic steht es in
    sensitivity_ds2_field_topics.csv. In der ersten Phase eines Feldes gibt es nichts zu rechnen."""
    e = rechner.ds2_feldweit()
    if e is None:
        return pd.DataFrame([{"n_topics": int(len(rechner.basis())), "earlier_phases": "", "note": "first phase of the field: nothing to compute"}])
    basis = rechner.basis()
    a, b = e["phase_werte"], e["feld_werte"]
    ok = a.notna() & b.notna()
    art0 = basis[MEMBERSHIP_COLS].idxmax(axis=1)
    art1 = e["zugehoerigkeiten"][MEMBERSHIP_COLS].idxmax(axis=1)
    rhos = _spearman_per_membership(basis, e["zugehoerigkeiten"])
    je = pd.DataFrame({"ds2_phase": a, "ds2_field": b, "configuration": art0, "configuration_field": art1,
                       "margin": basis["margin"], "margin_field": e["zugehoerigkeiten"]["margin"]})
    je.index.name = "topic"
    je.to_csv(Path(output_dir) / "sensitivity_ds2_field_topics.csv")
    neu = e["neu_eintraege"]
    return pd.DataFrame([{
        "n_topics": int(len(a)), "earlier_phases": ",".join(str(x) for x in e["fruehere_phasen"]),
        "earlier_documents": int(sum(e["dokumente_frueher"].values())), "phrases_in_vocabulary": e["phrasen_im_vokabular"],
        "phrases_with_earlier_first_year": e["phrasen_mit_frueherem_jahr"],
        "new_phrase_occurrences": neu, "of_these_older_in_field": e["neu_eintraege_im_feld_aelter"],
        "share_older_in_field": (e["neu_eintraege_im_feld_aelter"] / neu) if neu else np.nan,
        "n_topics_with_both_values": int(ok.sum()),
        "spearman_rho": float(spearmanr(a[ok], b[ok])[0]) if ok.sum() >= 3 else np.nan,
        "missing_replaced_field": e["ersetzt"], "sd_field": e["streuung_feld"],
        "ds2_counts_in_run": "yes" if e["ds2_zaehlt_im_lauf"] else "no",
        "n_changed_configuration": int((art0 != art1).sum()), "share_same_configuration": float((art0 == art1).mean()),
        **rhos, "note": "" if e["ds2_zaehlt_im_lauf"] else "DS2 does not count in this phase: memberships cannot change"}])


def indexing_latency_variant(
        df: pd.DataFrame,
        labels: np.ndarray,
        cutoff_months: int = SENSITIVITY_INDEXING_CUTOFF_MONTHS,
        betroffen: str = None) -> pd.DataFrame:
    if "Year" not in df.columns:
        return pd.DataFrame([{"error": "No Year column"}])

    max_year = int(df["Year"].max())
    months_per_year = 12
    cutoff_years = cutoff_months / months_per_year
    cutoff_boundary = max_year - cutoff_years

    mask_excluded = df["Year"] > cutoff_boundary
    n_excluded = int(mask_excluded.sum())
    n_total = len(df)

    return pd.DataFrame([{
        "cutoff_months": cutoff_months,
        "max_year": max_year,
        "cutoff_boundary": cutoff_boundary,
        "n_excluded": n_excluded,
        "n_total": n_total,
        "share_excluded": n_excluded / n_total if n_total else np.nan,
        "affected_indicators": betroffen or LATENZ_BETROFFEN,
        "note": ("Master-Batch: Re-Run dieser zwei Indikatoren unter "
                 "Maske (Year <= cutoff_boundary); Spearman-Vergleich."),
    }])


def zitationen_ohne_laufendes_jahr(rechner, output_dir: Path, jahr: int):
    """Nur nach den neuen Rechenregeln (config.ZITATIONEN_OHNE_LAUFENDES_JAHR): die Plaetze mit Zitationen ohne die
    Publikationen des laufenden Jahres, einzeln und zusammen ersetzt. Je Zeile Rangkorrelation des Platzes, der
    Zugehoerigkeiten und Zahl der Topics, deren staerkste Konfiguration wechselt. Dazu sensitivity_latency_topics.csv mit den
    Werten je Topic. Rueckgabe None, wenn die Phase vor dem laufenden Jahr endet."""
    erg = rechner.ohne_laufendes_jahr(jahr)
    if erg is None:
        return None
    ind, basis, neu = rechner.indikatoren(), rechner.basis(), erg["indikatoren"]
    vorher = basis[MEMBERSHIP_COLS].idxmax(axis=1)
    je_topic, zeilen = pd.DataFrame(index=ind.index), []
    for auswahl in [[p] for p in erg["plaetze"]] + ([erg["plaetze"]] if len(erg["plaetze"]) > 1 else []):
        x = ind.copy()
        x[auswahl] = neu[auswahl]
        memb = rechner.zugehoerigkeiten(x)
        nachher = memb[MEMBERSHIP_COLS].idxmax(axis=1).reindex(vorher.index)
        eigen = np.nan
        if len(auswahl) == 1:
            p = auswahl[0]
            je_topic[p], je_topic[f"{p}_without"] = ind[p], neu[p]
            if len(ind) >= 3:
                eigen = float(spearmanr(ind[p], neu[p])[0])
        zeilen.append({"indicators": ", ".join(auswahl), "excluded_year": int(jahr), "n_publications": erg["publikationen"],
                       "n_excluded": erg["ohne"], "n_replaced_by_median": int(sum(erg["ersetzt"][p] for p in auswahl)),
                       "rho_indicator": eigen, **_spearman_per_membership(basis, memb), **_margin_shift(basis, memb),
                       "n_configuration_changed": int((nachher != vorher).sum()),
                       "share_configuration_changed": float((nachher != vorher).mean())})
    je_topic["argmax_baseline"], je_topic["argmax_without"] = vorher, nachher       # alle Plaetze zusammen ersetzt
    je_topic["changed"] = nachher != vorher
    je_topic["margin"], je_topic["margin_without"] = basis["margin"], memb["margin"]
    je_topic.rename_axis("topic").to_csv(Path(output_dir) / "sensitivity_latency_topics.csv")
    return pd.DataFrame(zeilen)



def hybrid_alpha_sensitivity_cross_phase(
        phase1_dir: Path,
        phase2_dir: Path,
        alpha_grid=SENSITIVITY_HYBRID_ALPHA_GRID,
        baseline_alpha: float = 0.6,
        topk: int = 15,
        use_sbert: bool = True) -> pd.DataFrame:
    from step01b_cross_phase_matching import (
        load_topic_keywords, compute_pairwise_scores, best_matches,
    )

    p1_kw = load_topic_keywords(phase1_dir, topk)
    p2_kw = load_topic_keywords(phase2_dir, topk)

    base_scores = compute_pairwise_scores(
        p1_kw, p2_kw, alpha=baseline_alpha,
        use_sbert=use_sbert, p1_dir=phase1_dir, p2_dir=phase2_dir,
    )
    base_matches = best_matches(base_scores)
    cosine_source = ("sbert_centroid" if base_scores.attrs.get("sbert_active")
                     else "ctfidf")
    base_mutual = set(
        tuple(r) for r in base_matches[base_matches["mutual_best"]][
            ["phase1_topic", "phase2_topic"]].itertuples(index=False, name=None)
    )
    base_scores_sorted = base_scores.sort_values(
        ["phase1_topic", "phase2_topic"]).reset_index(drop=True)
    ref_hybrid = base_scores_sorted["hybrid"].to_numpy()

    records = []
    for a in alpha_grid:
        if abs(a - baseline_alpha) < 1e-9:
            scores_a = base_scores
            matches_a = base_matches
        else:
            scores_a = compute_pairwise_scores(
                p1_kw, p2_kw, alpha=a,
                use_sbert=use_sbert, p1_dir=phase1_dir, p2_dir=phase2_dir,
            )
            matches_a = best_matches(scores_a)

        mutual_a = set(
            tuple(r) for r in matches_a[matches_a["mutual_best"]][
                ["phase1_topic", "phase2_topic"]].itertuples(index=False, name=None)
        )
        scores_a_sorted = scores_a.sort_values(
            ["phase1_topic", "phase2_topic"]).reset_index(drop=True)
        rho, pval = spearmanr(ref_hybrid, scores_a_sorted["hybrid"].to_numpy(),
                                nan_policy="omit")

        best_p1_a = matches_a[matches_a["rank_p1_to_p2"] == 1][
            ["phase1_topic", "phase2_topic"]].set_index("phase1_topic")
        base_best_p1_map = base_matches[base_matches["rank_p1_to_p2"] == 1][
            ["phase1_topic", "phase2_topic"]].set_index("phase1_topic")
        common_p1 = base_best_p1_map.index.intersection(best_p1_a.index)
        n_best_changed = int(
            (base_best_p1_map.loc[common_p1, "phase2_topic"] !=
             best_p1_a.loc[common_p1, "phase2_topic"]).sum()
        )

        mutual_hyb = matches_a[matches_a["mutual_best"]]["hybrid"]
        n_unsicher = int((mutual_hyb < 0.25).sum())

        records.append({
            "alpha_hybrid": a,
            "n_mutual_best": len(mutual_a),
            "n_best_p1": int((matches_a["rank_p1_to_p2"] == 1).sum()),
            "n_best_p1_changed_vs_ref": n_best_changed,
            "jaccard_mutual_vs_ref": _jaccard_sets(base_mutual, mutual_a),
            "spearman_rho_hybrid_vs_ref": float(rho) if rho is not None else np.nan,
            "spearman_pvalue_hybrid_vs_ref": float(pval) if pval is not None else np.nan,
            "mean_hybrid_mutual": float(mutual_hyb.mean()) if len(mutual_hyb) else np.nan,
            "median_hybrid_mutual": float(mutual_hyb.median()) if len(mutual_hyb) else np.nan,
            "n_unsicher_mutual_lt_0_25": n_unsicher,
            "cosine_source": cosine_source,
        })

    return pd.DataFrame(records)


def step05c_cross_phase_sensitivity(
        phase1_dir: Path,
        phase2_dir: Path,
        output_dir: Path) -> pd.DataFrame:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n=== SCHRITT 5 (Cross-Phase): Hybrid-α-Sensitivität ===")
    # use_sbert explizit setzen, nicht auf den Default verlassen: step01b nutzt fuer
    # denselben Parameter ein Opt-in-Flag mit Default False. Genau diese stille
    # Abweichung liess Hauptlauf und Sensitivitaet auf verschiedenen Cosine-Quellen
    # rechnen (siehe CHANGELOG.md, v2.3). sigma_sem ist laut Gl. 3.2 SBERT-basiert.
    df_alpha = hybrid_alpha_sensitivity_cross_phase(
        phase1_dir=phase1_dir, phase2_dir=phase2_dir, use_sbert=True)
    out_path = output_dir / "sensitivity_hybrid_alpha.csv"
    df_alpha.to_csv(out_path, index=False)
    print(f"  [step05x] Geschrieben: {out_path}")
    print(df_alpha.to_string(index=False))
    return df_alpha



def _tabelle(df: pd.DataFrame) -> str:
    try:
        return df.to_markdown(index=False)
    except ImportError:                          # ohne das Paket tabulate
        return "```\n" + df.to_string(index=False) + "\n```"


def write_report(output_dir: Path, results: dict, rechner=None):
    name = getattr(rechner, "name", "")
    md = [f"# Sensitivitätsanalyse: Bericht (Pipeline V{config.PIPELINE_VERSION})\n",
          f"Ausgabeordner: `{output_dir}`\n"]
    if name:
        md.append(f"Indikatoren: {name}. Regel des Etiketts: {config.LABEL_RULE}.\n")
    md.append("Stabilitätsmaß: Spearman-ρ je Zugehörigkeit (m_ws, m_trend, m_ec, m_latent) und Verschiebung der Margin. "
              "ρ über 0,9 gilt als robust, ρ unter 0,7 braucht eine Einordnung. Die Parameter der Zugehörigkeiten und das "
              "Weglassen einzelner Plätze stehen im Multiversum von Schritt 2.\n")
    teile = [
        ("parameter_alpha", "## Prior der Review-Abwesenheit\n",
         "Der Indikator mit anderem Prior α; Spearman-ρ je Zugehörigkeit gegen den Lauf und für die Werte des "
         "Indikators selbst.\n"),
        ("parameter_hparam", "## Einstellungen der Einheitenbildung\n",
         "Raster über min_cluster_size, min_topic_size, n_neighbors und min_samples. Je Variante neue Topics und alle "
         "Indikatoren neu; Spearman-ρ der Zugehörigkeiten über die nach Überlappung zugeordneten Topics.\n"),
        ("fields", "## Alternative Datenfelder\n",
         "Spearman-ρ zwischen dem Indikator mit dem Standardfeld und dem mit dem alternativen Feld.\n"),
        ("seeds", "## Startwerte von UMAP\n",
         "UMAP und HDBSCAN mit anderen Startwerten; ARI und V-Maß der Zuordnung der Dokumente gegen den Lauf.\n"),
        ("recurrence", "## Wiederkehr der Topics\n",
         "UMAP und HDBSCAN mit weiteren Startwerten, je Startwert alle Indikatoren neu. share_recovered_same_configuration: wieder "
         "entstandene Topics mit derselben stärksten Konfiguration; share_m_ws bis share_m_latent: Anteile der Konfigurationen an "
         "den neuen Topics. Übrige Spalten wie bei den Startwerten (Überlappung ab "
         f"{config.SENSITIVITAET_JACCARD_MIN}). Je Topic steht in sensitivity_topic_recurrence.csv, wie oft es wieder entsteht und "
         "mit welcher Konfiguration. Die 18 Indikatorwerte je Topic und die Zuordnung der Publikationen stehen je Startwert im "
         "Unterordner clusterungen.\n"),
        ("transition_clusterings", "## Kennwerte für die Übergänge über mehrere Clusterungen\n",
         "Je Startwert von UMAP neue Topics und alle Indikatoren neu wie bei der Wiederkehr; dazu je Topic die Begriffe und der "
         "Zentroid der Einbettungen wie in Schritt 1 (Unterordner uebergaenge, eine Datei je Clusterung; clusterung_lauf ist die "
         "Zuordnung des Laufs). Verbunden und ausgezählt werden zwei Phasen in uebergaenge_clusterungen.py.\n"),
        ("splithalf", "## Zuverlässigkeit von IP1 und PE1 auf zwei Hälften\n",
         f"{HALBIERUNG_TEILUNGEN} Teilungen wie K2 der Entwicklung: je Topic die Publikationen zufällig halbiert, Publikationen "
         "ohne Topic in beiden Hälften. splithalf_r: mittlere Rangkorrelation der Hälften über die Topics; spearman_brown: "
         f"Hochrechnung auf die volle Länge. band: good ab {HALBIERUNG_GUT}, conditional ab {HALBIERUNG_BEDINGT}, darunter failed; "
         f"unter {HALBIERUNG_BAND_AB} Topics ohne Einstufung. Je Teilung steht es in sensitivity_splithalf_runs.csv.\n"),
        ("ds2_field", "## DS2 mit dem ersten Jahr aus dem ganzen Feld\n",
         "DS2 zählt eine Phrase als neu, wenn ihr erstes Jahr höchstens zwei Jahre vor dem Dokument liegt, und sucht dieses Jahr "
         "in der eigenen Phase. Hier stammt es aus allen früheren Phasen des Feldes und der eigenen. spearman_rho: "
         "Rangkorrelation beider Fassungen über die Topics; share_older_in_field: Anteil der als neu gezählten "
         "Phraseneinträge, die im Feld älter sind; n_changed_configuration: Topics, deren stärkste Konfiguration mit der Fassung "
         "über das Feld wechselt. Je Topic steht es in sensitivity_ds2_field_topics.csv.\n"),
        ("latency", "## Indexierungslatenz\n",
         "Anteil der Dokumente der letzten zwölf Monate; betroffen sind die Indikatoren mit Zitationen.\n"),
        ("latency_indicators", "### Zitationsindikatoren ohne das laufende Jahr\n",
         "DI4 und IP2 ohne die Publikationen des laufenden Jahres, einzeln und zusammen ersetzt: Spearman-ρ des Indikators "
         "und der Zugehörigkeiten, dazu die Zahl der Topics, deren stärkste Konfiguration wechselt.\n"),
        ("growth_rightedge", "## Wachstum am rechten Rand\n",
         "Wachstumsrate (CAGR) gegen OLS-Steigung und Median zweier Hälften, mit und ohne letztes Jahr. Die Pipeline rechnet immer "
         "mit der CAGR über alle Jahre der Phase. partial_end_year = ja: Das letzte Jahr ist das Jahr der Lieferung oder deutlich "
         "schwächer besetzt als die Jahre davor, also unvollständig erfasst. argmax_stable_pct misst die Wirkung auf die stärkste "
         "Konfiguration. Dazu growth_rate_comparison.csv und wp1_membership_stability.csv.\n"),
    ]
    wieder = ("Zeilen mit control = yes wiederholen die Einstellung des Laufs; sie müssen ihn wiedergeben und zählen nicht als "
              "Variante. share_assigned_both: Publikationen mit Topic in beiden Zuordnungen, gemessen an denen mit Topic im "
              "Lauf; ari_assigned: ARI nur über diese Publikationen; n_topics_unmatched: Topics des Laufs ohne Gegenstück; "
              f"share_topics_recovered: Topics mit einer Überlappung (Jaccard) ab {config.SENSITIVITAET_JACCARD_MIN}.\n")
    plaetze = getattr(rechner, "gueltige_plaetze", None)
    if plaetze is not None:
        md.append("Gültige Plätze der Phase (gehen in die Zugehörigkeiten ein): " + ", ".join(plaetze()) + ".\n")
    for key, kopf, erklaerung in teile:
        if key in results:
            md += [kopf, erklaerung] + ([wieder] if "control" in results[key].columns else [])
            if key == "parameter_alpha" and "indicator_valid" in results[key].columns and (results[key]["indicator_valid"] == "no").all():
                md.append("Der Indikator zählt in dieser Phase nicht (Standardabweichung über die Topics höchstens 0,01). Der Prior "
                          "ändert dann keine Zugehörigkeit; die Korrelationen der Zugehörigkeiten bleiben leer.\n")
            md.append(_tabelle(results[key]) + "\n")

    report_path = output_dir / "sensitivity_report.md"
    report_path.write_text("\n".join(md), encoding="utf-8")
    print(f"  [step05] Bericht gespeichert: {report_path}")


def analysen(rechner, output_dir, nur=None, raster=None, melde=print) -> dict:
    """Die Analysen einer Phase mit einem Rechner (Datenweg und Neuberechnung der Indikatoren, etwa
    phasenschalter/rechner18.py). nur: Auswahl aus ANALYSEN und ANALYSEN_AUF_WUNSCH, ohne Angabe alle aus ANALYSEN;
    raster: None oder "voll" fuer die Raster aus config, "klein" fuer eine Probe mit einem Wert je Parameter."""
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    unbekannt = [n for n in (nur or []) if n not in ANALYSEN + ANALYSEN_AUF_WUNSCH]
    if unbekannt:
        raise SystemExit("Unbekannte Analyse: " + ", ".join(unbekannt) + " (moeglich: " + ", ".join(ANALYSEN)
                         + "; nur auf Wunsch: " + ", ".join(ANALYSEN_AUF_WUNSCH) + ")")
    if raster not in (None, "voll", "klein"):
        raise SystemExit("raster ist voll oder klein")
    g = RASTER_KLEIN if raster == "klein" else {
        "alpha": SENSITIVITY_ALPHA_GRID, "min_cluster": SENSITIVITY_MIN_CLUSTER_GRID,
        "min_topic": SENSITIVITY_MIN_TOPIC_SIZE_GRID, "n_neighbors": SENSITIVITY_N_NEIGHBORS_GRID,
        "min_samples": SENSITIVITY_MIN_SAMPLES_GRID, "seeds": SENSITIVITY_SEEDS, "wiederkehr": config.WIEDERKEHR_STARTWERTE}

    def will(n):
        return nur is None or n in nur

    reduktionen = {}                             # UMAP-Laeufe, von Einheitenbildung und Startwerten geteilt
    weitere = Clusterungen(rechner, output_dir) if nur is not None and {"wiederkehr", "uebergaenge"} & set(nur) else None
    results = {}
    if will("alpha"):
        melde("Prior der Review-Abwesenheit ...")
        results["parameter_alpha"] = parameter_sensitivity_alpha(rechner, alpha_grid=g["alpha"])
        results["parameter_alpha"].to_csv(output_dir / "sensitivity_parameter_alpha.csv", index=False)
    if will("einheiten"):
        melde("Einstellungen der Einheitenbildung (alle Indikatoren je Variante neu) ...")
        results["parameter_hparam"] = bertopic_hyperparameter_sensitivity(
            rechner, min_cluster_grid=g["min_cluster"], min_samples_grid=g["min_samples"],
            min_topic_size_grid=g["min_topic"], n_neighbors_grid=g["n_neighbors"], reduktionen=reduktionen)
        results["parameter_hparam"].to_csv(output_dir / "sensitivity_parameter_hparam.csv", index=False)
    if will("felder"):
        melde("Alternative Datenfelder ...")
        results["fields"] = field_alternative_sensitivity(rechner)
        results["fields"].to_csv(output_dir / "sensitivity_fields.csv", index=False)
    if will("startwerte"):
        melde("Startwerte von UMAP ...")
        results["seeds"] = random_seed_stability(rechner.emb, rechner.labels, seeds=g["seeds"], reduktionen=reduktionen)
        results["seeds"].to_csv(output_dir / "sensitivity_seeds.csv", index=False)
    if nur is not None and "wiederkehr" in nur:
        melde("Wiederkehr der Topics (alle Indikatoren je Startwert neu) ...")
        je_topic, results["recurrence"] = wiederkehr(rechner, g["wiederkehr"], melde, weitere)
        je_topic.to_csv(output_dir / "sensitivity_topic_recurrence.csv", index=False)
        results["recurrence"].to_csv(output_dir / "sensitivity_topic_recurrence_runs.csv", index=False)
    if nur is not None and "uebergaenge" in nur:
        melde("Kennwerte fuer die Uebergaenge ueber mehrere Clusterungen (alle Indikatoren je Startwert neu) ...")
        results["transition_clusterings"] = uebergaenge(rechner, g["wiederkehr"], output_dir, melde, weitere)
        results["transition_clusterings"].to_csv(output_dir / "sensitivity_transition_clusterings.csv", index=False)
    if nur is not None and "halbierung" in nur:
        melde("Zuverlaessigkeit von IP1 und PE1 auf zwei Haelften ...")
        results["splithalf"], je_teilung = halbierung(rechner, g.get("halbierung", HALBIERUNG_TEILUNGEN), melde)
        results["splithalf"].to_csv(output_dir / "sensitivity_splithalf.csv", index=False)
        je_teilung.to_csv(output_dir / "sensitivity_splithalf_runs.csv", index=False)
    if nur is not None and "ds2_feld" in nur:
        melde("DS2 mit dem ersten Jahr aus dem ganzen Feld ...")
        results["ds2_field"] = ds2_feld(rechner, output_dir, melde)
        results["ds2_field"].to_csv(output_dir / "sensitivity_ds2_field.csv", index=False)
    if will("latenz"):
        melde("Indexierungslatenz ...")
        results["latency"] = indexing_latency_variant(rechner.df, rechner.labels,
                                                      betroffen=getattr(rechner, "latenz_betroffen", None))
        if config.ZITATIONEN_OHNE_LAUFENDES_JAHR:
            ohne = zitationen_ohne_laufendes_jahr(rechner, output_dir, config.CURRENT_YEAR)
            results["latency"]["note"] = (
                f"Zaehlung. Die Phase endet vor dem laufenden Jahr {config.CURRENT_YEAR}, es ist nichts nachzurechnen." if ohne is None
                else f"Zaehlung. Die Indikatoren ohne Publikationen aus {config.CURRENT_YEAR} stehen in "
                     "sensitivity_latency_indicators.csv und sensitivity_latency_topics.csv.")
            if ohne is not None:
                results["latency_indicators"] = ohne
                ohne.to_csv(output_dir / "sensitivity_latency_indicators.csv", index=False)
        results["latency"].to_csv(output_dir / "sensitivity_latency.csv", index=False)
    if will("rechtsrand"):
        melde("Wachstum am rechten Rand ...")
        results["growth_rightedge"] = growth_rate_rightedge(output_dir, rechner)
        results["growth_rightedge"].to_csv(output_dir / "sensitivity_growth_rightedge.csv", index=False)
    write_report(output_dir, results, rechner)
    melde("Sensitivitaet abgeschlossen: " + ", ".join(results))
    return results
