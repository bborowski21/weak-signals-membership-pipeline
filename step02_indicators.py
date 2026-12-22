
import math
import pandas as pd
import numpy as np
import pickle
import re
from pathlib import Path
from scipy.stats import entropy
from collections import Counter
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import StandardScaler

import config as _config
from config import (
    OUTPUT_DIR, DATA_PATH, CURRENT_YEAR,
    PHASE_YEAR_MIN, PHASE_YEAR_MAX,
    Y_MIN, Y_MAX, Y_CUTOFF, REVIEW_ABSENCE_ALPHA, REVIEW_ABSENCE_PRIOR,
    INDICATOR_DIMENSIONS, DIM_NAMES,
)


CANON_COLUMNS = {
    "Publication Year":     "Year",
    "Author Full Names":    "Authors",
    "Affiliations":         "Affiliations",
    "Addresses":            "Addresses",
    "Source Title":         "Source title",
    "Document Type":        "Document Type",
    "WoS Categories":       "WoS Categories",
    "Author Keywords":      "Author Keywords",
    "Keywords Plus":        "Keywords Plus",
    "Times Cited, WoS Core":"Times Cited",
    "ORCIDs":               "ORCIDs",
    "Funding Orgs":         "Funding Orgs",
    "RTW":                  "RTW",
    "CTW":                  "CTW",
    "Country List":         "Country List",
}



def safe_entropy(counts: list, base: int = 2) -> float:
    if not counts or sum(counts) == 0:
        return 0.0
    probs = np.array(counts) / sum(counts)
    return entropy(probs, base=base)


def jaccard_distance(set_a: set, set_b: set) -> float:
    if not set_a and not set_b:
        return 0.0
    union = set_a | set_b
    if not union:
        return 0.0
    return 1 - len(set_a & set_b) / len(union)


def hhi(counts: list) -> float:
    if not counts or sum(counts) == 0:
        return 1.0
    total = sum(counts)
    shares = [c / total for c in counts]
    return sum(s ** 2 for s in shares)


def gini(values: np.ndarray) -> float:
    sorted_vals = np.sort(values)
    n = len(sorted_vals)
    if n == 0 or sorted_vals.sum() == 0:
        return 0.5
    cumulative = np.cumsum(sorted_vals)
    total = cumulative[-1]
    return (2 * np.sum((np.arange(1, n + 1) * sorted_vals))) / (n * total) - (n + 1) / n


def extract_keywords(series: pd.Series, top_n: int = 20) -> set:
    """Top-N-Menge der Author Keywords (EO1 und DS2 bis v2.4.1; Gleichstände nach Zeilenfolge)."""
    kws = []
    for kw_str in series.dropna():
        kws.extend([k.strip().lower() for k in kw_str.split(";") if k.strip()])
    return set([k for k, _ in Counter(kws).most_common(top_n)])


def keyword_counts(series: pd.Series) -> Counter:
    """Häufigkeiten der Author Keywords einer Teilmenge (klein geschrieben, leere Einträge verworfen)."""
    counts = Counter()
    for kw_str in series.dropna():
        counts.update(k.strip().lower() for k in kw_str.split(";") if k.strip())
    return counts


def weighted_jaccard_distance(counts_a: Counter, counts_b: Counter) -> float:
    """Gewichtete Jaccard-Distanz (Ruzicka) der relativen Häufigkeiten: 1 - Summe min / Summe max.

    Nur für zwei nicht leere Zählungen definiert. 0 bei gleicher Verteilung, 1 ohne gemeinsames Keyword.
    math.fsum rundet exakt und ist damit unabhängig von der Reihenfolge der Schlüssel.
    """
    na, nb = sum(counts_a.values()), sum(counts_b.values())
    keys = set(counts_a) | set(counts_b)
    kleinste = math.fsum(min(counts_a.get(k, 0) / na, counts_b.get(k, 0) / nb) for k in keys)
    groesste = math.fsum(max(counts_a.get(k, 0) / na, counts_b.get(k, 0) / nb) for k in keys)
    return 1.0 - kleinste / groesste



def compute_keyword_volatility(df: pd.DataFrame, topic_ids: list,
                               labels: np.ndarray) -> dict:
    """EO1: gewichtete Jaccard-Distanz der Keyword-Häufigkeiten zwischen früher und später Hälfte (Median-Jahr).

    Ab v2.5 über alle Keywords mit ihren relativen Häufigkeiten; bis v2.4.1 Jaccard der 20 häufigsten als
    Menge, mit Gleichständen nach Zeilenfolge. Fehlen einer Hälfte die Keywords oder hat das Topic weniger
    als vier Publikationen, ist der Wert nicht bestimmbar (NaN); compute_all_indicators setzt dann den Median
    der Phase ein (bis v2.4.1: 1,0 bei einseitig fehlenden Keywords, sonst 0,5).
    """
    df_t = df.copy()
    df_t["topic"] = labels
    results = {}

    for tid in topic_ids:
        topic_df = df_t[df_t["topic"] == tid]
        years = topic_df["Year"].sort_values()

        if len(years) < 4:
            results[tid] = np.nan
            continue

        mid_year = years.median()
        kw_early = keyword_counts(topic_df[topic_df["Year"] <= mid_year]["Author Keywords"])
        kw_late = keyword_counts(topic_df[topic_df["Year"] > mid_year]["Author Keywords"])

        results[tid] = weighted_jaccard_distance(kw_early, kw_late) if (kw_early and kw_late) else np.nan

    return results


def compute_disciplinary_entropy(df: pd.DataFrame, topic_ids: list,
                                  labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels
    results = {}

    wc_col = "WoS Categories" if "WoS Categories" in df.columns else "Source title"

    for tid in topic_ids:
        raw = df_t.loc[df_t["topic"] == tid, wc_col].dropna()
        if len(raw) < 2:
            results[tid] = 0.0
            continue

        cats = []
        for s in raw:
            cats.extend([c.strip() for c in str(s).split(";") if c.strip()])

        if len(cats) < 2:
            results[tid] = 0.0
            continue

        counts = list(Counter(cats).values())
        max_ent = np.log2(len(counts)) if len(counts) > 1 else 1.0
        results[tid] = safe_entropy(counts) / max_ent if max_ent > 0 else 0.0

    return results


def compute_semantic_incoherence(df: pd.DataFrame, topic_ids: list,
                                  labels: np.ndarray,
                                  embeddings_sbert: np.ndarray) -> dict:
    results = {}

    for tid in topic_ids:
        indices = np.where(labels == tid)[0]

        if len(indices) < 3:
            results[tid] = 0.5
            continue

        if len(indices) > 200:
            sample_idx = np.random.RandomState(42).choice(indices, 200, replace=False)
        else:
            sample_idx = indices

        topic_vecs = embeddings_sbert[sample_idx]
        sim_matrix = cosine_similarity(topic_vecs)

        n = sim_matrix.shape[0]
        upper_tri = sim_matrix[np.triu_indices(n, k=1)]
        mean_sim = upper_tri.mean()

        results[tid] = 1.0 - mean_sim

    return results



def compute_relative_proportion(proportions: pd.DataFrame,
                                topic_ids: list) -> dict:
    results = {}
    avg_props = proportions.mean(axis=0)
    ranked = avg_props.rank(method="average", ascending=True)
    n_topics = len(ranked)

    for tid in topic_ids:
        if tid in ranked.index and n_topics > 0:
            results[tid] = 1.0 - (ranked[tid] / n_topics)
        else:
            results[tid] = 1.0

    return results


def compute_noise_ratio(labels: np.ndarray, embeddings_reduced: np.ndarray,
                        topic_ids: list) -> dict:
    results = {}

    for tid in topic_ids:
        mask = labels == tid
        if mask.sum() < 3:
            results[tid] = 0.5
            continue

        centroid = embeddings_reduced[mask].mean(axis=0).reshape(1, -1)
        k = min(mask.sum() * 2, len(labels))
        nn = NearestNeighbors(n_neighbors=k)
        nn.fit(embeddings_reduced)
        _, indices = nn.kneighbors(centroid)

        neighbor_labels = labels[indices.flatten()]
        noise_count = (neighbor_labels == -1).sum()
        results[tid] = noise_count / len(neighbor_labels)

    return results


def compute_journal_specificity(df: pd.DataFrame, topic_ids: list,
                                 labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels
    journal_sizes = df["Source title"].value_counts()
    median_size = journal_sizes.median()

    results = {}
    for tid in topic_ids:
        journals = df_t.loc[df_t["topic"] == tid, "Source title"].dropna()
        if len(journals) < 2:
            results[tid] = 0.5
            continue

        niche_count = sum(1 for j in journals if journal_sizes.get(j, 0) <= median_size)
        results[tid] = niche_count / len(journals)

    return results



def compute_temporal_novelty(df: pd.DataFrame, topic_ids: list,
                              labels: np.ndarray, jahre: tuple = None) -> dict:
    """Mittleres Erscheinungsjahr eines Topics auf [0, 1]. jahre: erstes und letztes Jahr der Skala; ohne Angabe die
    Jahresgrenzen des Feldes (Y_MIN, Y_MAX)."""
    df_t = df.copy()
    df_t["topic"] = labels
    y_von, y_bis = (Y_MIN, Y_MAX) if jahre is None else jahre
    span = y_bis - y_von
    results = {}

    for tid in topic_ids:
        years = df_t.loc[df_t["topic"] == tid, "Year"].dropna()
        if len(years) == 0 or span <= 0:
            results[tid] = 0.5
            continue
        mean_year = float(years.mean())
        nov = (mean_year - y_von) / span
        results[tid] = float(np.clip(nov, 0.0, 1.0))

    return results


def compute_terminological_instability(df: pd.DataFrame, topic_ids: list,
                                        labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels
    results = {}

    for tid in topic_ids:
        topic_df = df_t[df_t["topic"] == tid]
        years = sorted(topic_df["Year"].unique())

        if len(years) < 3:
            results[tid] = np.nan
            continue

        # Ab v2.5: gewichtete Jaccard-Distanz aller Keywords je Paar aufeinanderfolgender Jahre, nur wenn
        # beide Jahre Keywords haben (bis v2.4.1: 15 häufigste als Menge, einseitig leer zählte 1,0).
        volatilities = []
        for i in range(1, len(years)):
            kw1 = keyword_counts(topic_df[topic_df["Year"] == years[i - 1]]["Author Keywords"])
            kw2 = keyword_counts(topic_df[topic_df["Year"] == years[i]]["Author Keywords"])
            if kw1 and kw2:
                volatilities.append(weighted_jaccard_distance(kw1, kw2))

        results[tid] = float(np.mean(volatilities)) if volatilities else np.nan

    return results


def _is_review(doc_type) -> bool:
    """Dokumenttyp Review, unabhängig von der Schreibweise.

    Die KATI-Lieferung führt die Typen klein ("review"), der WoS-Export groß
    ("Review"); mehrteilige Angaben zählen ebenfalls ("Review; Early Access"
    im WoS-Export, "early access article|review" bei KATI).
    """
    if not isinstance(doc_type, str):
        return False
    return any(part.strip().lower() == "review"
               for part in re.split(r"[;|]", doc_type))


def compute_review_absence(df: pd.DataFrame, topic_ids: list,
                            labels: np.ndarray,
                            alpha: float = None,
                            prior: str = None) -> dict:
    """DS3: eins minus geglätteter Review-Anteil je Topic.

    DS3 = 1 - (r + 2 alpha m) / (n + 2 alpha); r = Reviews, n = Publikationen mit Dokumenttyp.
    prior="symmetric":   m = 0,5, also 1 - (r + alpha) / (n + 2 alpha).
    prior="phase_share": m = Review-Anteil über alle übergebenen Topics (Summe r / Summe n).
    Ohne Angabe gelten REVIEW_ABSENCE_ALPHA und REVIEW_ABSENCE_PRIOR aus config.py.
    """
    df_t = df.copy()
    df_t["topic"] = labels
    alpha = REVIEW_ABSENCE_ALPHA if alpha is None else float(alpha)
    prior = REVIEW_ABSENCE_PRIOR if prior is None else prior
    if prior not in ("symmetric", "phase_share"):
        raise ValueError(f"review_absence: unbekannter Prior {prior!r} "
                         "(erlaubt: 'symmetric', 'phase_share')")

    counts = {}
    for tid in topic_ids:
        types = df_t.loc[df_t["topic"] == tid, "Document Type"].dropna()
        # astype(bool): unter pandas 3 ergibt die Summe einer leeren Zeichenkettenserie sonst ''
        counts[tid] = (int(types.map(_is_review).astype(bool).sum()), len(types))

    results = {}
    if prior == "symmetric":
        for tid, (review_count, n_t) in counts.items():
            if n_t == 0:
                results[tid] = 0.5
                continue
            results[tid] = 1.0 - (review_count + alpha) / (n_t + 2 * alpha)
        return results

    n_all = sum(n_t for _, n_t in counts.values())
    p0 = sum(r for r, _ in counts.values()) / n_all if n_all else 0.5
    strength = 2 * alpha
    for tid, (review_count, n_t) in counts.items():
        if n_t == 0:
            results[tid] = 1.0 - p0
            continue
        results[tid] = 1.0 - (review_count + strength * p0) / (n_t + strength)
    return results



def compute_author_concentration(df: pd.DataFrame, topic_ids: list,
                                  labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels
    has_orcid = "ORCIDs" in df_t.columns

    if "Authors" not in df_t.columns or \
       df_t["Authors"].fillna("").astype(str).str.strip().eq("").all():
        return {tid: float("nan") for tid in topic_ids}

    results = {}

    for tid in topic_ids:
        topic_df = df_t[df_t["topic"] == tid]
        authors_raw = topic_df["Authors"].fillna("")
        orcids_raw = topic_df["ORCIDs"].fillna("") if has_orcid else None

        all_authors = []
        for i, a_str in enumerate(authors_raw):
            names = [a.strip() for a in str(a_str).split(";") if a.strip()]
            orcids = []
            if orcids_raw is not None:
                orcids = [o.strip() for o in str(orcids_raw.iloc[i]).split(";")]
            for j, name in enumerate(names):
                key = name
                if j < len(orcids) and orcids[j] and "/" in orcids[j]:
                    parts = orcids[j].split("/")
                    if len(parts) >= 2 and parts[-1].strip():
                        key = parts[-1].strip()
                all_authors.append(key)

        if len(all_authors) < 2:
            results[tid] = 1.0
            continue

        counts = np.array(list(Counter(all_authors).values()), dtype=float)
        results[tid] = max(0, min(1, gini(counts)))

    return results


def compute_institutional_concentration(df: pd.DataFrame, topic_ids: list,
                                         labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels

    if "Affiliations" not in df_t.columns or \
       df_t["Affiliations"].fillna("").astype(str).str.strip().eq("").all():
        return {tid: float("nan") for tid in topic_ids}

    results = {}

    for tid in topic_ids:
        mask = df_t["topic"] == tid
        n_docs = int(mask.sum())
        affils = df_t.loc[mask, "Affiliations"].dropna()

        all_insts = []
        for a_str in affils:
            all_insts.extend([i.strip() for i in str(a_str).split(";") if i.strip()])

        if len(all_insts) < 2 or n_docs == 0:
            results[tid] = 1.0
            continue

        n_unique = len(set(all_insts))
        results[tid] = 1 / (1 + np.log(1 + n_unique / n_docs))

    return results


_COUNTRY_ALIASES = {
    "USA": "USA", "U S A": "USA", "U.S.A.": "USA", "UNITED STATES": "USA",
    "UNITED STATES OF AMERICA": "USA",
    "UK": "UK", "U.K.": "UK", "UNITED KINGDOM": "UK",
    "ENGLAND": "UK", "SCOTLAND": "UK", "WALES": "UK", "NORTHERN IRELAND": "UK",
    "RUSSIA": "RUS", "RUSSIAN FEDERATION": "RUS",
    "SOUTH KOREA": "KOR", "KOREA": "KOR", "REPUBLIC OF KOREA": "KOR",
    "CZECH REPUBLIC": "CZE", "CZECHIA": "CZE",
    "PEOPLES R CHINA": "CHN", "PEOPLE'S REPUBLIC OF CHINA": "CHN",
    "CHINA": "CHN",
    "TAIWAN": "TWN", "REPUBLIC OF CHINA": "TWN",
}


def _normalize_country(raw: str) -> str | None:
    if not raw:
        return None
    key = raw.strip().upper().rstrip(".")
    if key.endswith(" USA"):                       # "CA 94305 USA": Bundesstaat und Postleitzahl vor dem Land
        return "USA"
    if 1 < len(key) < 50:
        return _COUNTRY_ALIASES.get(key, key)
    return None


def compute_geographic_concentration(df: pd.DataFrame, topic_ids: list,
                                      labels: np.ndarray) -> dict:
    """Konzentration der Laender je Topic (HHI). Nach den neuen Rechenregeln (config.DI3_OHNE_LAENDER "leer") rechnet DI3 nur
    aus der Laenderliste: Fehlt sie, hat kein Topic einen Wert; ein Topic ohne Laenderangabe ebenso. Sonst treten ohne
    Liste die Adressen an ihre Stelle, und ein Topic ohne Angabe bekommt 1."""
    nur_liste = getattr(_config, "DI3_OHNE_LAENDER", "adressen") == "leer"
    df_t = df.copy()
    df_t["topic"] = labels

    has_country_list = (
        "Country List" in df_t.columns
        and not df_t["Country List"].fillna("").astype(str)
                                   .str.strip().eq("").all()
    )

    if has_country_list:
        results = {}
        for tid in topic_ids:
            cls = df_t.loc[df_t["topic"] == tid, "Country List"].fillna("")
            countries = []
            for s in cls:
                record = {p.strip().upper() for p in str(s).split(";")
                          if p.strip()}
                countries.extend(record)

            if len(countries) < 2:
                results[tid] = float("nan") if nur_liste and not countries else 1.0
                continue

            results[tid] = hhi(list(Counter(countries).values()))
        return results

    if nur_liste:
        return {tid: float("nan") for tid in topic_ids}

    src = "Addresses" if "Addresses" in df_t.columns else \
          ("Affiliations" if "Affiliations" in df_t.columns else None)

    if src is None or \
       df_t[src].fillna("").astype(str).str.strip().eq("").all():
        return {tid: float("nan") for tid in topic_ids}

    results = {}

    for tid in topic_ids:
        addrs = df_t.loc[df_t["topic"] == tid, src].dropna()
        countries = []
        for a_str in addrs:
            record_countries = set()
            for inst in str(a_str).split(";"):
                parts = inst.strip().split(",")
                if parts:
                    c = _normalize_country(parts[-1])
                    if c:
                        record_countries.add(c)
            countries.extend(record_countries)

        if len(countries) < 2:
            results[tid] = 1.0
            continue

        results[tid] = hhi(list(Counter(countries).values()))

    return results


def _age_normalized_rates(topic_df: pd.DataFrame) -> np.ndarray:
    tc = topic_df["Times Cited"].fillna(0).astype(float).values
    years = topic_df["Year"].astype(float).values
    age = np.clip(Y_CUTOFF - years + 1, 1.0, None)
    return tc / age


def compute_citation_concentration(df: pd.DataFrame, topic_ids: list,
                                    labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels
    results = {}

    for tid in topic_ids:
        topic_df = df_t[df_t["topic"] == tid]

        if len(topic_df) < 3:
            results[tid] = 0.5
            continue

        rates = _age_normalized_rates(topic_df)
        if rates.sum() == 0:
            results[tid] = 0.5
            continue

        results[tid] = max(0, min(1, gini(np.sort(rates))))

    return results



def compute_growth_rate(tem_metrics: pd.DataFrame, topic_ids: list) -> dict:
    results = {}
    for tid in topic_ids:
        row = tem_metrics[tem_metrics["topic"] == tid]
        if len(row) > 0:
            gr = row.iloc[0]["growth_rate"]
            results[tid] = np.clip((gr + 0.5) / 1.5, 0, 1)
        else:
            results[tid] = 0.5
    return results


def compute_citation_momentum(df: pd.DataFrame, topic_ids: list,
                               labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels
    results = {}

    for tid in topic_ids:
        topic_df = df_t[df_t["topic"] == tid]
        # Ab v2.5: nicht bestimmbar (NaN, später Median der Phase) statt 0,5
        if len(topic_df) < 4:
            results[tid] = np.nan
            continue

        mid_year = topic_df["Year"].median()
        rates_all = _age_normalized_rates(topic_df)
        years = topic_df["Year"].astype(float).values

        early_rates = rates_all[years <= mid_year]
        late_rates = rates_all[years > mid_year]

        if len(early_rates) == 0 or len(late_rates) == 0:
            results[tid] = np.nan
            continue

        early_mean = float(early_rates.mean())
        late_mean = float(late_rates.mean())

        if early_mean > 0:
            ratio = late_mean / early_mean
            results[tid] = float(np.clip(ratio, 0, 2) / 2)
        else:
            results[tid] = 0.5 if late_mean > 0 else 0.0

    return results


def compute_field_breadth(df: pd.DataFrame, topic_ids: list,
                           labels: np.ndarray) -> dict:
    df_t = df.copy()
    df_t["topic"] = labels
    results = {}

    for tid in topic_ids:
        kw_series = df_t.loc[df_t["topic"] == tid, "Keywords Plus"].dropna()
        all_kw = []
        for kw_str in kw_series:
            all_kw.extend([k.strip().lower() for k in str(kw_str).split(";") if k.strip()])

        if len(all_kw) < 5:
            results[tid] = 0.5
            continue

        counts = list(Counter(all_kw).values())
        if len(counts) < 2:
            results[tid] = 0.0
            continue

        max_ent = np.log2(len(counts))
        results[tid] = safe_entropy(counts) / max_ent if max_ent > 0 else 0.0

    return results



def compute_all_indicators(
    df: pd.DataFrame,
    labels: np.ndarray,
    embeddings_sbert: np.ndarray,
    embeddings_reduced: np.ndarray,
    proportions: pd.DataFrame,
    tem_metrics: pd.DataFrame,
) -> pd.DataFrame:
    topic_ids = sorted(set(labels[labels >= 0]))
    print(f"\nBerechne 16 Indikatoren für {len(topic_ids)} Topics...")

    print("  [1/5] Epistemische Offenheit...")
    kw_vol = compute_keyword_volatility(df, topic_ids, labels)
    disc_ent = compute_disciplinary_entropy(df, topic_ids, labels)
    sem_inc = compute_semantic_incoherence(df, topic_ids, labels, embeddings_sbert)

    print("  [2/5] Wahrnehmbarkeit...")
    rel_prop = compute_relative_proportion(proportions, topic_ids)
    noise_r = compute_noise_ratio(labels, embeddings_reduced, topic_ids)
    jour_spec = compute_journal_specificity(df, topic_ids, labels)

    print("  [3/5] Entwicklungsphase...")
    temp_nov = compute_temporal_novelty(df, topic_ids, labels)
    term_inst = compute_terminological_instability(df, topic_ids, labels)
    rev_abs = compute_review_absence(df, topic_ids, labels)

    print("  [4/5] Diffusion (invertiert: hoher Wert = geringe Diffusion)...")
    auth_conc = compute_author_concentration(df, topic_ids, labels)
    inst_conc = compute_institutional_concentration(df, topic_ids, labels)
    geo_conc = compute_geographic_concentration(df, topic_ids, labels)
    cit_conc = compute_citation_concentration(df, topic_ids, labels)

    print("  [5/5] Wirkungspotenzial...")
    growth = compute_growth_rate(tem_metrics, topic_ids)
    cit_mom = compute_citation_momentum(df, topic_ids, labels)
    field_br = compute_field_breadth(df, topic_ids, labels)

    records = []
    for tid in topic_ids:
        records.append({
            "topic": tid,
            "keyword_volatility": kw_vol.get(tid, 0.5),
            "disciplinary_entropy": disc_ent.get(tid, 0.5),
            "semantic_incoherence": sem_inc.get(tid, 0.5),
            "relative_proportion_inv": rel_prop.get(tid, 0.5),
            "noise_ratio": noise_r.get(tid, 0.5),
            "journal_specificity": jour_spec.get(tid, 0.5),
            "temporal_novelty": temp_nov.get(tid, 0.5),
            "terminological_instability": term_inst.get(tid, 0.5),
            "review_absence": rev_abs.get(tid, 0.5),
            "author_concentration": auth_conc.get(tid, 0.5),
            "institutional_concentration": inst_conc.get(tid, 0.5),
            "geographic_concentration": geo_conc.get(tid, 0.5),
            "citation_concentration": cit_conc.get(tid, 0.5),
            "growth_rate": growth.get(tid, 0.5),
            "citation_momentum": cit_mom.get(tid, 0.5),
            "field_breadth": field_br.get(tid, 0.5),
        })

    indicator_df = pd.DataFrame(records).set_index("topic")
    # Ab v2.5: nicht bestimmbare Werte von EO1, DS2 und IP2 (keine Keywords auf einer Seite, leere Hälfte,
    # sehr kleine Topics) erhalten den Median der Phase statt fester Rückfallwerte.
    for col in ("keyword_volatility", "terminological_instability", "citation_momentum"):
        fehlt = indicator_df[col].isna()
        if fehlt.any():
            med = indicator_df[col].median()
            if pd.isna(med):
                med = 0.5
            indicator_df.loc[fehlt, col] = med
            print(f"  {col}: {int(fehlt.sum())} Topic(s) ohne bestimmbaren Wert, Median der Phase "
                  f"{med:.4f} eingesetzt (Topic {', '.join(str(t) for t in indicator_df.index[fehlt])})")
    print(f"  Indikator-Matrix: {indicator_df.shape}")
    return indicator_df



def compute_dimension_scores(indicator_df: pd.DataFrame) -> pd.DataFrame:
    scaler = StandardScaler()
    z_scores = pd.DataFrame(
        scaler.fit_transform(indicator_df),
        index=indicator_df.index,
        columns=indicator_df.columns,
    )

    dim_scores = pd.DataFrame(index=indicator_df.index)
    for dim_name, indicators in INDICATOR_DIMENSIONS.items():
        # Mindeststreuung auf den Rohwerten (wie EFA_MIN_VARIANCE in step03); nach der
        # z-Standardisierung haette jede nicht konstante Spalte die Standardabweichung 1
        valid = [ind for ind in indicators if ind in z_scores.columns
                 and indicator_df[ind].std() > 0.01]
        if valid:
            dim_scores[dim_name] = z_scores[valid].mean(axis=1)
        else:
            dim_scores[dim_name] = 0.0

    return dim_scores





def run():
    import re

    print("=" * 70)
    print("SCHRITT 2: INDIKATORBERECHNUNG — 16 Indikatoren × 5 Dimensionen")
    print("=" * 70)

    print("\nLade Daten und Topic-Model-Ergebnisse...")
    df = pd.read_csv(DATA_PATH)

    rename_map = {src: dst for src, dst in CANON_COLUMNS.items() if src in df.columns}
    df = df.rename(columns=rename_map)

    df["text"] = df["Title"].fillna("") + ". " + df["Abstract"].fillna("")
    df["text_clean"] = df["text"].apply(
        lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-]", " ", t.lower())).strip()
        if isinstance(t, str) else ""
    )

    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    df = df[(df["Year"] >= PHASE_YEAR_MIN) & (df["Year"] <= PHASE_YEAR_MAX)].copy()

    df = df[df["text_clean"].str.split().str.len() >= 10].reset_index(drop=True)
    print(f"  {len(df)} Dokumente geladen (Year-Filter "
          f"[{PHASE_YEAR_MIN}, {PHASE_YEAR_MAX}], Längen-Filter ≥ 10 Wörter; "
          f"WoS-Spaltenmapping: {len(rename_map)} Spalten)")

    with open(OUTPUT_DIR / "model_results.pkl", "rb") as f:
        model_data = pickle.load(f)

    labels = model_data["labels"]
    embeddings_sbert = model_data["embeddings_sbert"]
    embeddings_reduced = model_data["embeddings_reduced"]

    assert len(labels) == len(df), (
        f"Label-Länge ({len(labels)}) ≠ DataFrame-Länge ({len(df)}). "
        "Bitte Schritt 1 erneut ausführen."
    )

    tem_metrics = pd.read_csv(OUTPUT_DIR / "tem_metrics.csv")
    proportions = pd.read_csv(OUTPUT_DIR / "topic_proportions_yearly.csv", index_col=0)
    proportions.columns = proportions.columns.astype(int)

    indicator_df = compute_all_indicators(
        df=df,
        labels=labels,
        embeddings_sbert=embeddings_sbert,
        embeddings_reduced=embeddings_reduced,
        proportions=proportions,
        tem_metrics=tem_metrics,
    )

    print("\nBerechne Dimensionsscores (z-standardisiert)...")
    dim_scores = compute_dimension_scores(indicator_df)

    print("\nSpeichere Ergebnisse...")
    indicator_df.to_csv(OUTPUT_DIR / "indicators_16.csv")
    dim_scores.to_csv(OUTPUT_DIR / "dimension_scores.csv")

    print(f"\n{'=' * 70}")
    print("INDIKATORERGEBNIS (V2 — Membership-Pipeline)")
    print(f"{'=' * 70}")
    print(f"\nIndikator-Matrix: {indicator_df.shape[0]} Topics × "
          f"{indicator_df.shape[1]} Indikatoren")
    print(f"Dimensionsscores: {dim_scores.shape[0]} Topics × "
          f"{dim_scores.shape[1]} Dimensionen")
    print(f"\nDimensions-Statistiken (z-standardisierte Mittelwerte):")
    for dim in DIM_NAMES:
        vals = dim_scores[dim]
        print(f"  {dim:25s}: mean={vals.mean():+.3f}, std={vals.std():.3f}, "
              f"min={vals.min():+.2f}, max={vals.max():+.2f}")

    print(f"\nAlles gespeichert in {OUTPUT_DIR}/")
    print(f"Nächster Schritt: python step02_memberships.py")
    return indicator_df, dim_scores


if __name__ == "__main__":
    run()
