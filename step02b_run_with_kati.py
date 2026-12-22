
"""Schritt 2b: Referenzkohaerenz je Topic aus der Referenzliste von KATI (Spalten UID, UID_ref).

RO_topic ist die mittlere Jaccard-Aehnlichkeit der Referenzen zweier Dokumente eines Topics, RO_global dasselbe fuer zwei
beliebige Dokumente der Phase (Basislinie), ratio_vs_global der Quotient (rho im Paper).

Zwei Rechenwege, gewaehlt ueber config.REF_BASISPAARE (gesetzt vom Treiber nach den Rechenregeln des Feldes):
  None   wie im berichteten Lauf (run_phase): Basislinie und Topics aus je hoechstens 200 Paaren, Topics ohne
         Referenzen bekommen 0.
  Zahl   fuer neue Felder (run_phase_neu, Pruefbericht vom 21.12.2026, Nr. 3 und 4): Basislinie aus so vielen verschiedenen,
         gleichverteilt gezogenen Paaren aller Dokumente mit Referenzen; Topics aus allen Paaren, ueber
         config.REF_TOPICPAARE hinaus aus so vielen gezogenen. Dazu Standardfehler der Ziehung, Zahl der Paare und
         mehr Stellen. Leere Kennungen in UID_ref zaehlen nicht als gemeinsame Referenz. Haben weniger als zwei
         Dokumente eines Topics Referenzen, bleibt der Wert leer. Eine kleine Datei daneben
         (<Ausgabe>_abdeckung.json) nennt die Abdeckung, auch je Jahr.
"""
import argparse
import json
from pathlib import Path
from typing import Dict, Set, Tuple

import numpy as np
import pandas as pd

import config
from step02b_reference_overlap import jaccard, mean_pairwise_jaccard



_HERE = Path(__file__).resolve().parent

DEFAULT_PATHS: Dict[int, Dict[str, Path]] = {
    1: {
        "kati_refs": _HERE / ".." / ".." / "Data Kati"
                            / "Phase 1 2000-2015"
                            / "QC_2000-2015 References.csv",
        "topics":    _HERE / "output_phase1" / "topic_assignments.csv",
        "out":       _HERE / "output_phase1" / "reference_overlap_p1.csv",
    },
    2: {
        "kati_refs": _HERE / ".." / ".." / "Data Kati"
                            / "Phase 2 2016-2025"
                            / "QC_2016-2025 References.csv",
        "topics":    _HERE / "output_phase2" / "topic_assignments.csv",
        "out":       _HERE / "output_phase2" / "reference_overlap_p2.csv",
    },
}

GLOBAL_SAMPLE_SIZE = 500
MAX_PAIRS = 200
SEED = 42



def _normalize_uid(s):
    if isinstance(s, str):
        return s.strip().strip('"').strip()
    return s


def load_kati_refs(path: Path) -> Dict[str, Set[str]]:
    df = pd.read_csv(path, skipinitialspace=True, dtype=str)
    df.columns = [c.strip().strip('"') for c in df.columns]
    if "UID" not in df.columns or "UID_ref" not in df.columns:
        raise ValueError(
            f"KATI-Datei muss Spalten 'UID' und 'UID_ref' enthalten. "
            f"Gefunden: {list(df.columns)}"
        )
    df["UID"] = df["UID"].apply(_normalize_uid)
    df["UID_ref"] = df["UID_ref"].apply(_normalize_uid)
    return df.groupby("UID")["UID_ref"].apply(set).to_dict()


def load_topics(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, low_memory=False)
    if "UID" not in df.columns or "topic" not in df.columns:
        raise ValueError(
            f"Topic-Datei muss Spalten 'UID' und 'topic' enthalten. "
            f"Gefunden: {list(df.columns)}"
        )
    df["UID"] = df["UID"].apply(_normalize_uid)
    return df[["UID", "topic"]].copy()



def run_phase(phase: int,
              kati_path: Path,
              topics_path: Path,
              out_path: Path,
              max_pairs: int = MAX_PAIRS,
              global_sample_size: int = GLOBAL_SAMPLE_SIZE,
              seed: int = SEED) -> Tuple[pd.DataFrame, float]:
    print(f"[step2b-kati] Phase {phase}: lade KATI-Refs ...")
    refs_by_uid = load_kati_refs(kati_path)
    print(f"             {len(refs_by_uid):,} UIDs mit Ref-Sets")

    print(f"[step2b-kati] Phase {phase}: lade Topic-Zuweisungen ...")
    topics = load_topics(topics_path)
    print(f"             {len(topics):,} Dokumente, "
          f"{topics['topic'].nunique()} Topic-IDs")

    topics["ref_set"] = (
        topics["UID"]
        .map(refs_by_uid)
        .apply(lambda x: x if isinstance(x, set) else set())
    )
    topics["has_refs"] = topics["ref_set"].apply(lambda s: len(s) > 0)
    coverage_total = topics["has_refs"].mean()
    print(f"             Coverage (Docs mit Refs): {coverage_total:.1%}")

    rng = np.random.RandomState(seed)
    valid_idx = topics.index[topics["has_refs"]].tolist()
    sample_size = min(global_sample_size, len(valid_idx))
    g_idx = rng.choice(valid_idx, size=sample_size, replace=False)
    global_sample = topics.loc[g_idx, "ref_set"].tolist()
    ro_global = mean_pairwise_jaccard(global_sample,
                                      max_pairs=max_pairs, seed=seed)
    print(f"[step2b-kati] RO_global (n={sample_size}) = {ro_global:.5f}")

    rows = []
    topic_ids = sorted([t for t in topics["topic"].unique() if t >= 0])
    for tid in topic_ids:
        mask = topics["topic"] == tid
        topic_refs = topics.loc[mask, "ref_set"].tolist()
        non_empty = [r for r in topic_refs if r]

        ro_topic = mean_pairwise_jaccard(topic_refs,
                                         max_pairs=max_pairs, seed=seed)
        n_refs_mean = (float(np.mean([len(r) for r in non_empty]))
                       if non_empty else 0.0)
        coverage = (len(non_empty) / len(topic_refs)) if topic_refs else 0.0
        ratio = (ro_topic / ro_global) if ro_global > 0 else np.nan

        rows.append({
            "topic":           tid,
            "n_docs":          int(mask.sum()),
            "n_docs_with_refs": len(non_empty),
            "coverage":        round(coverage, 3),
            "RO_topic":        round(ro_topic, 5),
            "RO_global":       round(ro_global, 5),
            "n_refs_mean":     round(n_refs_mean, 1),
            "ratio_vs_global": (round(ratio, 2)
                                if not np.isnan(ratio) else np.nan),
        })

    result = pd.DataFrame(rows).set_index("topic")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path)
    print(f"[step2b-kati] Gespeichert: {out_path}")
    print(f"             n_topics={len(result)}, "
          f"ratio>2: {(result['ratio_vs_global']>2).sum()}, "
          f"ratio<1: {(result['ratio_vs_global']<1).sum()}")
    return result, ro_global



# ---------------------------------------------------------------- Rechenweg fuer neue Felder

JAHR_MIN_DOKUMENTE = 20      # Abdeckung je Jahr erst ab so vielen Dokumenten beurteilen


def ziehe_paare(n, hoechstens, rng):
    """Verschiedene Paare (i, j), i < j, aus n Dokumenten: alle, wenn es hoechstens so viele gibt, sonst gleichverteilt ohne
    Zuruecklegen gezogene. Rueckgabe (i, j, Zahl aller Paare)."""
    alle = n * (n - 1) // 2
    k = np.arange(alle) if alle <= hoechstens else np.sort(rng.choice(alle, size=hoechstens, replace=False, shuffle=False))
    ende = np.cumsum(np.arange(n - 1, 0, -1))            # Paare (0, .), (1, .), ... liegen hintereinander
    i = np.searchsorted(ende, k, side="right")
    j = k - np.concatenate(([0], ende))[i] + i + 1
    return i, j, alle


def mittlere_ueberlappung(mengen, hoechstens, rng):
    """Mittlere Jaccard-Aehnlichkeit ueber Paare nicht leerer Mengen. Rueckgabe (Mittel, Standardfehler, Zahl der Paare);
    unter zwei Mengen ist das Mittel NaN. Der Standardfehler beschreibt die Ziehung der Paare aus allen Paaren dieser
    Dokumente und ist 0, wenn alle gerechnet sind."""
    if len(mengen) < 2:
        return np.nan, np.nan, 0
    i, j, alle = ziehe_paare(len(mengen), hoechstens, rng)
    w = np.fromiter((jaccard(mengen[a], mengen[b]) for a, b in zip(i, j)), dtype=float, count=len(i))
    se = float(np.std(w, ddof=1) * np.sqrt((1 - len(w) / alle) / len(w))) if len(w) > 1 else 0.0
    return float(w.mean()), se, len(w)


def abdeckung(topics):
    """Anteil der Dokumente mit Referenzen, gesamt und je Jahr. Auffaellig ist ein Jahr mit mindestens
    JAHR_MIN_DOKUMENTE Dokumenten, dessen Anteil unter der Haelfte des oberen Viertels der Jahre liegt: So sieht eine
    abgeschnittene Liste aus."""
    erg = {"dokumente": int(len(topics)), "mit_referenzen": int(topics["has_refs"].sum()),
           "anteil": round(float(topics["has_refs"].mean()), 4) if len(topics) else None}
    if "Year" in topics.columns:
        g = topics.assign(Year=pd.to_numeric(topics["Year"], errors="coerce")).dropna(subset=["Year"])
        g = g.groupby(g["Year"].astype(int))["has_refs"].agg(["size", "mean"])
        erg["je_jahr"] = {int(y): [int(z["size"]), round(float(z["mean"]), 4)] for y, z in g.iterrows()}
        gross = g[g["size"] >= JAHR_MIN_DOKUMENTE]["mean"]
        grenze = 0.5 * float(gross.quantile(0.75)) if len(gross) else 0.0
        erg["auffaellige_jahre"] = [int(y) for y, m in gross.items() if m < grenze]
    return erg


def run_phase_neu(phase: int, kati_path: Path, topics_path: Path, out_path: Path, basispaare: int,
                  topicpaare: int, seed: int = SEED) -> Tuple[pd.DataFrame, float]:
    """Referenzkohaerenz nach den Rechenregeln fuer neue Felder (siehe oben)."""
    print(f"[step2b-kati] Phase {phase}: lade KATI-Refs ...")
    df = pd.read_csv(kati_path, skipinitialspace=True, dtype=str, keep_default_na=False)
    df.columns = [c.strip().strip('"') for c in df.columns]
    if "UID" not in df.columns or "UID_ref" not in df.columns:
        raise ValueError(f"KATI-Datei muss Spalten 'UID' und 'UID_ref' enthalten. Gefunden: {list(df.columns)}")
    df = df[["UID", "UID_ref"]].apply(lambda s: s.map(_normalize_uid))
    zeilen = len(df)
    df = df[(df["UID"] != "") & (df["UID_ref"] != "")]
    refs_by_uid = df.groupby("UID")["UID_ref"].apply(set).to_dict()
    print(f"             {zeilen:,} Zeilen, davon {zeilen - len(df):,} ohne Kennung weggelassen; "
          f"{len(refs_by_uid):,} UIDs mit Ref-Sets")

    topics = pd.read_csv(topics_path, low_memory=False)
    if "UID" not in topics.columns or "topic" not in topics.columns:
        raise ValueError(f"Topic-Datei muss Spalten 'UID' und 'topic' enthalten. Gefunden: {list(topics.columns)}")
    topics = topics[[c for c in ("UID", "topic", "Year") if c in topics.columns]].copy()
    topics["refs"] = topics["UID"].map(_normalize_uid).map(refs_by_uid)
    topics["has_refs"] = topics["refs"].map(lambda x: isinstance(x, set))
    deckung = abdeckung(topics)
    print(f"             {len(topics):,} Dokumente, davon {deckung['mit_referenzen']:,} mit Referenzen "
          f"({100 * (deckung['anteil'] or 0):.1f} Prozent)")

    mit = topics[topics["has_refs"]]
    ro_global, se_global, n_global = mittlere_ueberlappung(mit["refs"].tolist(), basispaare, np.random.default_rng([seed, 0]))
    print(f"[step2b-kati] RO_global = {ro_global:.6f}, Standardfehler {se_global:.6f}, aus {n_global:,} Paaren")

    rows = []
    for tid in sorted(int(t) for t in topics["topic"].unique() if t >= 0):
        im_topic = topics["topic"] == tid
        mengen = topics.loc[im_topic & topics["has_refs"], "refs"].tolist()
        ro, se, paare = mittlere_ueberlappung(mengen, topicpaare, np.random.default_rng([seed, 1, tid]))
        rows.append({"topic": tid, "n_docs": int(im_topic.sum()), "n_docs_with_refs": len(mengen),
                     "coverage": round(len(mengen) / int(im_topic.sum()), 3),
                     "RO_topic": round(ro, 8), "RO_global": round(ro_global, 8),
                     "n_refs_mean": round(float(np.mean([len(m) for m in mengen])), 1) if mengen else 0.0,
                     "ratio_vs_global": round(ro / ro_global, 4) if ro_global > 0 else np.nan,
                     "n_pairs": paare, "RO_topic_se": round(se, 8), "RO_global_se": round(se_global, 8)})
    result = pd.DataFrame(rows).set_index("topic")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path)
    rho = result["ratio_vs_global"]
    deckung.update({"zeilen_referenzliste": zeilen, "zeilen_ohne_kennung": int(zeilen - len(df)),
                    "RO_global": None if np.isnan(ro_global) else ro_global, "RO_global_se": None if np.isnan(se_global) else se_global,
                    "paare_basislinie": n_global, "topics": int(len(result)), "topics_mit_wert": int(rho.notna().sum())})
    out_path.with_name(out_path.stem + "_abdeckung.json").write_text(json.dumps(deckung, indent=1) + "\n", encoding="utf-8")
    print(f"[step2b-kati] Gespeichert: {out_path}")
    print(f"             {len(result)} Topics, davon {int(rho.notna().sum())} mit Wert; ueber 2: {int((rho > 2).sum())}, "
          f"unter 1: {int((rho < 1).sum())}")
    if deckung.get("auffaellige_jahre"):
        print(f"             ACHTUNG: wenig Referenzen in den Jahren {', '.join(map(str, deckung['auffaellige_jahre']))}")
    return result, ro_global


def main():
    parser = argparse.ArgumentParser(
        description="Step 2b Runner mit KATI-Edge-List Eingang."
    )
    parser.add_argument("--phase", type=int, required=True,
                        help="Phase 1 (2000-2015), Phase 2 (2016-2025) oder eine Phase der Phasentabelle "
                             "(ab 3 mit --kati-refs, --topics und --out).")
    parser.add_argument("--kati-refs", type=Path, default=None,
                        help="Override: Pfad zur KATI-CSV (UID, UID_ref).")
    parser.add_argument("--topics", type=Path, default=None,
                        help="Override: Pfad zur Topic-CSV (UID, topic).")
    parser.add_argument("--out", type=Path, default=None,
                        help="Override: Ausgabe-CSV.")
    parser.add_argument("--max-pairs", type=int, default=MAX_PAIRS)
    parser.add_argument("--global-sample-size", type=int,
                        default=GLOBAL_SAMPLE_SIZE)
    parser.add_argument("--seed", type=int, default=SEED)
    args = parser.parse_args()
    if args.phase < 1:
        parser.error("--phase muss 1 oder groesser sein")
    if args.phase not in DEFAULT_PATHS and not (args.kati_refs and args.topics and args.out):
        parser.error("ab Phase 3 sind --kati-refs, --topics und --out Pflicht")

    defaults = DEFAULT_PATHS.get(args.phase, {})
    kati_path = args.kati_refs or defaults["kati_refs"]
    topics_path = args.topics or defaults["topics"]
    out_path = args.out or defaults["out"]

    if getattr(config, "REF_BASISPAARE", None):
        run_phase_neu(phase=args.phase, kati_path=kati_path, topics_path=topics_path, out_path=out_path,
                      basispaare=int(config.REF_BASISPAARE), topicpaare=int(config.REF_TOPICPAARE), seed=args.seed)
        return

    run_phase(
        phase=args.phase,
        kati_path=kati_path,
        topics_path=topics_path,
        out_path=out_path,
        max_pairs=args.max_pairs,
        global_sample_size=args.global_sample_size,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
