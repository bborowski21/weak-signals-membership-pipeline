"""step06_cross_phase_transitions.py

Uebergangsmatrix der dominanten Konfiguration zwischen den beiden Phasen.

Liest die Mutual-Best-Paare aus step01b_cross_phase_matching.py und die
Memberships beider Phasen, bestimmt je Topic die dominante Konfiguration
(Argmax ueber m_ws, m_trend, m_ec, m_latent) und zaehlt aus, wie sich die
Zuordnung zwischen Phase 1 und Phase 2 verschiebt.

Erzeugt in output_cross_phase/:
  cross_phase_transitions.csv   die Matrix, Zeilen Phase 1, Spalten Phase 2
  cross_phase_transitions.json  dieselben Zahlen plus Kennziffern

Die beiden Groessen, die im Manuskript stehen koennen:
  changed_share   Anteil der Paare mit gewechselter Konfiguration (Abschnitt 4.1)
  ws_to_complement  Paare, die von Weak Signal nach Complement wechseln (der Schluessel folgt dem Kurznamen
                    der vierten Konfiguration in config.SIGNAL_SHORT)

WICHTIG zur Lesart: Die Paarmenge ist keine Zufallsstichprobe. Sie deckt
101 der 146 Topics aus Phase 1 und 101 der 265 aus Phase 2 ab; Anteile
daraus sind Aussagen ueber die verknuepfbaren Topics, nicht ueber das Feld.

Nach den neuen Rechenregeln (config.UEBERGAENGE_ZUFALL; Pruefbericht vom 21.12.2026, Nr. 28) kommt eine eigene Datei
dazu, cross_phase_transitions_null.json, mit zwei Vergleichen gegen den Zufall:
  pairs               Gegenseitig beste Paare entstehen auch ohne jeden Zusammenhang. Sind die Aehnlichkeiten zwischen n1
                      und n2 Topics unabhaengig und gleich verteilt, ist jeder Eintrag mit Wahrscheinlichkeit
                      1 / (n1 + n2 - 1) der groesste seiner Zeile und seiner Spalte; zu erwarten sind
                      n1 * n2 / (n1 + n2 - 1) Paare. Dazu Mittel und Spanne aus gezogenen Matrizen.
  same_configuration  Paare mit gleicher Konfiguration in beiden Phasen gegen eine zufaellige Paarung: Die Konfigurationen
                      der spaeteren Phase werden ueber die Paare permutiert (gleiche Randsummen).
Die p-Werte zaehlen den beobachteten Wert mit, (1 + Zahl) / (1 + Ziehungen). Die bisherigen Ausgaben bleiben gleich.

Aufruf:  python3 step06_cross_phase_transitions.py
         python3 step06_cross_phase_transitions.py --cross-dir output_cross_phase_sbert
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

import config

BASE_DIR = Path(__file__).resolve().parent

DEFAULT_PHASE1_DIR = BASE_DIR / "output_phase1"
DEFAULT_PHASE2_DIR = BASE_DIR / "output_phase2"
DEFAULT_CROSS_DIR = BASE_DIR / "output_cross_phase"

MEMBERSHIP_COLS = ["m_ws", "m_trend", "m_ec", "m_latent"]
# Kurznamen der Konfigurationen aus config.SIGNAL_SHORT (ab V2.7: Emergent und Complement)
LABELS = dict(config.SIGNAL_SHORT)
ORDER = [LABELS[c] for c in ("m_ws", "m_ec", "m_trend", "m_latent")]


def dominant(memberships_csv: Path) -> pd.Series:
    """Dominante Konfiguration je Topic, Argmax ueber die vier Memberships."""
    df = pd.read_csv(memberships_csv)
    missing = [c for c in MEMBERSHIP_COLS + ["topic"] if c not in df.columns]
    if missing:
        raise SystemExit(f"{memberships_csv}: Spalten fehlen: {missing}")
    dom = df[MEMBERSHIP_COLS].idxmax(axis=1).map(LABELS)
    return pd.Series(dom.values, index=df["topic"].astype(str), name="dominant")


SAAT_MATRIZEN = 20261223          # Startwert fuer die Matrizen zufaelliger Aehnlichkeiten
SAAT_PAARUNG = 20261222           # Startwert fuer die zufaellige Paarung (wie in der Auswertung des Laufs H-20261222)


def erwartete_paare(n1: int, n2: int) -> float:
    """Erwartete Zahl gegenseitig bester Paare bei unabhaengigen, gleich verteilten Aehnlichkeiten."""
    return n1 * n2 / (n1 + n2 - 1) if n1 > 0 and n2 > 0 else 0.0


def zaehle_gegenseitig_beste(M) -> int:
    """Eintraege einer Matrix, die das Maximum ihrer Zeile und ihrer Spalte sind (ohne Gleichstaende gerechnet)."""
    M = np.asarray(M)
    if M.size == 0:
        return 0
    spalte = M.argmax(axis=1)
    return int((M.argmax(axis=0)[spalte] == np.arange(M.shape[0])).sum())


def zufall_paare(n1: int, n2: int, beobachtet: int, ziehungen: int, saat: int = SAAT_MATRIZEN) -> dict:
    """Zahl gegenseitig bester Paare bei zufaelligen Aehnlichkeiten: Erwartung, Mittel und Spanne aus gezogenen Matrizen,
    Anteil der Ziehungen mit mindestens so vielen Paaren wie beobachtet."""
    rng = np.random.default_rng(saat)
    zug = np.array([zaehle_gegenseitig_beste(rng.random((n1, n2))) for _ in range(ziehungen)])
    return {"n_topics_phase1": int(n1), "n_topics_phase2": int(n2), "observed": int(beobachtet),
            "expected_random_similarity": round(erwartete_paare(n1, n2), 4),
            "simulated_mean": round(float(zug.mean()), 4), "simulated_p2_5": float(np.percentile(zug, 2.5)),
            "simulated_p97_5": float(np.percentile(zug, 97.5)),
            "p_at_least_observed": float((1 + int((zug >= beobachtet).sum())) / (1 + ziehungen)),
            "n_draws": int(ziehungen), "seed": int(saat)}


def zufall_gleiche_konfiguration(a, b, permutationen: int, saat: int = SAAT_PAARUNG) -> dict:
    """Paare mit gleicher Konfiguration gegen eine zufaellige Paarung mit denselben Randsummen. a, b: Konfiguration je
    Paar in der frueheren und der spaeteren Phase. Die Paare werden dazu nach der Matrix geordnet (Zeilen in der
    Reihenfolge ORDER, darin die Spalten), damit das Ergebnis nicht an der Reihenfolge in der Datei haengt."""
    code = {name: i for i, name in enumerate(ORDER)}
    paare = sorted((code[x], code[y]) for x, y in zip(a, b))
    x = np.array([q[0] for q in paare], dtype=np.int64)
    y = np.array([q[1] for q in paare], dtype=np.int64)
    rng = np.random.default_rng(saat)
    gleich = int((x == y).sum())
    zug = np.array([(x == rng.permutation(y)).sum() for _ in range(permutationen)]) if len(x) else np.zeros(permutationen)
    n = len(x)
    return {"n_pairs": int(n), "observed": gleich, "expected": round(float(zug.mean()), 4),
            "p2_5": float(np.percentile(zug, 2.5)), "p97_5": float(np.percentile(zug, 97.5)),
            "p_at_least_observed": float((1 + int((zug >= gleich).sum())) / (1 + permutationen)),
            "changed_share_observed": round((n - gleich) / n, 4) if n else None,
            "changed_share_expected": round(float((n - zug.mean()) / n), 4) if n else None,
            "n_permutations": int(permutationen), "seed": int(saat)}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--phase1-dir", type=Path, default=DEFAULT_PHASE1_DIR)
    ap.add_argument("--phase2-dir", type=Path, default=DEFAULT_PHASE2_DIR)
    ap.add_argument("--cross-dir", type=Path, default=DEFAULT_CROSS_DIR)
    args = ap.parse_args()

    pairs_csv = args.cross_dir / "topic_matches_mutual.csv"
    for p in (pairs_csv, args.phase1_dir / "signal_memberships.csv",
              args.phase2_dir / "signal_memberships.csv"):
        if not p.exists():
            raise SystemExit(f"fehlt: {p}")

    d1 = dominant(args.phase1_dir / "signal_memberships.csv")
    d2 = dominant(args.phase2_dir / "signal_memberships.csv")
    pairs = pd.read_csv(pairs_csv)

    a = pairs["phase1_topic"].astype(str).map(d1)
    b = pairs["phase2_topic"].astype(str).map(d2)
    if a.isna().any() or b.isna().any():
        raise SystemExit("Paare ohne Membership-Eintrag: "
                         f"{int(a.isna().sum())} in Phase 1, {int(b.isna().sum())} in Phase 2")

    matrix = (pd.crosstab(a, b)
                .reindex(index=ORDER, columns=ORDER, fill_value=0))
    matrix.index.name = "phase1"
    matrix.columns.name = "phase2"

    n = len(pairs)
    changed = int((a != b).sum())
    out = matrix.copy()
    out["Summe"] = out.sum(axis=1)
    out.loc["Summe"] = out.sum(axis=0)
    out.to_csv(args.cross_dir / "cross_phase_transitions.csv")

    kennziffern = {
        "n_pairs": n,
        "changed": changed,
        "changed_share": round(changed / n, 4),
        f"ws_to_{LABELS['m_latent'].lower()}": int(matrix.loc[LABELS["m_ws"], LABELS["m_latent"]]),
        f"{LABELS['m_latent'].lower()}_to_ws": int(matrix.loc[LABELS["m_latent"], LABELS["m_ws"]]),
        "n_topics_phase1": int(len(d1)),
        "n_topics_phase2": int(len(d2)),
        "coverage_phase1": round(n / len(d1), 4),
        "coverage_phase2": round(n / len(d2), 4),
        # orient="index": aeussere Schluessel sind die Phase-1-Zustaende,
        # innere die Phase-2-Zustaende, wie in der CSV. Das blanke
        # to_dict() liefert spaltenweise und liest sich transponiert.
        "matrix": matrix.to_dict(orient="index"),
    }
    (args.cross_dir / "cross_phase_transitions.json").write_text(
        json.dumps(kennziffern, indent=2, ensure_ascii=False), encoding="utf-8")

    print(out.to_string())
    print()
    print(f"Paare                      {n}")
    print(f"Konfiguration gewechselt   {changed}  ({100 * changed / n:.1f} %)")
    vierte = LABELS["m_latent"]
    print(f"Weak Signal -> {vierte}".ljust(27) + str(kennziffern[f"ws_to_{vierte.lower()}"]))
    print(f"{vierte} -> Weak Signal".ljust(27) + str(kennziffern[f"{vierte.lower()}_to_ws"]))
    print(f"Abdeckung Phase 1          {n} von {len(d1)} Topics ({100 * n / len(d1):.1f} %)")
    print(f"Abdeckung Phase 2          {n} von {len(d2)} Topics ({100 * n / len(d2):.1f} %)")
    print()
    print(f"geschrieben: {args.cross_dir / 'cross_phase_transitions.csv'}")
    print(f"geschrieben: {args.cross_dir / 'cross_phase_transitions.json'}")

    if getattr(config, "UEBERGAENGE_ZUFALL", False):
        null = {"pairs": zufall_paare(len(d1), len(d2), n, int(getattr(config, "UEBERGAENGE_ZUFALL_MATRIZEN", 2000))),
                "same_configuration": zufall_gleiche_konfiguration(
                    a.tolist(), b.tolist(), int(getattr(config, "UEBERGAENGE_ZUFALL_PERMUTATIONEN", 10000))),
                "p_rule": "(1 + count) / (1 + draws)"}
        (args.cross_dir / "cross_phase_transitions_null.json").write_text(
            json.dumps(null, indent=2, ensure_ascii=False), encoding="utf-8")
        z, g = null["pairs"], null["same_configuration"]
        print()
        print(f"Paare bei zufaelligen Aehnlichkeiten   erwartet {z['expected_random_similarity']:.1f} "
              f"({z['simulated_p2_5']:.0f} bis {z['simulated_p97_5']:.0f}), beobachtet {n}")
        print(f"gleiche Konfiguration, zufaellige Paarung  erwartet {g['expected']:.1f} ({g['p2_5']:.0f} bis {g['p97_5']:.0f}), "
              f"beobachtet {g['observed']}, p = {g['p_at_least_observed']:.4f}")
        print(f"geschrieben: {args.cross_dir / 'cross_phase_transitions_null.json'}")


if __name__ == "__main__":
    main()
