# -*- coding: utf-8 -*-
"""Monte-Carlo-Baender der Zugehoerigkeiten (Robustheit R.5; ab Pipeline V2.7 fuer Felder mit den Rechenregeln ab 2026-12).

Je Phase 1.000 Laeufe mit Seed 1600, wie V2.6 sie festlegt (v26_entwicklung/entblinden.mc_baender; die Funktionen runde und
mc_baender stehen hier woertlich wie dort, test_monte_carlo_baender.py prueft den Wortlaut). Je Lauf in dieser Reihenfolge:
18 Gewichte U(0,75; 1,25) in der Reihenfolge der Plaetze (innerhalb der Dimension und in der Zugehoerigkeit zu Emergent
normiert), k und lambda gleichverteilt aus den Gittern 0,5/1/2 und 0,3/0,5/0,7, dann die Standardisierung der Fassungen
(robust mit Wahrscheinlichkeit 1/2, sonst klassisch). Die Menge der gueltigen Plaetze einer Phase gilt wie in allen Varianten
und wird an der unveraenderten Matrix bestimmt.

Ausgaben (nur Werte je Topic und je Lauf, keine Daten der Publikationen):
  <root>/output_phase<N>/monte_carlo_baender.csv  je Topic: Median, 5. und 95. Perzentil jeder Zugehoerigkeit ueber die Laeufe,
                                                  Anteil der Laeufe mit derselben staerksten Konfiguration wie in der Grundfassung
                                                  (wie mc_baender.csv von V2.6), dazu Konfiguration und Margin der Grundfassung
  <root>/output_phase<N>/monte_carlo_laeufe.csv   je Lauf: k, lambda, Standardisierung, Anteile der Konfigurationen, Anteil der
                                                  Topics mit Margin unter 0,10, Uebereinstimmung mit der Grundfassung
  <root>/monte_carlo_zusammenfassung.csv          je Phase: Kennzahlen wie in V2.6, getrennt nach klaren (Margin ab 0,10) und
                                                  knappen Topics, Spannen ueber die Laeufe, Rangkorrelation von Margin und
                                                  Anteil gleicher Konfiguration

Aufruf: python3 monte_carlo_baender.py --root <Ergebnisordner> --code <Pipelineordner> --phasen 1,2,3,4
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

K_GITTER, L_GITTER = [0.5, 1.0, 2.0], [0.3, 0.5, 0.7]
MC_LAEUFE, MC_SEED, MC_SPANNE = 1000, 1600, (0.75, 1.25)
MARGIN_KLAR = 0.10
NAME = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Complement"}

# Aus der Pipeline, gesetzt in lade_schicht(): PLAETZE, KONFIG, zugehoerigkeit
PLAETZE, KONFIG, zugehoerigkeit = None, None, None


def lade_schicht():
    """Bindet die Zugehoerigkeitsschicht und die Plaetze aus der Pipeline an (schicht18, indikatoren, config)."""
    global PLAETZE, KONFIG, zugehoerigkeit
    import config
    import indikatoren
    import schicht18
    if [config.SENSITIVITY_SIGMOID_K_GRID, config.SENSITIVITY_LAMBDA_GRID] != [K_GITTER, L_GITTER]:
        raise SystemExit("Gitter fuer k und lambda in config weichen von V2.6 ab")
    PLAETZE, KONFIG, zugehoerigkeit = indikatoren.namen(), schicht18.KONFIG, schicht18.zugehoerigkeit
    return schicht18


# ---------------------------------------------------------------- woertlich aus v26_entwicklung/entblinden.py

def runde(x, k=6):
    return None if x is None or x != x else round(float(x), k)


def mc_baender(X, gueltig, basis):
    """1.000 Laeufe (Seed 1600). Je Lauf in dieser Reihenfolge: 18 Gewichte U(0,75; 1,25) in der Reihenfolge der Plaetze
    (innerhalb der Dimension und in der EC-Zugehoerigkeit normiert), k und lambda gleichverteilt aus den Gittern, dann die
    Standardisierung der Fassungen (robust mit Wahrscheinlichkeit 1/2, sonst klassisch)."""
    rng = np.random.default_rng(MC_SEED)
    werte = {c: np.empty((MC_LAEUFE, len(X))) for c in KONFIG}
    gleich = np.zeros(len(X))
    protokoll = []
    for r in range(MC_LAEUFE):
        u = rng.uniform(*MC_SPANNE, size=len(PLAETZE))
        k = float(rng.choice(K_GITTER))
        lam = float(rng.choice(L_GITTER))
        standard = "robust" if rng.random() < 0.5 else "klassisch"
        m = zugehoerigkeit(X, gueltig, k=k, lam=lam, gewicht=dict(zip(PLAETZE, u)), standard=standard)
        for c in KONFIG:
            werte[c][r] = m[c].to_numpy(float)
        gleich += (m["dominant"] == basis["dominant"]).to_numpy()
        protokoll.append((k, lam, standard))
    tab = pd.DataFrame(index=X.index)
    for c in KONFIG:
        tab[f"{c}_median"] = np.median(werte[c], axis=0)
        tab[f"{c}_p5"] = np.percentile(werte[c], 5, axis=0)
        tab[f"{c}_p95"] = np.percentile(werte[c], 95, axis=0)
    tab["anteil_gleich_dominant"] = gleich / MC_LAEUFE
    zus = {"laeufe": MC_LAEUFE, "seed": MC_SEED,
           "anteil_gleich_mittel": runde(tab["anteil_gleich_dominant"].mean()),
           "anteil_gleich_median": runde(tab["anteil_gleich_dominant"].median()),
           "topics_ab_90_prozent_gleich": runde((tab["anteil_gleich_dominant"] >= 0.9).mean()),
           "topics_unter_50_prozent_gleich": runde((tab["anteil_gleich_dominant"] < 0.5).mean()),
           "anteil_robust": runde(np.mean([s == "robust" for _, _, s in protokoll])),
           "verteilung_k": {str(k): int(sum(1 for x, _, _ in protokoll if x == k)) for k in K_GITTER},
           "verteilung_lambda": {str(lam): int(sum(1 for _, x, _ in protokoll if x == lam)) for lam in L_GITTER}}
    return tab, zus


# ---------------------------------------------------------------- Ergaenzung von V2.7: dieselben Laeufe, je Lauf ausgewertet

def mc_mit_laeufen(X, gueltig, basis):
    """mc_baender, dazu je Lauf die Anteile der Konfigurationen, der Anteil knapper Topics und die Uebereinstimmung mit der
    Grundfassung. Die Laeufe werden nicht noch einmal gerechnet: Waehrend mc_baender laeuft, schneidet ein Aufrufer um die
    Zugehoerigkeitsschicht jedes Ergebnis mit. Rueckgabe: Tabelle je Topic und Kennzahlen wie mc_baender, Tabelle je Lauf."""
    global zugehoerigkeit
    echt, zeilen, dom = zugehoerigkeit, [], basis["dominant"]

    def mitschnitt(X_, gueltig_, k, lam, gewicht, standard):
        m = echt(X_, gueltig_, k=k, lam=lam, gewicht=gewicht, standard=standard)
        zeilen.append({"lauf": len(zeilen), "k": k, "lambda": lam, "standard": standard,
                       **{f"share_{c}": float((m["dominant"] == c).mean()) for c in KONFIG},
                       "share_margin_below_0_10": float((m["margin"] < MARGIN_KLAR).mean()),
                       "agreement_with_baseline": float((m["dominant"] == dom).mean())})
        return m

    zugehoerigkeit = mitschnitt
    try:
        tab, zus = mc_baender(X, gueltig, basis)
    finally:
        zugehoerigkeit = echt
    return tab, zus, pd.DataFrame(zeilen)


def spearman(a, b):
    """Rangkorrelation ohne scipy (mittlere Raenge bei Gleichstaenden); nan, wenn eine Seite nicht streut."""
    a, b = pd.Series(a).rank(), pd.Series(b).rank()
    return float(a.corr(b)) if a.std() > 0 and b.std() > 0 else float("nan")


def zusammenfassung(phase, basis, tab, zus, laeufe, gueltig):
    klar = (basis["margin"] >= MARGIN_KLAR).to_numpy()
    g = tab["anteil_gleich_dominant"].to_numpy()
    z = {"phase": phase, "n_topics": int(len(tab)), "n_valid_indicators": int(len(gueltig)), "runs": zus["laeufe"], "seed": zus["seed"],
         "mean_share_same_configuration": zus["anteil_gleich_mittel"], "median_share_same_configuration": zus["anteil_gleich_median"],
         "share_topics_same_in_90_percent_of_runs": zus["topics_ab_90_prozent_gleich"],
         "share_topics_same_in_under_50_percent_of_runs": zus["topics_unter_50_prozent_gleich"],
         "n_clear": int(klar.sum()), "n_close": int((~klar).sum()),
         "mean_share_same_clear": runde(g[klar].mean()) if klar.any() else None,
         "mean_share_same_close": runde(g[~klar].mean()) if (~klar).any() else None,
         "share_clear_same_in_90_percent_of_runs": runde((g[klar] >= 0.9).mean()) if klar.any() else None,
         "share_close_same_in_90_percent_of_runs": runde((g[~klar] >= 0.9).mean()) if (~klar).any() else None,
         "spearman_margin_share_same": runde(spearman(basis["margin"].to_numpy(), g)),
         "share_runs_robust": zus["anteil_robust"]}
    for c in KONFIG + ["margin_below_0_10"]:
        s = laeufe[f"share_{c}"]
        z[f"baseline_share_{c}"] = runde((basis["dominant"] == c).mean() if c in KONFIG else (basis["margin"] < MARGIN_KLAR).mean())
        z[f"runs_share_{c}_p5"], z[f"runs_share_{c}_median"], z[f"runs_share_{c}_p95"] = (runde(np.percentile(s, q)) for q in (5, 50, 95))
    z["runs_agreement_p5"], z["runs_agreement_median"] = runde(np.percentile(laeufe["agreement_with_baseline"], 5)), runde(laeufe["agreement_with_baseline"].median())
    return z


def rechne_phase(ordner, phase):
    """Eine Phase: liest die Indikatormatrix und die Zugehoerigkeiten des Laufs, rechnet die Laeufe, schreibt zwei Dateien."""
    import indikatoren
    import schicht18
    ordner = Path(ordner)
    X = indikatoren.lade(ordner)
    if list(X.columns) != PLAETZE:
        raise SystemExit(f"Phase {phase}: Die Indikatormatrix hat nicht die 18 Plaetze in ihrer Reihenfolge")
    ref = pd.read_csv(ordner / "signal_memberships.csv", index_col=0, float_precision="round_trip")
    gueltig = schicht18.gueltige(X)
    basis = zugehoerigkeit(X, gueltig)
    if list(ref.index) != list(basis.index) or float(np.abs(basis[KONFIG + ["margin"]].values - ref[KONFIG + ["margin"]].values).max()) > 1e-9:
        raise SystemExit(f"Phase {phase}: Die Grundfassung gibt signal_memberships.csv nicht wieder")
    tab, zus, laeufe = mc_mit_laeufen(X, gueltig, basis)
    if len(laeufe) != MC_LAEUFE or abs(laeufe["agreement_with_baseline"].mean() - tab["anteil_gleich_dominant"].mean()) > 1e-12:
        raise SystemExit(f"Phase {phase}: Mitschnitt der Laeufe und Tabelle je Topic passen nicht zusammen")
    aus = tab.copy()
    aus.insert(0, "configuration", basis["dominant"].map(NAME))
    aus.insert(1, "margin", basis["margin"])
    aus.rename_axis("topic").to_csv(ordner / "monte_carlo_baender.csv")
    laeufe.to_csv(ordner / "monte_carlo_laeufe.csv", index=False)
    return zusammenfassung(phase, basis, tab, zus, laeufe, gueltig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--code", default=None)
    ap.add_argument("--phasen", default="1,2", help="Nummern der Phasen, durch Komma getrennt")
    a = ap.parse_args()
    root = Path(a.root).resolve()
    sys.path.insert(0, str(Path(a.code).resolve() if a.code else root))
    lade_schicht()
    zeilen = [rechne_phase(root / f"output_phase{int(x)}", int(x)) for x in a.phasen.split(",")]
    out = pd.DataFrame(zeilen)
    out.to_csv(root / "monte_carlo_zusammenfassung.csv", index=False)
    pd.set_option("display.width", 250)
    print(out[["phase", "n_topics", "n_valid_indicators", "mean_share_same_configuration", "share_topics_same_in_90_percent_of_runs", "mean_share_same_clear",
               "mean_share_same_close", "spearman_margin_share_same"]].round(3).to_string(index=False))


if __name__ == "__main__":
    main()
