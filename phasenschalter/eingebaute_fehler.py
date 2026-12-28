#!/usr/bin/env python3
"""Gegenprobe der Tests: Welche absichtlich eingebauten Rechenfehler bemerken sie? (Pruefbericht vom 21.12.2026, Nr. 36)

Je Fehler entsteht eine Kopie der noetigen Dateien in einem temporaeren Ordner, darin wird genau eine Stelle geaendert und der Test
gestartet. Bemerkt heisst: Der Test endet nicht mit 0. Die Dateien im Pipelineordner bleiben unveraendert.

Aufruf (im Pipelineordner):  python3 -I -B phasenschalter/eingebaute_fehler.py [phasenwahl|sensitivitaet] [--parallel N]
Dauer: je Fehler so lange wie der Test (Phasenwahl rund 20 Sekunden, Sensitivitaet rund eine Minute).
"""
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

V27 = Path(__file__).resolve().parents[1]
PHASENWAHL = [
    ("Bruchjahr gehoert zur spaeteren Phase", "[int(b) + 1 for b in bruchjahre]", "[int(b) for b in bruchjahre]"),
    ("Schwelle 10 statt 5 Prozent", '        if st["p"] <= alpha:\n            k0 += 1', '        if st["p"] <= 2 * alpha:\n            k0 += 1'),
    ("kleinster p-Wert ohne Eichung", "p = float((minp <= minp[0] + 1e-12).sum() / Bp)", "p = float(minp[0])"),
    ("Vorausschau wirkungslos", "for k in range(k0 + 1, k0 + vorschau + 1)", "for k in range(k0 + 1, k0 + 2)"),
    ("Intervalle auf 60 statt 95 Prozent", "al = (1.0 - niveau) / 2.0", "al = 0.20"),
    ("Wachstum je Jahr falsch umgerechnet", '"wachstum_prozent": 100.0 * (math.exp(st) - 1.0)', '"wachstum_prozent": 50.0 * st'),
    ("Intervall der Rate nicht in Prozent", '"wachstum_intervall_prozent": [100.0 * (math.exp(lo) - 1.0), 100.0 * (math.exp(hi) - 1.0)]', '"wachstum_intervall_prozent": [lo, hi]'),
    ("Steigungen nicht aufsummiert", "steig = np.cumsum(np.concatenate([[beta[1]], beta[2:]]))", "steig = np.concatenate([[beta[1]], beta[2:]])"),
    ("Verdopplungszeit falsch", "(math.log(2.0) / st) if st > 0", "(1.0 / st) if st > 0"),
    ("Ende der Abschnitte um ein Jahr verschoben", "bis = bruchjahre[j] if j < k else int(t[-1])", "bis = bruchjahre[j] + 1 if j < k else int(t[-1])"),
    ("p-Wert der Autokorrelation verkehrt herum", "(phis >= phi0).sum()", "(phis <= phi0).sum()"),
    ("Hebelkorrektur fehlt im Resampling", 'a["res_w"] / np.sqrt(np.maximum(1.0 - hebel(a["Xw"]), 0.05))', 'a["res_w"] * 1.0'),
    ("Zaehlstreuung fehlt im Varianzmodell", "return eta + (y - mu) / mu, 1.0 / mu + s2, mu", "return eta + (y - mu) / mu, 0.0 * mu + s2 + 1e-3, mu"),
    ("Informationskriterien ohne Strafe", "p = 2 * k + 3\n", "p = 3\n"),
    ("Abstract-Regel mit 80 statt 50 Prozent", "mit_abstract=None, anteil=0.5)", "mit_abstract=None, anteil=0.8)"),
    ("Pruefung des letzten Jahres verkehrt herum", "(ziehungen <= y_voll[-1])", "(ziehungen >= y_voll[-1])"),
    ("Publikationen je Phase ohne das letzte Jahr", "for j, w in d.items() if von <= j <= bis))}", "for j, w in d.items() if von <= j < bis))}"),
]
SENSITIVITAET = [
    ("Rangkorrelation: Paare falsch zugeordnet", "pairs_new.append(new_memberships.loc[nt, MEMBERSHIP_COLS])", "pairs_new.insert(0, new_memberships.loc[nt, MEMBERSHIP_COLS])"),
    ("Abgleich nimmt das Topic mit der kleinsten Ueberlappung", "if j > best_j:", "if best is None or j < best_j:"),
    ("rho_min ist das Maximum", 'rhos["rho_min"] = float(np.min(vals)) if vals else np.nan\n    rhos["n_matched_pairs"]',
     'rhos["rho_min"] = float(np.max(vals)) if vals else np.nan\n    rhos["n_matched_pairs"]'),
    ("Startwert ohne Wirkung", "reduced = umap_reduktion(embeddings_sbert, UMAP_N_NEIGHBORS, seed, reduktionen)", "reduced = umap_reduktion(embeddings_sbert, UMAP_N_NEIGHBORS, 42, reduktionen)"),
    ("min_samples ohne Wirkung", "min_samples=min_samples,\n", "min_samples=HDBSCAN_MIN_SAMPLES,\n"),
    ("min_cluster_size ohne Wirkung", "hdbscan.HDBSCAN(min_cluster_size=min_cluster,", "hdbscan.HDBSCAN(min_cluster_size=HDBSCAN_MIN_CLUSTER_SIZE,"),
    ("Filter min_topic_size entfernt nichts", "to_drop = set(tids[counts < min_size].tolist())", "to_drop = set()"),
    ("ARI gegen sich selbst", "ari = adjusted_rand_score(baseline_labels, new_labels)", "ari = adjusted_rand_score(new_labels, new_labels)"),
    ("Rauschen falsch gezaehlt", '"n_noise": int((new_labels == -1).sum()),\n            **rhos', '"n_noise": int((new_labels == 0).sum()),\n            **rhos'),
    ("Anteil der letzten zwoelf Monate verdoppelt", '"share_excluded": n_excluded / n_total', '"share_excluded": 2 * n_excluded / n_total'),
    ("Jahr der Lieferung gilt als vollstaendig", "end_year >= config.CURRENT_YEAR", "end_year > config.CURRENT_YEAR"),
    ("Verschiebung der Margin mit falschem Vorzeichen", "float(nm.median() - bm.median())", "float(bm.median() - nm.median())"),
    ("ohne letztes Jahr heisst ohne zwei Jahre", "end_year=end_year - 1)", "end_year=end_year - 2)"),
    ("Gewicht im Abgleich ohne Wirkung", "p1_kw, p2_kw, alpha=a,", "p1_kw, p2_kw, alpha=baseline_alpha,"),
]
SAETZE = {"phasenwahl": ("phasenschalter/phasenwahl.py", "phasenschalter/test_phasenwahl.py", PHASENWAHL),
          "sensitivitaet": ("step05_sensitivity.py", "test_sensitivitaet.py", SENSITIVITAET)}


def probe(satz, name, alt, neu):
    modul, test, _ = SAETZE[satz]
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        shutil.copytree(V27 / "phasenschalter", d / "phasenschalter", ignore=shutil.ignore_patterns("__pycache__"))
        for f in V27.glob("*.py"):
            shutil.copy2(f, d / f.name)
        text = (d / modul).read_text(encoding="utf-8")
        if alt is not None:
            if alt not in text:
                return name, None, "Stelle nicht gefunden"
            (d / modul).write_text(text.replace(alt, neu, 1), encoding="utf-8")
        r = subprocess.run([sys.executable, "-I", "-B", str(d / test)], cwd=d, capture_output=True, text=True)
        z = [x for x in r.stdout.splitlines() if x.startswith("FEHLER")]
        return name, r.returncode != 0, (z[0][:110] if z else (r.stderr.strip().splitlines() or [""])[-1][:110])


def main():
    a = sys.argv[1:]
    n = int(a[a.index("--parallel") + 1]) if "--parallel" in a else 1
    saetze = [x for x in a if x in SAETZE] or list(SAETZE)
    schlecht = 0
    for satz in saetze:
        faelle = [("unveraendert", None, None)] + SAETZE[satz][2]
        with ThreadPoolExecutor(n) as pool:
            erg = list(pool.map(lambda f: probe(satz, *f), faelle))
        for name, gefunden, was in erg:
            print(f"{'nicht pruefbar' if gefunden is None else 'bemerkt' if gefunden else 'nicht bemerkt':14s} {name}" + (f" | {was}" if gefunden or gefunden is None else ""), flush=True)
        ganz, treffer = erg[0][1] is False, sum(bool(x[1]) for x in erg[1:])
        print(f"{satz}: {treffer} von {len(faelle) - 1} eingebauten Fehlern bemerkt; der unveraenderte Code besteht den Test: {'ja' if ganz else 'nein'}", flush=True)
        schlecht += (not ganz) + (treffer < len(faelle) - 1)
    return 1 if schlecht else 0


if __name__ == "__main__":
    sys.exit(main())
