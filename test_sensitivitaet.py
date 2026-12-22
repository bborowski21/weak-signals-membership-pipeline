#!/usr/bin/env python3
"""T1 zu den Sensitivitaetsanalysen der Pipeline V2.7 (step05_sensitivity.analysen): synthetisch, liest keine Daten des
Projekts. UMAP und HDBSCAN sind durch einfache, deterministische Platzhalter ersetzt (zufaellige Projektion, k-Means);
geprueft wird die Logik der Analysen, nicht die Verfahren selbst.

  S1  analysen() schreibt genau die Dateien der sechs Analysen, die Tabellen des rechten Rands und den Bericht; keine
      Datei der entfallenen Analysen (Parameter der Zugehoerigkeiten, Weglassen einzelner Indikatoren, Phasengrenzen).
  S2  Spalten und Zeilen jeder Tabelle; die Werte, die der Rechner vorgibt (Datenfelder, betroffene Indikatoren).
  S3  Zwischenspeicher der UMAP-Laeufe: jede Einstellung (n_neighbors, Startwert) wird einmal gerechnet, Einheitenbildung
      und Startwerte teilen sich die Laeufe; UMAP bekommt die Einstellungen aus config.
  S4  Geteilte Laeufe aendern kein Ergebnis: Startwerte und Einheitenbildung gleichen einer frischen Rechnung.
  S5  Eine Variante ohne eine einzige Einheit: eine Zeile mit 0 Topics, Rangkorrelationen leer, rechner.neu() nicht gerufen.
  S6  nur: nur die gewaehlten Analysen, der Bericht nur mit ihren Abschnitten, ohne UMAP.
  S7  Unbekannte Analysen und Raster brechen mit Meldung ab.
  S8  Bericht: Kopf, Name der Indikatoren, Abschnitte in fester Reihenfolge, kein Geviertstrich.
  S9  Ohne Angabe im Rechner nennt die Latenz die Plaetze mit Zitationen der 18 Fassungen (DI4, IP2).
  S10 Rechter Rand: nur die Wachstumsspalte des Rechners wird ersetzt, (g + 0,5) / 1,5 auf [0, 1] gekappt.
  S11 Prior der Review-Abwesenheit: nur die Review-Spalte des Rechners wird ersetzt, durch review_absence(alpha).
  S12 analysen() greift nur auf die dokumentierte Schnittstelle des Rechners zu; Rechner18 stellt sie bereit.
  S13 wiederfinden(): gleiche Zuordnung, umbenannte Topics, geteilte und verlorene Topics, nur Rauschen; ARI ohne Rauschen wie
      scikit-learn auf der Teilmenge; das Rauschen hebt den bisherigen ARI, den neuen nicht.
  S14 Neue Rechenregeln: Raster 30, 40, 50; Kontrollen gekennzeichnet (Einstellung des Laufs, Startwert 42); neue Spalten nur
      am Ende, die bisherigen Werte unveraendert; Erklaerung im Bericht.
  S15 Neue Rechenregeln: Zitationsindikatoren ohne das laufende Jahr einzeln und zusammen ersetzt, Tabelle je Topic, Wechsel
      der staerksten Konfiguration; endet die Phase vor dem laufenden Jahr, bleibt es bei der Zaehlung.
  S16 Wiederkehr der Topics: laeuft nur auf Wunsch; Zahlen je Topic und je Startwert wie eine zweite, unabhaengige Rechnung;
      gleiche Zuordnung mit gleichen Zugehoerigkeiten ergibt lauter Treffer; ein Startwert ohne Topics zaehlt als keiner.

Aufruf (im Pipelineordner, braucht numpy, pandas, scipy, scikit-learn):  python3 -I -B test_sensitivitaet.py
"""
import ast
import contextlib
import io
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []
KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]
SCHNITTSTELLE = {"df", "labels", "emb", "basis", "indikatoren", "zugehoerigkeiten", "neu", "review_absence",
                 "feld_alternativen", "ohne_laufendes_jahr", "spalte_review", "spalte_wachstum", "latenz_betroffen", "name"}


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


# ---------------------------------------------------------------- Platzhalter fuer UMAP und HDBSCAN

UMAP_AUFRUFE = []


class _Umap:
    def __init__(self, n_components, n_neighbors, min_dist, metric, random_state):
        self.k = dict(n_components=n_components, n_neighbors=n_neighbors, min_dist=min_dist, metric=metric,
                      random_state=random_state)

    def fit_transform(self, X):
        UMAP_AUFRUFE.append(self.k)
        rng = np.random.default_rng(1000 * int(self.k["random_state"]) + int(self.k["n_neighbors"]))
        X = np.asarray(X, float)
        return X @ rng.normal(size=(X.shape[1], int(self.k["n_components"])))


class _Hdbscan:
    def __init__(self, min_cluster_size, min_samples, cluster_selection_method):
        self.mcs, self.ms = int(min_cluster_size), int(min_samples)

    def fit_predict(self, R):
        from sklearn.cluster import KMeans
        n = len(R)
        if self.mcs >= 10 ** 6:                          # Variante ohne Einheiten
            return np.full(n, -1)
        k = max(2, min(20, n // (2 * self.mcs)))
        lab = KMeans(n_clusters=k, n_init=3, random_state=self.ms).fit_predict(R)
        d = np.linalg.norm(R - R.mean(axis=0), axis=1)
        lab[d > np.quantile(d, 0.92)] = -1               # die aeussersten Punkte als Rauschen
        return lab


def platzhalter_einsetzen():
    sys.modules["umap"] = types.SimpleNamespace(UMAP=_Umap)
    sys.modules["hdbscan"] = types.SimpleNamespace(HDBSCAN=_Hdbscan)


# ---------------------------------------------------------------- synthetischer Rechner

class Rechner:
    """Synthetischer Rechner mit der Schnittstelle, die analysen() braucht (wie phasenschalter/rechner18.py)."""
    name = "Testrechner (synthetisch)"
    spalte_review, spalte_wachstum = "RX", "WX"        # bewusst andere Namen als in Rechner18
    latenz_betroffen = "X1, X2"

    def __init__(self, seed=7, n=480, k=10):
        rng = np.random.default_rng(seed)
        jahre = np.arange(2016, 2026)
        gewicht = np.r_[np.linspace(1, 3, 9), 0.4]       # das Endjahr nur teilweise erfasst
        self.df = pd.DataFrame({"Year": rng.choice(jahre, size=n, p=gewicht / gewicht.sum())})
        mitte = rng.normal(scale=4, size=(k, 12))
        self.labels = rng.integers(0, k, size=n)
        self.labels[rng.random(n) < 0.08] = -1
        self.emb = mitte[np.maximum(self.labels, 0)] + rng.normal(size=(n, 12))
        t = pd.Index(range(k), name="topic")
        self._ind = pd.DataFrame(rng.random((k, 6)), index=t, columns=["RX", "WX", "EO1", "EO2", "PE1", "DI4"])
        self.aufrufe = {"zugehoerigkeiten": [], "neu": 0, "review_absence": [], "feld_alternativen": 0, "ohne": []}

    @staticmethod
    def _memb(ind):
        z = (ind - ind.mean()) / ind.std(ddof=0).replace(0, 1)
        w = np.arange(1, z.shape[1] * 4 + 1, dtype=float).reshape(z.shape[1], 4) % 5 - 2
        s = z.to_numpy() @ w
        e = np.exp(s - s.max(axis=1, keepdims=True))
        m = pd.DataFrame(e / e.sum(axis=1, keepdims=True), index=ind.index, columns=KONFIG)
        o = np.sort(m.to_numpy(), axis=1)
        m["margin"] = o[:, -1] - o[:, -2]
        return m

    def indikatoren(self):
        return self._ind.copy()

    def basis(self):
        return self._memb(self._ind)

    def zugehoerigkeiten(self, ind):
        self.aufrufe["zugehoerigkeiten"].append(ind.copy())
        return self._memb(ind)

    def neu(self, labels, reduziert):
        self.aufrufe["neu"] += 1
        t = sorted(set(labels[labels >= 0]))
        x = pd.DataFrame({f"c{j}": [reduziert[labels == u, j].mean() for u in t] for j in range(4)},
                         index=pd.Index(t, name="topic"))
        x["n"] = [int((labels == u).sum()) for u in t]
        return self._memb(x)

    def review_absence(self, alpha):
        self.aufrufe["review_absence"].append(alpha)
        t = list(self._ind.index)
        n = np.array([(self.labels == u).sum() for u in t], float)
        return pd.Series((n % 7 + alpha) / (n + alpha), index=t)

    def feld_alternativen(self):
        self.aufrufe["feld_alternativen"] += 1
        return pd.DataFrame([{"indikator": "EO2", "standard": "WoS Categories", "alternative": "Research Areas",
                              "spearman_rho": 0.91, "n_topics": 10},
                             {"indikator": "IP3", "standard": "Keywords Plus", "alternative": "Author Keywords",
                              "spearman_rho": 0.83, "n_topics": 10}])


    def ohne_laufendes_jahr(self, jahr):
        self.aufrufe["ohne"].append(jahr)
        ohne = int((self.df["Year"] >= jahr).sum())
        if not ohne:
            return None
        x = self._ind.copy()
        x["DI4"], x["PE1"] = 1 - x["DI4"], x["PE1"] + 0.01 * np.arange(len(x))
        return {"indikatoren": x, "plaetze": ["DI4", "PE1"], "ersetzt": {"DI4": 2, "PE1": 1}, "publikationen": len(self.df),
                "ohne": ohne}


class Protokoll:
    """Haelt einen Rechner und merkt sich, auf welche Namen zugegriffen wird."""

    def __init__(self, r):
        object.__setattr__(self, "_r", r)
        object.__setattr__(self, "namen", set())

    def __getattr__(self, name):
        self.namen.add(name)
        return getattr(self._r, name)


def tabelle(pfad):
    return pd.read_csv(pfad)


def still(fn, *a, **k):
    """Ruft fn ohne die Fortschrittsmeldungen der Analysen auf (Abbrueche kommen durch)."""
    with contextlib.redirect_stdout(io.StringIO()):
        return fn(*a, **k)


def teil_neue_regeln(tmp, config, s5):
    """S13 bis S15: die Werte aus phasen.NEUE_RECHENREGELN fuer die Sensitivitaet, danach wieder die Voreinstellung."""
    from sklearn.metrics import adjusted_rand_score
    w = s5.wiederfinden
    a = np.array([0] * 10 + [1] * 10 + [2] * 10 + [-1] * 10)
    g = w(a, a, True)
    ok(g == {"control": "yes", "share_assigned_both": 1.0, "ari_assigned": 1.0, "n_topics_unmatched": 0,
             "share_topics_recovered": 1.0, "median_jaccard": 1.0}, f"S13 gleiche Zuordnung: alles wiedergefunden ({g})")
    b = np.where(a >= 0, a + 7, -1)
    ok({**w(a, b, False), "control": "yes"} == g, "S13 umbenannte Topics: dasselbe Ergebnis")
    b = a.copy()
    b[10:15], b[20:30] = 5, -1                               # Topic 1 zerfaellt in zwei Haelften, Topic 2 loest sich auf
    g = w(a, b, False)
    ok(g["control"] == "no" and abs(g["share_assigned_both"] - 20 / 30) < 1e-12 and g["n_topics_unmatched"] == 1
       and abs(g["share_topics_recovered"] - 1 / 3) < 1e-12 and g["median_jaccard"] == 0.5
       and g["ari_assigned"] == adjusted_rand_score(a[:20], b[:20]),
       f"S13 ein Topic geteilt, eines aufgeloest: Anteile, Ueberlappung und ARI ohne Rauschen stimmen ({g})")
    g = w(a, np.full(len(a), -1), False)
    ok(g["share_assigned_both"] == 0 and np.isnan(g["ari_assigned"]) and g["n_topics_unmatched"] == 3
       and g["share_topics_recovered"] == 0 and g["median_jaccard"] == 0, "S13 nur Rauschen: nichts wiedergefunden, ARI leer")
    rng = np.random.default_rng(3)
    a = np.full(4000, -1)
    a[:300] = np.repeat(np.arange(10), 30)
    b = a.copy()
    b[:300] = rng.permutation(a[:300])                       # dieselben Publikationen, voellig anders auf die Topics verteilt
    alt, g = adjusted_rand_score(a, b), w(a, b, False)
    ok(alt > 0.9 and abs(g["ari_assigned"]) < 0.05 and g["share_topics_recovered"] == 0 and g["share_assigned_both"] == 1,
       f"S13 kein Topic kehrt wieder: bisheriger ARI {alt:.2f}, ohne Rauschen {g['ari_assigned']:.2f}")

    import ast as _ast
    baum = _ast.parse((HIER / "phasenschalter" / "phasen.py").read_text(encoding="utf-8"))
    regeln = next(_ast.literal_eval(k.value) for k in baum.body
                  if isinstance(k, _ast.Assign) and getattr(k.targets[0], "id", None) == "NEUE_RECHENREGELN")
    neu = {k: regeln[k] for k in ("SENSITIVITY_MIN_TOPIC_SIZE_GRID", "SENSITIVITAET_WIEDERFINDEN", "ZITATIONEN_OHNE_LAUFENDES_JAHR")}
    vorher = {k: getattr(config, k) for k in (*neu, "CURRENT_YEAR")}
    bisher = still(s5.analysen, Rechner(seed=5, n=900, k=9), tmp / "bisher", nur=["einheiten", "startwerte"], melde=lambda *_: None)
    raster_alt = s5.SENSITIVITY_MIN_TOPIC_SIZE_GRID
    try:
        for k, v in neu.items():
            setattr(config, k, v)
        s5.SENSITIVITY_MIN_TOPIC_SIZE_GRID = config.SENSITIVITY_MIN_TOPIC_SIZE_GRID      # im Lauf beim Import gebunden
        r = Rechner(seed=5, n=900, k=9)
        res = still(s5.analysen, r, tmp / "neu", nur=["einheiten", "startwerte"], melde=lambda *_: None)
        h, sd = res["parameter_hparam"], res["seeds"]
        neu_sp = ["control", "share_assigned_both", "ari_assigned", "n_topics_unmatched", "share_topics_recovered", "median_jaccard"]
        ok(h.loc[h["param"] == "bertopic_min_topic_size", "value"].tolist() == [30, 40, 50]
           and set(map(tuple, h.loc[h["control"] == "yes", ["param", "value"]].to_numpy().tolist()))
           == {("hdbscan_min_cluster_size", 25), ("umap_n_neighbors", 15), ("hdbscan_min_samples", 8)}
           and sd.loc[sd["control"] == "yes", "seed"].tolist() == [42],
           "S14 Mindestgroesse 30, 40, 50; Kontrollen: min_cluster_size 25, n_neighbors 15, min_samples 8, Startwert 42")
        hb = bisher["parameter_hparam"]
        gleich = [p for p in ("hdbscan_min_cluster_size", "umap_n_neighbors", "hdbscan_min_samples")
                  if h.loc[h["param"] == p, list(hb.columns)].reset_index(drop=True).equals(hb[hb["param"] == p].reset_index(drop=True))]
        ok(list(h.columns) == list(hb.columns) + neu_sp and list(sd.columns) == list(bisher["seeds"].columns) + neu_sp
           and len(gleich) == 3 and sd[list(bisher["seeds"].columns)].equals(bisher["seeds"]),
           "S14 neue Spalten am Ende, die bisherigen Werte bleiben gleich")
        gross = pd.Series(r.labels[r.labels >= 0]).value_counts()
        z = h[(h["param"] == "bertopic_min_topic_size")].set_index("value")
        ok(all(int(z.loc[m, "n_topics"]) == int((gross >= m).sum()) and int(z.loc[m, "n_topics_unmatched"]) == int((gross < m).sum())
               for m in (30, 40, 50)), "S14 Mindestgroesse: verlorene Topics stehen als Topics ohne Gegenstueck da")
        text = (tmp / "neu" / "sensitivity_report.md").read_text(encoding="utf-8")
        alt_text = (tmp / "bisher" / "sensitivity_report.md").read_text(encoding="utf-8")
        ok(text.count("Zeilen mit control = yes") == 2 and "control" not in alt_text and "\u2014" not in text,
           "S14 Bericht erklaert die Spalten bei Einheitenbildung und Startwerten, der bisherige nennt sie nicht")

        # S15: das laufende Jahr ist 2025, das letzte Jahr des synthetischen Felds
        config.CURRENT_YEAR = 2025
        r = Rechner()
        res = still(s5.analysen, r, tmp / "latenz_neu", nur=["latenz"], melde=lambda *_: None)
        z, basis = res["latency_indicators"], r.basis()
        ohne = r.ohne_laufendes_jahr(2025)["indikatoren"]
        ok(z["indicators"].tolist() == ["DI4", "PE1", "DI4, PE1"] and z["excluded_year"].tolist() == [2025] * 3
           and z["n_replaced_by_median"].tolist() == [2, 1, 3] and z["n_excluded"].nunique() == 1
           and int(z.loc[0, "n_excluded"]) == int((r.df["Year"] == 2025).sum())
           and abs(z.loc[0, "rho_indicator"] + 1) < 1e-12 and np.isnan(z.loc[2, "rho_indicator"]),
           "S15 drei Zeilen: jeder Indikator einzeln ersetzt, dann beide; ausgelassene Publikationen und Rangkorrelation")
        wechsel = []
        for sp in (["DI4"], ["PE1"], ["DI4", "PE1"]):
            x = r.indikatoren()
            x[sp] = ohne[sp]
            wechsel.append(int((r._memb(x)[KONFIG].idxmax(axis=1) != basis[KONFIG].idxmax(axis=1)).sum()))
        je = pd.read_csv(tmp / "latenz_neu" / "sensitivity_latency_topics.csv", index_col="topic")
        ok(z["n_configuration_changed"].tolist() == wechsel and int(je["changed"].sum()) == wechsel[2] and wechsel[2] > 0
           and np.allclose(je["DI4_without"], ohne["DI4"]) and np.allclose(je["PE1"], r.indikatoren()["PE1"])
           and list(je.columns) == ["DI4", "DI4_without", "PE1", "PE1_without", "argmax_baseline", "argmax_without", "changed",
                                    "margin", "margin_without"],
           f"S15 Wechsel der staerksten Konfiguration nachgerechnet ({wechsel}), Tabelle je Topic mit beiden Fassungen")
        text = (tmp / "latenz_neu" / "sensitivity_report.md").read_text(encoding="utf-8")
        note = pd.read_csv(tmp / "latenz_neu" / "sensitivity_latency.csv").loc[0, "note"]
        ok("### Zitationsindikatoren ohne das laufende Jahr" in text and "sensitivity_latency_indicators.csv" in note
           and note.startswith("Zaehlung."), "S15 Bericht mit eigenem Abschnitt; die Zaehlung heisst Zaehlung und nennt die Tabellen")
        config.CURRENT_YEAR = 2026
        r = Rechner()
        res = still(s5.analysen, r, tmp / "latenz_ohne", nur=["latenz"], melde=lambda *_: None)
        ok(r.aufrufe["ohne"] == [2026] and "latency_indicators" not in res
           and {p.name for p in (tmp / "latenz_ohne").iterdir()} == {"sensitivity_latency.csv", "sensitivity_report.md"}
           and "nichts nachzurechnen" in res["latency"].loc[0, "note"], "S15 Phase endet vor dem laufenden Jahr: nur die Zaehlung")
    finally:
        for k, v in vorher.items():
            setattr(config, k, v)
        s5.SENSITIVITY_MIN_TOPIC_SIZE_GRID = raster_alt
    r = Rechner()
    still(s5.analysen, r, tmp / "latenz_bericht", nur=["latenz"], melde=lambda *_: None)
    ok(not r.aufrufe["ohne"] and "Master-Batch" in pd.read_csv(tmp / "latenz_bericht" / "sensitivity_latency.csv").loc[0, "note"],
       "S15 nach den Regeln des berichteten Laufs: keine Zusatzrechnung, Ausgabe wie bisher")


def teil_wiederkehr(tmp, config, s5):
    """S16: Wiederkehr der Topics."""
    alt = config.WIEDERKEHR_STARTWERTE
    ok(len(set(alt)) == 20 and not set(alt) & set(config.SENSITIVITY_SEEDS), "S16 zwanzig eigene Startwerte, keiner aus der Tabelle der Startwerte")
    r = Rechner(seed=11, n=1500, k=12)
    n0 = len(UMAP_AUFRUFE)
    res = still(s5.analysen, r, tmp / "wiederkehr", nur=["wiederkehr"], melde=lambda *_: None)
    ok({p.name for p in (tmp / "wiederkehr").iterdir()} == {"sensitivity_topic_recurrence.csv", "sensitivity_topic_recurrence_runs.csv", "sensitivity_report.md"}
       and list(res) == ["recurrence"] and r.aufrufe["neu"] == 20
       and [u["random_state"] for u in UMAP_AUFRUFE[n0:]] == alt and {u["n_neighbors"] for u in UMAP_AUFRUFE[n0:]} == {config.UMAP_N_NEIGHBORS},
       "S16 auf Wunsch: zwei Tabellen und Bericht, je Startwert ein UMAP-Lauf mit den Einstellungen des Laufs und alle Indikatoren neu")
    je, lf = (pd.read_csv(tmp / "wiederkehr" / f) for f in ("sensitivity_topic_recurrence.csv", "sensitivity_topic_recurrence_runs.csv"))
    # zweite Rechnung mit Mengen statt Matrizen
    q, a, art0 = Rechner(seed=11, n=1500, k=12), r.labels, r.basis()[KONFIG].idxmax(axis=1)
    treffer, gleich, best, formen = {t: 0 for t in art0.index}, {t: 0 for t in art0.index}, {t: [] for t in art0.index}, []
    for s in alt:
        red = still(s5.umap_reduktion, q.emb, config.UMAP_N_NEIGHBORS, s)
        b = _Hdbscan(config.HDBSCAN_MIN_CLUSTER_SIZE, config.HDBSCAN_MIN_SAMPLES, "eom").fit_predict(red)
        art = q.neu(b, red)[KONFIG].idxmax(axis=1)
        formen.append([float((art == c).mean()) for c in KONFIG])
        M = {u: set(np.where(b == u)[0]) for u in set(b[b >= 0].tolist())}
        for t in art0.index:
            A = set(np.where(a == t)[0])
            j, u = max((len(A & B) / len(A | B), u) for u, B in M.items())
            best[t].append(j)
            if j >= config.SENSITIVITAET_JACCARD_MIN:
                treffer[t] += 1
                gleich[t] += art[u] == art0[t]
    je = je.set_index("topic")
    ok(je["n_recovered"].to_dict() == treffer and je["n_same_configuration"].to_dict() == gleich and (je["n_runs"] == 20).all()
       and np.allclose(je["median_jaccard"], [np.median(best[t]) for t in je.index]) and np.allclose(je["min_jaccard"], [min(best[t]) for t in je.index])
       and (je[[f"n_{c}" for c in KONFIG]].sum(axis=1) == je["n_recovered"]).all() and je["configuration"].to_dict() == art0.to_dict()
       and 0 < sum(treffer.values()) < 20 * len(treffer), f"S16 je Topic wie die zweite Rechnung ({sum(treffer.values())} Treffer, {sum(gleich.values())} mit gleicher Konfiguration)")
    ok(np.allclose(lf[[f"share_{c}" for c in KONFIG]], formen) and np.allclose(lf["share_topics_recovered"] * len(treffer), (np.array([best[t] for t in je.index]) >= config.SENSITIVITAET_JACCARD_MIN).sum(axis=0))
       and "control" not in lf and lf["seed"].tolist() == alt, "S16 je Startwert: Anteile der Konfigurationen und der wieder entstandenen Topics stimmen")

    class Gleich(Rechner):                                    # jede Clusterung gibt den Lauf wieder
        def neu(self, labels, reduziert):
            self.aufrufe["neu"] += 1
            return self.basis()
    r, echt = Gleich(seed=11), sys.modules["hdbscan"].HDBSCAN
    zaehler = []

    class Fest:
        def __init__(self, **k): pass

        def fit_predict(self, R):
            zaehler.append(1)
            return np.full(len(R), -1) if len(zaehler) == 3 else r.labels.copy()
    sys.modules["hdbscan"].HDBSCAN = Fest
    try:
        je, lf = still(s5.wiederkehr, r, [1, 2, 3, 4], lambda *_: None)
    finally:
        sys.modules["hdbscan"].HDBSCAN = echt
    ok((je["n_recovered"] == 3).all() and (je["n_same_configuration"] == 3).all() and (je["min_jaccard"] == 0).all() and (je["median_jaccard"] == 1).all()
       and lf["n_topics"].tolist() == [10, 10, 0, 10] and lf["share_topics_recovered"].tolist() == [1, 1, 0, 1] and r.aufrufe["neu"] == 3
       and np.isnan(lf.loc[2, "share_m_ws"]) and lf.loc[0, "share_recovered_same_configuration"] == 1,
       "S16 gleiche Zuordnung: drei von drei; der Startwert ohne Topics zaehlt als nicht wieder entstanden und ruft rechner.neu() nicht")
    r = Rechner()
    still(s5.analysen, r, tmp / "wk_klein", nur=["wiederkehr"], raster="klein", melde=lambda *_: None)
    text = (tmp / "wk_klein" / "sensitivity_report.md").read_text(encoding="utf-8")
    ok(r.aufrufe["neu"] == 2 and "## Wiederkehr der Topics" in text and "\u2014" not in text and "Zeilen mit control" not in text, "S16 kleines Raster: zwei Startwerte; Bericht mit eigenem Abschnitt")


def main():
    platzhalter_einsetzen()
    import config
    import step05_sensitivity as s5

    ERWARTET = {"sensitivity_parameter_alpha.csv", "sensitivity_parameter_hparam.csv", "sensitivity_fields.csv",
                "sensitivity_seeds.csv", "sensitivity_latency.csv", "sensitivity_growth_rightedge.csv",
                "growth_rate_comparison.csv", "wp1_membership_stability.csv", "sensitivity_report.md"}
    ENTFALLEN = {"sensitivity_membership_kl.csv", "sensitivity_ablation.csv", "sensitivity_phase.csv"}
    RHO = [f"rho_{c}" for c in KONFIG] + ["rho_mean", "rho_min"]

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)

        # S1, S2, S3: kleines Raster, alle Analysen
        r = Rechner()
        UMAP_AUFRUFE.clear()
        res = still(s5.analysen, r, tmp / "klein", raster="klein", melde=lambda *_: None)
        dateien = {p.name for p in (tmp / "klein").iterdir()}
        ok(dateien == ERWARTET, f"S1 kleines Raster: {len(dateien)} Dateien, genau die der sechs Analysen und der Bericht")
        ok(not (dateien & ENTFALLEN), "S1 keine Datei der entfallenen Analysen")
        ok(set(res) == {"parameter_alpha", "parameter_hparam", "fields", "seeds", "latency", "growth_rightedge"},
           "S1 Rueckgabe: sechs Ergebnisse")

        g = s5.RASTER_KLEIN
        a = tabelle(tmp / "klein" / "sensitivity_parameter_alpha.csv")
        ok(list(a.columns) == ["param", "value"] + RHO + ["n_common", "delta_median_margin", "delta_share_unklar",
                                                         "rho_margin", "spearman_rho_ep3", "spearman_pvalue_ep3"]
           and a["value"].tolist() == g["alpha"], "S2 Prior: Spalten, eine Zeile je alpha des kleinen Rasters")
        h = tabelle(tmp / "klein" / "sensitivity_parameter_hparam.csv")
        ok(h["param"].tolist() == ["hdbscan_min_cluster_size", "bertopic_min_topic_size", "umap_n_neighbors",
                                   "hdbscan_min_samples"]
           and h["value"].tolist() == g["min_cluster"] + g["min_topic"] + g["n_neighbors"] + g["min_samples"]
           and list(h.columns) == ["param", "value", "n_topics", "n_noise"] + RHO + ["n_matched_pairs"],
           "S2 Einheitenbildung: vier Zeilen in fester Reihenfolge, Spalten")
        f = tabelle(tmp / "klein" / "sensitivity_fields.csv")
        ok(f.equals(r.feld_alternativen()), "S2 Datenfelder: die Tabelle des Rechners unveraendert")
        sd = tabelle(tmp / "klein" / "sensitivity_seeds.csv")
        ok(list(sd.columns) == ["seed", "ari", "v_measure", "n_topics", "n_noise"] and sd["seed"].tolist() == g["seeds"],
           "S2 Startwerte: Spalten, eine Zeile je Startwert")
        la = tabelle(tmp / "klein" / "sensitivity_latency.csv")
        ok(la.loc[0, "affected_indicators"] == "X1, X2" and int(la.loc[0, "n_total"]) == len(r.df)
           and int(la.loc[0, "max_year"]) == 2025, "S2 Latenz: betroffene Indikatoren aus dem Rechner, Umfang, Endjahr")
        gr = tabelle(tmp / "klein" / "sensitivity_growth_rightedge.csv")
        ok(len(gr) == 1 and int(gr.loc[0, "end_year"]) == 2025 and gr.loc[0, "partial_end_year"] == "ja"
           and int(gr.loc[0, "n_topics"]) == len(r.indikatoren())
           and gr.loc[0, "decision"] in ("CAGR beibehalten", "Half-Split-Fallback"),
           "S2 Rechter Rand: eine Zeile, Endjahr als Teiljahr erkannt, alle Topics, Entscheidung nach der Regel")
        wp = pd.read_csv(tmp / "klein" / "wp1_membership_stability.csv", index_col=0)
        ok(list(wp.columns) == ["argmax_baseline", "argmax_detrend", "changed"] and len(wp) == len(r.indikatoren()),
           "S2 Stabilitaet der staerksten Konfiguration: Spalten, ein Eintrag je Topic")

        schluessel = [(k["n_neighbors"], k["random_state"]) for k in UMAP_AUFRUFE]
        erwartet = {(config.UMAP_N_NEIGHBORS, 42)} | {(nn, 42) for nn in g["n_neighbors"]} | \
                   {(config.UMAP_N_NEIGHBORS, sd_) for sd_ in g["seeds"]}
        ok(len(schluessel) == len(set(schluessel)) == len(erwartet) and set(schluessel) == erwartet,
           f"S3 kleines Raster: {len(schluessel)} UMAP-Laeufe statt "
           f"{len(g['min_cluster']) + len(g['min_topic']) + len(g['n_neighbors']) + len(g['min_samples']) + len(g['seeds'])}")
        ok(all(k["n_components"] == config.UMAP_N_COMPONENTS and k["min_dist"] == config.UMAP_MIN_DIST
               and k["metric"] == config.UMAP_METRIC for k in UMAP_AUFRUFE), "S3 UMAP mit den Einstellungen aus config")

        # S3, S4: volles Raster aus config, geteilte Laeufe gegen frische Rechnung
        r2 = Rechner(seed=11, n=360, k=8)
        UMAP_AUFRUFE.clear()
        res2 = still(s5.analysen, r2, tmp / "voll", raster="voll", melde=lambda *_: None)
        schluessel = [(k["n_neighbors"], k["random_state"]) for k in UMAP_AUFRUFE]
        erwartet = {(config.UMAP_N_NEIGHBORS, 42)} | {(nn, 42) for nn in config.SENSITIVITY_N_NEIGHBORS_GRID} | \
                   {(config.UMAP_N_NEIGHBORS, sd_) for sd_ in config.SENSITIVITY_SEEDS}
        zeilen = (len(config.SENSITIVITY_MIN_CLUSTER_GRID) + len(config.SENSITIVITY_MIN_TOPIC_SIZE_GRID)
                  + len(config.SENSITIVITY_N_NEIGHBORS_GRID) + len(config.SENSITIVITY_MIN_SAMPLES_GRID))
        ok(len(schluessel) == len(set(schluessel)) and set(schluessel) == erwartet
           and len(res2["parameter_hparam"]) == zeilen and len(res2["seeds"]) == len(config.SENSITIVITY_SEEDS),
           f"S3 volles Raster: {len(schluessel)} UMAP-Laeufe fuer {zeilen} Varianten der Einheitenbildung und "
           f"{len(config.SENSITIVITY_SEEDS)} Startwerte")
        frisch_s = still(s5.random_seed_stability, r2.emb, r2.labels, seeds=config.SENSITIVITY_SEEDS, reduktionen=None)
        frisch_h = still(s5.bertopic_hyperparameter_sensitivity, Rechner(seed=11, n=360, k=8), reduktionen=None)
        ok(frisch_s.equals(res2["seeds"]) and frisch_h.equals(res2["parameter_hparam"]),
           "S4 geteilte UMAP-Laeufe: Startwerte und Einheitenbildung gleichen einer frischen Rechnung")

        # S5: Variante ohne Einheiten
        r3 = Rechner()
        leer = still(s5.bertopic_hyperparameter_sensitivity, r3, min_cluster_grid=[10 ** 6], min_samples_grid=[],
                                                      min_topic_size_grid=[], n_neighbors_grid=[])
        ok(len(leer) == 1 and int(leer.loc[0, "n_topics"]) == 0 and int(leer.loc[0, "n_noise"]) == len(r3.labels)
           and leer[RHO].isna().all(axis=None) and int(leer.loc[0, "n_matched_pairs"]) == 0 and r3.aufrufe["neu"] == 0,
           "S5 ohne Einheiten: 0 Topics, Rangkorrelationen leer, rechner.neu() nicht gerufen")

        # S6: Auswahl
        r4 = Rechner()
        UMAP_AUFRUFE.clear()
        still(s5.analysen, r4, tmp / "nur", nur=["alpha", "latenz"], melde=lambda *_: None)
        bericht = (tmp / "nur" / "sensitivity_report.md").read_text(encoding="utf-8")
        ok({p.name for p in (tmp / "nur").iterdir()} == {"sensitivity_parameter_alpha.csv", "sensitivity_latency.csv",
                                                         "sensitivity_report.md"}
           and not UMAP_AUFRUFE and r4.aufrufe["feld_alternativen"] == 0,
           "S6 nur alpha und latenz: zwei Tabellen und der Bericht, kein UMAP, keine Datenfelder")
        ok(bericht.count("\n## ") == 2 and "## Prior der Review-Abwesenheit" in bericht
           and "## Indexierungslatenz" in bericht, "S6 Bericht nur mit den gewaehlten Abschnitten")

        # S7: Abbrueche
        for nur, raster, wort in ((["ablation"], None, "Unbekannte Analyse: ablation"),
                                  (None, "gross", "raster ist voll oder klein")):
            try:
                still(s5.analysen, Rechner(), tmp / "abbruch", nur=nur, raster=raster, melde=lambda *_: None)
                meldung = None
            except SystemExit as ex:
                meldung = str(ex)
            ok(meldung is not None and wort in meldung, f"S7 Abbruch mit Meldung: {wort}")

        # S8: Bericht
        b = (tmp / "klein" / "sensitivity_report.md").read_text(encoding="utf-8")
        koepfe = [z for z in b.splitlines() if z.startswith("## ")]
        ok(b.startswith("# Sensitivitätsanalyse: Bericht (Pipeline V2.7)") and "Indikatoren: Testrechner (synthetisch)."
           in b and "Multiversum von Schritt 2" in b, "S8 Bericht: Kopf, Name der Indikatoren, Hinweis auf Schritt 2")
        ok(koepfe == ["## Prior der Review-Abwesenheit", "## Einstellungen der Einheitenbildung",
                      "## Alternative Datenfelder", "## Startwerte von UMAP", "## Indexierungslatenz",
                      "## Wachstum am rechten Rand"] and "\u2014" not in b,
           "S8 Bericht: sechs Abschnitte in fester Reihenfolge, kein Geviertstrich")

        # S9: Latenz ohne Angabe im Rechner
        class OhneLatenz(Rechner):
            latenz_betroffen = None
        still(s5.analysen, OhneLatenz(), tmp / "latenz", nur=["latenz"], melde=lambda *_: None)
        ok(tabelle(tmp / "latenz" / "sensitivity_latency.csv").loc[0, "affected_indicators"] == "DI4, IP2"
           == s5.LATENZ_BETROFFEN, "S9 ohne Angabe im Rechner: DI4, IP2")

        # S10: rechter Rand ersetzt nur die Wachstumsspalte
        r5 = Rechner()
        still(s5.analysen, r5, tmp / "rand", nur=["rechtsrand"], melde=lambda *_: None)
        neu_ind = r5.aufrufe["zugehoerigkeiten"][-1]
        cmp = pd.read_csv(tmp / "rand" / "growth_rate_comparison.csv", index_col=0)
        soll = np.clip((cmp["growth_rate_cagr_trim"] + 0.5) / 1.5, 0, 1).reindex(neu_ind.index)
        andere = [c for c in neu_ind.columns if c != "WX"]
        ok(neu_ind[andere].equals(r5.indikatoren()[andere]) and np.allclose(neu_ind["WX"], soll, atol=1e-6),
           "S10 rechter Rand: nur die Wachstumsspalte des Rechners ersetzt, (g + 0,5) / 1,5 auf [0, 1] gekappt")

        # S11: Prior ersetzt nur die Review-Spalte
        r6 = Rechner()
        still(s5.analysen, r6, tmp / "prior", nur=["alpha"], raster="klein", melde=lambda *_: None)
        neu_ind = r6.aufrufe["zugehoerigkeiten"][-1]
        andere = [c for c in neu_ind.columns if c != "RX"]
        ok(r6.aufrufe["review_absence"] == s5.RASTER_KLEIN["alpha"] and neu_ind[andere].equals(r6.indikatoren()[andere])
           and np.allclose(neu_ind["RX"], r6.review_absence(s5.RASTER_KLEIN["alpha"][0]).to_numpy()),
           "S11 Prior: nur die Review-Spalte des Rechners ersetzt, durch review_absence(alpha)")

        # S12: Schnittstelle
        p = Protokoll(Rechner())
        still(s5.analysen, p, tmp / "schnitt", raster="klein", melde=lambda *_: None)
        fremd = {n for n in p.namen if not n.startswith("_")} - SCHNITTSTELLE
        ok(not fremd, "S12 analysen() nutzt nur die Schnittstelle des Rechners"
           + (f" (dazu: {', '.join(sorted(fremd))})" if fremd else f" ({len(p.namen)} Namen)"))
        baum = ast.parse((HIER / "phasenschalter" / "rechner18.py").read_text(encoding="utf-8"))
        klasse = next(k for k in baum.body if isinstance(k, ast.ClassDef) and k.name == "Rechner18")
        namen = {f.name for f in klasse.body if isinstance(f, ast.FunctionDef)}
        for z in klasse.body:
            if isinstance(z, ast.Assign):
                for t in z.targets:
                    namen |= {e.id for e in (t.elts if isinstance(t, ast.Tuple) else [t]) if isinstance(e, ast.Name)}
        init = next(f for f in klasse.body if isinstance(f, ast.FunctionDef) and f.name == "__init__")
        for z in ast.walk(init):
            if isinstance(z, ast.Attribute) and isinstance(z.ctx, ast.Store) and getattr(z.value, "id", "") == "self":
                namen.add(z.attr)
        ok(SCHNITTSTELLE <= namen, "S12 Rechner18 stellt die Schnittstelle bereit"
           + (f" (es fehlen {', '.join(sorted(SCHNITTSTELLE - namen))})" if not SCHNITTSTELLE <= namen else ""))

        teil_neue_regeln(tmp, config, s5)
        teil_wiederkehr(tmp, config, s5)

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"T1 Sensitivitaet: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
