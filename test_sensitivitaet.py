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
  S17 Prior der Review-Abwesenheit, wenn der Rechner die gueltigen Plaetze nennt (Pruefbericht Nr. 46): Spalte indicator_valid;
      zaehlt der Indikator nicht, bleiben die Korrelationen der Zugehoerigkeiten leer, der Bericht sagt es; ohne die Angabe
      des Rechners bleibt die Tabelle, wie sie war.
  S18 Halbierung (Rechnung R3): nur auf Wunsch; Teilungen wie K2 der Entwicklung (Startwert 1000 plus Nummer, Publikationen
      ohne Topic in beiden Haelften); Rangkorrelationen und Spearman-Brown wie eine zweite Rechnung; Einstufung nach den
      Baendern, unter 30 Topics keine; scheitert der Selbsttest des Rechners, wird nichts gerechnet.
  S19 DS2 ueber das ganze Feld (Rechnung R3): nur auf Wunsch; Kennzahlen aus den Werten des Rechners; erste Phase ohne Rechnung.
  S20 Kennwerte fuer die Uebergaenge (Rechnung R2): nur auf Wunsch; je Startwert und fuer den Lauf eine Datei mit Topics,
      Konfiguration, Begriffen und Zentroiden; ein Startwert ohne Topics schreibt keine.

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
                 "feld_alternativen", "ohne_laufendes_jahr", "spalte_review", "spalte_wachstum", "latenz_betroffen", "name",
                 # freiwillig oder nur fuer Analysen auf Wunsch (23.12.2026)
                 "gueltige_plaetze", "teilwerte", "teilwerte_selbsttest", "ds2_feldweit", "abgleichswerte",
                 "abgleichswerte_selbsttest"}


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


class RechnerMitPlaetzen(Rechner):
    """Wie Rechner, nennt aber die gueltigen Plaetze (wie Rechner18)."""

    def __init__(self, gueltig, **k):
        super().__init__(**k)
        self._gueltig = list(gueltig)

    def gueltige_plaetze(self):
        return list(self._gueltig)


class RechnerAufWunsch(Rechner):
    """Rechner mit den Methoden fuer die Analysen auf Wunsch. teilwerte: Anteil und Trend eines Topics aus den Dokumenten
    des Teils, mit einstellbarem Rauschen je Aufruf; ds2_feldweit und abgleichswerte mit festen, nachrechenbaren Werten."""

    def __init__(self, rauschen=0.0, selbsttest=True, phase_eins=False, begriffe_gleich=True, **k):
        super().__init__(**k)
        self._rauschen, self._selbsttest, self._phase_eins = rauschen, selbsttest, phase_eins
        self._begriffe_gleich = begriffe_gleich
        self.teile, self.abgleiche = [], []
        self._rng = np.random.default_rng(99)

    def teilwerte(self, keep):
        keep = np.sort(np.asarray(keep))
        self.teile.append(keep)
        lab, jahr = self.labels[keep], self.df["Year"].to_numpy()[keep]
        t = sorted(set(self.labels[self.labels >= 0].tolist()))
        pe1 = [float((lab == u).sum() / len(keep)) for u in t]
        ip1 = [float(jahr[lab == u].mean() - jahr.mean()) if (lab == u).any() else np.nan for u in t]
        x = pd.DataFrame({"PE1": pe1, "IP1": ip1}, index=pd.Index(t, name="topic"))
        if self._rauschen:
            x["IP1"] = x["IP1"] + self._rng.normal(scale=self._rauschen, size=len(x))
        return x

    def teilwerte_selbsttest(self):
        return {"max_abweichung": 0.0 if self._selbsttest else 0.5, "bestanden": self._selbsttest}

    def ds2_feldweit(self):
        if self._phase_eins:
            return None
        t = list(self._ind.index)
        a = pd.Series(np.linspace(-0.2, 0.3, len(t)) ** 3, index=pd.Index(t, name="topic"))   # nicht linear in den Raengen
        b = a.copy()
        b.iloc[[0, 1]] = b.iloc[[1, 0]].to_numpy()               # zwei Topics tauschen den Rang
        b.iloc[-1] = np.nan
        ind = self._ind.copy()
        ind["EO1"] = ind["EO1"].to_numpy()[::-1]                 # andere Zugehoerigkeiten mit der Fassung ueber das Feld
        return {"phase_werte": a, "feld_werte": b, "zugehoerigkeiten": self._memb(ind), "fruehere_phasen": [1, 2],
                "dokumente_frueher": {"1": 100, "2": 250}, "phrasen_im_vokabular": 4000, "phrasen_mit_frueherem_jahr": 900,
                "neu_eintraege": 800, "neu_eintraege_im_feld_aelter": 300, "ersetzt": 1, "streuung_feld": float(b.std()),
                "ds2_zaehlt_im_lauf": True}

    def abgleichswerte(self, labels):
        labels = np.asarray(labels)
        self.abgleiche.append(labels.copy())
        t = sorted(set(labels[labels >= 0].tolist()))
        return {"topics": np.asarray(t, dtype=np.int64), "begriffe": [[f"wort{u}_{i}" for i in range(3 + u % 4)] for u in t],
                "zentroide": np.vstack([self.emb[labels == u].mean(axis=0) for u in t]) if t else np.zeros((0, self.emb.shape[1])),
                "n": np.asarray([int((labels == u).sum()) for u in t], dtype=np.int64)}

    def abgleichswerte_selbsttest(self):
        if self._begriffe_gleich:
            return {"bestanden": True, "topics": 10, "topics_abweichend": 0, "topics_mit_anderen_begriffen": 0, "erste_abweichende": []}
        return {"bestanden": False, "topics": 10, "topics_abweichend": 3, "topics_mit_anderen_begriffen": 2, "erste_abweichende": [0, 4, 7]}


def teil_auf_wunsch(tmp, config, s5):
    """S17 bis S20: Prior mit gueltigen Plaetzen und die Analysen auf Wunsch der Rechnungen R2 und R3."""
    from scipy.stats import spearmanr
    RHO = [f"rho_{c}" for c in KONFIG] + ["rho_mean", "rho_min"]
    # S17
    r0 = Rechner()
    still(s5.analysen, r0, tmp / "p0", nur=["alpha"], melde=lambda *_: None)
    a0 = pd.read_csv(tmp / "p0" / "sensitivity_parameter_alpha.csv")
    rj = RechnerMitPlaetzen(["RX", "WX", "EO1", "EO2", "PE1", "DI4"])
    still(s5.analysen, rj, tmp / "pj", nur=["alpha"], melde=lambda *_: None)
    aj = pd.read_csv(tmp / "pj" / "sensitivity_parameter_alpha.csv", keep_default_na=False, na_values=[""])
    ok("indicator_valid" not in a0.columns and list(aj.columns) == list(a0.columns) + ["indicator_valid", "sd_with_this_alpha", "note"]
       and aj[list(a0.columns)].equals(a0) and (aj["indicator_valid"] == "yes").all() and aj["note"].isna().all(),
       "S17 Rechner nennt gueltige Plaetze und der Indikator zaehlt: drei Spalten am Ende, die bisherigen Werte unveraendert")
    ok(np.allclose(aj["sd_with_this_alpha"], [rj.review_absence(a).std() for a in config.SENSITIVITY_ALPHA_GRID]), "S17 Streuung des Indikators je Prior")
    rn = RechnerMitPlaetzen(["WX", "EO1", "EO2", "PE1", "DI4"])
    still(s5.analysen, rn, tmp / "pn", nur=["alpha"], melde=lambda *_: None)
    an = pd.read_csv(tmp / "pn" / "sensitivity_parameter_alpha.csv")
    form = [c for c in a0.columns if c in RHO or "margin" in c.lower() or "shift" in c.lower() or "argmax" in c.lower()]
    ok((an["indicator_valid"] == "no").all() and an[RHO].isna().all().all() and an[[c for c in form if c not in RHO]].isna().all().all()
       and np.allclose(an["spearman_rho_ep3"], a0["spearman_rho_ep3"]) and an["note"].str.contains("RX does not count").all()
       and len(rn.aufrufe["review_absence"]) == len(config.SENSITIVITY_ALPHA_GRID),
       f"S17 der Indikator zaehlt nicht: Korrelationen der Zugehoerigkeiten und Verschiebungen leer ({len(form)} Spalten), der Indikator selbst bleibt")
    text_n = (tmp / "pn" / "sensitivity_report.md").read_text(encoding="utf-8")
    text_j = (tmp / "pj" / "sensitivity_report.md").read_text(encoding="utf-8")
    ok("zählt in dieser Phase nicht" in text_n and "Gültige Plätze der Phase" in text_n and "WX, EO1, EO2, PE1, DI4" in text_n
       and "zählt in dieser Phase nicht" not in text_j and "Gültige Plätze der Phase" in text_j
       and "Gültige Plätze" not in (tmp / "p0" / "sensitivity_report.md").read_text(encoding="utf-8"), "S17 Bericht: gueltige Plaetze am Anfang, Hinweis nur, wo der Indikator nicht zaehlt")

    # S18 Halbierung
    r = RechnerAufWunsch(seed=5, n=3000, k=40)
    res = still(s5.analysen, r, tmp / "halb", nur=["halbierung"], melde=lambda *_: None)
    ok({p.name for p in (tmp / "halb").iterdir()} == {"sensitivity_splithalf.csv", "sensitivity_splithalf_runs.csv", "sensitivity_report.md"}
       and list(res) == ["splithalf"] and len(r.teile) == 2 * s5.HALBIERUNG_TEILUNGEN == 100 and r.aufrufe["neu"] == 0,
       "S18 auf Wunsch: zwei Tabellen und Bericht, je Teilung zwei Haelften, keine neue Clusterung")
    # zweite Rechnung der Teilungen
    lab = r.labels
    rausch = set(np.where(lab < 0)[0].tolist())
    gut, soll = True, {"IP1": [], "PE1": []}
    q = RechnerAufWunsch(seed=5, n=3000, k=40)
    for nr in range(50):
        g = np.random.default_rng(1000 + nr)
        ha, hb = set(rausch), set(rausch)
        for u in sorted(set(lab[lab >= 0].tolist())):
            idx = g.permutation(np.where(lab == u)[0])
            ha |= set(idx[:len(idx) // 2].tolist())
            hb |= set(idx[len(idx) // 2:].tolist())
        gut &= set(r.teile[2 * nr].tolist()) == ha and set(r.teile[2 * nr + 1].tolist()) == hb and ha & hb == rausch
        xa, xb = q.teilwerte(sorted(ha)), q.teilwerte(sorted(hb))
        for p_ in ("IP1", "PE1"):
            soll[p_].append(spearmanr(xa[p_], xb[p_])[0])
    ok(gut, "S18 Teilungen wie K2: Startwert 1000 plus Nummer, je Topic halbiert, Publikationen ohne Topic in beiden Haelften")
    sh = pd.read_csv(tmp / "halb" / "sensitivity_splithalf.csv", keep_default_na=False, na_values=[""]).set_index("indicator")
    lf = pd.read_csv(tmp / "halb" / "sensitivity_splithalf_runs.csv")
    gut = True
    for p_ in ("IP1", "PE1"):
        rm = float(np.mean(soll[p_]))
        gut &= np.allclose(lf.loc[lf["indicator"] == p_, "rho"], soll[p_]) and abs(sh.at[p_, "splithalf_r"] - rm) < 1e-12 \
            and abs(sh.at[p_, "spearman_brown"] - 2 * rm / (1 + rm)) < 1e-12 and sh.at[p_, "n_splits"] == 50 and sh.at[p_, "n_topics"] == 40 \
            and abs(sh.at[p_, "r_min"] - min(soll[p_])) < 1e-12 and abs(sh.at[p_, "r_max"] - max(soll[p_])) < 1e-12
    ok(gut and list(sh.index) == ["IP1", "PE1"] and len(lf) == 100 and (lf["n_topics"] == 40).all(), "S18 Rangkorrelationen je Teilung, Mittel und Spearman-Brown wie die zweite Rechnung")

    def band(wert, topics=40):
        x = RechnerAufWunsch(seed=5, n=3000, k=topics)
        x.teilwerte = lambda keep: pd.DataFrame({"PE1": np.arange(topics, dtype=float), "IP1": np.arange(topics, dtype=float)},
                                                index=pd.Index(range(topics), name="topic"))
        alt = s5._rho_haelften
        s5._rho_haelften = lambda a, b: wert
        try:
            t_, _ = still(s5.halbierung, x, 4, lambda *_: None)
        finally:
            s5._rho_haelften = alt
        return t_.set_index("indicator")
    # r knapp neben den Grenzen von Spearman-Brown: SB = 2r / (1 + r), also 0,75 bei r = 0,6 und 0,5 bei r = 1/3
    ok(band(0.61).at["IP1", "band"] == "good" and abs(band(0.61).at["IP1", "spearman_brown"] - 1.22 / 1.61) < 1e-12 and band(0.59).at["IP1", "band"] == "conditional"
       and band(0.34).at["PE1", "band"] == "conditional" and band(0.33).at["PE1", "band"] == "failed" and band(-0.2).at["PE1", "band"] == "failed"
       and s5.HALBIERUNG_GUT == 0.75 and s5.HALBIERUNG_BEDINGT == 0.5,
       "S18 Einstufung: good ab 0,75, conditional ab 0,5, darunter failed")
    klein = band(0.9, topics=29)
    ok(klein.at["IP1", "band"] == "" and "fewer than 30 topics" in klein.at["IP1", "note"] and abs(klein.at["IP1", "spearman_brown"] - 1.8 / 1.9) < 1e-12
       and band(0.9, topics=30).at["IP1", "band"] == "good", "S18 unter 30 Topics: Werte ohne Einstufung")
    zehn = RechnerAufWunsch(seed=5, n=600, k=10)
    t10, l10 = still(s5.halbierung, zehn, 3, lambda *_: None)
    ok(t10["splithalf_r"].isna().all() and (t10["n_splits"] == 0).all() and t10["note"].str.contains("not computable").all() and l10["rho"].isna().all(),
       "S18 zehn Topics: nicht berechenbar (wie K2 erst mit mehr als zehn)")
    laut = RechnerAufWunsch(seed=5, n=3000, k=40, rauschen=5.0)
    tl, _ = still(s5.halbierung, laut, 12, lambda *_: None)
    tl = tl.set_index("indicator")
    ok(tl.at["IP1", "spearman_brown"] < 0.5 < sh.at["PE1", "spearman_brown"] and tl.at["IP1", "band"] == "failed", "S18 ein verrauschter Platz faellt durch, ein stabiler nicht")
    try:
        still(s5.analysen, RechnerAufWunsch(selbsttest=False), tmp / "halb_x", nur=["halbierung"], melde=lambda *_: None)
        ok(False, "S18 gescheiterter Selbsttest des Rechners bricht ab")
    except SystemExit as ex:
        ok("geben PE1 und IP1 des Laufs nicht wieder" in str(ex) and not (tmp / "halb_x" / "sensitivity_splithalf.csv").exists(), "S18 gescheiterter Selbsttest des Rechners bricht ab, nichts geschrieben")
    kl = RechnerAufWunsch(seed=5, n=3000, k=40)
    still(s5.analysen, kl, tmp / "halb_klein", nur=["halbierung"], raster="klein", melde=lambda *_: None)
    ok(len(kl.teile) == 6 and "## Zuverlässigkeit von IP1 und PE1 auf zwei Hälften" in (tmp / "halb_klein" / "sensitivity_report.md").read_text(encoding="utf-8"),
       "S18 kleines Raster: drei Teilungen; Bericht mit eigenem Abschnitt")

    # S19 DS2 ueber das ganze Feld
    r = RechnerAufWunsch()
    res = still(s5.analysen, r, tmp / "ds2", nur=["ds2_feld"], melde=lambda *_: None)
    z = pd.read_csv(tmp / "ds2" / "sensitivity_ds2_field.csv", keep_default_na=False, na_values=[""]).iloc[0]
    je = pd.read_csv(tmp / "ds2" / "sensitivity_ds2_field_topics.csv", index_col="topic")
    e = r.ds2_feldweit()
    ok_ = e["phase_werte"].notna() & e["feld_werte"].notna()
    art0, art1 = r.basis()[KONFIG].idxmax(axis=1), e["zugehoerigkeiten"][KONFIG].idxmax(axis=1)
    ok({p.name for p in (tmp / "ds2").iterdir()} == {"sensitivity_ds2_field.csv", "sensitivity_ds2_field_topics.csv", "sensitivity_report.md"} and list(res) == ["ds2_field"]
       and z["n_topics"] == 10 and z["earlier_phases"] == "1,2" and z["earlier_documents"] == 350 and z["new_phrase_occurrences"] == 800
       and z["of_these_older_in_field"] == 300 and abs(z["share_older_in_field"] - 0.375) < 1e-12 and z["n_topics_with_both_values"] == 9
       and abs(z["spearman_rho"] - spearmanr(e["phase_werte"][ok_], e["feld_werte"][ok_])[0]) < 1e-12 and z["missing_replaced_field"] == 1
       and z["n_changed_configuration"] == int((art0 != art1).sum()) > 0 and abs(z["share_same_configuration"] - float((art0 == art1).mean())) < 1e-12
       and z["ds2_counts_in_run"] == "yes" and pd.isna(z["note"]), "S19 Kennzahlen aus den Werten des Rechners: Rangkorrelation, aeltere Phrasen, Wechsel der Konfiguration")
    ok(np.allclose(je["ds2_phase"], e["phase_werte"]) and je["configuration"].tolist() == art0.tolist() and je["configuration_field"].tolist() == art1.tolist()
       and je["ds2_field"].isna().sum() == 1 and len(je) == 10, "S19 Tabelle je Topic: beide Fassungen und beide Konfigurationen")
    eins = RechnerAufWunsch(phase_eins=True)
    still(s5.analysen, eins, tmp / "ds2_eins", nur=["ds2_feld"], melde=lambda *_: None)
    z1 = pd.read_csv(tmp / "ds2_eins" / "sensitivity_ds2_field.csv", keep_default_na=False).iloc[0]
    ok("first phase" in z1["note"] and not (tmp / "ds2_eins" / "sensitivity_ds2_field_topics.csv").exists()
       and "## DS2 mit dem ersten Jahr aus dem ganzen Feld" in (tmp / "ds2_eins" / "sensitivity_report.md").read_text(encoding="utf-8"), "S19 erste Phase: nichts zu rechnen, mit Vermerk")

    # S20 Kennwerte fuer die Uebergaenge
    r = RechnerAufWunsch(seed=11, n=1500, k=12)
    n0 = len(UMAP_AUFRUFE)
    res = still(s5.analysen, r, tmp / "ueb", nur=["uebergaenge"], melde=lambda *_: None)
    d = tmp / "ueb" / "uebergaenge"
    seeds = config.WIEDERKEHR_STARTWERTE
    tab_ = pd.read_csv(tmp / "ueb" / "sensitivity_transition_clusterings.csv")
    ok({p.name for p in (tmp / "ueb").iterdir()} == {"sensitivity_transition_clusterings.csv", "sensitivity_report.md", "uebergaenge"}
       and {p.name for p in d.iterdir()} == {"clusterung_lauf.npz"} | {f"clusterung_{s_}.npz" for s_ in seeds} and list(res) == ["transition_clusterings"]
       and r.aufrufe["neu"] == 20 and len(r.abgleiche) == 21 and [u["random_state"] for u in UMAP_AUFRUFE[n0:]] == seeds
       and tab_["clustering"].astype(str).tolist() == ["lauf"] + [str(s_) for s_ in seeds], "S20 auf Wunsch: je Startwert und fuer den Lauf eine Datei, je Startwert alle Indikatoren neu")
    with np.load(d / "clusterung_lauf.npz", allow_pickle=False) as f:
        c = {k_: f[k_] for k_ in f.files}
    basis = r.basis()
    w0 = r.abgleichswerte(r.labels)
    ok(set(c) == {"topics", "art", "margin", "n", "zentroide", "begriffe"} and c["topics"].tolist() == list(basis.index)
       and c["art"].tolist() == basis[KONFIG].idxmax(axis=1).tolist() and np.allclose(c["margin"], basis["margin"]) and np.allclose(c["zentroide"], w0["zentroide"])
       and c["n"].tolist() == w0["n"].tolist() and c["begriffe"].shape == (12, config.CTFIDF_TOP_N_WORDS)
       and [[x for x in z_ if x] for z_ in c["begriffe"].tolist()] == w0["begriffe"] and tab_.loc[0, "n_topics"] == 12,
       "S20 Kennwerte des Laufs: Topics, staerkste Konfiguration, Margin, Zentroide und Begriffe (aufgefuellt auf 15)")
    q, s1 = Rechner(seed=11, n=1500, k=12), seeds[0]
    red = still(s5.umap_reduktion, q.emb, config.UMAP_N_NEIGHBORS, s1)
    b = _Hdbscan(config.HDBSCAN_MIN_CLUSTER_SIZE, config.HDBSCAN_MIN_SAMPLES, "eom").fit_predict(red)
    with np.load(d / f"clusterung_{s1}.npz", allow_pickle=False) as f:
        c1 = {k_: f[k_] for k_ in f.files}
    m1 = q.neu(b, red)
    ok(np.array_equal(r.abgleiche[1], b) and c1["art"].tolist() == m1[KONFIG].idxmax(axis=1).tolist() and c1["topics"].tolist() == sorted(set(b[b >= 0].tolist()))
       and abs(tab_.loc[1, "share_m_ws"] - float((m1[KONFIG].idxmax(axis=1) == "m_ws").mean())) < 1e-12, "S20 Kennwerte eines Startwerts wie eine zweite Rechnung")
    echt = sys.modules["hdbscan"].HDBSCAN

    class Leer:
        def __init__(self, **k): pass

        def fit_predict(self, R):
            return np.full(len(R), -1)
    sys.modules["hdbscan"].HDBSCAN = Leer
    try:
        r = RechnerAufWunsch()
        t0 = still(s5.uebergaenge, r, [1, 2], tmp / "ueb_leer", lambda *_: None)
    finally:
        sys.modules["hdbscan"].HDBSCAN = echt
    ok({p.name for p in (tmp / "ueb_leer" / "uebergaenge").iterdir()} == {"clusterung_lauf.npz"} and t0["n_topics"].tolist() == [10, 0, 0] and r.aufrufe["neu"] == 0,
       "S20 Startwerte ohne Topics: Zeile mit 0 Topics, keine Datei, rechner.neu() nicht gerufen")
    anders = RechnerAufWunsch(begriffe_gleich=False)
    try:
        still(s5.analysen, anders, tmp / "ueb_anders", nur=["uebergaenge"], raster="klein", melde=lambda *_: None)
        text = ""
    except SystemExit as e:
        text = str(e)
    ok("geben topic_keywords.csv des Laufs nicht wieder (3 von 10 Topics weichen ab, zuerst [0, 4, 7]); nichts gerechnet" in text
       and not anders.abgleiche and anders.aufrufe["neu"] == 0 and not (tmp / "ueb_anders" / "uebergaenge").exists(),
       "S20 Begriffe des Laufs nicht wiedergegeben: Abbruch vor der ersten Clusterung, keine Datei")
    meldungen = []
    still(s5.uebergaenge, RechnerAufWunsch(), [1], tmp / "ueb_meldung", meldungen.append)
    ok(meldungen and meldungen[0] == "  Selbsttest: Begriffe des Laufs wiedergegeben, 10 Topics", "S20 der bestandene Selbsttest steht in der Ausgabe")
    kl = RechnerAufWunsch()
    still(s5.analysen, kl, tmp / "ueb_klein", nur=["uebergaenge"], raster="klein", melde=lambda *_: None)
    ok(kl.aufrufe["neu"] == 2 and "## Kennwerte für die Übergänge über mehrere Clusterungen" in (tmp / "ueb_klein" / "sensitivity_report.md").read_text(encoding="utf-8"),
       "S20 kleines Raster: zwei Startwerte; Bericht mit eigenem Abschnitt")
    alle = RechnerAufWunsch()
    still(s5.analysen, alle, tmp / "ohne_wunsch", raster="klein", melde=lambda *_: None)
    ok(not alle.teile and not alle.abgleiche and not (tmp / "ohne_wunsch" / "uebergaenge").exists()
       and not any((tmp / "ohne_wunsch" / n_).exists() for n_ in ("sensitivity_splithalf.csv", "sensitivity_ds2_field.csv", "sensitivity_transition_clusterings.csv")),
       "S18 bis S20 ohne Wunsch laeuft keine der drei Analysen")


def teil_zweite_rechnung(tmp, config, s5):
    """S22 bis S27: berichtete Zahlen gegen Werte von Hand oder eine zweite, eigene Rechnung (Pruefbericht vom 21.12.2026, Nr. 36)."""
    from step01c_tem_robustness import detect_partial_years
    # S22 Hilfsfunktionen an Faellen von Hand
    t = pd.Index(range(4), name="topic")
    basis = pd.DataFrame({"m_ws": [.1, .2, .3, .4], "m_trend": [.4, .1, .2, .3], "m_ec": [.2, .3, .4, .1], "m_latent": [.3, .4, .1, .2],
                          "margin": [.02, .05, .30, .40]}, index=t)
    x = basis.assign(m_trend=-basis["m_trend"], margin=basis["margin"] + 0.06)
    r, m = s5._spearman_per_membership(basis, x), s5._margin_shift(basis, x)
    ok(np.allclose([r["rho_m_ws"], r["rho_m_trend"], r["rho_m_ec"], r["rho_m_latent"], r["rho_mean"], r["rho_min"]], [1, -1, 1, 1, .5, -1])
       and r["n_common"] == 4 and np.allclose([m["delta_median_margin"], m["delta_share_unklar"], m["rho_margin"]], [.06, -.25, 1]),
       "S22 Rangkorrelation und Margin: eine umgekehrte Zugehoerigkeit ergibt -1, eine groessere Margin eine positive Verschiebung")
    a = np.array([0] * 6 + [1] * 6 + [-1] * 2)
    b = np.array([5] * 5 + [6] * 5 + [7] * 2 + [-1] * 2)
    ok(s5._match_topics_by_overlap(a, b) == {5: 0, 6: 1, 7: 1}, "S22 Zuordnung nach der groessten Ueberlappung: 5/6 und 1/10, 4/7 und 1/10, 2/6")
    neu = pd.DataFrame({c: [basis.loc[q, c] for q in (3, 0, 2, 1)] for c in KONFIG}, index=[10, 11, 12, 13])
    neu["m_trend"] = -neu["m_trend"]
    r = s5._spearman_membership_aligned(basis, neu, {10: 3, 11: 0, 12: 2, 13: 1})
    ok(np.allclose([r["rho_m_ws"], r["rho_m_trend"], r["rho_m_ec"], r["rho_m_latent"], r["rho_mean"], r["rho_min"]], [1, -1, 1, 1, .5, -1])
       and r["n_matched_pairs"] == 4, "S22 Rangkorrelation ueber zugeordnete Topics: jedes Paar aus denselben zwei Topics")

    # S23 Einheitenbildung: jede Variante mit Mengen statt mit den Funktionen des Skripts nachgerechnet
    rech, q = Rechner(seed=5, n=900, k=9), Rechner(seed=5, n=900, k=9)
    raster = {"hdbscan_min_cluster_size": [15, 40], "bertopic_min_topic_size": [30, 100], "umap_n_neighbors": [10, 30], "hdbscan_min_samples": [5, 12]}
    h = still(s5.bertopic_hyperparameter_sensitivity, rech, min_cluster_grid=raster["hdbscan_min_cluster_size"], min_samples_grid=raster["hdbscan_min_samples"],
              min_topic_size_grid=raster["bertopic_min_topic_size"], n_neighbors_grid=raster["umap_n_neighbors"])
    umap_ = lambda nn, saat: _Umap(config.UMAP_N_COMPONENTS, nn, config.UMAP_MIN_DIST, config.UMAP_METRIC, saat).fit_transform(q.emb)
    alt, base = q.labels, q.basis()
    mengen = lambda lab: {u: set(np.flatnonzero(lab == u)) for u in sorted(set(lab[lab >= 0].tolist()))}
    rang = lambda u, v: float(np.corrcoef(pd.Series(u).rank(), pd.Series(v).rank())[0, 1])
    soll = []
    for par, werte in raster.items():
        for w_ in werte:
            red = umap_(w_ if par == "umap_n_neighbors" else config.UMAP_N_NEIGHBORS, 42)
            if par == "bertopic_min_topic_size":
                lab = np.array([u if u >= 0 and (alt == u).sum() >= w_ else -1 for u in alt])
            else:
                lab = _Hdbscan(w_ if par == "hdbscan_min_cluster_size" else config.HDBSCAN_MIN_CLUSTER_SIZE,
                               w_ if par == "hdbscan_min_samples" else config.HDBSCAN_MIN_SAMPLES, "eom").fit_predict(red)
            M, N, paare = mengen(alt), mengen(lab), []
            for u, su in N.items():
                j = {v: len(su & sv) / len(su | sv) for v, sv in M.items()}
                v = max(j, key=lambda y: (j[y], -y))
                if j[v] >= 0.05:
                    paare.append((v, u))
            memb = q.neu(lab, red)
            rho = [rang([base.loc[v, c] for v, _ in paare], [memb.loc[u, c] for _, u in paare]) if len(paare) >= 3 else np.nan for c in KONFIG]
            soll.append([par, w_, len(N), int((lab == -1).sum()), *rho, float(np.mean(rho)), min(rho), len(paare)])
    ist = h[["param", "value", "n_topics", "n_noise"] + [f"rho_{c}" for c in KONFIG] + ["rho_mean", "rho_min", "n_matched_pairs"]]
    soll = pd.DataFrame(soll, columns=ist.columns).set_index(["param", "value"]).loc[list(zip(ist["param"], ist["value"]))]
    verschieden = [len(set(map(tuple, soll.loc[par].round(9).to_numpy().tolist()))) == 2 for par in raster]
    ok(np.allclose(ist.set_index(["param", "value"]).to_numpy(float), soll.to_numpy(float), atol=1e-9, equal_nan=True) and all(verschieden)
       and soll["rho_mean"].notna().sum() == 7, "S23 acht Varianten der Einheitenbildung: Topics, Rauschen, Rangkorrelationen und Paare wie in "
       "der zweiten Rechnung; unter drei Paaren keine Korrelation")

    # S24 Startwerte: ARI und V-Mass aus der Kreuztabelle
    sd, c2, zwei = still(s5.random_seed_stability, rech.emb, rech.labels, seeds=[0, 1, 42]).set_index("seed"), lambda z: float((z * (z - 1) / 2).sum()), []
    for saat in (0, 1, 42):
        lab = _Hdbscan(config.HDBSCAN_MIN_CLUSTER_SIZE, config.HDBSCAN_MIN_SAMPLES, "eom").fit_predict(umap_(config.UMAP_N_NEIGHBORS, saat))
        k = pd.crosstab(alt, lab).to_numpy(float)
        n, za, zb = k.sum(), k.sum(axis=1), k.sum(axis=0)
        erw = c2(za) * c2(zb) / c2(np.array([n]))
        ent = lambda z: -float((z[z > 0] / n * np.log(z[z > 0] / n)).sum())
        hom, voll = 1 - (ent(k.ravel()) - ent(zb)) / ent(za), 1 - (ent(k.ravel()) - ent(za)) / ent(zb)
        zwei.append([(c2(k.ravel()) - erw) / ((c2(za) + c2(zb)) / 2 - erw), 2 * hom * voll / (hom + voll), len(set(lab[lab >= 0])), (lab == -1).sum()])
    ok(np.allclose(sd[["ari", "v_measure", "n_topics", "n_noise"]].to_numpy(float), np.array(zwei, float), atol=1e-9) and sd["ari"].nunique() == 3
       and sd["ari"].max() < 0.999, "S24 je Startwert ARI, V-Mass, Topics und Rauschen wie in der zweiten Rechnung")

    # S25 rechter Rand: Anteile 5, 10, 15, 40 und 10 Prozent von je 100 Publikationen
    r2 = Rechner(n=500, k=2)
    r2.df = pd.DataFrame({"Year": np.repeat(np.arange(2016, 2021), 100)})
    r2.labels = np.concatenate([[0] * z + [1] * (100 - z) for z in (5, 10, 15, 40, 10)])
    (tmp / "rand_hand").mkdir()
    erg = s5.growth_rate_rightedge(tmp / "rand_hand", r2).iloc[0]
    g = pd.read_csv(tmp / "rand_hand" / "growth_rate_comparison.csv", index_col="topic")
    ok(np.allclose(g.loc[0, ["growth_rate_cagr_full", "growth_rate_cagr_trim", "growth_rate_ols_full", "growth_rate_ols_trim", "growth_rate_halfsplit"]].to_numpy(float),
                   [2 ** .25 - 1, 1.0, .25, .11 / .175, 1.75], atol=1e-6)
       and np.allclose(g.loc[1, ["growth_rate_cagr_full", "growth_rate_cagr_trim"]].to_numpy(float), [(90 / 95) ** .25 - 1, (60 / 95) ** (1 / 3) - 1], atol=1e-6),
       "S25 rechter Rand: Wachstumsraten mit und ohne letztes Jahr wie von Hand")
    d0, d1 = 1.0 - (2 ** .25 - 1), (60 / 95) ** (1 / 3) - (90 / 95) ** .25
    ok(np.allclose([erg["median_shift_trim_minus_full"], erg["mean_abs_delta"]], [round((d0 + d1) / 2, 4), round((abs(d0) + abs(d1)) / 2, 4)], atol=1e-9)
       and erg["topics_biased_down"] == 1 and erg["end_year"] == 2020 and erg["partial_end_year"] == "nein"
       and [y for y, *_ in detect_partial_years(pd.Series([100, 100, 100, 59], index=range(2017, 2021)))] == [2020]
       and not detect_partial_years(pd.Series([100, 100, 100, 60], index=range(2017, 2021))),
       "S25 Zusammenfassung wie von Hand; der Detektor meldet ein Jahr erst unter 60 Prozent des Medians der drei Jahre davor")

    # S26 Latenz: Anteil der letzten zwoelf und 24 Monate
    df = pd.DataFrame({"Year": [2020] * 50 + [2021] * 30 + [2022] * 20})
    la = [s5.indexing_latency_variant(df, np.zeros(100, int), cutoff_months=mo).iloc[0] for mo in (12, 24)]
    ok([(int(z["n_excluded"]), float(z["share_excluded"])) for z in la] == [(20, 0.2), (50, 0.5)], "S26 Latenz: 20 von 100 in zwoelf, 50 von 100 in 24 Monaten")

    # S27 Gewicht im Abgleich der Phasen: mit 0,2 statt 0,6 wechselt der beste Partner von Topic 0
    for o, topics in (("p1", [{"a": 10, "b": 1, "c": 1, "d": 1}, {"x": 3, "y": 4}]), ("p2", [{"a": 10, "e": 1, "f": 1, "g": 1}, {"b": 10, "c": 10, "d": 10, "h": 1}, {"x": 3, "y": 4}])):
        (tmp / o).mkdir()
        pd.DataFrame([(i, k_, w_) for i, z in enumerate(topics) for k_, w_ in z.items()], columns=["topic", "keyword", "score"]).to_csv(tmp / o / "topic_keywords.csv", index=False)
    hy = still(s5.hybrid_alpha_sensitivity_cross_phase, tmp / "p1", tmp / "p2", alpha_grid=[0.2, 0.6], baseline_alpha=0.6, use_sbert=False).set_index("alpha_hybrid")
    cos0, cos1 = 100 / 103, 30 / np.sqrt(103 * 301)
    ok(np.allclose(hy["mean_hybrid_mutual"], [(.2 * cos1 + .8 * .6 + 1) / 2, (.6 * cos0 + .4 / 7 + 1) / 2]) and hy["n_best_p1_changed_vs_ref"].tolist() == [1, 0]
       and np.allclose(hy["jaccard_mutual_vs_ref"], [1 / 3, 1]) and hy["n_mutual_best"].tolist() == [2, 2] and (hy["cosine_source"] == "ctfidf").all(),
       "S27 Gewicht im Abgleich der Phasen: Werte, Wechsel des besten Partners und gemeinsame Paare wie von Hand")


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
           and gr.loc[0, "decision"].startswith("CAGR ueber alle Jahre; Endjahr unvollstaendig"),
           "S2 Rechter Rand: eine Zeile, Endjahr als Teiljahr erkannt, alle Topics, die CAGR bleibt")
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
        ok(b.startswith(f"# Sensitivitätsanalyse: Bericht (Pipeline V{config.PIPELINE_VERSION})") and f"Indikatoren: Testrechner (synthetisch). Regel des Etiketts: {config.LABEL_RULE}."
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

        # S21: Endjahr unvollstaendig, sobald es das Jahr der Lieferung ist, auch wenn der Detektor nichts meldet (Pruefbericht Nr. 26)
        from step01c_tem_robustness import detect_partial_years
        r6, vorher = Rechner(seed=3, n=900), config.CURRENT_YEAR
        r6.df["Year"] = np.random.default_rng(3).choice(np.arange(2016, 2026), size=900, p=np.linspace(1, 3, 10) / np.linspace(1, 3, 10).sum())
        zahl = r6.df["Year"][r6.labels >= 0].value_counts().sort_index()
        gr2 = {}
        try:
            for jahr in (2025, 2026):
                config.CURRENT_YEAR = jahr
                gr2[jahr] = still(s5.analysen, r6, tmp / f"rand_{jahr}", nur=["rechtsrand"], melde=lambda *_: None)["growth_rightedge"].iloc[0]
        finally:
            config.CURRENT_YEAR = vorher
        rest = [c for c in gr2[2025].index if c not in ("partial_end_year", "decision")]
        ok(not detect_partial_years(zahl) and gr2[2025]["partial_end_year"] == "ja" and gr2[2026]["partial_end_year"] == "nein"
           and gr2[2025]["decision"].startswith("CAGR ueber alle Jahre; Endjahr unvollstaendig")
           and gr2[2026]["decision"] == "CAGR ueber alle Jahre; Endjahr vollstaendig" and gr2[2025][rest].equals(gr2[2026][rest]),
           "S21 Jahr der Lieferung gilt als unvollstaendig, auch wenn der Detektor nichts meldet; die Zahlen aendern sich nicht")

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
        teil_auf_wunsch(tmp, config, s5)
        teil_zweite_rechnung(tmp, config, s5)

    fehler = [t for b_, t in ERGEBNIS if not b_]
    print(f"T1 Sensitivitaet: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    return 1 if fehler else 0


if __name__ == "__main__":
    sys.exit(main())
