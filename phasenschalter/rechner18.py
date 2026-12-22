#!/usr/bin/env python3
"""Rechner fuer die Sensitivitaet mit den 18 Fassungen von V2.6 (Pipeline V2.7, Bauplan Sensitivitaet vom 17.12.2026).

Rechnet im Modus rechnung des Phasenschalters die 18 Fassungen und die Zugehoerigkeiten einer Phase fuer eine beliebige
Zuordnung der Dokumente zu Topics, mit den Bausteinen von Schritt 2 (schritt2_18.py): die sieben bestehenden Indikatoren
(bestehende), die zehn Kandidaten (kandidaten), EO4 R3B aus den Satzwerten je Dokument (ak.topicwerte), danach
fassungswerte, gueltige und zugehoerigkeit aus entblinden.py. Die Tabellen gehen wie in schritt2_18.teil_rechnen einmal
durch das CSV-Format; so bleiben die Werte bis in die letzte Stelle dieselben wie in den Ausgaben von Schritt 2.

Der Rechner ist die Schnittstelle, mit der step05_sensitivity.py arbeitet:
  df, labels, emb, red            Dokumente, Zuordnung, Einbettungen und reduzierter Raum der Phase (bt.lade)
  indikatoren()                   Topics mal 18 Plaetze, Werte nach Ersetzung (wie sie in die Zugehoerigkeiten eingehen)
  basis()                         Zugehoerigkeiten und Margin des Laufs
  zugehoerigkeiten(ind)           Zugehoerigkeiten fuer eine geaenderte Tabelle derselben Topics (gueltige Plaetze des Laufs)
  neu(labels, reduziert)          Zugehoerigkeiten fuer eine neue Zuordnung (gueltige Plaetze an der neuen Tabelle bestimmt)
  review_absence(alpha)           DS3 je Topic mit anderem Prior
  feld_alternativen()             EO2 und IP3 mit alternativen Datenfeldern
  ohne_laufendes_jahr(jahr)       DI4 und IP2 ohne die Publikationen ab diesem Jahr; None, wenn die Phase keine hat
  selbsttest(W)                   gibt der Rechner die Ausgaben des Teils rechnen wieder?
Jeder Lesezugriff auf die Eingaben laeuft ueber die Module von V2.6 und steht damit im Zugriffsprotokoll des Laufs.
"""
import io
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import schritt2_18 as s18  # noqa: E402

KONFIG = ["m_ws", "m_trend", "m_ec", "m_latent"]


def _rundreise(t):
    """Eine Tabelle einmal durch das CSV-Format, wie die Zwischendateien in schritt2_18.teil_rechnen."""
    return pd.read_csv(io.StringIO(t.to_csv()), index_col=0)


def _abstand(a, b):
    """Groesste absolute Abweichung zweier Zahlenfelder; fehlende Werte an derselben Stelle gelten als gleich."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != b.shape or not (np.isnan(a) == np.isnan(b)).all():
        return float("inf")
    d = np.abs(a - b)
    d = d[np.isfinite(d)]
    return float(d.max()) if d.size else 0.0


class Rechner18:
    name = "18 Fassungen von V2.6"
    spalte_review, spalte_wachstum = "DS3", "IP1"       # Plaetze der Review-Abwesenheit und des Wachstums
    latenz_betroffen = "DI4, IP2"                       # Plaetze mit Zitationen

    def __init__(self, eb, lauf_seed=0):
        self.eb, self.bt, self.bk, self.ak = eb, eb.bt, eb.bk, eb.ak
        self.lauf_seed = lauf_seed
        self.df, self.labels, self.emb, self.red = self.bt.lade()
        self.labels = np.asarray(self.labels)
        self.K = self.bk.Korpus(time.time())
        if not np.array_equal(np.asarray(self.K.labels), self.labels):
            raise SystemExit("Zwischenspeicher und Lauf haben verschiedene Zuordnungen")
        x, self.eo4_info = self.ak.eo4_dokumente(len(self.labels))
        fehlend = [c for c in s18.EO4_TEILE if c not in x]
        if fehlend:
            raise SystemExit(f"{', '.join(fehlend)} fehlen: zuerst den Teil vermerke rechnen")
        self.x_eo4 = {c: x[c] for c in s18.EO4_TEILE}
        self.ref0 = self.fassungen(self.labels, self.red)
        self.X0, self.gueltig0, self.memb0 = self._schicht(self.ref0, self.labels)

    # ------------------------------------------------------------ Rechnung

    def fassungen(self, labels, reduziert):
        """Rohwerte der 18 Fassungen je Topic fuer eine Zuordnung (Tabelle wie indicators_18.csv)."""
        labels = np.asarray(labels)
        alle = np.arange(len(labels))
        best = _rundreise(s18.bestehende(self.bt, self.df, labels, reduziert))[s18.BESTEHENDE]
        best.columns = [self.bt.CODE[c] + "_BEST" for c in best.columns]
        kand = _rundreise(s18.kandidaten(self.bk, self.K, alle, labels, self.lauf_seed))[s18.KANDIDATEN]
        e4 = _rundreise(self.ak.topicwerte(self.x_eo4, alle, labels))[s18.EO4_TEILE]
        e4["EO4_R3B"] = (self.ak.z(e4["EO4_A1B"]) + self.ak.z(e4["EO4_A2B"])) / 2
        return pd.concat([best, kand, e4], axis=1)[s18.FASSUNGEN]

    def _schicht(self, ref, labels, gueltig=None):
        """Werte nach Ersetzung, gueltige Plaetze und Zugehoerigkeiten wie in schritt2_18.teil_rechnen."""
        labels = np.asarray(labels)
        tids = sorted(set(labels[labels >= 0].tolist()))
        D = {"tids": tids, "n": pd.Series(labels[labels >= 0]).value_counts().reindex(tids), "ref": ref}
        X, _ = self.eb.fassungswerte(D)
        g = self.eb.gueltige(X) if gueltig is None else gueltig
        return X, g, self.eb.zugehoerigkeit(X, g)[KONFIG + ["margin"]]

    # ------------------------------------------------------------ Schnittstelle fuer step05_sensitivity

    def indikatoren(self):
        return self.X0.copy()

    def basis(self):
        return self.memb0.copy()

    def zugehoerigkeiten(self, ind):
        """Zugehoerigkeiten fuer eine geaenderte Tabelle derselben Topics; die gueltigen Plaetze sind die des Laufs."""
        return self.eb.zugehoerigkeit(ind[list(self.X0.columns)], self.gueltig0)[KONFIG + ["margin"]]

    def neu(self, labels, reduziert):
        """Zugehoerigkeiten fuer eine neue Zuordnung: alle 18 Fassungen neu, gueltige Plaetze an der neuen Tabelle."""
        return self._schicht(self.fassungen(labels, reduziert), labels)[2]

    def review_absence(self, alpha):
        tids = list(self.X0.index)
        with_alpha = self.bt.s2.compute_review_absence(self.df, tids, self.labels, alpha=alpha)
        return pd.Series(with_alpha).reindex(tids)

    def feld_alternativen(self):
        """EO2 mit Research Areas statt WoS-Kategorien, IP3 mit Author Keywords statt Keywords Plus: Rangkorrelation der
        Fassung mit dem Standardfeld und der mit dem alternativen Feld. Die Matrizen der alternativen Felder entstehen
        wie die der Standardfelder im Zwischenspeicher (backtest_kandidaten.baue_cache)."""
        from scipy.stats import spearmanr
        bk, K, df = self.bk, self.K, self.df
        tids = sorted(set(self.labels[self.labels >= 0].tolist()))
        pos = {t: np.where(self.labels == t)[0] for t in tids}
        zeilen = []

        def eintrag(platz, feld_a, feld_b, a, b):
            a, b = np.asarray(a, float), np.asarray(b, float)
            ok = ~np.isnan(a) & ~np.isnan(b)
            rho, p = spearmanr(a[ok], b[ok]) if ok.sum() >= 3 else (np.nan, np.nan)
            zeilen.append({"indicator": platz, "field_A": feld_a, "field_B": feld_b, "spearman_rho": rho, "p_value": p,
                           "n_topics": int(ok.sum()), "note": "" if ok.sum() >= 3 else "fewer than three topics"})

        def fehlt(platz, feld_a, feld_b):
            """Ein Feld fehlt in den Daten: Zeile ohne Wert, damit der Grund in der Ausgabe steht."""
            namen = [f for f in (feld_a, feld_b) if f not in df.columns]
            if namen:
                zeilen.append({"indicator": platz, "field_A": feld_a, "field_B": feld_b, "spearman_rho": np.nan,
                               "p_value": np.nan, "n_topics": 0, "note": "field missing in the data: " + ", ".join(namen)})
            return bool(namen)

        fehlt("EO2", "WoS Categories", "Research Areas")
        fehlt("IP3", "Keywords Plus", "Author Keywords")
        if "Research Areas" in df.columns and "WoS Categories" in df.columns:
            RA, vok = bk.matrix([[c.strip() for c in s.split(";") if c.strip()] for s in bk.spalte(df, "Research Areas")],
                                zaehlen=True)
            ln_ra = float(np.log(len(vok))) if len(vok) > 1 else float("nan")

            def eo2(M, ln_k):
                r2 = bk.renyi2(M)
                return r2 / ln_k if r2 == r2 else np.nan
            eintrag("EO2", "WoS Categories", "Research Areas",
                    [eo2(K.M["kategorien"][pos[t]], K.ln_k) for t in tids], [eo2(RA[pos[t]], ln_ra) for t in tids])
        if "Author Keywords" in df.columns and "Keywords Plus" in df.columns:
            AK, _ = bk.matrix([[k.strip().lower() for k in s.split(";") if k.strip()]
                               for s in bk.spalte(df, "Author Keywords")])
            eintrag("IP3", "Keywords Plus", "Author Keywords",
                    [bk.renyi2(K.M["kwplus"][pos[t]]) for t in tids], [bk.renyi2(AK[pos[t]]) for t in tids])
        return pd.DataFrame(zeilen, columns=["indicator", "field_A", "field_B", "spearman_rho", "p_value", "n_topics",
                                             "note"])

    def ohne_laufendes_jahr(self, jahr):
        """DI4 und IP2 ohne die Publikationen ab jahr (noch kaum zitiert), alle uebrigen Plaetze wie im Lauf. Fehlende Werte
        ersetzt der Median der Topics wie in Schritt 2. Rueckgabe None, wenn die Phase keine solchen Publikationen hat,
        sonst Tabelle, Plaetze, Zahl der Ersetzungen und der Publikationen."""
        jahre, tc, tids = np.asarray(self.K.jahr), np.asarray(self.K.tc), list(self.X0.index)
        drin = jahre < jahr
        if drin.all():
            return None
        alle = _rundreise(s18.zitationsindikatoren(jahre, tc, self.labels, tids))
        if _abstand(alle.to_numpy(float), self.ref0[list(alle.columns)].to_numpy(float)) > 1e-9:
            raise SystemExit("DI4 und IP2 mit allen Publikationen gleichen nicht den Werten von Schritt 2")
        neu = _rundreise(s18.zitationsindikatoren(jahre[drin], tc[drin], self.labels[drin], tids))
        X, ersetzt = self.X0.copy(), {}
        for spalte in neu.columns:
            platz, median = spalte.split("_")[0], neu[spalte].median()
            ersetzt[platz] = int(neu[spalte].isna().sum())
            X[platz] = neu[spalte].fillna(0.5 if median != median else median)
        return {"indikatoren": X, "plaetze": list(ersetzt), "ersetzt": ersetzt, "publikationen": int(len(jahre)),
                "ohne": int((~drin).sum())}

    # ------------------------------------------------------------ Pruefung

    def selbsttest(self, W):
        """Gibt der Rechner mit der Zuordnung des Laufs die Ausgaben des Teils rechnen wieder (indicators_18.csv,
        signal_memberships.csv)? Bestanden bis 1e-9; ob die Werte bitgleich sind, steht daneben."""
        W = Path(W)
        ref = pd.read_csv(W / "indicators_18.csv", index_col=0, float_precision="round_trip")[s18.FASSUNGEN]
        memb = pd.read_csv(W / "signal_memberships.csv", index_col=0, float_precision="round_trip")[KONFIG + ["margin"]]
        topics = list(ref.index) == list(self.ref0.index) and list(memb.index) == list(self.memb0.index)
        d_ind = _abstand(self.ref0.to_numpy(float), ref.to_numpy(float)) if topics else float("inf")
        d_mem = _abstand(self.memb0.to_numpy(float), memb.to_numpy(float)) if topics else float("inf")
        return {"topics": int(len(self.ref0)), "gleiche_topics": bool(topics),
                "indikatoren_bitgleich": bool(d_ind == 0.0), "max_abweichung_indikatoren": d_ind,
                "zugehoerigkeiten_bitgleich": bool(d_mem == 0.0), "max_abweichung_zugehoerigkeiten": d_mem,
                "bestanden": bool(topics and d_ind <= 1e-9 and d_mem <= 1e-9)}
