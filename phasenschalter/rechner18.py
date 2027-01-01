#!/usr/bin/env python3
"""Rechner fuer die Sensitivitaet mit den 18 Fassungen von V2.6 (Pipeline V2.7, Bauplan Sensitivitaet vom 17.12.2026).

Rechnet im Modus rechnung des Phasenschalters die 18 Fassungen und die Zugehoerigkeiten einer Phase fuer eine beliebige
Zuordnung der Dokumente zu Topics, mit den Bausteinen von Schritt 2 (schritt2_18.py): die sieben bestehenden Indikatoren
(bestehende), die zehn Kandidaten (kandidaten), EO4 R3B aus den Satzwerten je Dokument (ak.topicwerte), danach
fassungswerte aus entblinden.py and, since V2.8, the memberships from schicht18.py (label rule: config.LABEL_RULE). Die
Tabellen gehen wie in schritt2_18.teil_rechnen einmal durch das CSV-Format; so bleiben die Werte bis in die letzte Stelle
dieselben wie in den Ausgaben von Schritt 2.

Der Rechner ist die Schnittstelle, mit der step05_sensitivity.py arbeitet:
  df, labels, emb, red            Dokumente, Zuordnung, Einbettungen und reduzierter Raum der Phase (bt.lade)
  indikatoren()                   Topics mal 18 Plaetze, Werte nach Ersetzung (wie sie in die Zugehoerigkeiten eingehen)
  basis()                         Zugehoerigkeiten und Margin des Laufs
  zugehoerigkeiten(ind)           Zugehoerigkeiten fuer eine geaenderte Tabelle derselben Topics (gueltige Plaetze des Laufs)
  neu(labels, reduziert)          Zugehoerigkeiten fuer eine neue Zuordnung (gueltige Plaetze an der neuen Tabelle bestimmt)
  neu_mit_werten(labels, reduziert)  the same together with the 18 indicator values and the indicators that count
  tabelle(labels, X, gueltig, memb)  these values as one table per topic (files clusterungen/werte_<seed>.csv)
  review_absence(alpha)           DS3 je Topic mit anderem Prior
  feld_alternativen()             EO2 und IP3 mit alternativen Datenfeldern
  ohne_laufendes_jahr(jahr)       DI4 und IP2 ohne die Publikationen ab diesem Jahr; None, wenn die Phase keine hat
  gueltige_plaetze()              Plaetze, die in die Zugehoerigkeiten des Laufs eingehen
  teilwerte(keep)                 PE1 und IP1 je Topic auf einem Teil der Dokumente (Analyse halbierung)
  ds2_feldweit()                  DS2 mit dem ersten Jahr jeder Phrase aus dem ganzen Feld (Analyse ds2_feld)
  abgleichswerte(labels)          Begriffe und Zentroide je Topic wie in Schritt 1 (Analyse uebergaenge)
  abgleichswerte_selbsttest()     geben die Begriffe fuer die Zuordnung des Laufs topic_keywords.csv des Laufs wieder?
  selbsttest(W)                   gibt der Rechner die Ausgaben des Teils rechnen wieder?
Jeder Lesezugriff auf die Eingaben laeuft ueber die Module von V2.6 und steht damit im Zugriffsprotokoll des Laufs.
"""
import contextlib
import io
import re
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import schritt2_18 as s18  # noqa: E402

schicht18 = s18.etikett()
KONFIG = schicht18.KONFIG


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
        g = schicht18.gueltige(X) if gueltig is None else gueltig
        return X, g, schicht18.memberships(X, g)

    # ------------------------------------------------------------ Schnittstelle fuer step05_sensitivity

    def indikatoren(self):
        return self.X0.copy()

    def basis(self):
        return self.memb0.copy()

    def zugehoerigkeiten(self, ind):
        """Zugehoerigkeiten fuer eine geaenderte Tabelle derselben Topics; die gueltigen Plaetze sind die des Laufs."""
        return schicht18.memberships(ind[list(self.X0.columns)], self.gueltig0)

    def neu(self, labels, reduziert):
        """Zugehoerigkeiten fuer eine neue Zuordnung: alle 18 Fassungen neu, gueltige Plaetze an der neuen Tabelle."""
        return self.neu_mit_werten(labels, reduziert)[2]

    def neu_mit_werten(self, labels, reduziert):
        """For a new assignment: the 18 values per topic (after replacement of missing ones), the indicators that count, and
        the memberships with the margin."""
        return self._schicht(self.fassungen(labels, reduziert), labels)

    @staticmethod
    def tabelle(labels, X, gueltig, memb):
        """One row per topic: number of publications, the 18 values, the four memberships, the margin and the dominant
        configuration. Indicators that do not count are still listed; the set that counts follows from schicht18.gueltige()."""
        labels = np.asarray(labels)
        n = pd.Series(labels[labels >= 0]).value_counts().reindex(X.index)
        t = pd.concat([n.rename("n"), X.add_prefix("wert_"), memb], axis=1)
        t["dominant"] = memb[KONFIG].idxmax(axis=1)
        if schicht18.gueltige(X) != list(gueltig):
            raise SystemExit("tabelle: another set of indicators counts than the values imply")
        return t.rename_axis("topic")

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

    def gueltige_plaetze(self):
        """Plaetze, die in die Zugehoerigkeiten des Laufs eingehen (Standardabweichung ueber die Topics ueber 0,01)."""
        return list(self.gueltig0)

    # ------------------------------------------------------------ Analysen auf Wunsch (Rechnungen R2 und R3)

    def teilwerte(self, keep):
        """PE1 und IP1 je Topic auf einem Teil der Dokumente der Phase (keep: Zeilennummern), mit den Zeilen aus
        schritt2_18.bestehende fuer diese zwei Plaetze. Fuer die Zuverlaessigkeit auf zwei Haelften (K2 der Entwicklung,
        backtest_phase1.teil_split)."""
        df, labels, _, _ = self.bt.teilkorpus(self.df, self.labels, self.emb, self.red, keep)
        tem_df, prop = self.bt.tem(df, labels)
        prop.columns = prop.columns.astype(int)
        tids = sorted(set(labels[labels >= 0]))
        with contextlib.redirect_stdout(io.StringIO()):
            werte = {"PE1": self.bt.s2.compute_relative_proportion(prop, tids), "IP1": self.bt.s2.compute_growth_rate(tem_df, tids)}
        return _rundreise(pd.DataFrame({k: [v.get(t, 0.5) for t in tids] for k, v in werte.items()}, index=pd.Index(tids, name="topic")))

    def teilwerte_selbsttest(self):
        """Geben die Teilwerte auf allen Dokumenten PE1 und IP1 des Laufs wieder (Abweichung hoechstens 1e-12)?"""
        t = self.teilwerte(np.arange(len(self.labels)))
        d = max(_abstand(t["PE1"].to_numpy(float), self.ref0["PE1_BEST"].to_numpy(float)),
                _abstand(t["IP1"].to_numpy(float), self.ref0["IP1_BEST"].to_numpy(float))) if list(t.index) == list(self.ref0.index) else float("inf")
        return {"max_abweichung": None if d == float("inf") else d, "bestanden": bool(d <= 1e-12)}

    def _texte_der_phase(self, ph):
        """Titel und Abstract und Jahr der Dokumente einer Phase des Feldes, gelesen und gefiltert wie in
        backtest_phase1.lade() (Spaltennamen, Jahresfenster der Phase, mindestens zehn Woerter). Der Lesezugriff steht
        vorher im Zugriffsprotokoll."""
        phs, s2 = self.bt.phs, self.bt.s2
        pfad = phs.LAUF / ph.daten_roh
        zweck = "Phasendatei fuer DS2 mit dem ersten Jahr aus dem ganzen Feld (Analyse ds2_feld)"
        if ph.nr == phs.PHASE:
            pfad = phs.lies(pfad, zweck)
        else:
            s18.protokolliere(pfad, zweck, phs.LAUF_ID, phs.FELD.name, phs.PHASE)
        df = pd.read_csv(pfad)
        df = df.rename(columns={s: d for s, d in s2.CANON_COLUMNS.items() if s in df.columns})
        df["text"] = df["Title"].fillna("") + ". " + df["Abstract"].fillna("")
        df["text_clean"] = df["text"].apply(
            lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-]", " ", t.lower())).strip() if isinstance(t, str) else "")
        df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
        df = df[(df["Year"] >= ph.jahr_min) & (df["Year"] <= ph.jahr_max)].copy()
        df = df[df["text_clean"].str.split().str.len() >= 10].reset_index(drop=True)
        return df[["text", "Year"]]

    def _ds2(self, erst):
        """DS2 A3 je Topic mit den Zeilen aus schritt2_18.kandidaten, fuer ein gegebenes erstes Jahr je Phrase des
        Vokabulars der Phase. Rueckgabe: Werte je Topic, je Dokument das Kennzeichen neu je Phraseneintrag, Zeilennummer
        je Eintrag."""
        bk, K, lab = self.bk, self.K, self.labels
        tids = sorted(set(lab[lab >= 0].tolist()))
        pos = {t: np.where(lab == t)[0] for t in tids}
        jahr_k = K.jahr
        Pk = K.M["phrasen"]
        zeile = np.repeat(np.arange(Pk.shape[0]), np.diff(Pk.indptr))
        neu = erst[Pk.indices] >= (jahr_k[zeile] - bk.NEU_FENSTER)
        laenge_p = np.diff(Pk.indptr).astype(float)
        mit_p = laenge_p > 0
        anteil_neu = np.full(Pk.shape[0], np.nan)
        anteil_neu[mit_p] = np.bincount(zeile, weights=neu, minlength=Pk.shape[0])[mit_p] / laenge_p[mit_p]
        neu_norm = np.full(Pk.shape[0], np.nan)
        for y in np.unique(jahr_k[mit_p]):
            w = np.where(mit_p & (jahr_k == y))[0]
            neu_norm[w] = anteil_neu[w] - anteil_neu[w].mean()
        werte = {}
        for t in tids:
            p = pos[t]
            jt = K.jahr[p]
            okn = (jt >= bk.NEU_AB) & ~np.isnan(neu_norm[p])
            werte[t] = float(neu_norm[p][okn].mean()) if okn.any() else np.nan
        return pd.Series(werte, name="DS2_A3").rename_axis("topic"), neu, zeile

    def ds2_feldweit(self):
        """DS2 mit dem ersten Jahr jeder Phrase aus allen frueheren Phasen des Feldes und der eigenen Phase; alles Uebrige
        wie in V2.6 (Fenster, Dokumente ab NEU_AB, Normierung je Jahrgang). Pruefbericht vom 21.12.2026, Nr. 30: DS2
        sucht das erste Jahr nur in der eigenen Phase, was im Feld schon frueher stand, gilt dort wieder als neu.
        Rueckgabe None fuer die erste Phase. Sonst ein Woerterbuch mit den Werten je Topic nach beiden Fassungen, den
        Zugehoerigkeiten mit der Fassung ueber das Feld (fehlende Werte durch den Median ersetzt wie in Schritt 2; die
        gueltigen Plaetze sind die des Laufs) und Kennzahlen. Zwei Selbsttests brechen ab, wenn sie scheitern: Die Texte
        der eigenen Phase muessen sich mit dem Leseweg fuer fruehere Phasen genau wiedergeben lassen, und die Rechnung
        mit dem ersten Jahr aus der eigenen Phase muss DS2 des Laufs wiedergeben."""
        bk, K, phs = self.bk, self.K, self.bt.phs
        frueher = [ph for ph in phs.FELD.phasen if ph.nr < phs.PHASE]
        if not frueher:
            return None
        eigen = self._texte_der_phase(phs.PHASE_T)
        if (len(eigen) != len(self.df) or not (eigen["text"].to_numpy() == self.df["text"].to_numpy()).all()
                or not (eigen["Year"].to_numpy() == self.df["Year"].to_numpy()).all()):
            raise SystemExit("ds2_feld: Der Leseweg fuer fruehere Phasen gibt die Dokumente der eigenen Phase nicht wieder")
        ph_eigen = [bk.phrasen(x) for x in self.df["text"].fillna("")]
        dfz = Counter(q for s in ph_eigen for q in s)
        vok = sorted(q for q, c in dfz.items() if bk.MIN_DF <= c <= bk.MAX_DF * len(ph_eigen))
        Pk = K.M["phrasen"]
        if len(vok) != Pk.shape[1]:
            raise SystemExit("ds2_feld: Phrasenvokabular passt nicht zum Zwischenspeicher")
        # erstes Jahr in der eigenen Phase, wie in kandidaten()
        Pc = Pk.tocsc()
        erst = np.full(Pc.shape[1], 10 ** 6, dtype=np.int64)
        belegt = np.diff(Pc.indptr) > 0
        if belegt.any():
            erst[belegt] = np.minimum.reduceat(K.jahr[Pc.indices], Pc.indptr[:-1][belegt])
        phase_werte, neu_phase, zeile = self._ds2(erst)
        d = _abstand(_rundreise(phase_werte.to_frame())["DS2_A3"].to_numpy(float), self.ref0["DS2_A3"].to_numpy(float)) \
            if list(phase_werte.index) == list(self.ref0.index) else float("inf")
        if not d <= 1e-12:
            raise SystemExit("ds2_feld: Die Rechnung mit dem ersten Jahr aus der eigenen Phase gibt DS2 des Laufs nicht wieder")
        # erstes Jahr in den frueheren Phasen, fuer die Phrasen des Vokabulars
        index = {q: j for j, q in enumerate(vok)}
        erst_frueher = np.full(len(vok), 10 ** 6, dtype=np.int64)
        dokumente = {}
        for ph in frueher:
            texte = self._texte_der_phase(ph)
            dokumente[str(ph.nr)] = int(len(texte))
            for text, jahr in zip(texte["text"], texte["Year"].astype(int)):
                for q in bk.phrasen(text):
                    j = index.get(q)
                    if j is not None and jahr < erst_frueher[j]:
                        erst_frueher[j] = jahr
        erst_feld = np.minimum(erst, erst_frueher)
        feld_werte, neu_feld, _ = self._ds2(erst_feld)
        feld_werte = _rundreise(feld_werte.to_frame())["DS2_A3"]
        phase_werte = _rundreise(phase_werte.to_frame())["DS2_A3"]
        # Anteil der als neu gezaehlten Phraseneintraege, die mit dem ersten Jahr aus dem Feld nicht mehr neu sind:
        # in den Dokumenten, die in DS2 eingehen (ab NEU_AB, mit Topic)
        zaehlt = (K.jahr[zeile] >= bk.NEU_AB) & (self.labels[zeile] >= 0)
        neu_n = int((neu_phase & zaehlt).sum())
        aelter_n = int((neu_phase & ~neu_feld & zaehlt).sum())
        X = self.X0.copy()
        median = feld_werte.median()
        ersetzt = int(feld_werte.isna().sum())
        X["DS2"] = feld_werte.fillna(0.5 if median != median else median).reindex(X.index).to_numpy()
        memb = schicht18.memberships(X[list(self.X0.columns)], self.gueltig0)
        return {"phase_werte": phase_werte, "feld_werte": feld_werte, "zugehoerigkeiten": memb,
                "fruehere_phasen": [ph.nr for ph in frueher], "dokumente_frueher": dokumente,
                "phrasen_im_vokabular": int(len(vok)), "phrasen_mit_frueherem_jahr": int((erst_frueher < erst).sum()),
                "neu_eintraege": neu_n, "neu_eintraege_im_feld_aelter": aelter_n, "ersetzt": ersetzt,
                "streuung_feld": float(feld_werte.std()) if feld_werte.notna().sum() > 1 else float("nan"),
                "ds2_zaehlt_im_lauf": bool("DS2" in self.gueltig0)}

    def _dokumente_schritt1(self):
        """Dokumente der Phase, wie Schritt 1 sie liest: die bereinigte Phasendatei, gelesen und gefiltert wie in
        step01_topic_modeling.load_and_clean. Daraus entstehen dort die Begriffe der Topics; Schritt 2 liest die rohe
        Fassung. Beide behalten dieselben Dokumente in derselben Folge (das prueft der Treiber vor der Einheitenbildung,
        hier noch einmal an Zahl, Jahr und Kennung), der Text kann sich unterscheiden. Der Lesezugriff steht vorher im
        Zugriffsprotokoll."""
        if getattr(self, "_s1_df", None) is None:
            phs = self.bt.phs
            pfad = phs.LAUF / phs.PHASE_T.daten_bereinigt
            if not Path(pfad).is_file():
                raise SystemExit(f"uebergaenge: bereinigte Phasendatei fehlt ({phs.PHASE_T.daten_bereinigt})")
            s18.protokolliere(pfad, "bereinigte Phasendatei fuer die Begriffe der Topics wie in Schritt 1 (Analyse uebergaenge)",
                              phs.LAUF_ID, phs.FELD.name, phs.PHASE)
            df = pd.read_csv(pfad)
            df["text"] = df["Title"].fillna("") + ". " + df["Abstract"].fillna("")
            df["text_clean"] = df["text"].apply(
                lambda t: re.sub(r"\s+", " ", re.sub(r"[^a-z0-9\s\-]", " ", t.lower())).strip() if isinstance(t, str) else "")
            df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
            df = df[(df["Year"] >= phs.JAHR_MIN) & (df["Year"] <= phs.JAHR_MAX)].copy()
            df = df[df["text_clean"].str.split().str.len() >= 10].reset_index(drop=True)
            gleich = len(df) == len(self.df) and bool((df["Year"].to_numpy() == self.df["Year"].to_numpy()).all())
            if gleich and "UID" in df.columns and "UID" in self.df.columns:
                gleich = bool((df["UID"].astype(str).to_numpy() == self.df["UID"].astype(str).to_numpy()).all())
            if not gleich:
                raise SystemExit("uebergaenge: Die bereinigte Phasendatei behaelt nicht dieselben Dokumente in derselben Folge wie "
                                 "die rohe; die Begriffe der Topics lassen sich nicht wie in Schritt 1 bilden")
            self._s1_df = df[["text_clean", "Year"]]
        return self._s1_df

    def abgleichswerte(self, labels):
        """Begriffe und Zentroide je Topic einer Zuordnung, wie Schritt 1 sie fuer den Abgleich der Phasen schreibt: die
        Begriffe aus step01_topic_modeling.compute_topic_keywords auf der bereinigten Phasendatei (topic_keywords.csv), die
        Zentroide als Mittel der Einbettungen je Topic wie in step01b_cross_phase_matching.try_load_topic_centroids."""
        import step01_topic_modeling as s1
        labels = np.asarray(labels)
        with contextlib.redirect_stdout(io.StringIO()):
            begriffe, _ = s1.compute_topic_keywords(self._dokumente_schritt1(), labels)
        tids = sorted(set(labels[labels >= 0].tolist()))
        emb = np.asarray(self.emb)
        zentroide = np.zeros((len(tids), emb.shape[1]), dtype=np.float64)
        for i, t in enumerate(tids):
            zentroide[i] = emb[labels == t].mean(axis=0)
        return {"topics": np.asarray(tids, dtype=np.int64), "begriffe": [[w for w, _ in begriffe.get(t, [])] for t in tids],
                "zentroide": zentroide, "n": np.asarray([int((labels == t).sum()) for t in tids], dtype=np.int64)}

    def abgleichswerte_selbsttest(self):
        """Geben die Begriffe fuer die Zuordnung des Laufs die Begriffe des Laufs wieder (topic_keywords.csv aus Schritt 1,
        je Topic dieselben Begriffe in derselben Folge)? Der Abgleich der Phasen rechnet mit diesen Begriffen; weichen sie
        ab, sind die Uebergaenge ueber die Clusterungen nicht mit denen des Laufs vergleichbar."""
        import config
        phs = self.bt.phs
        datei = Path(self.bt.REF) / "topic_keywords.csv"
        if not datei.is_file():
            return {"bestanden": False, "grund": "topic_keywords.csv des Laufs fehlt", "topics": 0, "topics_abweichend": None}
        soll = pd.read_csv(phs.lies(datei, "Begriffe der Topics des Laufs (Selbsttest der Analyse uebergaenge)"),
                           dtype={"keyword": str}, keep_default_na=False)
        soll = soll[soll["topic"] != -1]
        je = {int(t): g["keyword"].tolist()[:config.CTFIDF_TOP_N_WORDS] for t, g in soll.groupby("topic", sort=True)}
        w = self.abgleichswerte(self.labels)
        ist = {int(t): list(b)[:config.CTFIDF_TOP_N_WORDS] for t, b in zip(w["topics"].tolist(), w["begriffe"])}
        anders = sorted(t for t in set(je) | set(ist) if je.get(t) != ist.get(t))
        menge = sorted(t for t in set(je) | set(ist) if set(je.get(t) or []) != set(ist.get(t) or []))
        return {"bestanden": bool(not anders), "topics": int(len(ist)), "topics_abweichend": int(len(anders)),
                "topics_mit_anderen_begriffen": int(len(menge)), "erste_abweichende": anders[:5]}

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
