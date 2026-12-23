#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
phasenwahl.py: Bruchpunkte und Phasen aus dem Publikationsverlauf eines Feldes.

Das Modul prueft den Korpus eines Feldes: Es zaehlt die Publikationen je Jahr, bestimmt
die Bruchpunkte im Wachstum und gibt die Phasen als Tabelle und als Abbildung aus.

Verfahren in Kurzform
  1. Reihe. Publikationen je Jahr bis zum letzten Jahr des Korpus. Beginn: das erste
     Jahr, ab dem die Mehrheit der Publikationen ein Abstract hat. Web of Science erfasst
     Abstracts seit 1991, aeltere Jahreswerte sind nicht vergleichbar; der Beginn folgt
     aus dem Korpus selbst. Ohne Angaben zu Abstracts: ab dem Jahr nach der ersten
     Publikation. Jahre ohne Publikation bleiben in der Reihe, es gibt keine Schwelle
     fuer die Zahl der Publikationen.
  2. Modell. Die Jahreswerte sind Zaehlungen. Ihr Erwartungswert folgt einer stetigen,
     stueckweise linearen Funktion auf der log-Skala, Bruchpunkte an ganzen Jahren
     (Joinpoint-Regression, Kim et al. 2000, hier als Zaehlmodell mit log-Link). Die
     Steigung eines Abschnitts ist die Wachstumsrate. Varianz: mu + s2 mu^2, also
     Zaehlstreuung plus uebrige Streuung s2. Fruehe Jahre mit wenigen Publikationen
     zaehlen dadurch von selbst wenig.
  3. Zahl der Bruchpunkte. Folge von Tests: null gegen mehr, dann einer gegen mehr und so
     weiter. Jede Stufe passt das Modell mit k Bruchpunkten an, schaetzt s2 aus dessen
     Abweichungen und prueft es gegen k+1 und k+2 Bruchpunkte gemeinsam (kleinster
     p-Wert). Die Vergleichsverteilung entsteht durch zufaelligen Vorzeichenwechsel der
     Abweichungen; jede Abweichung bleibt dabei in ihrem Jahr. Die Folge endet, sobald
     eine Stufe nicht verwirft. Es gibt keine gesetzte Hoechstzahl und keine inhaltliche
     Mindestlaenge; es gilt nur die technische Untergrenze, ohne die sich ein Abschnitt
     nicht schaetzen laesst (zwei Jahreswerte zwischen zwei Bruchpunkten und bis zum Rand).
  4. Letztes Jahr. Alle Jahre des Korpus gehen in die Anpassung ein (Einstellung "drin",
     Festlegung vom 18.12.2026). Zur Einordnung wird die Reihe zusaetzlich ohne das letzte
     Jahr geschaetzt und fortgeschrieben; liegt der Wert des letzten Jahres klar unter der
     Fortschreibung, nennt der Bericht das und dazu die Bruchjahre ohne dieses Jahr. Mit
     "pruefen" entscheidet diese Pruefung, ob das Jahr in die Anpassung eingeht; mit "raus"
     bleibt es in jedem Fall draussen. Das Jahr zaehlt immer zur letzten Phase.
  5. Unsicherheit. Intervalle fuer Bruchjahre und Wachstumsraten aus Resampling. Die Intervalle
     der Bruchjahre halten ihr Niveau. Die der Wachstumsraten sind bei kurzen Reihen zu eng
     (bei 36 Jahreswerten enthalten sie den wahren Wert in 86 bis 93 statt 95 Prozent der
     Faelle). Der Befehl eiche misst das an Reihen aus dem angepassten Modell und waehlt das
     Niveau der Ziehungen so, dass die Intervalle 95 Prozent erreichen; ohne Eichung heissen
     sie in Tabelle, Abbildung und Bericht Naeherung.
  6. Pruefungen. Autokorrelation der Abweichungen, Variante mit autokorrelierten Fehlern
     (Kim et al. 2000, Abschnitt 2.3), Informationskriterien zum Vergleich, Stabilitaet
     gegenueber den technischen Einstellungen.

Warum nicht einfach kleinste Quadrate auf log y mit Permutationstest (Kim et al. 2000)?
Bei Reihen, die mit einer Handvoll Publikationen je Jahr beginnen, verwirft dieser Test
ohne jeden Bruchpunkt in 11 bis 14 statt in 5 Prozent der Faelle: Der Logarithmus kleiner
Zaehlwerte ist verzerrt, und die standardisierten Abweichungen kleiner und grosser Jahre
sind nicht vertauschbar. Das Zaehlmodell mit Vorzeichenwechsel haelt die 5 Prozent
(pruefung/simulation.py).

Aufruf
  python3 phasenwahl.py lauf    --korpus feld.csv --feld quantum --ordner ausgabe
  python3 phasenwahl.py zaehle  --korpus feld.csv --feld quantum --aus jahreswerte.json
  python3 phasenwahl.py waehle  --jahreswerte jahreswerte.json --ordner ausgabe
  python3 phasenwahl.py zeichne --ergebnis ergebnis.json --aus abbildung
  python3 phasenwahl.py eiche   --ergebnis ergebnis.json --ordner ausgabe

Abhaengigkeiten: numpy; matplotlib nur fuer die Abbildung.
"""
import argparse
import csv
import datetime
import hashlib
import io
import json
import math
import os
import sys
import time

import numpy as np

VERSION = "1.2"
STAND = "2026-12-23"
MEDIAN_CHI2_1 = 0.454936423119572  # Median der Chi-Quadrat-Verteilung mit einem Freiheitsgrad
SAAT = 20261217


# --------------------------------------------------------------------------------------
# Reihe
# --------------------------------------------------------------------------------------

def reihe_bilden(jahre, werte, beginn="auto", ende=None, mit_abstract=None, anteil=0.5):
    """Zusammenhaengende Jahresreihe aus Jahreswerten. Fehlende Jahre zaehlen als 0.

    beginn:
      "abstract"     ab dem ersten Jahr, ab dem in jedem Jahr mindestens die Haelfte der
                     Publikationen ein Abstract hat. Web of Science erfasst Abstracts erst
                     seit 1991; eine Topic-Suche findet aeltere Publikationen nur ueber den
                     Titel, die Jahreswerte davor sind deshalb nicht vergleichbar
                     (Haunschild, Bornmann und Marx 2016; Liu 2021). Der Beginn folgt hier
                     aus dem Korpus selbst. Liegt er nicht nach der ersten Publikation,
                     gilt "nach_erster".
      "nach_erster"  ab dem Jahr nach der ersten Publikation; Jahre ohne Publikation bleiben
                     drin. Das Jahr der ersten Publikation legt den Beginn fest und waere
                     deshalb immer mindestens 1; ohne es ist die Reihe frei von dieser Auswahl.
      "erste"        ab dem Jahr der ersten Publikation.
      "nach_null"    ab dem ersten Jahr, ab dem jedes Jahr mindestens eine Publikation hat.
      ganze Zahl N   ab dem ersten Jahr, ab dem jedes Jahr mindestens N Publikationen hat.
      "auto"         "abstract", wenn die Zahl der Publikationen mit Abstract je Jahr
                     vorliegt, sonst "nach_erster".
    ende begrenzt das letzte Jahr.
    """
    d, da = {}, {}
    for i, (j, w) in enumerate(zip(jahre, werte)):
        d[int(j)] = d.get(int(j), 0) + int(w)
        if mit_abstract is not None:
            da[int(j)] = da.get(int(j), 0) + int(mit_abstract[i])
    if not d:
        raise ValueError("keine Jahreswerte")
    j0, j1 = min(d), max(d)
    if ende is not None:
        j1 = min(j1, int(ende))
    alle = np.arange(j0, j1 + 1)
    y = np.array([d.get(int(j), 0) for j in alle], dtype=float)
    pos = np.nonzero(y >= 1)[0]
    if pos.size == 0:
        raise ValueError("keine Publikation in den Jahreswerten")
    regel = beginn
    if regel == "auto":
        regel = "abstract" if mit_abstract is not None else "nach_erster"
    zusatz = {}
    if regel == "abstract":
        if mit_abstract is None:
            raise ValueError("der Beginn 'abstract' braucht die Zahl der Publikationen mit Abstract je Jahr")
        ma = np.array([da.get(int(j), 0) for j in alle], dtype=float)
        quote = np.where(y > 0, ma / np.maximum(y, 1.0), np.nan)
        unter = np.nonzero((y > 0) & (quote < anteil))[0]
        start = 0 if unter.size == 0 else int(unter[-1]) + 1
        if start <= int(pos[0]):
            regel, start = "nach_erster", int(pos[0]) + 1
        else:
            um = range(max(start - 3, 0), min(start + 3, alle.size))
            zusatz = {"anteil_schwelle": anteil,
                      "anteil_mit_abstract_um_den_beginn": {str(int(alle[i])): (None if y[i] == 0 else round(float(quote[i]), 3)) for i in um}}
    elif regel == "erste":
        start = int(pos[0])
    elif regel == "nach_erster":
        start = int(pos[0]) + 1
    else:
        schwelle = 1 if regel == "nach_null" else int(regel)
        unter = np.nonzero(y < schwelle)[0]
        start = 0 if unter.size == 0 else int(unter[-1]) + 1
    if start >= alle.size:
        raise ValueError("kein Jahr erfuellt die Bedingung fuer den Beginn der Reihe")
    info = {"erstes_jahr_daten": int(j0), "letztes_jahr_daten": int(j1), "erste_publikation": int(alle[pos[0]]),
            "beginn": int(alle[start]), "beginn_regel": str(regel),
            "jahre_ohne_publikation_in_der_reihe": int((y[start:] < 1).sum()),
            "publikationen_vor_beginn": int(y[:start].sum())}
    info.update(zusatz)
    return alle[start:].astype(float), y[start:], info


# --------------------------------------------------------------------------------------
# Varianzmodell und Gewichte
# --------------------------------------------------------------------------------------

def varianz(y, s2):
    """Var(log y_t) = 1/y_t + s2. s2 = None steht fuer gleiche Gewichte."""
    if s2 is None:
        return np.ones_like(y, dtype=float)
    return 1.0 / y + float(s2)


def entkorrelierer(v, phi=0.0):
    """Matrix L mit L Sigma L' = I fuer Sigma = D^(1/2) R(phi) D^(1/2), D = diag(v).

    phi = 0: Gewichtung allein. phi != 0: zusaetzlich Autokorrelation erster Ordnung
    (Prais-Winsten-Transformation).
    """
    n = v.size
    L = np.diag(1.0 / np.sqrt(v))
    if phi:
        P = np.eye(n)
        P[0, 0] = math.sqrt(1.0 - phi * phi)
        for i in range(1, n):
            P[i, i - 1] = -phi
        L = P @ L
    return L


def _nullstelle_fallend(f, hi=1e-6):
    """Nullstelle einer fallenden Funktion auf [0, unendlich); 0, wenn f(0) <= 0."""
    if f(0.0) <= 0.0:
        return 0.0
    lo = 0.0
    while f(hi) > 0.0:
        lo, hi = hi, hi * 4.0
        if hi > 1e6:
            return hi
    for _ in range(80):
        mi = 0.5 * (lo + hi)
        if f(mi) > 0.0:
            lo = mi
        else:
            hi = mi
    return 0.5 * (lo + hi)


def _beta_gestutzt(c):
    """Erwartungswert von min(Z^2, c^2) fuer eine Standardnormalverteilung."""
    Phi = 0.5 * (1.0 + math.erf(c / math.sqrt(2.0)))
    phi = math.exp(-0.5 * c * c) / math.sqrt(2.0 * math.pi)
    return (2.0 * Phi - 1.0) - 2.0 * c * phi + c * c * 2.0 * (1.0 - Phi)


def s2_aus_differenzen(z, y, c=2.5):
    """Uebrige Streuung s2 aus den zweiten Differenzen der log-Werte, ohne Modell.

    Fuer eine stueckweise lineare Funktion haben die zweiten Differenzen
    d_t = z_(t-1) - 2 z_t + z_(t+1) den Erwartungswert 0, ausser an einem Bruchpunkt.
    Bei unabhaengigen Abweichungen ist ihre Varianz q_t + 6 s2 mit der Zaehlstreuung
    q_t = 1/y_(t-1) + 4/y_t + 1/y_(t+1). s2 loest die Momentengleichung
        Summe_t  w_t * ( min(d_t^2 / (q_t + 6 s2), c^2) - beta_c ) = 0,
    mit den Informationsgewichten w_t = 1 / (q_t + 6 s2): Jahre mit vielen Publikationen
    sagen viel ueber s2, Jahre mit wenigen fast nichts. Das Stutzen bei c^2 begrenzt den
    Einfluss einzelner Bruchpunkte und Ausreisser; beta_c gleicht es im Mittel aus.
    Reicht die Zaehlstreuung allein, ist s2 = 0.
    """
    if z.size < 5:
        return 0.0
    d2 = (z[:-2] - 2.0 * z[1:-1] + z[2:]) ** 2
    q = 1.0 / y[:-2] + 4.0 / y[1:-1] + 1.0 / y[2:]
    beta = _beta_gestutzt(c)
    s2 = 0.0
    for _ in range(100):
        w = 1.0 / (q + 6.0 * s2)
        neu = _nullstelle_fallend(lambda x: float((w * (np.minimum(d2 / (q + 6.0 * x), c * c) - beta)).sum()))
        if abs(neu - s2) <= 1e-12 + 1e-6 * s2:
            s2 = neu
            break
        s2 = neu
    return float(s2)


def anpassung(t, z, L, pos):
    """Kleinste Quadrate im entkorrelierten Raum fuer Bruchpunkte an den Positionen pos."""
    n = t.size
    tc = t - t.mean()
    X = np.column_stack([np.ones(n), tc] + [np.maximum(t - t[i], 0.0) for i in pos])
    Xw, zw = L @ X, L @ z
    beta, *_ = np.linalg.lstsq(Xw, zw, rcond=None)
    fw = Xw @ beta
    res = zw - fw
    steig = np.cumsum(np.concatenate([[beta[1]], beta[2:]]))
    return {"beta": beta, "X": X, "Xw": Xw, "fit": X @ beta, "fit_w": fw, "res_w": res,
            "rss": float(res @ res), "steigungen": steig}


# --------------------------------------------------------------------------------------
# Vollstaendige Suche ueber alle Lagen der Bruchpunkte
# --------------------------------------------------------------------------------------

class Suche:
    """Vollstaendige Suche nach den besten Bruchpunkten an ganzen Jahren.

    Positionen i = 0..n-1 der Reihe. Zulaessig: mindestens m_rand Jahreswerte zwischen
    einem Bruchpunkt und dem Rand und mindestens m_zw Jahreswerte zwischen zwei
    Bruchpunkten, den Bruchpunkt selbst nicht mitgezaehlt. Die Suche laeuft als Baum:
    Jede Lage mit k Bruchpunkten erweitert eine Lage mit k-1 Bruchpunkten um einen
    weiteren rechts davon. Je Knoten kostet das eine Orthogonalisierung und ein Produkt
    mit allen Datenspalten, die erklaerte Quadratsumme ergibt sich als Summe.
    """

    def __init__(self, t, L, m_rand=2, m_zw=2):
        t = np.asarray(t, dtype=float)
        n = t.size
        self.t, self.n = t, n
        self.m_rand, self.m_zw = int(m_rand), int(m_zw)
        if self.m_rand < 1 or self.m_zw < 0:
            raise ValueError("m_rand muss mindestens 1, m_zw mindestens 0 sein")
        tc = t - t.mean()
        self.pos = np.arange(self.m_rand, n - self.m_rand)
        X0 = L @ np.column_stack([np.ones(n), tc])
        self.Q0, _ = np.linalg.qr(X0)
        if self.pos.size:
            self.C = L @ np.maximum(t[:, None] - t[self.pos][None, :], 0.0)
        else:
            self.C = np.zeros((n, 0))
        self.cnorm = np.sqrt((self.C ** 2).sum(0))
        c = self.pos.size
        k_lage = 0 if c == 0 else 1 + (c - 1) // (self.m_zw + 1)
        self.k_tech = int(max(0, min(k_lage, n - 3)))  # hoechstens n - 3, damit Freiheitsgrade bleiben
        self.knoten = 0

    def beste(self, Y, K, mit_lagen=False):
        """Groesste erklaerte Quadratsumme je Zahl der Bruchpunkte 0..K und je Datenspalte.

        Y: (n, B) im entkorrelierten Raum. Rueckgabe: ss (K+1, B), lagen (Liste der besten
        Positionen je k fuer Spalte 0) und, mit mit_lagen, die besten Positionen der
        Stufe K fuer jede Spalte als Feld (B, K).
        """
        Y = np.ascontiguousarray(Y, dtype=float)
        if Y.ndim == 1:
            Y = Y[:, None]
        B = Y.shape[1]
        K = int(min(K, self.k_tech))
        ss = np.full((K + 1, B), -np.inf)
        lagen = [None] * (K + 1)
        ss[0] = ((self.Q0.T @ Y) ** 2).sum(0)
        lagen[0] = ()
        alle = np.full((B, K), -1, dtype=np.int64) if (mit_lagen and K >= 1) else None
        self.knoten = 0
        if K >= 1:
            self._rek(self.Q0, ss[0].copy(), 0, 1, (), Y, K, ss, lagen, alle)
        return ss, lagen, alle

    def _melde(self, S, tiefe, pfad, idx, ss, lagen, alle):
        """Traegt die Quadratsummen S (Kinder x Spalten) der Ebene tiefe in die Bestwerte ein."""
        m = S.max(0)
        j0 = int(np.argmax(S[:, 0]))
        if S[j0, 0] > ss[tiefe, 0]:
            lagen[tiefe] = pfad + (int(self.pos[idx[j0]]),)
        if alle is not None:
            besser = m > ss[tiefe]
            if besser.any():
                j = np.argmax(S[:, besser], axis=0)
                if pfad:
                    alle[besser, :-1] = np.array(pfad, dtype=np.int64)
                alle[besser, -1] = self.pos[idx[j]]
        np.maximum(ss[tiefe], m, out=ss[tiefe])
        self.knoten += S.shape[0]

    def _rek(self, Q, ss_eltern, start, tiefe, pfad, Y, K, ss, lagen, alle):
        """Wertet alle Lagen aus, die pfad um Bruchpunkte ab Position start erweitern.

        Q: orthonormale Basis des bisherigen Modells. Die Ebene tiefe (ein weiterer
        Bruchpunkt) ergibt sich aus den gegen Q orthogonalisierten Knotenspalten U:
        Zuwachs (u'y)^2 / (u'u). Ist die uebernaechste Ebene die letzte, folgt sie ohne
        weitere Orthogonalisierung aus den Skalarprodukten G = U'U und W = U'Y:
        Zuwachs (w_b - g_ab w_a / g_aa)^2 / (g_bb - g_ab^2 / g_aa).
        """
        c = self.pos.size
        idx = np.arange(start, c)
        if idx.size == 0:
            return
        U = self.C[:, idx]
        U = U - Q @ (Q.T @ U)
        U = U - Q @ (Q.T @ U)
        g = (U ** 2).sum(0)
        ok = g > (1e-10 * self.cnorm[idx]) ** 2
        if not ok.all():
            idx, U, g = idx[ok], U[:, ok], g[ok]
            if idx.size == 0:
                return
        W = U.T @ Y
        S1 = W * W
        S1 /= g[:, None]
        S1 += ss_eltern
        self._melde(S1, tiefe, pfad, idx, ss, lagen, alle if tiefe == K else None)
        if tiefe == K:
            return
        schritt = self.m_zw + 1
        if tiefe == K - 1:
            G = U.T @ U
            for a in range(idx.size):
                b0 = int(np.searchsorted(idx, idx[a] + schritt))
                if b0 >= idx.size:
                    break
                gab = G[a, b0:]
                den = g[b0:] - gab * gab / g[a]
                den = np.where(den > 1e-10 * g[b0:], den, np.inf)
                S2 = W[b0:] - (gab / g[a])[:, None] * W[a][None, :]
                S2 *= S2
                S2 /= den[:, None]
                S2 += S1[a]
                self._melde(S2, K, pfad + (int(self.pos[idx[a]]),), idx[b0:], ss, lagen, alle)
            return
        for a in range(idx.size):
            nxt = int(idx[a]) + schritt
            if nxt < c:
                self._rek(np.column_stack([Q, U[:, a] / math.sqrt(g[a])]), S1[a], nxt, tiefe + 1,
                          pfad + (int(self.pos[idx[a]]),), Y, K, ss, lagen, alle)


# --------------------------------------------------------------------------------------
# Zaehlmodell: Erwartungswert exp(stueckweise linear), Varianz mu + s2 mu^2
# --------------------------------------------------------------------------------------

def _abweichung(y, mu, s2):
    """Quasi-Devianz des Zaehlmodells (Poisson fuer s2 = 0, sonst negativ-binomial mit festem s2)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        t1 = np.where(y > 0, y * np.log(np.where(y > 0, y, 1.0) / mu), 0.0)
    if s2 > 0:
        t2 = (y + 1.0 / s2) * np.log((1.0 + s2 * y) / (1.0 + s2 * mu))
        return 2.0 * float((t1 - t2).sum())
    return 2.0 * float((t1 - (y - mu)).sum())


def _arbeitswerte(y, eta, s2):
    """Arbeitswert und seine Varianz an der Stelle eta: z = eta + (y - mu)/mu, Var(z) = 1/mu + s2."""
    mu = np.exp(np.clip(eta, -30.0, 30.0))
    return eta + (y - mu) / mu, 1.0 / mu + s2, mu


def _irls_fest(t, y, s2, pos, eta, max_iter=200, tol=1e-9):
    """Anpassung des Zaehlmodells fuer feste Bruchpunkte durch wiederholte gewichtete kleinste Quadrate.

    Der Startwert eta muss nicht im Modell liegen (etwa log(y + 0.5)). Der erste Schritt
    wird deshalb ohne Bedingung angenommen; erst danach, innerhalb des Modells, wird ein
    Schritt halbiert, falls er die Quasi-Devianz erhoehen wuerde.
    """
    eta = np.clip(eta, -30.0, 30.0)
    dev = None
    for it in range(max_iter):
        z, v, _ = _arbeitswerte(y, eta, s2)
        ziel = np.clip(anpassung(t, z, np.diag(1.0 / np.sqrt(v)), pos)["fit"], -30.0, 30.0)
        if dev is None:
            neu, dev_neu = ziel, _abweichung(y, np.exp(ziel), s2)
        else:
            schritt = 1.0
            for _ in range(40):
                neu = eta + schritt * (ziel - eta)
                dev_neu = _abweichung(y, np.exp(neu), s2)
                if dev_neu <= dev + 1e-10 * (1.0 + abs(dev)):
                    break
                schritt *= 0.5
        d = float(np.max(np.abs(neu - eta)))
        eta, dev = neu, dev_neu
        if it >= 1 and d < tol:
            break
    return eta, dev


def _zaehl_fest(t, y, s2, k, m_rand, m_zw):
    """Bestes Zaehlmodell mit k Bruchpunkten bei fester uebriger Streuung s2."""
    eta = np.log(y + 0.5)
    gesehen, pos, dev = {}, None, None
    for _ in range(40):
        z, v, _ = _arbeitswerte(y, eta, s2)
        L = np.diag(1.0 / np.sqrt(v))
        su = Suche(t, L, m_rand, m_zw)
        kk = min(int(k), su.k_tech)
        _, lagen, _ = su.beste(L @ z, kk)
        neu = tuple(lagen[kk])
        if neu == pos:
            break
        if neu in gesehen:
            pos = min(gesehen, key=lambda q: gesehen[q][1])
            eta, dev = gesehen[pos]
            break
        eta, dev = _irls_fest(t, y, s2, neu, eta)
        gesehen[neu] = (eta, dev)
        pos = neu
    z, v, mu = _arbeitswerte(y, eta, s2)
    pearson = float((((y - mu) ** 2) / (mu + s2 * mu * mu)).sum())
    return {"pos": tuple(pos), "eta": eta, "mu": mu, "z": z, "v": v, "abweichung": float(dev), "pearson": pearson,
            "s2": float(s2)}


def s2_moment(y, mu, fg):
    """Uebrige Streuung s2 so, dass die Pearson-Quadratsumme den Freiheitsgraden fg entspricht; 0, wenn die Zaehlstreuung reicht."""
    if fg <= 0:
        return 0.0
    return float(_nullstelle_fallend(lambda s2: float((((y - mu) ** 2) / (mu + s2 * mu * mu)).sum()) - fg))


def zaehl_anpassung(t, y, s2, k, m_rand=2, m_zw=2):
    """Bestes Zaehlmodell mit k Bruchpunkten: Suche der Lage und Anpassung im Wechsel.

    Die Jahreswerte sind Zaehlungen. Das Modell beschreibt ihren Erwartungswert,
    log E[y_t] stueckweise linear, mit Var(y_t) = mu_t + s2 mu_t^2. Der Logarithmus
    kleiner Zaehlwerte wird nie gebildet, deshalb verzerren fruehe Jahre mit wenigen
    Publikationen die Anpassung nicht, und Jahre ohne Publikation koennen in der Reihe
    bleiben. Am jeweiligen Stand wird das Modell linearisiert (Arbeitswert z, Varianz
    1/mu + s2); darin findet die vollstaendige Suche die beste Lage, dann wird fuer diese
    Lage bis zur Konvergenz angepasst. Das endet, wenn die Suche am konvergierten Stand
    dieselbe Lage liefert.

    s2 = "moment": s2 wird gemeinsam mit dem Modell geschaetzt, so dass die
    Pearson-Quadratsumme den Freiheitsgraden n - (2k + 2) entspricht. Der Wert haengt
    dann nur von den Betraegen der Abweichungen ab, nicht von ihren Vorzeichen.
    """
    if s2 != "moment":
        return _zaehl_fest(t, y, float(s2), k, m_rand, m_zw)
    akt = s2_aus_differenzen(np.log(y + 0.5), y + 0.5)
    na = None
    for _ in range(30):
        na = _zaehl_fest(t, y, akt, k, m_rand, m_zw)
        neu = s2_moment(y, na["mu"], t.size - (2 * len(na["pos"]) + 2))
        if abs(neu - akt) <= 1e-9 + 1e-4 * akt:
            break
        akt = neu
    return na


# --------------------------------------------------------------------------------------
# Permutationstest einer Stufe und Folge der Stufen
# --------------------------------------------------------------------------------------

def teststufe(t, z, v, k0, *, B, rng, m_rand=2, m_zw=2, vorschau=2, fehler="unabhaengig", B_erst=None, alpha=0.05,
              ziehung="permutation", s2=None):
    """Permutationstest: k0 Bruchpunkte gegen k0+1 bis k0+vorschau Bruchpunkte.

    ziehung = "permutation", nach Kim et al. (2000): Nullmodell anpassen, entkorrelierte Abweichungen permutieren,
    zur Anpassung addieren, Null- und Alternativmodell je permutierter Reihe neu suchen,
    Pruefgroesse T = RSS(k0) / RSS(k1). Bei mehreren Alternativen zaehlt der kleinste
    p-Wert, geeicht an denselben Permutationen. fehler = "ar1": Autokorrelation erster
    Ordnung aus den Abweichungen des Nullmodells geschaetzt und herausgerechnet.
    Rueckgabe None, wenn kein weiterer Bruchpunkt technisch moeglich ist.

    B_erst: Mit einer kleineren ersten Zahl von Permutationen beginnen und nur dann auf B
    erhoehen, wenn das Ergebnis nicht klar ist (p zwischen alpha/5 und 4 alpha). Liegt der
    wahre p-Wert bei alpha, faellt p aus 199 Permutationen mit weniger als einem Promille
    Wahrscheinlichkeit unter alpha/5 oder ueber 4 alpha.
    """
    if B_erst and B_erst < B:
        erst = teststufe(t, z, v, k0, B=int(B_erst), rng=rng, m_rand=m_rand, m_zw=m_zw, vorschau=vorschau,
                         fehler=fehler, alpha=alpha, ziehung=ziehung, s2=s2)
        if erst is None or erst["p"] <= alpha / 5.0 or erst["p"] >= 4.0 * alpha:
            if erst is not None:
                erst["frueh_beendet"] = True
            return erst
    n = t.size
    L = entkorrelierer(v)
    su = Suche(t, L, m_rand, m_zw)
    alts = [k for k in range(k0 + 1, k0 + vorschau + 1) if k <= su.k_tech]
    if not alts or k0 > su.k_tech:
        return None
    phi = 0.0
    if fehler == "ar1":
        # Autokorrelation erster Ordnung aus den Abweichungen des Nullmodells bei unabhaengig angenommenen
        # Fehlern (Kim et al. 2000). Aus dem groesseren Modell der Stufe geschaetzt, faellt sie zu klein aus:
        # Der Test verwirft dann ohne jeden Bruchpunkt in 17 bis 30 Prozent der Faelle (pruefung/simulation.py).
        _, lag0, _ = su.beste(L @ z, k0)
        e = anpassung(t, z, L, lag0[k0])["res_w"]
        phi = float((e[1:] * e[:-1]).sum() / max((e[:-1] ** 2).sum(), 1e-300))
        phi = max(-0.95, min(0.95, phi))
        L = entkorrelierer(v, phi)
        su = Suche(t, L, m_rand, m_zw)
    elif fehler != "unabhaengig":
        raise ValueError("fehler muss 'unabhaengig' oder 'ar1' sein")
    zw = L @ z
    K = alts[-1]
    _, lag0, _ = su.beste(zw, k0)
    a0 = anpassung(t, z, L, lag0[k0])
    Y = np.empty((n, B + 1))
    Y[:, 0] = zw
    if ziehung == "permutation":
        perm = rng.random((B, n)).argsort(axis=1)
        Y[:, 1:] = a0["fit_w"][:, None] + a0["res_w"][perm].T
    elif ziehung == "vorzeichen":
        # Jede Abweichung bleibt in ihrem Jahr und wechselt zufaellig das Vorzeichen. Das setzt keine
        # gleiche Streuung der standardisierten Abweichungen ueber die Jahre voraus.
        vz = rng.integers(0, 2, size=(n, B)) * 2.0 - 1.0
        Y[:, 1:] = a0["fit_w"][:, None] + a0["res_w"][:, None] * vz
    elif ziehung == "modell":
        # Zaehlwerte aus dem angepassten Nullmodell ziehen (negativ-binomial mit Var = mu + s2 mu^2)
        # und als Pearson-Abweichungen zur Anpassung addieren. Nur im Zaehlmodell ohne Autokorrelation.
        if s2 is None or phi:
            raise ValueError("ziehung 'modell' braucht das Zaehlmodell mit unabhaengigen Fehlern")
        mu = 1.0 / np.maximum(v - s2, 1e-300)
        lam = mu[:, None] * (rng.gamma(1.0 / s2, s2, size=(n, B)) if s2 > 0 else 1.0)
        ys = rng.poisson(lam)
        Y[:, 1:] = a0["fit_w"][:, None] + (ys - mu[:, None]) / np.sqrt(mu + s2 * mu * mu)[:, None]
    else:
        raise ValueError("ziehung muss 'permutation', 'vorzeichen' oder 'modell' sein")
    ss, lagen, _ = su.beste(Y, K)
    rss = np.maximum((Y ** 2).sum(0)[None, :] - ss, 1e-300)
    Bp = B + 1
    rang, p_alt, T_obs = [], {}, {}
    for k in alts:
        T = rss[k0] / rss[k]
        s = np.sort(T)
        ge = Bp - np.searchsorted(s, T * (1.0 - 1e-12), side="left")
        r = ge / Bp
        rang.append(r)
        p_alt[k] = float(r[0])
        T_obs[k] = float(T[0])
    minp = np.min(np.vstack(rang), axis=0)
    p = float((minp <= minp[0] + 1e-12).sum() / Bp)
    return {"k0": int(k0), "alternativen": alts, "p": p, "p_je_alternative": p_alt, "T": T_obs,
            "phi": phi, "B": int(B), "lagen": lagen, "rss": [float(x) for x in rss[:, 0]],
            "knoten": int(su.knoten), "k_tech": int(su.k_tech)}


def zahl_waehlen(t, y, s2, *, modell="zaehl", alpha=0.05, B=4999, saat=SAAT, m_rand=2, m_zw=2, vorschau=2,
                 fehler="unabhaengig", ziehung="permutation", melde=None, B_erst=None):
    """Folge der Permutationstests: 0 gegen mehr, 1 gegen mehr und so weiter.

    Die Folge endet mit der ersten Stufe, die nicht verwirft, oder an der technischen
    Obergrenze. Weil sie mit der ersten nicht verworfenen Stufe endet, ist die
    Wahrscheinlichkeit, zu viele Bruchpunkte zu waehlen, hoechstens etwa alpha.

    modell = "zaehl": Je Stufe wird das Zaehlmodell mit k0 Bruchpunkten angepasst und an
    dieser Anpassung linearisiert; der Test laeuft auf den Arbeitswerten (Score-Test, die
    Pearson-Abweichungen des Nullmodells werden neu gezogen). Mit s2 = "moment" stammt
    die uebrige Streuung jeder Stufe aus dem Nullmodell dieser Stufe. modell = "log": gewichtete kleinste Quadrate
    auf log y wie in Kim et al. (2000); nur fuer Reihen ohne kleine Zaehlwerte geeignet.
    """
    k0, stufen, grund, na = 0, [], "", None
    while True:
        rng = np.random.default_rng([int(saat), 7919, k0])
        t0 = time.time()
        if modell == "zaehl":
            na = zaehl_anpassung(t, y, s2, k0, m_rand, m_zw)
            z, v, s2_stufe = na["z"], na["v"], na["s2"]
        elif modell == "log":
            z, v = np.log(y), varianz(y, s2)
        else:
            raise ValueError("modell muss 'zaehl' oder 'log' sein")
        st = teststufe(t, z, v, k0, B=B, rng=rng, m_rand=m_rand, m_zw=m_zw, vorschau=vorschau, fehler=fehler,
                       B_erst=B_erst, alpha=alpha, ziehung=ziehung, s2=s2_stufe if modell == "zaehl" else None)
        if st is None:
            grund = "technische Obergrenze erreicht"
            break
        st["sekunden"] = round(time.time() - t0, 2)
        st["s2"] = float(s2_stufe) if modell == "zaehl" else (None if s2 is None else float(s2))
        stufen.append(st)
        if melde:
            melde("  Stufe %d gegen %s: p = %.4f (%s), %.1f s" % (
                k0, " und ".join(str(a) for a in st["alternativen"]), st["p"],
                "verworfen" if st["p"] <= alpha else "nicht verworfen", st["sekunden"]))
        if st["p"] <= alpha:
            k0 += 1
            continue
        grund = "kein weiterer Bruchpunkt gestützt"
        break
    if modell == "zaehl":
        pos = tuple(na["pos"])
    else:
        # Die letzte Stufe kennt die beste Lage fuer k0 Bruchpunkte, auch wenn sie verworfen hat und
        # die naechste Stufe technisch nicht mehr moeglich war.
        pos = tuple(stufen[-1]["lagen"][k0]) if stufen else ()
        na = {"pos": pos, "z": z, "v": v}
    return {"k": int(k0), "pos": pos, "stufen": stufen, "grund": grund, "anpassung": na}


# --------------------------------------------------------------------------------------
# Kern: Gewichte und Zahl der Bruchpunkte
# --------------------------------------------------------------------------------------

def kern(jahre, y, *, modell="zaehl", alpha=0.05, B=4999, saat=SAAT, m_rand=2, m_zw=2, vorschau=2,
         fehler="unabhaengig", gewichte="nullmodell", ziehung="vorzeichen", melde=None, B_erst=None):
    """Uebrige Streuung und Zahl der Bruchpunkte fuer eine Reihe.

    gewichte:
      "nullmodell"   (Vorgabe, nur Zaehlmodell) s2 wird in jeder Teststufe gemeinsam mit dem
                     Nullmodell dieser Stufe geschaetzt. Der Wert haengt nur von den Betraegen
                     der Abweichungen ab und passt damit zum Vorzeichenwechsel im Test.
      "differenzen"  s2 aus den zweiten Differenzen, ohne Modell.
      "poisson"      s2 = 0.
      Zahl           fester Wert fuer s2.
      "gleich"       keine Gewichtung (nur im Modell "log").
    """
    t = np.asarray(jahre, dtype=float)
    y = np.asarray(y, dtype=float)
    if modell == "zaehl":
        s2_diff = s2_aus_differenzen(np.log(y + 0.5), y + 0.5)
    else:
        if (y < 1).any():
            raise ValueError("das Modell 'log' braucht Jahreswerte von mindestens 1")
        s2_diff = s2_aus_differenzen(np.log(y), y)
    if gewichte == "nullmodell":
        s2 = "moment" if modell == "zaehl" else s2_diff
    elif gewichte == "differenzen":
        s2 = s2_diff
    elif gewichte == "gleich":
        if modell == "zaehl":
            raise ValueError("gleiche Gewichte gibt es nur im Modell 'log'")
        s2 = None
    elif gewichte == "poisson":
        s2 = 0.0
    else:
        s2 = float(gewichte)
    sel = zahl_waehlen(t, y, s2, modell=modell, alpha=alpha, B=B, saat=saat, m_rand=m_rand, m_zw=m_zw,
                       vorschau=vorschau, fehler=fehler, ziehung=ziehung, melde=melde, B_erst=B_erst)
    if modell == "zaehl":
        s2_end = float(sel["anpassung"]["s2"])
    else:
        s2_end = s2
    return {"t": t, "y": y, "s2": s2_end, "s2_differenzen": s2_diff, "k": sel["k"], "pos": tuple(sel["pos"]),
            "wahl": sel, "anpassung": sel["anpassung"], "modell": modell, "gewichte": gewichte,
            "fehler": fehler, "ziehung": ziehung}


# --------------------------------------------------------------------------------------
# Resampling: Intervalle, Autokorrelation, Fortschreibung
# --------------------------------------------------------------------------------------

def ziehe_abweichungen(res, groesse, rng):
    """Zieht aus der geglaetteten empirischen Verteilung der Abweichungen.

    Kim et al. (2022), Gleichung 4: lineare Interpolation zwischen den geordneten
    Abweichungen, mit gestutzten Enden z(0) und z(n+1).
    """
    e = np.sort(np.asarray(res, dtype=float))
    n = e.size
    q1, q3 = np.percentile(e, [25, 75])
    iqr = q3 - q1
    D = 1.5 * iqr
    z0 = e[0] - (2.0 / n) * iqr if e[0] <= q1 - D else q1 - D
    zn = e[-1] + (2.0 / n) * iqr if e[-1] >= q3 + D else q3 + D
    zz = np.concatenate([[z0], e, [zn]])
    u = rng.random(groesse) * (n + 1)
    i = np.minimum(np.floor(u).astype(np.int64), n)
    return zz[i] + (zz[i + 1] - zz[i]) * (u - i)


def _quantil(x, p):
    """Empirisches Quantil, das einen beobachteten Wert liefert."""
    x = np.sort(np.asarray(x))
    i = int(min(max(math.ceil(p * x.size) - 1, 0), x.size - 1))
    return x[i]


def hebel(Xw):
    """Hebelwerte der Anpassung im entkorrelierten Raum."""
    Q, _ = np.linalg.qr(Xw)
    return (Q ** 2).sum(1)


def resampling(t, z, v, pos, *, B=1999, rng=None, m_rand=2, m_zw=2, niveau=0.95, t_neu=None,
               ziehung="vorzeichen", mit_ziehungen=False):
    """Resampling um das gewaehlte Modell.

    Je Ziehung: Abweichungen ziehen, zur Anpassung addieren, das Modell mit derselben
    Zahl von Bruchpunkten neu suchen. ziehung = "vorzeichen": Jede Abweichung bleibt in
    ihrem Jahr, wird um ihren Hebel berichtigt und wechselt zufaellig das Vorzeichen.
    ziehung = "permutation": Ziehen aus der geglaetteten empirischen Verteilung aller
    Abweichungen (Empirical-Quantile-Verfahren, Kim et al. 2022). Liefert Intervalle fuer
    Bruchjahre und Steigungen (empirische Quantile), die Verteilung der Autokorrelation
    der Abweichungen unter Unabhaengigkeit und, mit t_neu, Ziehungen der Fortschreibung
    auf das Jahr t_neu samt je einer standardisierten Abweichung fuer dieses Jahr.
    mit_ziehungen: gibt zusaetzlich die Steigungen und Lagen aller Ziehungen zurueck (fuer die
    Eichung).
    """
    rng = rng or np.random.default_rng(SAAT)
    n, k = t.size, len(pos)
    L = entkorrelierer(v)
    su = Suche(t, L, m_rand, m_zw)
    a = anpassung(t, z, L, pos)
    if ziehung == "vorzeichen":
        r = a["res_w"] / np.sqrt(np.maximum(1.0 - hebel(a["Xw"]), 0.05))
        E = r[:, None] * (rng.integers(0, 2, size=(n, B)) * 2.0 - 1.0)
        r_neu = r[rng.integers(0, n, size=B)] * (rng.integers(0, 2, size=B) * 2.0 - 1.0)
    else:
        E = ziehe_abweichungen(a["res_w"], (n, B), rng)
        r_neu = ziehe_abweichungen(a["res_w"], B, rng)
    Y = a["fit_w"][:, None] + E
    if k >= 1:
        _, _, lagen = su.beste(Y, k, mit_lagen=True)
    else:
        lagen = np.zeros((B, 0), dtype=np.int64)
    Linv = np.linalg.inv(L)
    steig = np.empty((B, k + 1))
    phis = np.empty(B)
    vorhersage = np.full(B, np.nan)
    tm = t.mean()
    for b in range(B):
        pb = tuple(int(i) for i in lagen[b])
        ab = anpassung(t, Linv @ Y[:, b], L, pb)
        steig[b] = ab["steigungen"]
        e = ab["res_w"]
        phis[b] = (e[1:] * e[:-1]).sum() / max((e[:-1] ** 2).sum(), 1e-300)
        if t_neu is not None:
            x = np.concatenate([[1.0, t_neu - tm], [max(t_neu - t[i], 0.0) for i in pb]])
            vorhersage[b] = float(x @ ab["beta"])
    al = (1.0 - niveau) / 2.0
    erg = {"B": int(B), "niveau": niveau, "ziehung": ziehung}
    erg["bruch_intervalle"] = [
        [int(t[_quantil(lagen[:, j], al)]), int(t[_quantil(lagen[:, j], 1.0 - al)])] for j in range(k)]
    erg["bruch_verteilung"] = []
    for j in range(k):
        w, c = np.unique(lagen[:, j], return_counts=True)
        erg["bruch_verteilung"].append({str(int(t[i])): round(float(x) / B, 4) for i, x in zip(w, c)})
    erg["steigung_intervalle"] = [
        [float(_quantil(steig[:, j], al)), float(_quantil(steig[:, j], 1.0 - al))] for j in range(k + 1)]
    e0 = a["res_w"]
    phi0 = float((e0[1:] * e0[:-1]).sum() / max((e0[:-1] ** 2).sum(), 1e-300))
    erg["autokorrelation"] = {
        "phi": phi0,
        "p_positiv": float((1 + (phis >= phi0).sum()) / (B + 1)),
        "mittel_unter_unabhaengigkeit": float(phis.mean()),
        "intervall_unter_unabhaengigkeit": [float(_quantil(phis, al)), float(_quantil(phis, 1.0 - al))]}
    if t_neu is not None:
        erg["fortschreibung"] = {"eta": vorhersage, "abweichung": r_neu}
    if mit_ziehungen:
        erg["steigung_ziehungen"], erg["lagen_ziehungen"] = steig, lagen
    return erg


# --------------------------------------------------------------------------------------
# Eichung der Intervalle der Wachstumsraten
# --------------------------------------------------------------------------------------

EICH_NIVEAUS = (0.95, 0.975, 0.99, 0.995)


def ziehe_reihe(mu, s2, rng):
    """Eine Reihe von Zaehlwerten mit Mittel mu und Varianz mu + s2 mu^2 (negative Binomialverteilung als
    Poisson-Gamma-Mischung; mit s2 = 0 Poisson)."""
    mu = np.asarray(mu, dtype=float)
    if s2 and s2 > 0:
        return rng.poisson(rng.gamma(1.0 / s2, mu * s2)).astype(float)
    return rng.poisson(mu).astype(float)


def _quantil_intervall(x, niveau):
    al = (1.0 - niveau) / 2.0
    return float(_quantil(x, al)), float(_quantil(x, 1.0 - al))


def waehle_niveau(ueberdeckung, ziel):
    """Das kleinste Niveau, bei dem jede Wachstumsrate mindestens ziel erreicht; None, wenn keines reicht.
    ueberdeckung: Woerterbuch Niveau -> Anteile je Rate."""
    reicht = [nv for nv in sorted(ueberdeckung) if (np.asarray(ueberdeckung[nv], dtype=float) >= ziel).all()]
    return reicht[0] if reicht else None


def eichung(erg, *, reihen=2000, B=1999, niveaus=EICH_NIVEAUS, ziel=0.95, saat=SAAT, melde=None):
    """Eicht die Intervalle der Wachstumsraten eines Ergebnisses von analyse().

    Die Intervalle aus resampling() sind Quantile der Ziehungen zum Niveau 95 Prozent. Bei kurzen
    Reihen enthalten sie den wahren Wert seltener. Die Eichung misst das am angepassten Modell:
    Sie zieht Reihen aus diesem Modell (Mittel je Jahr aus der Anpassung, Varianz mu + s2 mu^2),
    passt jede mit derselben Zahl von Bruchpunkten neu an (Lagen neu gesucht), wertet sie wie die
    echte Reihe aus und zaehlt je Wachstumsrate und Niveau der Ziehungen, wie oft das Intervall
    die wahre Rate enthaelt. Geeicht heisst das kleinste Niveau aus niveaus, bei dem jede Rate
    mindestens ziel erreicht. Die Intervalle der echten Reihe zu diesem Niveau stammen aus
    denselben Ziehungen wie im Ergebnis (gleicher Startwert); zur Kontrolle muessen die Intervalle
    zum Niveau 95 Prozent die des Ergebnisses wiedergeben.

    Bruchjahre, ihre Intervalle und die Pruefung des letzten Jahres bleiben unberuehrt. Rueckgabe:
    Woerterbuch fuer erg["eichung"]; die Intervalle je Abschnitt stehen unter "abschnitte".
    """
    sag = melde or (lambda *_: None)
    ein, e = erg["einstellungen"], erg["ergebnis"]
    if ein.get("modell", "zaehl") != "zaehl":
        raise ValueError("die Eichung gibt es nur fuer das Zaehlmodell")
    niveaus = tuple(float(x) for x in niveaus)
    if not niveaus or min(niveaus) < 0.5 or max(niveaus) >= 1.0 or 0.95 not in niveaus:
        raise ValueError("niveaus: Werte zwischen 0,5 und 1, darunter 0,95")
    if not 0.0 < ziel < 1.0:
        raise ValueError("ziel: ein Anteil zwischen 0 und 1")
    t = np.asarray(e["anpassung"]["jahre"], dtype=float)
    y = np.asarray(e["anpassung"]["werte"], dtype=float)
    mu = np.asarray(e["anpassung"]["mittel"], dtype=float)
    k, m_rand, m_zw, ziehung = int(e["k"]), int(ein["m_rand"]), int(ein["m_zw"]), ein["ziehung"]
    s2 = erg["streuung"]["s2"] or 0.0
    wahr = np.array([ab["steigung"] for ab in e["abschnitte"]], dtype=float)
    pos = tuple(int(np.where(t == b)[0][0]) for b in e["bruchjahre"])

    # ---- die echte Reihe: dieselben Ziehungen wie in analyse(), Kontrolle am Niveau 95 Prozent
    na = zaehl_anpassung(t, y, "moment", k, m_rand, m_zw)
    if tuple(int(i) for i in na["pos"]) != pos:
        raise ValueError("die Anpassung gibt die Bruchjahre des Ergebnisses nicht wieder")
    rs = resampling(t, na["z"], na["v"], pos, B=int(ein["B_res"]), m_rand=m_rand, m_zw=m_zw,
                    rng=np.random.default_rng([int(ein["saat"]), 15485863]), ziehung=ziehung, mit_ziehungen=True)
    echt = rs["steigung_ziehungen"]
    proz = lambda x: 100.0 * (math.exp(x) - 1.0)
    for j, ab in enumerate(e["abschnitte"]):
        lo, hi = _quantil_intervall(echt[:, j], 0.95)
        if max(abs(proz(lo) - ab["wachstum_intervall_prozent"][0]), abs(proz(hi) - ab["wachstum_intervall_prozent"][1])) > 1e-9:
            raise ValueError("die Ziehungen geben das Intervall des Ergebnisses nicht wieder (Abschnitt %d)" % (j + 1))

    # ---- Reihen aus dem angepassten Modell
    rng = np.random.default_rng([int(saat), 32452843])
    drin = {nv: np.zeros(k + 1, dtype=np.int64) for nv in niveaus}
    drin_bruch = np.zeros(k, dtype=np.int64)
    gleiche_lagen, gueltig, schaetz = 0, 0, []
    t0 = time.time()
    for s in range(int(reihen)):
        ys = ziehe_reihe(mu, s2, rng)
        try:
            ns = zaehl_anpassung(t, ys, "moment", k, m_rand, m_zw)
            ps = tuple(int(i) for i in ns["pos"])
            r = resampling(t, ns["z"], ns["v"], ps, B=int(B), m_rand=m_rand, m_zw=m_zw,
                           rng=np.random.default_rng([int(saat), 49979687, s]), ziehung=ziehung, mit_ziehungen=True)
            st = anpassung(t, ns["z"], entkorrelierer(ns["v"]), ps)["steigungen"]
        except Exception:      # eine Reihe, die sich nicht anpassen laesst, zaehlt nicht mit und wird berichtet
            continue
        gueltig += 1
        schaetz.append(np.asarray(st, dtype=float))
        gleiche_lagen += ps == pos
        for nv in niveaus:
            for j in range(k + 1):
                lo, hi = _quantil_intervall(r["steigung_ziehungen"][:, j], nv)
                drin[nv][j] += lo <= wahr[j] <= hi
        for j in range(k):
            lo, hi = r["bruch_intervalle"][j]
            drin_bruch[j] += lo <= e["bruchjahre"][j] <= hi
        if (s + 1) % 250 == 0:
            sag("  Eichung: %d von %d Reihen, %.0f s" % (s + 1, int(reihen), time.time() - t0))
    if gueltig < max(100, int(0.9 * int(reihen))):
        raise ValueError("zu wenige Reihen liessen sich anpassen (%d von %d)" % (gueltig, int(reihen)))
    ueber = {nv: (drin[nv] / gueltig) for nv in niveaus}
    gewaehlt = waehle_niveau(ueber, ziel)
    schaetz = np.array(schaetz)
    name = lambda nv: ("%g" % (100.0 * nv))
    abschnitte = []
    for j, ab in enumerate(e["abschnitte"]):
        je = {}
        for nv in niveaus:
            lo, hi = _quantil_intervall(echt[:, j], nv)
            je[name(nv)] = [proz(lo), proz(hi)]
        abschnitte.append({"nr": ab["nr"], "steigung": float(wahr[j]),
                           "ueberdeckung": {name(nv): float(ueber[nv][j]) for nv in niveaus},
                           "intervall_prozent": je,
                           "schaetzung_mittel": float(schaetz[:, j].mean()), "schaetzung_streuung": float(schaetz[:, j].std(ddof=1))})
    return {"modul_version": VERSION, "reihen": int(reihen), "reihen_angepasst": int(gueltig), "B": int(B),
            "niveaus_prozent": [float(name(nv)) for nv in niveaus], "ziel": float(ziel), "saat": int(saat),
            "verteilung": "negative Binomialverteilung" if s2 > 0 else "Poisson", "s2": float(s2),
            "standardfehler_bei_ziel": float(math.sqrt(ziel * (1.0 - ziel) / gueltig)),
            "niveau_geeicht_prozent": None if gewaehlt is None else float(name(gewaehlt)),
            "art": "geeicht" if gewaehlt is not None else "naeherung",
            "ueberdeckung_min_bei_95": float(ueber[0.95].min()), "ueberdeckung_max_bei_95": float(ueber[0.95].max()),
            "ueberdeckung_bruchjahre_bei_95": [float(x) for x in drin_bruch / gueltig],
            "anteil_gleiche_bruchjahre": float(gleiche_lagen / gueltig),
            "abschnitte": abschnitte, "sekunden": round(time.time() - t0, 1)}


def eiche_ergebnis(erg, **kw):
    """Fuegt einem Ergebnis die Eichung hinzu: erg["eichung"] und je Abschnitt das geeichte Intervall."""
    ei = eichung(erg, **kw)
    erg["eichung"] = ei
    for ab, z in zip(erg["ergebnis"]["abschnitte"], ei["abschnitte"]):
        if ei["niveau_geeicht_prozent"] is not None:
            ab["wachstum_intervall_geeicht_prozent"] = list(z["intervall_prozent"]["%g" % ei["niveau_geeicht_prozent"]])
        else:
            ab.pop("wachstum_intervall_geeicht_prozent", None)
    return erg


# --------------------------------------------------------------------------------------
# Informationskriterien
# --------------------------------------------------------------------------------------

def kriterien(rss, n):
    """AIC, AICc, BIC und BIC3 je Zahl der Bruchpunkte aus den gewichteten Quadratsummen.

    Parameterzahl 2k + 3 (Achsenabschnitt, Steigung, k Steigungsaenderungen, k Lagen,
    Varianz); BIC3 mit Strafe 3 ln(n) je Bruchpunkt (Kim et al. 2022).
    """
    aus = []
    for k, r in enumerate(rss):
        p = 2 * k + 3
        ll = n * math.log(r / n)
        aicc = ll + 2 * p + (2.0 * p * (p + 1) / (n - p - 1) if n - p - 1 > 0 else float("inf"))
        aus.append({"k": k, "rss": float(r), "aic": ll + 2 * p, "aicc": aicc,
                    "bic": ll + p * math.log(n), "bic3": ll + (3 * k + 3) * math.log(n)})
    wahl = {name: int(min(aus, key=lambda q: q[name])["k"]) for name in ("aic", "aicc", "bic", "bic3")}
    return aus, wahl


# --------------------------------------------------------------------------------------
# Auswertung eines Feldes
# --------------------------------------------------------------------------------------

def _jahre_von(t, pos):
    return [int(t[i]) for i in pos]


def phasen_bilden(jahre, werte, bruchjahre, mit_abstract=None):
    """Phasen aus den Bruchjahren. Das Bruchjahr gehoert zur frueheren Phase."""
    d = {int(j): int(w) for j, w in zip(jahre, werte)}
    da = {int(j): int(w) for j, w in zip(jahre, mit_abstract)} if mit_abstract is not None else None
    j0, j1 = min(d), max(d)
    grenzen = [j0] + [int(b) + 1 for b in bruchjahre] + [j1 + 1]
    aus = []
    for i in range(len(grenzen) - 1):
        von, bis = grenzen[i], grenzen[i + 1] - 1
        ph = {"nr": i + 1, "von": von, "bis": bis, "jahre": bis - von + 1,
              "publikationen": int(sum(w for j, w in d.items() if von <= j <= bis))}
        if da is not None:
            ph["mit_abstract"] = int(sum(w for j, w in da.items() if von <= j <= bis))
            mit = [j for j, w in da.items() if von <= j <= bis and w > 0]
            ph["erstes_jahr_mit_abstract"] = int(min(mit)) if mit else None
        aus.append(ph)
    return aus


def _kurz(kn, t):
    """Kurzfassung eines Kernlaufs fuer die Ausgabe."""
    return {"k": int(kn["k"]), "bruchjahre": _jahre_von(t, kn["pos"]),
            "s2": None if kn["s2"] is None else float(kn["s2"]),
            "stufen": [{"k0": st["k0"], "alternativen": st["alternativen"], "p": st["p"],
                        "p_je_alternative": {str(a): b for a, b in st["p_je_alternative"].items()},
                        "B": st["B"], "phi": st["phi"], "s2": st.get("s2"),
                        "frueh_beendet": bool(st.get("frueh_beendet", False)),
                        "sekunden": st.get("sekunden")} for st in kn["wahl"]["stufen"]],
            "grund": kn["wahl"]["grund"]}


def analyse(jahre, werte, *, feld="", mit_abstract=None, alpha=0.05, B=4999, B_vor=999, B_res=1999, B_stab=999,
            saat=SAAT, modell="zaehl", ziehung="vorzeichen", gewichte="nullmodell", m_rand=2, m_zw=2, vorschau=2,
            beginn="auto", ende=None, letztes_jahr="drin", stabil=True, vergleich=None, melde=None):
    """Vollstaendige Auswertung eines Feldes: Reihe, letztes Jahr, Bruchpunkte, Phasen, Pruefungen.

    jahre, werte: Publikationen je Jahr aus dem Korpus des Feldes. Rueckgabe: Woerterbuch,
    das sich als JSON speichern laesst.
    """
    sag = melde or (lambda *_: None)
    opt = dict(modell=modell, alpha=alpha, saat=saat, m_rand=m_rand, m_zw=m_zw, vorschau=vorschau,
               gewichte=gewichte, ziehung=ziehung)
    jahre = [int(j) for j in jahre]
    werte = [int(w) for w in werte]
    if ende is not None:
        behalten = [i for i, j in enumerate(jahre) if j <= int(ende)]
        jahre, werte = [jahre[i] for i in behalten], [werte[i] for i in behalten]
        if mit_abstract is not None:
            mit_abstract = [mit_abstract[i] for i in behalten]
    t_voll, y_voll, info = reihe_bilden(jahre, werte, beginn=beginn, mit_abstract=mit_abstract)
    hinweise = []
    sag("Reihe ab %d (Regel: %s)" % (info["beginn"], info["beginn_regel"]))

    # ---- letztes Jahr: passt sein Wert zur Fortschreibung der Reihe ohne dieses Jahr?
    # "drin": das Jahr geht immer ein, die Pruefung wird nur berichtet. "pruefen": die Pruefung entscheidet.
    # "raus": das Jahr geht nie ein, ohne Pruefung.
    if letztes_jahr not in ("pruefen", "drin", "raus"):
        raise ValueError("letztes_jahr muss 'pruefen', 'drin' oder 'raus' sein")
    lj = {"jahr": int(t_voll[-1]), "wert": int(y_voll[-1]), "modus": letztes_jahr, "in_anpassung": letztes_jahr != "raus"}
    if letztes_jahr in ("pruefen", "drin"):
        sag("Pruefung des letzten Jahres (%d): Reihe ohne dieses Jahr" % lj["jahr"])
        try:
            vor = kern(t_voll[:-1], y_voll[:-1], B=B_vor, B_erst=199, melde=melde, **opt)
            na = vor["anpassung"]
            rs = resampling(vor["t"], na["z"], na["v"], vor["pos"], B=B_res, m_rand=m_rand, m_zw=m_zw,
                            rng=np.random.default_rng([int(saat), 104729]), t_neu=float(t_voll[-1]), ziehung=ziehung)
            eta, r = rs["fortschreibung"]["eta"], rs["fortschreibung"]["abweichung"]
            s2v = 0.0 if vor["s2"] is None else float(vor["s2"])
            mu = np.exp(np.clip(eta, -30.0, 30.0))
            if modell == "zaehl":
                ziehungen = mu * (1.0 + r * np.sqrt(1.0 / mu + s2v))
            else:
                ziehungen = np.exp(eta + r * np.sqrt(1.0 / mu + s2v))
            p_tief = float((1 + (ziehungen <= y_voll[-1]).sum()) / (ziehungen.size + 1))
            erwartet = float(np.median(mu))
            tief = bool(p_tief <= alpha)
            lj.update({"erwartet": erwartet, "anteil_am_erwarteten": float(y_voll[-1] / erwartet),
                       "erwartet_intervall": [float(_quantil(ziehungen, 0.025)), float(_quantil(ziehungen, 0.975))],
                       "p_tief": p_tief, "unter_der_fortschreibung": tief,
                       "in_anpassung": True if letztes_jahr == "drin" else not tief,
                       "bruchjahre_ohne_letztes_jahr": _jahre_von(vor["t"], vor["pos"])})
            if letztes_jahr == "drin":
                urteil = "liegt unter der Fortschreibung, bleibt nach der Festlegung in der Anpassung" if tief else "passt zur Fortschreibung"
            else:
                urteil = "bleibt in der Anpassung" if lj["in_anpassung"] else "gilt als unvollstaendig"
            sag(" Wert %d, erwartet rund %.0f, p = %.4f: %s" % (lj["wert"], erwartet, p_tief, urteil))
        except Exception as ex:
            if letztes_jahr == "pruefen":
                raise
            lj["pruefung_fehler"] = str(ex)   # die Einordnung darf scheitern, das Jahr bleibt drin
            sag(" Pruefung des letzten Jahres nicht moeglich: %s" % ex)
    t, y = (t_voll, y_voll) if lj["in_anpassung"] else (t_voll[:-1], y_voll[:-1])

    # ---- Hauptlauf
    sag("Hauptlauf: %d Jahreswerte, %d bis %d" % (t.size, int(t[0]), int(t[-1])))
    haupt = kern(t, y, B=B, melde=melde, **opt)
    na, pos, k, n = haupt["anpassung"], haupt["pos"], haupt["k"], t.size
    L = entkorrelierer(na["v"])
    a = anpassung(t, na["z"], L, pos)
    rs = resampling(t, na["z"], na["v"], pos, B=B_res, m_rand=m_rand, m_zw=m_zw,
                    rng=np.random.default_rng([int(saat), 15485863]), ziehung=ziehung)
    bruchjahre = _jahre_von(t, pos)
    abschnitte = []
    for j in range(k + 1):
        von = int(t[0]) if j == 0 else bruchjahre[j - 1]
        bis = bruchjahre[j] if j < k else int(t[-1])
        st = float(a["steigungen"][j])
        lo, hi = rs["steigung_intervalle"][j]
        abschnitte.append({"nr": j + 1, "von": von, "bis": bis, "steigung": st,
                           "wachstum_prozent": 100.0 * (math.exp(st) - 1.0),
                           "wachstum_intervall_prozent": [100.0 * (math.exp(lo) - 1.0), 100.0 * (math.exp(hi) - 1.0)],
                           "verdopplung_jahre": (math.log(2.0) / st) if st > 0 else None})
    fg = n - (2 * k + 2)
    streuung = a["rss"] / fg if fg > 0 else None
    halb = np.argsort(np.argsort(y)) >= n // 2  # Jahre mit den groesseren Werten
    e2 = a["res_w"] ** 2
    letzte = haupt["wahl"]["stufen"][-1] if haupt["wahl"]["stufen"] else None
    krit = None
    if letzte is not None:
        tab, wahl = kriterien(letzte["rss"], n)
        krit = {"tabelle": tab, "wahl": wahl,
                "hinweis": "Quadratsummen im linearisierten Modell der letzten Teststufe (k0 = %d)" % letzte["k0"]}
    erg = {
        "modul": {"name": "phasenwahl.py", "version": VERSION, "stand": STAND},
        "erstellt_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "feld": feld,
        "einstellungen": {"alpha": alpha, "B": B, "B_vor": B_vor, "B_res": B_res, "B_stab": B_stab, "saat": saat,
                          "modell": modell, "ziehung": ziehung, "gewichte": gewichte, "m_rand": m_rand, "m_zw": m_zw,
                          "vorschau": vorschau, "beginn": str(beginn), "ende": ende, "letztes_jahr": letztes_jahr},
        "daten": {"jahre": jahre, "publikationen": werte, "mit_abstract": mit_abstract},
        "reihe": dict(info, n=int(n), ende=int(t[-1])),
        "letztes_jahr": lj,
        "streuung": {"s2": None if haupt["s2"] is None else float(haupt["s2"]),
                     "s": None if haupt["s2"] is None else math.sqrt(float(haupt["s2"])),
                     "s2_aus_differenzen": float(haupt["s2_differenzen"]),
                     "streuung_der_abweichungen": streuung,
                     "streuung_kleine_jahre": float(e2[~halb].mean()), "streuung_grosse_jahre": float(e2[halb].mean())},
        "tests": _kurz(haupt, t)["stufen"],
        "ergebnis": {"k": int(k), "bruchjahre": bruchjahre, "bruch_intervalle": rs["bruch_intervalle"],
                     "bruch_verteilung": rs["bruch_verteilung"], "abschnitte": abschnitte,
                     "grund": haupt["wahl"]["grund"],
                     "anpassung": {"jahre": [int(x) for x in t], "werte": [float(x) for x in y],
                                   "log_mittel": [float(x) for x in a["fit"]],
                                   "mittel": [float(math.exp(x)) for x in a["fit"]],
                                   "abweichung_standardisiert": [float(x) for x in a["res_w"]]}},
        "phasen": phasen_bilden(jahre, werte, bruchjahre, mit_abstract),
        "pruefungen": {"autokorrelation": rs["autokorrelation"], "kriterien": krit},
        "vergleich": vergleich,
        "hinweise": hinweise,
    }
    if k >= 1 and min(p["publikationen"] for p in erg["phasen"]) == 0:
        hinweise.append("Eine Phase enthält keine Publikation.")
    if rs["autokorrelation"]["p_positiv"] <= alpha:
        hinweise.append("Die Abweichungen sind positiv autokorreliert (phi = %.2f); die Variante mit "
                        "autokorrelierten Fehlern ist die vorsichtigere Lesart." % rs["autokorrelation"]["phi"])

    # ---- Stabilitaet: dieselbe Reihe unter anderen technischen Einstellungen
    if stabil:
        sag("Stabilitaet")
        zeilen = []

        def variante(name, tt=t, yy=y, **aend):
            o = dict(opt)
            o.update(aend)
            try:
                kv = kern(tt, yy, B=B_stab, B_erst=199, **o)
                z = {"name": name, "k": int(kv["k"]), "bruchjahre": _jahre_von(tt, kv["pos"]),
                     "s2": None if kv["s2"] is None else float(kv["s2"]),
                     "stufen": [{"k0": st["k0"], "p": st["p"], "phi": st["phi"]} for st in kv["wahl"]["stufen"]]}
            except Exception as ex:  # eine Variante darf scheitern, ohne den Lauf zu beenden
                z = {"name": name, "fehler": str(ex)}
            z["wie_hauptlauf"] = z.get("bruchjahre") == bruchjahre
            zeilen.append(z)
            sag("  %-58s %s" % (name, z.get("bruchjahre", z.get("fehler"))))

        if lj["in_anpassung"]:
            variante("ohne das letzte Jahr", t_voll[:-1], y_voll[:-1])
        else:
            variante("mit dem letzten Jahr", t_voll, y_voll)
        variante("Fehler autokorreliert (Kim et al. 2000, Abschnitt 2.3)", fehler="ar1")
        andere = "permutation" if ziehung == "vorzeichen" else "vorzeichen"
        variante("Ziehung: %s" % ("Permutation" if andere == "permutation" else "Vorzeichenwechsel"), ziehung=andere)
        variante("ohne Vorausschau (k gegen k+1)", vorschau=1)
        variante("Mindestabstand 1 Jahreswert", m_rand=1, m_zw=1)
        variante("Mindestabstand 3 Jahreswerte", m_rand=3, m_zw=3)
        variante("übrige Streuung aus den zweiten Differenzen, ohne Modell", gewichte="differenzen")
        if haupt["s2"]:
            variante("übrige Streuung fest: Wert des Hauptlaufs geviertelt", gewichte=float(haupt["s2"]) / 4.0)
            variante("übrige Streuung fest: Wert des Hauptlaufs vervierfacht", gewichte=float(haupt["s2"]) * 4.0)
        variante("nur Zählstreuung (s2 = 0)", gewichte="poisson")
        for regel, name in (("nach_erster", "Beginn: Jahr nach der ersten Publikation"),
                            ("nach_null", "Beginn: ab da durchgehend Publikationen"),
                            (10, "Beginn: ab da mindestens 10 je Jahr"), (30, "Beginn: ab da mindestens 30 je Jahr")):
            if str(regel) == info["beginn_regel"]:
                continue
            try:
                tb, yb, ib = reihe_bilden(jahre, werte, beginn=regel)
                if ib["beginn"] == info["beginn"]:
                    continue
                if not lj["in_anpassung"]:
                    tb, yb = tb[:-1], yb[:-1]
                variante("%s (%d)" % (name, int(tb[0])), tb, yb)
            except ValueError:
                pass
        if (y >= 1).all():
            variante("kleinste Quadrate auf log y mit Permutation (Kim et al. 2000)", modell="log",
                     ziehung="permutation", gewichte="differenzen")
        erg["pruefungen"]["stabilitaet"] = zeilen
    return erg


# --------------------------------------------------------------------------------------
# Korpus zaehlen
# --------------------------------------------------------------------------------------

def protokolliere(protokoll, datei, zweck, lauf, feld, relativ_zu=None):
    """Vermerkt einen Lesezugriff im Zugriffsprotokoll der Pipeline, bevor die Datei ausgewertet wird."""
    h = hashlib.sha256()
    with open(datei, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    name = os.path.relpath(datei, relativ_zu) if relativ_zu else os.path.basename(datei)
    eintrag = {"zeit_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "datei": name, "groesse": os.path.getsize(datei), "sha256": h.hexdigest(), "zweck": zweck,
               "skript": "phasenwahl.py", "phase": None, "lauf": lauf, "feld": feld, "modus": "rechnung",
               "art": "feld", "teil": "zaehle"}
    with open(protokoll, "a", encoding="utf-8") as f:
        f.write(json.dumps(eintrag, ensure_ascii=False) + "\n")
    return eintrag


def zaehle_korpus(pfad, jahr_spalte="Year", abstract_spalte="Abstract", typ_spalte="Document Type"):
    """Zaehlt die Publikationen je Jahr im Korpus eines Feldes (CSV mit Kopfzeile).

    Es verlassen nur Zaehlwerte die Funktion: je Jahr die Zahl der Datensaetze und die
    Zahl der Datensaetze mit Abstract, dazu die Haeufigkeit der Dokumenttypen.
    """
    csv.field_size_limit(1 << 30)
    alle, mit, typen, ohne = {}, {}, {}, 0
    with io.open(pfad, encoding="utf-8-sig", newline="") as f:
        r = csv.DictReader(f)
        kopf = list(r.fieldnames or [])
        if jahr_spalte not in kopf:
            raise SystemExit("Spalte %r fehlt im Korpus; vorhanden: %s" % (jahr_spalte, ", ".join(kopf)))
        for zeile in r:
            try:
                j = int(float((zeile.get(jahr_spalte) or "").strip()))
            except ValueError:
                ohne += 1
                continue
            alle[j] = alle.get(j, 0) + 1
            if abstract_spalte in kopf and (zeile.get(abstract_spalte) or "").strip():
                mit[j] = mit.get(j, 0) + 1
            if typ_spalte in kopf:
                ty = (zeile.get(typ_spalte) or "").strip()
                typen[ty] = typen.get(ty, 0) + 1
    if not alle:
        raise SystemExit("kein Datensatz mit Jahr im Korpus")
    jahre = list(range(min(alle), max(alle) + 1))
    return {"jahre": jahre, "publikationen": [alle.get(j, 0) for j in jahre],
            "mit_abstract": [mit.get(j, 0) for j in jahre] if abstract_spalte in kopf else None,
            "ohne_jahr": ohne, "datensaetze": sum(alle.values()) + ohne,
            "dokumenttypen": dict(sorted(typen.items(), key=lambda q: -q[1])), "spalten": kopf}


# --------------------------------------------------------------------------------------
# Ausgabe: Tabelle, Kurzbericht, Abbildung
# --------------------------------------------------------------------------------------

FARBEN = {"flaeche": "#ffffff", "tinte": "#191919", "tinte2": "#666666", "gitter": "#e7e7e7", "achse": "#c2c2c2",
          "werte": "#257de0", "modell": "#f47230"}

TEXTE = {
    "de": {
        "titel": "{feld}: Publikationen je Jahr und Phasen",
        "unter": "{n} Publikationen, {von} bis {bis}",
        "unter2": "Bruchpunkte aus dem Verlauf des Wachstums, Zahl durch Tests mit {alpha} % Irrtumswahrscheinlichkeit. Das Bruchjahr gehört zur früheren Phase.",
        "y_log": "Publikationen je Jahr, logarithmische Achse",
        "y_lin": "Publikationen je Jahr",
        "werte": "Publikationen je Jahr",
        "modell": "Angepasster Verlauf",
        "aus": "Nicht in der Anpassung",
        "band": "95-%-Intervall des Bruchjahrs",
        "phase": "Phase {nr}",
        "kopf": ["Phase", "Jahre", "Wachstum je Jahr (95-%-Intervall)", "Verdopplung", "Publikationen", "mit Abstract"],
        "kopf_rate": {"geeicht": "Wachstum je Jahr (95-%-Intervall, geeicht)", "naeherung": "Wachstum je Jahr (Intervall, Näherung)"},
        "fuss_geeicht": "Intervalle der Wachstumsraten geeicht an {reihen} Reihen aus dem angepassten Modell (Niveau der Ziehungen {niveau} %).",
        "fuss_naeherung": "Intervalle der Wachstumsraten: Näherung aus Resampling. Bei kurzen Reihen sind sie zu eng{zusatz}.",
        "fuss_zusatz": " (gemessene Überdeckung {lo} bis {hi} % statt 95 %)",
        "bis": "bis", "jahre": "Jahre", "ohne": "kein Wachstum", "dez": ",", "tsd": ".",
        "fuss": "Verfahren: Joinpoint-Regression für Zählwerte auf der log-Skala, Bruchpunkte an ganzen Jahren; Intervalle aus Resampling. phasenwahl.py {version}, Lauf vom {datum}.",
        "letztes": "{jahr}: {wert} Publikationen statt rund {erw} nach der Fortschreibung; das Jahr gilt als unvollständig, geht nicht in die Anpassung ein und zählt zur letzten Phase.",
        "letztes_drin": "{jahr}: {wert} Publikationen statt rund {erw} nach der Fortschreibung (p = {p}). Das Jahr bleibt nach der Festlegung in der Anpassung; ohne es: {ohne}.",
        "beginn_abstract": "Anpassung ab {jahr}: Erst ab diesem Jahr hat die Mehrheit der Publikationen ein Abstract. Die Datenbank erfasst Abstracts seit 1991, ältere Jahreswerte sind nicht vergleichbar.",
        "beginn_sonst": "Anpassung ab {jahr}.",
    },
    "en": {
        "titel": "{feld}: publications per year and phases",
        "unter": "{n} publications, {von} to {bis}",
        "unter2": "Break points from the growth path, number selected by tests at the {alpha} % level. The break year belongs to the earlier phase.",
        "y_log": "Publications per year, log axis",
        "y_lin": "Publications per year",
        "werte": "Publications per year",
        "modell": "Fitted path",
        "aus": "Not used in the fit",
        "band": "95% interval of the break year",
        "phase": "Phase {nr}",
        "kopf": ["Phase", "Years", "Growth per year (95% interval)", "Doubling time", "Publications", "with abstract"],
        "kopf_rate": {"geeicht": "Growth per year (95% interval, calibrated)", "naeherung": "Growth per year (interval, approximate)"},
        "fuss_geeicht": "Intervals of the growth rates calibrated on {reihen} series drawn from the fitted model (level of the draws {niveau} %).",
        "fuss_naeherung": "Intervals of the growth rates: approximation from resampling. For short series they are too narrow{zusatz}.",
        "fuss_zusatz": " (measured coverage {lo} to {hi} % instead of 95 %)",
        "bis": "to", "jahre": "years", "ohne": "no growth", "dez": ".", "tsd": ",",
        "fuss": "Method: joinpoint regression for counts on the log scale, break points at whole years; intervals from resampling. phasenwahl.py {version}, run of {datum}.",
        "letztes": "{jahr}: {wert} publications instead of about {erw} by extrapolation; the year is treated as incomplete, is not used in the fit and belongs to the last phase.",
        "letztes_drin": "{jahr}: {wert} publications instead of about {erw} by extrapolation (p = {p}). By rule the year stays in the fit; without it: {ohne}.",
        "beginn_abstract": "Fit from {jahr}: from this year on most publications carry an abstract. The database records abstracts since 1991; earlier annual counts are not comparable.",
        "beginn_sonst": "Fit from {jahr}.",
    },
}
def _zahl(x, nk=0, sprache="de"):
    """Zahl mit Tausendertrennung und Dezimalzeichen der Sprache."""
    T = TEXTE[sprache]
    s = ("{:,.%df}" % nk).format(x)
    return s.replace(",", "\u0000").replace(".", T["dez"]).replace("\u0000", T["tsd"])


def raten_art(erg):
    """"geeicht", wenn das Ergebnis eine Eichung traegt, die 95 Prozent erreicht; sonst "naeherung"."""
    ei = erg.get("eichung") or {}
    return "geeicht" if ei.get("niveau_geeicht_prozent") is not None else "naeherung"


def raten_intervall(erg, ab):
    """Intervall der Wachstumsrate eines Abschnitts in Prozent: das geeichte, sonst das aus Resampling."""
    if raten_art(erg) == "geeicht":
        return ab["wachstum_intervall_geeicht_prozent"]
    return ab["wachstum_intervall_prozent"]


def kopfzeile(erg, sprache="de"):
    """Kopf der Phasentabelle; die Spalte der Wachstumsrate nennt, ob das Intervall geeicht ist."""
    T = TEXTE[sprache]
    return T["kopf"][:2] + [T["kopf_rate"][raten_art(erg)]] + T["kopf"][3:]


def fuss_raten(erg, sprache="de"):
    """Fusszeile zu den Intervallen der Wachstumsraten."""
    T, ei = TEXTE[sprache], erg.get("eichung") or {}
    if raten_art(erg) == "geeicht":
        return T["fuss_geeicht"].format(reihen=_zahl(ei["reihen_angepasst"], 0, sprache), niveau=_zahl(ei["niveau_geeicht_prozent"], 1, sprache))
    zusatz = ""
    if ei:
        zusatz = T["fuss_zusatz"].format(lo=_zahl(100 * ei["ueberdeckung_min_bei_95"], 0, sprache),
                                         hi=_zahl(100 * ei["ueberdeckung_max_bei_95"], 0, sprache))
    return T["fuss_naeherung"].format(zusatz=zusatz)


def phasen_zeilen(erg, sprache="de"):
    """Zeilen der Phasentabelle als Text, fuer Abbildung, CSV und Kurzbericht."""
    T = TEXTE[sprache]
    zeilen = []
    for ph, ab in zip(erg["phasen"], erg["ergebnis"]["abschnitte"]):
        lo, hi = raten_intervall(erg, ab)
        w = "%s %% (%s %s %s)" % (_zahl(ab["wachstum_prozent"], 1, sprache), _zahl(lo, 1, sprache), T["bis"], _zahl(hi, 1, sprache))
        if ab["wachstum_prozent"] > 0:
            w = "+" + w
        vd = ("%s %s" % (_zahl(ab["verdopplung_jahre"], 1, sprache), T["jahre"])) if ab["verdopplung_jahre"] else T["ohne"]
        zeilen.append({"phase": str(ph["nr"]), "jahre": "%d %s %d" % (ph["von"], T["bis"], ph["bis"]), "wachstum": w,
                       "verdopplung": vd, "publikationen": _zahl(ph["publikationen"], 0, sprache),
                       "mit_abstract": _zahl(ph["mit_abstract"], 0, sprache) if "mit_abstract" in ph else ""})
    return zeilen


def schreibe_phasen_csv(erg, pfad):
    """Vorschlag fuer die Phasen als CSV (Semikolon, Dezimalkomma)."""
    with io.open(pfad, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(["phase", "von", "bis", "jahre", "publikationen", "mit_abstract", "erstes_jahr_mit_abstract",
                    "wachstum_prozent_je_jahr", "wachstum_untergrenze", "wachstum_obergrenze", "verdopplung_jahre",
                    "bruchjahr_am_ende", "bruchjahr_untergrenze", "bruchjahr_obergrenze", "intervall_der_rate"])
        k = erg["ergebnis"]["k"]
        art = raten_art(erg)
        for i, (ph, ab) in enumerate(zip(erg["phasen"], erg["ergebnis"]["abschnitte"])):
            de = lambda x: "" if x is None else ("%.2f" % x).replace(".", ",")
            br = erg["ergebnis"]["bruchjahre"][i] if i < k else ""
            bi = erg["ergebnis"]["bruch_intervalle"][i] if i < k else ["", ""]
            w.writerow([ph["nr"], ph["von"], ph["bis"], ph["jahre"], ph["publikationen"], ph.get("mit_abstract", ""),
                        ph.get("erstes_jahr_mit_abstract", "") or "", de(ab["wachstum_prozent"]),
                        de(raten_intervall(erg, ab)[0]), de(raten_intervall(erg, ab)[1]),
                        de(ab["verdopplung_jahre"]), br, bi[0], bi[1], "geeicht" if art == "geeicht" else "Näherung"])


def zeichne(erg, basis, sprache="de", formate=("png", "pdf"), dpi=200, titel=None):
    """Abbildung: Jahreswerte, angepasster Verlauf, Bruchpunkte mit Intervall und Phasen.

    Oben logarithmische Achse (gleiche Steigung heisst gleiche Wachstumsrate), darunter
    dieselben Werte auf linearer Achse, darunter die Phasentabelle.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

    T, F = TEXTE[sprache], FARBEN
    schrift = "sans-serif"
    for name in ("Helvetica Neue", "Helvetica", "Arial", "Liberation Sans", "DejaVu Sans"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            schrift = name
            break
        except Exception:
            continue
    d, e, lj = erg["daten"], erg["ergebnis"], erg["letztes_jahr"]
    jahre = np.array(d["jahre"], dtype=float)
    werte = np.array(d["publikationen"], dtype=float)
    fj = np.array(e["anpassung"]["jahre"], dtype=float)
    fm = np.array(e["anpassung"]["mittel"], dtype=float)
    in_fit = np.isin(jahre, fj)
    bruch, inter = e["bruchjahre"], e["bruch_intervalle"]
    zeilen = phasen_zeilen(erg, sprache)
    mit_abs = any(z["mit_abstract"] for z in zeilen)
    nz = len(zeilen)
    aus_jahr = lj.get("modus") == "pruefen" and not lj.get("in_anpassung", True)
    drin_tief = lj.get("modus") == "drin" and bool(lj.get("unter_der_fortschreibung"))
    pos = werte >= 1
    griffe = [Line2D([], [], ls="none", marker="o", ms=6.0, mfc=F["werte"], mec=F["flaeche"], mew=1.2, label=T["werte"]),
              Line2D([], [], color=F["modell"], lw=1.9, label=T["modell"])]
    if (~in_fit & pos).any():
        griffe.append(Line2D([], [], ls="none", marker="o", ms=5.2, mfc=F["flaeche"], mec=F["werte"], mew=1.4, label=T["aus"]))
    if any(hi > lo for lo, hi in inter):
        griffe.append(Patch(facecolor=F["tinte"], alpha=0.09, lw=0, label=T["band"]))
    vg = erg.get("vergleich")
    if vg and vg.get("jahre"):
        griffe.append(Line2D([], [], ls="none", marker="^", ms=6.5, mfc=F["tinte2"], mec=F["flaeche"], mew=0.8, label=vg["name"]))
    leg_zeilen = int(math.ceil(len(griffe) / 3.0))
    # Hoehen in Zoll, von oben nach unten
    h_kopf = 1.10 + 0.24 * leg_zeilen + 0.32          # Titel, zwei Untertitelzeilen, Legende, Bruchjahre
    h_achsen = 5.25                                    # beide Diagramme samt Abstand
    h_xachse = 0.42                                    # Beschriftung der Jahresachse
    h_tab = 0.42 + 0.27 * nz                           # Phasentabelle
    spaeter = erg["reihe"]["beginn"] > erg["reihe"]["erste_publikation"] + 1
    h_fuss = 0.30 + (0.20 if (aus_jahr or drin_tief) else 0.0) + (0.20 if spaeter else 0.0) + 0.20 + 0.20
    hoehe = h_kopf + h_achsen + h_xachse + h_tab + h_fuss
    rc = {"font.family": schrift, "font.size": 9.5, "axes.edgecolor": F["achse"], "axes.linewidth": 0.8,
          "xtick.color": F["tinte2"], "ytick.color": F["tinte2"], "text.color": F["tinte"],
          "axes.labelcolor": F["tinte2"], "pdf.fonttype": 42, "svg.fonttype": "none",
          "figure.facecolor": F["flaeche"], "axes.facecolor": F["flaeche"], "savefig.facecolor": F["flaeche"]}
    li, re_ = 0.085, 0.975
    with plt.rc_context(rc):
        fig = plt.figure(figsize=(10.4, hoehe))
        yz = lambda zoll_von_oben: 1.0 - zoll_von_oben / hoehe
        gs = fig.add_gridspec(2, 1, height_ratios=[3.0, 1.45], hspace=0.10, left=li, right=re_,
                              top=yz(h_kopf), bottom=yz(h_kopf + h_achsen))
        ax1 = fig.add_subplot(gs[0])
        ax2 = fig.add_subplot(gs[1], sharex=ax1)
        x0, x1 = jahre.min() - 1.2, jahre.max() + 1.6
        for ax in (ax1, ax2):
            for b, (lo, hi) in zip(bruch, inter):
                if hi > lo:
                    ax.axvspan(lo, hi, color=F["tinte"], alpha=0.09, lw=0, zorder=1)
                ax.axvline(b, color=F["tinte"], lw=0.9, zorder=2)
            for s_ in ("top", "right", "left"):
                ax.spines[s_].set_visible(False)
            ax.tick_params(axis="both", length=0, labelsize=9)
            ax.yaxis.grid(True, color=F["gitter"], lw=0.8, zorder=0)
            ax.set_axisbelow(True)
            ax.plot(fj, fm, color=F["modell"], lw=1.9, solid_capstyle="round", solid_joinstyle="round", zorder=5)
        ax1.plot(jahre[pos & in_fit], werte[pos & in_fit], ls="none", marker="o", ms=6.0, mfc=F["werte"], mec=F["flaeche"], mew=1.2, zorder=4)
        ax1.plot(jahre[pos & ~in_fit], werte[pos & ~in_fit], ls="none", marker="o", ms=5.2, mfc=F["flaeche"], mec=F["werte"], mew=1.4, zorder=6)
        ax2.plot(jahre[in_fit], werte[in_fit], ls="none", marker="o", ms=5.0, mfc=F["werte"], mec=F["flaeche"], mew=1.0, zorder=4)
        ax2.plot(jahre[~in_fit], werte[~in_fit], ls="none", marker="o", ms=4.6, mfc=F["flaeche"], mec=F["werte"], mew=1.3, zorder=6)
        ax1.set_yscale("log")
        ymax = max(werte.max(), fm.max())
        ax1.set_ylim(0.7, ymax * 4.0)
        dek = [10 ** i for i in range(0, int(math.floor(math.log10(ymax * 4.0))) + 1)]
        ax1.yaxis.set_major_locator(FixedLocator(dek))
        ax1.yaxis.set_minor_locator(NullLocator())
        ax1.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _zahl(v, 0, sprache)))
        ax2.set_ylim(0, ymax * 1.08)
        ax2.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _zahl(v, 0, sprache)))
        ax2.locator_params(axis="y", nbins=4)
        ax1.set_xlim(x0, x1)
        schritt = 5 if (x1 - x0) <= 45 else 10
        ax1.xaxis.set_major_locator(FixedLocator(np.arange(math.ceil(x0 / schritt) * schritt, x1, schritt)))
        plt.setp(ax1.get_xticklabels(), visible=False)
        ax1.set_ylabel(T["y_log"], fontsize=9)
        ax2.set_ylabel(T["y_lin"], fontsize=9)
        tr = ax1.get_xaxis_transform()
        for b in bruch:
            ax1.text(b, 1.012, str(b), transform=tr, ha="center", va="bottom", fontsize=9.5, fontweight="bold", color=F["tinte"])
        for ph in erg["phasen"]:
            a_, b_ = max(ph["von"] - 0.5, x0), min(ph["bis"] + 0.5, x1)
            txt = T["phase"].format(nr=ph["nr"]) if (b_ - a_) >= 5 else str(ph["nr"])
            ax1.text((a_ + b_) / 2.0, 0.965, txt, transform=tr, ha="center", va="top", fontsize=9, color=F["tinte2"])
        if vg and vg.get("jahre"):
            ax1.plot(vg["jahre"], [0.022] * len(vg["jahre"]), ls="none", marker="^", ms=6.5, mfc=F["tinte2"], mec=F["flaeche"],
                     mew=0.8, transform=tr, clip_on=False, zorder=7)
        # Kopf: Titel, Untertitel, Legende
        name = erg.get("feld_name") or erg.get("feld") or ""
        fig.text(li, yz(0.40), titel or T["titel"].format(feld=name), fontsize=14, fontweight="bold", color=F["tinte"], va="center")
        unter = T["unter"].format(n=_zahl(sum(d["publikationen"]), 0, sprache), von=int(jahre.min()), bis=int(jahre.max()))
        if erg.get("beschreibung"):
            unter = erg["beschreibung"] + "; " + unter
        fig.text(li, yz(0.70), unter, fontsize=9.2, color=F["tinte2"], va="center")
        fig.text(li, yz(0.90), T["unter2"].format(alpha=_zahl(100 * erg["einstellungen"]["alpha"], 0, sprache)),
                 fontsize=9.2, color=F["tinte2"], va="center")
        leg = fig.legend(handles=griffe, loc="upper left", bbox_to_anchor=(li - 0.008, yz(1.02)), ncol=3, frameon=False,
                         fontsize=8.6, handlelength=1.6, columnspacing=2.2, labelspacing=0.5, borderaxespad=0.0)
        for txt in leg.get_texts():
            txt.set_color(F["tinte2"])
        # Phasentabelle
        spalten = [("phase", li, "left"), ("jahre", 0.150, "left"), ("wachstum", 0.330, "left"), ("verdopplung", 0.610, "left"),
                   ("publikationen", 0.855 if mit_abs else re_, "right")]
        if mit_abs:
            spalten.append(("mit_abstract", re_, "right"))
        z0 = h_kopf + h_achsen + h_xachse
        for (schl, x, ha), ueb in zip(spalten, kopfzeile(erg, sprache)):
            fig.text(x, yz(z0 + 0.12), ueb, fontsize=8.6, color=F["tinte2"], ha=ha, va="center")
        fig.add_artist(Line2D([li, re_], [yz(z0 + 0.27)] * 2, color=F["achse"], lw=0.8))
        for i, z in enumerate(zeilen):
            for schl, x, ha in spalten:
                fig.text(x, yz(z0 + 0.46 + 0.27 * i), z[schl], fontsize=9.3, color=F["tinte"], ha=ha, va="center")
        z1 = z0 + h_tab + 0.22
        if spaeter:
            schl = "beginn_abstract" if erg["reihe"]["beginn_regel"] == "abstract" else "beginn_sonst"
            fig.text(li, yz(z1), T[schl].format(jahr=erg["reihe"]["beginn"]), fontsize=7.8, color=F["tinte2"], va="center")
            z1 += 0.20
        if aus_jahr:
            fig.text(li, yz(z1), T["letztes"].format(jahr=lj["jahr"], wert=_zahl(lj["wert"], 0, sprache),
                                                     erw=_zahl(round(lj["erwartet"], -2), 0, sprache)),
                     fontsize=7.8, color=F["tinte2"], va="center")
            z1 += 0.20
        if drin_tief:
            ohne = lj.get("bruchjahre_ohne_letztes_jahr") or []
            ohne_text = ", ".join(str(j) for j in ohne) if ohne else ("kein Bruchpunkt" if sprache == "de" else "no break point")
            fig.text(li, yz(z1), T["letztes_drin"].format(jahr=lj["jahr"], wert=_zahl(lj["wert"], 0, sprache),
                                                          erw=_zahl(round(lj["erwartet"], -2), 0, sprache),
                                                          p=_zahl(lj["p_tief"], 3, sprache), ohne=ohne_text),
                     fontsize=7.8, color=F["tinte2"], va="center")
            z1 += 0.20
        datum = erg.get("erstellt_utc", "")[:10]
        if sprache == "de" and len(datum) == 10:
            datum = "%s.%s.%s" % (datum[8:10], datum[5:7], datum[0:4])
        fig.text(li, yz(z1), fuss_raten(erg, sprache), fontsize=7.8, color=F["tinte2"], va="center")
        z1 += 0.20
        fig.text(li, yz(z1), T["fuss"].format(version=erg["modul"]["version"], datum=datum), fontsize=7.8, color=F["tinte2"], va="center")
        aus = []
        for fm_ in formate:
            pfad = "%s.%s" % (basis, fm_)
            fig.savefig(pfad, dpi=dpi)
            aus.append(pfad)
        plt.close(fig)
    return aus


# --------------------------------------------------------------------------------------
# Kurzbericht und Kommandozeile
# --------------------------------------------------------------------------------------

def _aufzaehlung(teile):
    """"a", "a und b", "a, b und c"."""
    teile = list(teile)
    return teile[0] if len(teile) == 1 else (", ".join(teile[:-1]) + " und " + teile[-1] if teile else "")


def kurzbericht(erg):
    """Kurzbericht als Markdown: Ergebnis, Reihe, Tests, Pruefungen, Stabilitaet."""
    e, r, lj, st = erg["ergebnis"], erg["reihe"], erg["letztes_jahr"], erg["streuung"]
    al = erg["einstellungen"]["alpha"]
    Z = []
    name = erg.get("feld_name") or erg.get("feld") or ""
    Z.append("# Phasenwahl: %s" % name)
    Z.append("")
    datum = erg["erstellt_utc"]
    Z.append("Lauf vom %s.%s.%s, phasenwahl.py %s." % (datum[8:10], datum[5:7], datum[0:4], erg["modul"]["version"]))
    if erg.get("beschreibung"):
        Z.append("Korpus: %s." % erg["beschreibung"])
    Z.append("")
    Z.append("## Ergebnis")
    Z.append("")
    if e["k"] == 0:
        Z.append("Kein Bruchpunkt: Die Reihe ist mit einer einzigen Wachstumsrate vereinbar.")
    else:
        teile = ["%d (95-%%-Intervall %d bis %d)" % (b, lo, hi) for b, (lo, hi) in zip(e["bruchjahre"], e["bruch_intervalle"])]
        Z.append("%d Bruchpunkt%s: %s. Das Bruchjahr zählt zur früheren Phase." % (
            e["k"], "" if e["k"] == 1 else "e", "; ".join(teile)))
    Z.append("")
    kopf = kopfzeile(erg, "de")
    mit_abs = "mit_abstract" in erg["phasen"][0]
    Z.append("| " + " | ".join(kopf if mit_abs else kopf[:5]) + " |")
    Z.append("|" + "---|" * (6 if mit_abs else 5))
    for z in phasen_zeilen(erg, "de"):
        zeile = [z["phase"], z["jahre"], z["wachstum"], z["verdopplung"], z["publikationen"]] + ([z["mit_abstract"]] if mit_abs else [])
        Z.append("| " + " | ".join(zeile) + " |")
    Z.append("")
    Z.append(fuss_raten(erg, "de"))
    ei = erg.get("eichung")
    if ei:
        Z.append("")
        Z.append("## Intervalle der Wachstumsraten")
        Z.append("")
        Z.append("Eichung mit phasenwahl.py %s an %s Reihen aus dem angepassten Modell (%s, übrige Streuung s = %s %%), jede mit "
                 "%d Bruchpunkt%s neu angepasst und mit %s Ziehungen ausgewertet. Die Tabelle nennt, in welchem Anteil der Reihen das "
                 "Intervall die wahre Rate enthält; der Standardfehler eines Anteils um 95 %% beträgt %s Prozentpunkte." % (
                     ei["modul_version"], _zahl(ei["reihen_angepasst"]), ei["verteilung"], _zahl(100 * math.sqrt(ei["s2"]), 1), e["k"],
                     "" if e["k"] == 1 else "en", _zahl(ei["B"]), _zahl(100 * ei["standardfehler_bei_ziel"], 1)))
        Z.append("")
        nvs = ["%g" % x for x in ei["niveaus_prozent"]]
        Z.append("| Phase | " + " | ".join("Niveau %s %%" % n.replace(".", ",") for n in nvs) + " | Intervall der Rate |")
        Z.append("|---|" + "---|" * (len(nvs) + 1))
        for ab, z in zip(e["abschnitte"], ei["abschnitte"]):
            lo, hi = raten_intervall(erg, ab)
            Z.append("| %d | %s | %s bis %s %% |" % (ab["nr"], " | ".join(_zahl(100 * z["ueberdeckung"][n], 1) + " %" for n in nvs),
                                                   _zahl(lo, 1), _zahl(hi, 1)))
        Z.append("")
        if ei["niveau_geeicht_prozent"] is not None:
            Z.append("Geeicht: Mit dem Niveau %s %% der Ziehungen enthält das Intervall jeder Rate den wahren Wert in mindestens "
                     "%s %% der Reihen. Die Tabelle der Phasen nennt diese Intervalle." % (
                         _zahl(ei["niveau_geeicht_prozent"], 1), _zahl(100 * ei["ziel"])))
        else:
            Z.append("Kein geprüftes Niveau erreicht %s %% für jede Rate. Die Intervalle bleiben eine Näherung." % _zahl(100 * ei["ziel"]))
        Z.append("Die Intervalle der Bruchjahre enthielten das wahre Bruchjahr in %s der Reihen; in %s %% der Reihen lagen alle "
                 "Bruchjahre wie im Modell." % (
                     _aufzaehlung([_zahl(100 * x, 1) + " %" for x in ei["ueberdeckung_bruchjahre_bei_95"]]) or "keinem Fall (kein Bruchpunkt)",
                     _zahl(100 * ei["anteil_gleiche_bruchjahre"], 1)))
    Z.append("")
    Z.append("## Reihe")
    Z.append("")
    if r["beginn_regel"] == "abstract":
        qu = r.get("anteil_mit_abstract_um_den_beginn", {})
        teile = ", ".join("%s: %s" % (j, "ohne Publikation" if q is None else _zahl(100 * q) + " %") for j, q in qu.items())
        Z.append("Jahreswerte von %d bis %d, Anpassung ab %d, %d Jahreswerte. Ab %d hat in jedem Jahr mindestens die Hälfte der "
                 "Publikationen ein Abstract (Anteil je Jahr: %s). Web of Science erfasst Abstracts seit 1991; ältere "
                 "Publikationen findet eine Topic-Suche fast nur über den Titel, ihre Jahreswerte sind deshalb nicht vergleichbar "
                 "(Haunschild, Bornmann und Marx 2016; Liu 2021). Die %s Publikationen vor %d zählen zur ersten Phase." % (
                     r["erstes_jahr_daten"], r["letztes_jahr_daten"], r["beginn"], r["n"], r["beginn"], teile,
                     _zahl(r["publikationen_vor_beginn"]), r["beginn"]))
    elif r["beginn_regel"] == "nach_erster":
        Z.append("Jahreswerte von %d bis %d, Anpassung ab %d (Jahr nach der ersten Publikation %d), %d Jahreswerte, davon %d ohne Publikation." % (
            r["erstes_jahr_daten"], r["letztes_jahr_daten"], r["beginn"], r["erste_publikation"], r["n"],
            r["jahre_ohne_publikation_in_der_reihe"]))
    else:
        Z.append("Jahreswerte von %d bis %d, Anpassung ab %d (Regel: %s), %d Jahreswerte." % (
            r["erstes_jahr_daten"], r["letztes_jahr_daten"], r["beginn"], r["beginn_regel"], r["n"]))
    Z.append("")
    if lj["modus"] in ("pruefen", "drin") and "p_tief" in lj:
        if lj["modus"] == "pruefen":
            urteil = ("Das Jahr bleibt in der Anpassung." if lj["in_anpassung"] else
                      "Das Jahr gilt als unvollständig und geht nicht in die Anpassung ein; es zählt zur letzten Phase.")
        else:
            ohne = lj.get("bruchjahre_ohne_letztes_jahr") or []
            urteil = ("Festlegung: Alle Jahre des Korpus gehen in die Anpassung ein, auch dieses. "
                      + ("Der Wert liegt unter der Fortschreibung; " if lj.get("unter_der_fortschreibung") else "Der Wert passt zur Fortschreibung; ")
                      + "ohne das Jahr: %s." % (("Bruchjahre " + ", ".join(str(j) for j in ohne)) if ohne else "kein Bruchpunkt"))
        Z.append("Letztes Jahr %d: %s Publikationen; aus der Reihe ohne dieses Jahr fortgeschrieben rund %s (95-%%-Bereich %s bis %s), "
                 "das sind %s %% des erwarteten Werts, p = %s. %s" % (
                     lj["jahr"], _zahl(lj["wert"]), _zahl(lj["erwartet"]), _zahl(lj["erwartet_intervall"][0]),
                     _zahl(lj["erwartet_intervall"][1]), _zahl(100 * lj["anteil_am_erwarteten"]), _zahl(lj["p_tief"], 4), urteil))
        if al / 2.0 <= lj["p_tief"] <= 2.0 * al:
            Z.append("")
            Z.append("Der p-Wert liegt nahe an der Grenze von %s. Mit einer vorsichtigeren Berichtigung der Abweichungen kann er "
                     "darüber liegen; die Einordnung des letzten Jahres ist deshalb unsicher." % _zahl(al, 2))
    else:
        Z.append("Letztes Jahr %d: %s (ohne Prüfung)." % (lj["jahr"], "in der Anpassung" if lj["in_anpassung"] else "nicht in der Anpassung"))
    Z.append("")
    Z.append("## Tests")
    Z.append("")
    Z.append("| Stufe | geprüft | p-Wert | p je Alternative | übrige Streuung s im Nullmodell | Entscheidung |")
    Z.append("|---|---|---|---|---|---|")
    for t_ in erg["tests"]:
        je = ", ".join("%s: %s" % (k, _zahl(v, 4)) for k, v in t_["p_je_alternative"].items())
        s_ = "" if t_.get("s2") is None else _zahl(100 * math.sqrt(t_["s2"]), 1) + " %"
        Z.append("| %d | %d gegen %s | %s | %s | %s | %s |" % (
            t_["k0"] + 1, t_["k0"], " und ".join(str(a) for a in t_["alternativen"]), _zahl(t_["p"], 4), je, s_,
            "verworfen" if t_["p"] <= al else "nicht verworfen"))
    Z.append("")
    Z.append("Jede Stufe prüft k Bruchpunkte gegen k+1 und k+2 gemeinsam, %s Ziehungen, Irrtumswahrscheinlichkeit %s %%. Ende: %s." % (
        _zahl(erg["einstellungen"]["B"]), _zahl(100 * al), e["grund"]))
    Z.append("")
    Z.append("## Prüfungen")
    Z.append("")
    if st["s"] is not None:
        Z.append("Übrige Streuung neben der Zählstreuung: s = %s %% im gewählten Modell; ohne Modell aus den zweiten Differenzen: %s %%." % (
            _zahl(100 * st["s"], 1), _zahl(100 * math.sqrt(st["s2_aus_differenzen"]), 1)))
        Z.append("")
    Z.append("Mittleres Quadrat der standardisierten Abweichungen: %s in der Hälfte der Jahre mit den kleineren Werten, %s in der Hälfte "
             "mit den größeren. Weichen die beiden voneinander ab, streuen kleine und große Jahre anders, als das Varianzmodell annimmt; "
             "der Vorzeichenwechsel im Test setzt gleiche Streuung nicht voraus." % (
                 _zahl(st["streuung_kleine_jahre"], 2), _zahl(st["streuung_grosse_jahre"], 2)))
    Z.append("")
    ak = erg["pruefungen"]["autokorrelation"]
    Z.append("Autokorrelation der Abweichungen: %s; bei unabhängigen Abweichungen läge sie zwischen %s und %s (95 %%); p für positive "
             "Autokorrelation = %s." % (
                 _zahl(ak["phi"], 2), _zahl(ak["intervall_unter_unabhaengigkeit"][0], 2),
                 _zahl(ak["intervall_unter_unabhaengigkeit"][1], 2), _zahl(ak["p_positiv"], 3)))
    kr = erg["pruefungen"].get("kriterien")
    if kr:
        Z.append("")
        Z.append("Informationskriterien zum Vergleich, Zahl der Bruchpunkte: AIC %d, AICc %d, BIC %d, BIC3 %d." % (
            kr["wahl"]["aic"], kr["wahl"]["aicc"], kr["wahl"]["bic"], kr["wahl"]["bic3"]))
    for h in erg.get("hinweise", []):
        Z.append("")
        Z.append("Hinweis: " + h)
    sb = erg["pruefungen"].get("stabilitaet")
    if sb:
        Z.append("")
        Z.append("## Stabilität")
        Z.append("")
        Z.append("| Variante | Bruchjahre | wie Hauptlauf |")
        Z.append("|---|---|---|")
        for z in sb:
            if "fehler" in z:
                Z.append("| %s | nicht gerechnet: %s | |" % (z["name"], z["fehler"]))
            else:
                Z.append("| %s | %s | %s |" % (z["name"], ", ".join(str(b) for b in z["bruchjahre"]) or "keiner",
                                              "ja" if z["wie_hauptlauf"] else "nein"))
        ar = [z for z in sb if z["name"].startswith("Fehler autokorreliert") and "stufen" in z]
        if ar:
            teile = ["Stufe %d: Autokorrelation %s, p = %s" % (q["k0"] + 1, _zahl(q["phi"], 2), _zahl(q["p"], 3)) for q in ar[0]["stufen"]]
            Z.append("")
            Z.append("Variante mit autokorrelierten Fehlern: %s. Die Autokorrelation wird aus dem Modell der jeweiligen Stufe "
                     "geschätzt. Fehlt diesem Modell ein großer Bruch, hängen seine Abweichungen stark zusammen; die Variante "
                     "rechnet das als Autokorrelation heraus und verliert Trennschärfe." % "; ".join(teile))
    vg = erg.get("vergleich")
    if vg and vg.get("jahre"):
        Z.append("")
        Z.append("Zum Vergleich, %s: %s." % (vg["name"], ", ".join(str(j) for j in vg["jahre"])))
    return "\n".join(Z) + "\n"


def _json_tauglich(o):
    if isinstance(o, dict):
        return {str(k): _json_tauglich(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_tauglich(v) for v in o]
    if isinstance(o, np.ndarray):
        return [_json_tauglich(v) for v in o.tolist()]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def _schreibe_json(o, pfad):
    with io.open(pfad, "w", encoding="utf-8") as f:
        json.dump(_json_tauglich(o), f, ensure_ascii=False, indent=1)
        f.write("\n")


def _vergleich(text):
    """"Name:1996,2018" wird zu {"name": "Name", "jahre": [1996, 2018]}."""
    if not text:
        return None
    name, _, js = text.rpartition(":")
    return {"name": name.strip(), "jahre": [int(x) for x in js.split(",") if x.strip()]}


def _waehle_und_schreibe(jw, a):
    os.makedirs(a.ordner, exist_ok=True)
    feld = a.feld or jw.get("feld") or "feld"
    erg = analyse(jw["jahre"], jw["publikationen"], feld=feld, mit_abstract=jw.get("mit_abstract"), alpha=a.alpha,
                  B=a.B, B_vor=a.B_vor, B_res=a.B_res, B_stab=a.B_stab, saat=a.saat, beginn=a.beginn, ende=a.ende,
                  letztes_jahr=a.letztes_jahr, stabil=not a.ohne_stabilitaet, vergleich=_vergleich(a.vergleich),
                  melde=None if a.still else (lambda x: print(x, flush=True)))
    erg["feld_name"] = a.name or feld
    erg["beschreibung"] = a.beschreibung or jw.get("beschreibung")
    erg["quelle"] = jw.get("quelle")
    basis = os.path.join(a.ordner, "phasenwahl_%s" % feld)
    _schreibe_json(erg, basis + ".json")
    schreibe_phasen_csv(erg, basis + "_phasen.csv")
    with io.open(basis + "_bericht.md", "w", encoding="utf-8") as f:
        f.write(kurzbericht(erg))
    bilder = zeichne(erg, basis, sprache=a.sprache)
    print("Bruchjahre %s: %s" % (feld, ", ".join(str(b) for b in erg["ergebnis"]["bruchjahre"]) or "keine"))
    print("geschrieben: %s" % ", ".join([basis + ".json", basis + "_phasen.csv", basis + "_bericht.md"] + bilder))
    return erg


def main(argv=None):
    ap = argparse.ArgumentParser(description="Bruchpunkte und Phasen aus dem Publikationsverlauf eines Feldes")
    sub = ap.add_subparsers(dest="befehl", required=True)

    def korpus_args(p):
        p.add_argument("--korpus", required=True, help="CSV des Feld-Korpus mit Kopfzeile")
        p.add_argument("--jahr-spalte", default="Year")
        p.add_argument("--abstract-spalte", default="Abstract")
        p.add_argument("--typ-spalte", default="Document Type")
        p.add_argument("--protokoll", help="Zugriffsprotokoll der Pipeline (JSONL); der Lesezugriff wird vorher vermerkt")
        p.add_argument("--lauf", default="", help="Kennung des Laufs fuer das Zugriffsprotokoll")
        p.add_argument("--relativ-zu", help="Ordner, zu dem der Dateiname im Protokoll relativ angegeben wird")

    def wahl_args(p):
        p.add_argument("--feld", default="")
        p.add_argument("--name", default="", help="Name des Feldes fuer Titel und Bericht")
        p.add_argument("--beschreibung", default="", help="kurze Beschreibung des Korpus fuer Untertitel und Bericht")
        p.add_argument("--ordner", required=True, help="Ausgabeordner")
        p.add_argument("--alpha", type=float, default=0.05)
        p.add_argument("--B", type=int, default=4999, help="Ziehungen je Teststufe im Hauptlauf")
        p.add_argument("--B-vor", dest="B_vor", type=int, default=999)
        p.add_argument("--B-res", dest="B_res", type=int, default=1999)
        p.add_argument("--B-stab", dest="B_stab", type=int, default=999)
        p.add_argument("--saat", type=int, default=SAAT)
        p.add_argument("--beginn", default="auto",
                       help="auto, abstract, nach_erster, erste, nach_null oder eine Mindestzahl je Jahr")
        p.add_argument("--ende", type=int, default=None, help="letztes Jahr, das beruecksichtigt wird")
        p.add_argument("--letztes-jahr", dest="letztes_jahr", default="drin", choices=["pruefen", "drin", "raus"],
                       help="drin: alle Jahre gehen ein, die Pruefung wird nur berichtet (Standard); pruefen: die Pruefung entscheidet; raus")
        p.add_argument("--ohne-stabilitaet", action="store_true")
        p.add_argument("--vergleich", default="", help='Bruchjahre zum Vergleich, Form "Name:1996,2018"')
        p.add_argument("--sprache", default="de", choices=["de", "en"])
        p.add_argument("--still", action="store_true")

    p = sub.add_parser("zaehle", help="Publikationen je Jahr aus dem Korpus zaehlen")
    korpus_args(p)
    p.add_argument("--feld", default="")
    p.add_argument("--aus", required=True)
    p = sub.add_parser("waehle", help="Bruchpunkte und Phasen aus Jahreswerten bestimmen")
    p.add_argument("--jahreswerte", required=True)
    wahl_args(p)
    p = sub.add_parser("lauf", help="zaehlen, waehlen, zeichnen")
    korpus_args(p)
    wahl_args(p)
    p = sub.add_parser("zeichne", help="Abbildung aus einem Ergebnis neu zeichnen")
    p.add_argument("--ergebnis", required=True)
    p.add_argument("--aus", required=True)
    p.add_argument("--sprache", default="de", choices=["de", "en"])
    p.add_argument("--titel", default=None)
    p = sub.add_parser("eiche", help="Intervalle der Wachstumsraten an Reihen aus dem angepassten Modell eichen")
    p.add_argument("--ergebnis", required=True, help="Ergebnis von waehle oder lauf (JSON)")
    p.add_argument("--ordner", required=True, help="Ausgabeordner; das Ergebnis mit Eichung, Tabelle, Bericht und Abbildung")
    p.add_argument("--reihen", type=int, default=2000)
    p.add_argument("--ziehungen", type=int, default=1999)
    p.add_argument("--saat", type=int, default=SAAT)
    p.add_argument("--sprache", default="de", choices=["de", "en"])
    p.add_argument("--ohne-abbildung", action="store_true")
    p.add_argument("--still", action="store_true")
    a = ap.parse_args(argv)

    if a.befehl in ("zaehle", "lauf"):
        quelle = None
        if a.protokoll:
            quelle = protokolliere(a.protokoll, a.korpus, "Publikationen je Jahr zaehlen (Phasenwahl)", a.lauf, a.feld,
                                   relativ_zu=a.relativ_zu)
        jw = zaehle_korpus(a.korpus, a.jahr_spalte, a.abstract_spalte, a.typ_spalte)
        jw["feld"] = a.feld
        jw["quelle"] = {"datei": os.path.basename(a.korpus), "groesse": os.path.getsize(a.korpus),
                        "sha256": quelle["sha256"] if quelle else None,
                        "gezaehlt_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}
        if a.befehl == "zaehle":
            _schreibe_json(jw, a.aus)
            print("%d Datensaetze, %d bis %d, geschrieben: %s" % (jw["datensaetze"], jw["jahre"][0], jw["jahre"][-1], a.aus))
            return 0
        os.makedirs(a.ordner, exist_ok=True)
        _schreibe_json(jw, os.path.join(a.ordner, "jahreswerte_%s.json" % (a.feld or "feld")))
        _waehle_und_schreibe(jw, a)
        return 0
    if a.befehl == "waehle":
        with io.open(a.jahreswerte, encoding="utf-8") as f:
            jw = json.load(f)
        _waehle_und_schreibe(jw, a)
        return 0
    if a.befehl == "zeichne":
        with io.open(a.ergebnis, encoding="utf-8") as f:
            erg = json.load(f)
        print("geschrieben: %s" % ", ".join(zeichne(erg, a.aus, sprache=a.sprache, titel=a.titel)))
        return 0
    if a.befehl == "eiche":
        with io.open(a.ergebnis, "rb") as f:
            roh = f.read()
        erg = json.loads(roh.decode("utf-8"))
        if os.path.abspath(a.ordner) == os.path.abspath(os.path.dirname(a.ergebnis)):
            raise SystemExit("Der Ausgabeordner muss ein anderer sein als der Ordner des Ergebnisses; das Ergebnis bleibt, wie es ist")
        os.makedirs(a.ordner, exist_ok=True)
        eiche_ergebnis(erg, reihen=a.reihen, B=a.ziehungen, saat=a.saat,
                       melde=None if a.still else (lambda x: print(x, flush=True)))
        erg["eichung"]["ergebnis_sha256"] = hashlib.sha256(roh).hexdigest()
        feld = erg.get("feld") or "feld"
        basis = os.path.join(a.ordner, "phasenwahl_%s" % feld)
        _schreibe_json(erg, basis + ".json")
        schreibe_phasen_csv(erg, basis + "_phasen.csv")
        with io.open(basis + "_bericht.md", "w", encoding="utf-8") as f:
            f.write(kurzbericht(erg))
        bilder = [] if a.ohne_abbildung else zeichne(erg, basis, sprache=a.sprache)
        ei = erg["eichung"]
        print("Eichung %s: Ueberdeckung beim Niveau 95 %% zwischen %.1f und %.1f %%; %s" % (
            feld, 100 * ei["ueberdeckung_min_bei_95"], 100 * ei["ueberdeckung_max_bei_95"],
            ("geeicht mit dem Niveau %g %%" % ei["niveau_geeicht_prozent"]) if ei["niveau_geeicht_prozent"] is not None
            else "kein Niveau erreicht das Ziel, die Intervalle bleiben eine Naeherung"))
        print("geschrieben: %s" % ", ".join([basis + ".json", basis + "_phasen.csv", basis + "_bericht.md"] + bilder))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
