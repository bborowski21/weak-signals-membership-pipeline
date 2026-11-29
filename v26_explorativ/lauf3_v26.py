#!/usr/bin/env python3
"""Lauf 3 des Pruefprogramms (V2.6, Validierungsrahmen (d)(7), Behauptung I3), Laufkennung L3-20261107: Gesamttest des
fest gleich gewichteten gegen das frei gewichtete Kompositmodell.

Vorabfestlegung: Analysen/V2.6/Pruefprogramm/Vorabfestlegung_Lauf3_Gesamttest.md (SHA-256 1b7afef36679cdee; Stand
05.11.2026, Wahlpunkte am 07.11.2026 entschieden: W1 ULS, W2 2.000 Ziehungen, W3 nach den PIC-Daten, W4 Rangfassung).
Nachtrag 1 vom 29.11.2026 (Analysen/V2.6/Pruefprogramm/Nachtrag1_Vorabfestlegung_Lauf3.md, vor jeder Rechnung auf
echten Daten) zu 7.1 (b) und zum Ablauf: Die Kalibrierung gilt als bestanden, wenn (b1) die Ablehnungsrate von M0
hoechstens 9 Prozent betraegt, (b2) eine parametrische Gegenprobe das 95-Prozent-Quantil der wahren Nullverteilung trifft
und (b3) das Mittel der Bollen-Stine-Verteilung das Mittel der wahren Nullverteilung trifft; eine Rate unter 2 Prozent
gilt als Konservativitaet des Bollen-Stine-Tests bei 146 Topics und wird mit Intervall berichtet. Vor jeder Rechnung
zusaetzlich: R jeder Phase und Fassung mit kleinstem Eigenwert ueber 1e-6. Die Vorpruefung schreibt
output_v26_explorativ/lauf3/lauf3_vorpruefung.json; rechnen setzt die zuletzt geschriebene Vorpruefung voraus, bestanden
und mit derselben Fassung des Skripts, und uebernimmt deren Kalibrierung in die Ausgabe.
Aendert nichts an V2.6. Abschnittsnummern beziehen sich auf die Vorabfestlegung.

  (2) M0: w_j proportional zum Einsvektor mit w_j' R_jj w_j = 1, Ladungen lambda_j = R_jj w_j, Kompositkorrelationen
      rho_jk = w_j' R_jk w_k; Sigma innerhalb der Bloecke gleich R, zwischen den Bloecken lambda_j rho_jk lambda_k'
      (118 Freiheitsgrade). d_L = 1/2 Summe ueber i < j von (r_ij - sigma_ij)^2; SRMR (171 Elemente) und d_G nur
      beschreibend. Bollen-Stine: X* = X R^(-1/2) Sigma^(1/2) (symmetrische Wurzeln), B = 2.000 Ziehungen mit
      Zuruecklegen (numpy default_rng, Seed 13 fuer Phase 1, 17 fuer Phase 2; dieselben Indizes in (3), (4) und (6)),
      p = (1 + #{d_L* >= d_L}) / (B + 1), abgelehnt bei p < 0,05. Verworfen wird eine Ziehung mit konstanter Spalte
      oder singulaerem R*; mehr als 1 Prozent verworfen heisst nicht bestimmbar.
  (3) M1: Gewichte frei; ULS nach W1 (a): scipy minimize, L-BFGS-B ueber die 18 Gewichte, im Zielwert blockweise auf
      Varianz 1 normiert, analytischer Gradient; Starts MAXVAR und Gleichgewichte, gewertet der kleinere Zielwert
      (105 Freiheitsgrade). Vorzeichen: jedes Komposit korreliert positiv mit dem gleich gewichteten Komposit seines
      Blocks. Test wie (2) auf Sigma(M1), M1 in jeder Ziehung neu geschaetzt; mehr als 1 Prozent nicht konvergiert
      heisst nicht bestimmbar.
  (4) Vergleich: Delta d = d_L(M0) - d_L(M1) >= 0; Nullverteilung aus den Ziehungen von (2), beide Modelle neu.
  (5) Residuen zwischen den Bloecken (alle 128), die zehn groessten |e| mit Paar und Vorzeichen, je Blockpaar der
      Beitrag zu d_L und die Quadratsumme der doppelt zentrierten Residuen; fuer M1 dieselben Groessen beschreibend.
  (6) Sensitivitaet: (2) bis (5) auf normierten Raengen (R als Spearman-Matrix); Erwartungen E1 bis E5 gegen das
      Ergebnis gelesen, keine Kriterien.
Vor jeder Rechnung, fuer beide Phasen: Pruefungen wie in Lauf 1 (endliche Werte, n > 0, eindeutige Topics, mindestens
30 Topics, alle Dimensionen mit gueltigen Fassungen; Grundfassung der Zugehoerigkeiten mit k = 1 und lambda = 0,5 neu
gerechnet und abgeglichen), Blockstruktur (5, 3, 3, 4, 3) mit allen 18 Fassungen gueltig, R jeder Fassung mit kleinstem
Eigenwert ueber 1e-6 (Nachtrag 1), Rang der Jacobi-Matrix 35 und 48; jede Verletzung bricht ab, bevor gerechnet wird.

Liest zugehoerigkeiten.csv beider Phasen (abgeleitete Groessen); jeder Lesezugriff steht vorher mit Laufkennung im
Zugriffsprotokoll der explorativen Auswertungen. Ausgabe output_v26_explorativ/lauf3/lauf3_ergebnis.json, nur
Kennzahlen, keine Werte je Topic; eine vorhandene Ausgabe wird nicht ueberschrieben.

Aufruf: python3 -I -B lauf3_v26.py test                                (synthetische Daten, liest und schreibt nichts
                                                                        im Projekt)
        python3 -I -B lauf3_v26.py vorpruefung                         (Pruefungen vor jeder Rechnung, Tests (b1) bis
                                                                        (b3), (c) und (e) mit der Population aus
                                                                        Phase 1, (f) an beiden Phasen; schreibt
                                                                        lauf3_vorpruefung.json und ins
                                                                        Zugriffsprotokoll, keine Kennzahl zu einer
                                                                        Behauptung)
        python3 -I -B lauf3_v26.py rechnen --laufkennung L3-20261107   (auf Bens Mac, einmal, nach bestandener
                                                                        Vorpruefung)

Auslegungen, die die Festlegung offen laesst (fuer die Pruefung durch die getrennte Instanz, Abschnitt 7.2):
  A1 Rangfassung: Die normierten Raenge treten an die Stelle der z-Werte; Transformation und Ziehungen wie in (2) bis
     (4) mit denselben Indizes, in jeder Ziehung R* als Pearson-Matrix der transformierten Raenge. Abweichend von Z4 in
     Lauf 1 werden die Raenge nicht je Ziehung neu gebildet: Nur so ist die Pearson-Matrix von X*, die in jeder Ziehung
     gebildet wird, genau Sigma; mit neuer Rangbildung ginge die Spearman-Matrix der Ziehungen ein, fuer die X* die
     Nullhypothese nicht exakt erfuellt.
  A2 Ersetzte Werte: zugehoerigkeiten.csv enthaelt die Werte nach der Ersetzung durch den Median (entblinden.py);
     gezaehlt wird aus den Spalten ersetzt_*. Fehlen sie, steht ersetzt_spalten_vorhanden auf false und die Zaehlung
     auf null. Ein nicht endlicher Wert bricht ab wie in Lauf 1.
  A3 Verworfene Ziehungen zaehlen nicht in B des p-Werts; nicht konvergierte Ziehungen gehen mit ihrem Endwert ein.
  A4 Population fuer (b) und (c): Normalverteilung mit Sigma(M0) aus Phase 1 (vorpruefung); der Test auf
     synthetischen Daten nutzt eine Ersatzpopulation (ERSATZ_*), weil er keine Projektdaten liest.
  A5 Jacobi-Matrix: komplexe Schrittweite; M0 an der Stelle der Daten mit Gleichgewichten, M1 an der MAXVAR-Loesung;
     Rang mit relativer Schwelle 1e-8.
  A6 Zweiter informativer Partner (Lesart der Residuen): |rho_jl| >= 0,3 fuer ein weiteres l, unter dem Modell der
     jeweiligen Residuentabelle.
  A7 d_L folgt der Definition der Festlegung (1/2 Summe ueber i < j); ein anderer konstanter Faktor aendert weder
     p-Werte noch Schaetzung, nur den berichteten Betrag.
  A8 Die Ziehungsindizes werden im Lauf gehalten und wiederverwendet; ihre Pruefsumme steht in der Ausgabe.
  A9 Konvergenz: Meldet L-BFGS-B fuer einen Start keinen Erfolg, wird bis zu zweimal vom erreichten Punkt neu gestartet.
     Gewertet wird der kleinere Endwert; als konvergiert gilt die Schaetzung, wenn dieser Start konvergiert ist oder ein
     anderer konvergierter Start hoechstens TOL_STARTS * max(1, d_L) darueber liegt (Bestaetigung durch den anderen
     Start). Sonst sind an den Daten der M1-Test und der Vergleich nicht bestimmbar, die Lesart der Phase damit auch; in
     den Ziehungen zaehlt die Schaetzung nach Abschnitt 3. d_L(M1), die Gewichte und die Neustarts werden berichtet.
  A10 Reproduktion: An den Daten ist die Reproduktion von Sigma durch X* bis 1e-10 (Test (f)) Voraussetzung jedes
     Tests, sonst ist er nicht bestimmbar. Die Vorpruefung rechnet (f) fuer M0 an beiden Phasen und Fassungen.
"""
import sys

sys.dont_write_bytecode = True

import argparse  # noqa: E402
import contextlib  # noqa: E402
import hashlib  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
import warnings  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy  # noqa: E402
import scipy.linalg  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.stats import binomtest, rankdata, spearmanr  # noqa: E402

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
import struktur_v26 as st  # noqa: E402  (Schicht, Pruefungen vor jeder Rechnung und Abgleich wie in Lauf 1)

SKRIPT = "v26_explorativ/lauf3_v26.py"
LAUF = "L3-20261107"
VORAB = "Analysen/V2.6/Pruefprogramm/Vorabfestlegung_Lauf3_Gesamttest.md"
VORAB_SHA16 = "1b7afef36679cdee"
NACHTRAG = "Analysen/V2.6/Pruefprogramm/Nachtrag1_Vorabfestlegung_Lauf3.md"   # Nachtrag 1 vom 29.11.2026 zu 7.1 (b)
PLAETZE, DIMS, KONFIG, V26 = st.PLAETZE, st.DIMS, st.KONFIG, st.V26
r, abbruch = st.r, st.abbruch

# Abschnitt 1
BLOECKE = {"EO": ["EO1", "EO2", "EO3", "EO4", "EO5"], "PE": ["PE1", "PE2", "PE3"], "DS": ["DS1", "DS2", "DS3"],
           "DI": ["DI1", "DI2", "DI3", "DI4"], "IP": ["IP1", "IP2", "IP3"]}
GROESSEN = (5, 3, 3, 4, 3)
FREIE_RICHTUNGEN = {"M0": 35, "M1": 48}
MIN_SD = st.MIN_SD                       # gueltig ab Standardabweichung 0,01
ORDNER = {1: ("output_v26_entblinden", "phase1"), 2: ("output_v26_bestaetigung", "phase2", "entblinden")}
ERSETZT = [f"ersetzt_{p}" for p in PLAETZE]
# Abschnitte 2 bis 4
B_ZIEHUNGEN = 2000                       # W2 (a)
SEED = {1: 13, 2: 17}
ALPHA = 0.05
ANTEIL_MAX = 0.01                        # verworfene oder nicht konvergierte Ziehungen, darueber nicht bestimmbar
EIGENWERT_MIN = 1e-10                    # wie Lauf 1: darunter gilt eine Korrelationsmatrix als singulaer
OPTIONEN = {"maxiter": 2000, "maxls": 50, "ftol": 1e-13, "gtol": 1e-9}
NEUSTARTS = 2                            # A9: Neustarts vom erreichten Punkt, wenn L-BFGS-B keinen Erfolg meldet
EIGENWERT_R_MIN = 1e-6                   # Nachtrag 1: R jeder Phase und Fassung, sonst Abbruch vor jeder Rechnung
TOL_BOLLEN_STINE = 1e-10                 # Test (f); an echten Daten Voraussetzung jedes Tests
TOL_STARTS = 1e-8                        # zwei Starts mit verschiedenem Endwert (nur berichtet)
RANG_TOL, H_KOMPLEX = 1e-8, 1e-30
# Abschnitte 4 bis 6
PARTNER_MIN = 0.3
LESARTEN = {(False, False): "global nicht widerlegt", (True, False): "Gewichtsproblem",
            (True, True): "Uebertragungs- oder Zuordnungsproblem", (False, True): "Grenzfall der Teststaerke"}
E4_PAARE = {frozenset(p) for p in [("IP3", "EO1"), ("IP3", "EO3"), ("IP3", "EO5"), ("IP1", "DS1"), ("DS3", "EO1"),
                                   ("DS3", "EO3"), ("DS3", "EO5"), ("DS3", "IP3"), ("DI4", "IP3"), ("PE3", "DS3")]}
E4_MIN = 6
E5_BLOCKPAARE = {"EO mit IP", "DS mit IP"}
# Abschnitt 7.1
KAL_N, KAL_STICHPROBEN, KAL_B = 146, 200, 500
# Nachtrag 1: (b1) Ablehnungsrate hoechstens 9 Prozent, (b2) parametrische Gegenprobe mit 2.000 Stichproben fuer die wahre
# Nullverteilung und 30 Stichproben mit je B Ziehungen, Abweichung des 95-Prozent-Quantils unter 3 Prozent, (b3) Mittel
# der Bollen-Stine-Verteilung in denselben 30 Stichproben, Abweichung unter 5 Prozent; das Band der Fassung vom 07.11.
# (2 bis 9 Prozent) wird nur berichtet
KAL_OBERGRENZE, KAL_BAND_07_11 = 0.09, (0.02, 0.09)
GEGEN_WAHR, GEGEN_STICHPROBEN, GEGEN_TOL = 2000, 30, 0.03
GEGEN_TOL_MITTEL = 0.05                  # (b3): Mittel der Bollen-Stine-Verteilung gegen das Mittel der wahren
EO_GEWICHTE_C = (0.85, 0.45, 0.25, 0.25, 0.25)
QUER_D, N_D, PAAR_D = 0.30, 2000, ("DS2", "DI3")
SEED_SYNTH = {"b": 7101, "c": 7102, "d": 7103, "m1": 7104, "tabellen": 7105, "allgemein": 7106, "gegenprobe": 7107}
# Ersatzpopulation fuer den Test ohne Projektdaten (A4): Einfaktor-Bloecke mit schwachen bis mittleren Ladungen (je eine
# Fassung in PE und DS gegenlaeufig, wie in Lauf 1 befundet) und Kompositkorrelationen in der Groessenordnung des
# Vorwissens (Abschnitt 0.4)
ERSATZ_LADUNGEN = {"EO": (0.45, 0.4, 0.3, 0.25, 0.2), "PE": (0.7, 0.4, -0.3), "DS": (0.6, 0.45, -0.3),
                   "DI": (0.6, 0.5, 0.35, 0.2), "IP": (0.65, 0.55, 0.4)}
ERSATZ_RHO = {("EO", "PE"): 0.15, ("EO", "DS"): 0.30, ("EO", "DI"): 0.35, ("EO", "IP"): 0.55, ("PE", "DS"): 0.10,
              ("PE", "DI"): -0.20, ("PE", "IP"): -0.15, ("DS", "DI"): 0.10, ("DS", "IP"): 0.45, ("DI", "IP"): 0.40}
ZWECK_RECHNEN = ("Lauf 3 (Gesamttest fest gegen frei gewichtet): Fassungswerte, Topicgröße und Zugehörigkeiten V2.6 "
                 "je Topic, nur Kennzahlen")
ZWECK_VOR = ("Lauf 3, Vorprüfung: Prüfungen vor jeder Rechnung und Population für Kalibrierung und Teststärke, keine "
             "Kennzahl zu einer Behauptung")

IDX = [np.array([PLAETZE.index(p) for p in BLOECKE[d]]) for d in DIMS]
BLOCK_VON = np.zeros(len(PLAETZE), dtype=int)
for _j, _ix in enumerate(IDX):
    BLOCK_VON[_ix] = _j
ZWISCHEN = BLOCK_VON[:, None] != BLOCK_VON[None, :]
UNTEN = np.tril_indices(len(PLAETZE), -1)
UNTEN_D = np.tril_indices(len(PLAETZE))
PAARE = [(j, k) for j in range(len(DIMS)) for k in range(j + 1, len(DIMS))]
ZW_I, ZW_K = np.nonzero(np.tril(ZWISCHEN, -1))
EINS = np.ones(len(PLAETZE))


def wiss(x):
    """Kleine Betraege in wissenschaftlicher Schreibweise (drei Stellen)."""
    if x is None or not np.isfinite(x):
        return None
    return float(f"{float(x):.3e}")


def sha16(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype="<i8").tobytes()).hexdigest()[:16]


# ---------------------------------------------------------------- Groessen (Abschnitt 1)
def z_klassisch(A):
    """Klassische z-Werte je Spalte (Standardabweichung mit n im Nenner); eine konstante Spalte bricht ab."""
    A = np.asarray(A, float)
    sd = A.std(axis=0)
    if not (sd > 0).all():
        abbruch("konstante Spalte bei der Standardisierung")
    return (A - A.mean(axis=0)) / sd


def normierte_raenge(A):
    """Abschnitt 6: mittlere Raenge je Fassung, klassisch standardisiert; ihre Korrelationsmatrix ist die Spearman-Matrix."""
    return z_klassisch(rankdata(np.asarray(A, float), axis=0))


def korrelation(Y):
    R = np.corrcoef(np.asarray(Y, float), rowvar=False)
    R = (R + R.T) / 2.0
    np.fill_diagonal(R, 1.0)
    return R


def potenz(A, q):
    """Symmetrische Matrixpotenz A^q ueber die Eigenzerlegung; None, wenn A nicht positiv definit ist."""
    ev, V = np.linalg.eigh((A + A.T) / 2.0)
    if not ev[0] > EIGENWERT_MIN:
        return None
    return (V * ev ** q) @ V.T


# ---------------------------------------------------------------- Kompositmodell
def gewichte(theta, R):
    """Gewichtsmatrix W (18 x 5, blockdiagonal) mit w_j proportional zu theta_j und w_j' R_jj w_j = 1; None, wenn ein
    Block keine Varianz traegt."""
    theta = np.asarray(theta, float)
    W = np.zeros((len(PLAETZE), len(DIMS)))
    for j, ix in enumerate(IDX):
        t = theta[ix]
        s2 = t @ R[np.ix_(ix, ix)] @ t
        if not s2 > 1e-12:
            return None
        W[ix, j] = t / np.sqrt(s2)
    return W


def richte(W, R):
    """Vorzeichenregel (Abschnitt 3): jedes Komposit korreliert positiv mit dem gleich gewichteten Komposit seines Blocks."""
    W = W.copy()
    for j, ix in enumerate(IDX):
        if float(W[ix, j] @ R[np.ix_(ix, ix)] @ np.ones(len(ix))) < 0:
            W[ix, j] = -W[ix, j]
    return W


def implizit(R, W):
    """Sigma des Kompositmodells zu den Gewichten W: innerhalb der Bloecke R, zwischen den Bloecken lambda_j rho_jk lambda_k'."""
    D = np.where(ZWISCHEN, 0.0, R)
    L = D @ W
    Pk = W.T @ R @ W
    S = np.where(ZWISCHEN, L @ Pk @ L.T, R)
    return S, L, Pk


class Ziel:
    """d_L als Funktion der 18 Gewichte (im Zielwert blockweise auf Varianz 1 normiert) mit analytischem Gradienten.
    d_L = 1/2 Summe ueber i < j = 1/4 Summe ueber alle i, j der quadrierten Residuen (innerhalb der Bloecke 0)."""

    def __init__(self, R):
        self.R = R
        self.D = np.where(ZWISCHEN, 0.0, R)
        self.Rb = [R[np.ix_(ix, ix)] for ix in IDX]

    def teile(self, theta):
        W = np.zeros((len(PLAETZE), len(DIMS)))
        s = np.empty(len(DIMS))
        for j, ix in enumerate(IDX):
            t = theta[ix]
            s2 = t @ self.Rb[j] @ t
            if not s2 > 1e-12:
                return None
            s[j] = np.sqrt(s2)
            W[ix, j] = t / s[j]
        L = self.D @ W
        Pk = W.T @ self.R @ W
        E = np.where(ZWISCHEN, self.R - L @ Pk @ L.T, 0.0)
        return W, s, L, Pk, E

    def wert(self, theta):
        t = self.teile(np.asarray(theta, float))
        return np.inf if t is None else 0.25 * float(np.sum(t[4] * t[4]))

    def __call__(self, theta):
        t = self.teile(theta)
        if t is None:
            return 1e10, np.zeros(len(PLAETZE))
        W, s, L, Pk, E = t
        f = 0.25 * float(np.sum(E * E))
        G = L.T @ E @ L
        GW = -(self.D @ (E @ (L @ Pk)) + self.R @ (W @ G))            # Ableitung nach W (alle Eintraege)
        g = np.empty(len(PLAETZE))
        for j, ix in enumerate(IDX):                                    # Kettenregel durch die Normierung
            w, gj = W[ix, j], GW[ix, j]
            g[ix] = (gj - (self.Rb[j] @ w) * float(w @ gj)) / s[j]
        return f, g


def maxvar_theta(R):
    """MAXVAR (Kettenring 1971): fuehrender Eigenvektor v von D^(-1/2) R D^(-1/2), D die Blockdiagonale der R_jj;
    theta_j = R_jj^(-1/2) v_j (Skalierung und Vorzeichen in gewichte und richte). None, wenn ein R_jj nicht positiv
    definit ist oder ein Block im Eigenvektor kein Gewicht hat."""
    Dmh = np.zeros_like(R)
    for ix in IDX:
        M = potenz(R[np.ix_(ix, ix)], -0.5)
        if M is None:
            return None
        Dmh[np.ix_(ix, ix)] = M
    C = Dmh @ R @ Dmh
    _, V = np.linalg.eigh((C + C.T) / 2.0)
    theta = Dmh @ V[:, -1]
    return theta if gewichte(theta, R) is not None else None


def schaetze_m1(R, ziel=None, theta_mv=None):
    """M1 nach W1 (a): Gewichte minimieren d_L (L-BFGS-B, analytischer Gradient), Starts MAXVAR und Gleichgewichte,
    gewertet der kleinere Zielwert. Meldet L-BFGS-B keinen Erfolg, wird bis zu NEUSTARTS-mal vom erreichten Punkt neu
    gestartet (A9). Ein Lauf bewegt sich nur zu einem Punkt, der nicht schlechter ist; damit gilt d_L(M1) <= d_L(M0) in
    jeder Stichprobe."""
    ziel = Ziel(R) if ziel is None else ziel
    if theta_mv is None:
        theta_mv = maxvar_theta(R)
    starts = ([("MAXVAR", theta_mv)] if theta_mv is not None else []) + [("Gleichgewichte", EINS)]
    laeufe = []
    for name, t0 in starts:
        x = np.asarray(t0, float)
        f0 = ziel.wert(x)
        ok, nit, neustarts = False, 0, 0
        for versuch in range(1 + NEUSTARTS):
            neustarts += versuch > 0
            f_vor = ziel.wert(x)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                res = minimize(ziel, x, jac=True, method="L-BFGS-B", options=OPTIONEN)
            nit += int(res.nit)
            f_neu = ziel.wert(res.x)
            if f_neu <= f_vor:
                x = np.asarray(res.x, float)
            ok = bool(res.success) and f_neu <= f_vor
            if ok:
                break
        laeufe.append({"start": name, "d_L": ziel.wert(x), "x": x, "konvergiert": ok, "iterationen": nit,
                       "neustarts": int(neustarts), "d_L_start": f0})
    best, konvergiert, bestaetigt, verschieden = auswahl(laeufe)
    return {"d_L": best["d_L"], "W": richte(gewichte(best["x"], R), R), "start": best["start"], "konvergiert": konvergiert,
            "konvergenz_durch_anderen_start": bestaetigt, "iterationen": best["iterationen"], "neustarts": best["neustarts"],
            "laeufe": laeufe, "starts_verschieden": verschieden, "maxvar_verfuegbar": theta_mv is not None}


def auswahl(laeufe):
    """A9: gewertet der kleinere Endwert; konvergiert, wenn dieser Start konvergiert ist oder ein anderer konvergierter
    Start hoechstens TOL_STARTS * max(1, d_L) darueber liegt. Zwei Starts mit verschiedenem Endwert werden gezaehlt."""
    best = min(laeufe, key=lambda e: e["d_L"])
    grenze = best["d_L"] + TOL_STARTS * max(1.0, best["d_L"])
    bestaetigt = (not best["konvergiert"]) and any(e["konvergiert"] and e["d_L"] <= grenze for e in laeufe)
    verschieden = len(laeufe) == 2 and abs(laeufe[0]["d_L"] - laeufe[1]["d_L"]) > TOL_STARTS * max(1.0, best["d_L"])
    return best, bool(best["konvergiert"] or bestaetigt), bool(bestaetigt), bool(verschieden)


def geodaetisch(R, S):
    """d_G = 1/2 Summe der quadrierten Logarithmen der Eigenwerte von R^-1 Sigma (verallgemeinertes Eigenproblem)."""
    try:
        phi = scipy.linalg.eigh(S, R, eigvals_only=True)
    except (np.linalg.LinAlgError, ValueError):
        return None
    if not (phi > 0).all():
        return None
    return 0.5 * float(np.sum(np.log(phi) ** 2))


def modellwerte(R, W, dl):
    S, L, Pk = implizit(R, W)
    E = R - S
    if not abs(0.25 * float(np.sum(E * E)) - dl) <= 1e-12 * max(1.0, dl):
        abbruch("d_L aus Zielfunktion und Residuen weichen ab")
    return {"S": S, "L": L, "P": Pk, "E": E, "W": W, "d_L": dl, "srmr": float(np.sqrt(np.mean(E[UNTEN_D] ** 2))),
            "d_G": geodaetisch(R, S)}


def transformiere(Z, R, S):
    """Bollen-Stine: X* = Z R^(-1/2) Sigma^(1/2) mit symmetrischen Wurzeln; X* hat die Korrelationsmatrix Sigma."""
    Rmh, Sh = potenz(R, -0.5), potenz(S, 0.5)
    if Rmh is None or Sh is None:
        return None
    return Z @ Rmh @ Sh


def reproduktion(Xs, S):
    return None if Xs is None else float(np.abs(korrelation(Xs) - S).max())


# ---------------------------------------------------------------- Freiheitsgrade (Abschnitt 1)
def innen_aus(R):
    return np.concatenate([R[np.ix_(ix, ix)][np.triu_indices(len(ix), 1)] for ix in IDX])


def sigma_parameter(innen, rho, theta):
    """Die 153 modellimplizierten Korrelationen unter der Diagonale als Funktion der 25 Innerblockkorrelationen, der zehn
    Kompositkorrelationen und der 18 Gewichte (komplex zulaessig fuer die komplexe Schrittweite)."""
    typ = np.result_type(innen, rho, theta, float)
    S = np.zeros((len(PLAETZE), len(PLAETZE)), dtype=typ)
    lam, pos = [], 0
    for ix in IDX:
        m = len(ix)
        iu = np.triu_indices(m, 1)
        k = len(iu[0])
        Rjj = np.eye(m, dtype=typ)
        Rjj[iu] = innen[pos:pos + k]
        Rjj[(iu[1], iu[0])] = innen[pos:pos + k]
        pos += k
        S[np.ix_(ix, ix)] = Rjj
        t = np.asarray(theta, dtype=typ)[ix]
        lam.append(Rjj @ (t / np.sqrt(t @ Rjj @ t)))
    for q, (j, k) in enumerate(PAARE):
        blk = rho[q] * np.outer(lam[j], lam[k])
        S[np.ix_(IDX[j], IDX[k])] = blk
        S[np.ix_(IDX[k], IDX[j])] = blk.T
    return S[UNTEN]


def jacobi_rang(innen, rho, theta, frei):
    """Rang der Jacobi-Matrix der 153 Korrelationen nach den freien Parametern (25 innerhalb, zehn rho, bei M1 dazu die
    18 Gewichte); komplexe Schrittweite, relative Schwelle RANG_TOL."""
    teile = [np.asarray(innen, float), np.asarray(rho, float)] + ([np.asarray(theta, float)] if frei else [])
    psi = np.concatenate(teile)
    n_i, n_r = len(teile[0]), len(teile[1])
    J = np.empty((len(UNTEN[0]), len(psi)))
    for i in range(len(psi)):
        d = psi.astype(complex)
        d[i] += 1j * H_KOMPLEX
        th = d[n_i + n_r:] if frei else np.asarray(theta, complex)
        J[:, i] = sigma_parameter(d[:n_i], d[n_i:n_i + n_r], th).imag / H_KOMPLEX
    s = np.linalg.svd(J, compute_uv=False)
    return int(np.sum(s > s[0] * RANG_TOL)), s


def pruefe_jacobi(R, ph=None):
    """Freiheitsgrade ueber den Rang der Jacobi-Matrix an der Stelle der Daten (A5); Abbruch, wenn nicht 35 und 48."""
    wo = "" if ph is None else f"Phase {ph}: "
    W0 = gewichte(EINS, R)
    if W0 is None:
        abbruch(wo + "Gleichgewichte nicht normierbar")
    th = maxvar_theta(R)
    th = EINS if th is None else th
    W1 = gewichte(th, R)
    P0, P1 = W0.T @ R @ W0, W1.T @ R @ W1
    out = {}
    for name, Pk, theta, frei in (("M0", P0, EINS, False), ("M1", P1, th, True)):
        rang, s = jacobi_rang(innen_aus(R), [Pk[j, k] for j, k in PAARE], theta, frei)
        out[name] = {"freie_richtungen": rang, "freiheitsgrade": int(len(UNTEN[0]) - rang),
                     "kleinster_singulaerwert_im_rang": wiss(s[rang - 1] / s[0]),
                     "groesster_singulaerwert_ausserhalb": wiss(s[rang] / s[0]) if rang < len(s) else None}
    if (out["M0"]["freie_richtungen"], out["M1"]["freie_richtungen"]) != (FREIE_RICHTUNGEN["M0"], FREIE_RICHTUNGEN["M1"]):
        abbruch(wo + f"Rang der Jacobi-Matrix {out['M0']['freie_richtungen']} und {out['M1']['freie_richtungen']} statt 35 und 48")
    return out


# ---------------------------------------------------------------- Pruefungen vor jeder Rechnung
def pruefe_struktur():
    """Blockstruktur (5, 3, 3, 4, 3) gegen die Zuordnung, nach der die Schicht rechnet (st.V26; im Abgleich der
    Grundfassung gegen die gespeicherten Zugehoerigkeiten bestaetigt), und Zaehlung der Korrelationen (N18)."""
    if list(V26) != DIMS or {d: list(V26[d]) for d in DIMS} != BLOECKE:
        abbruch("Zuordnung der Fassungen weicht von der Blockstruktur der Vorabfestlegung ab")
    if [p for d in DIMS for p in BLOECKE[d]] != PLAETZE or tuple(len(BLOECKE[d]) for d in DIMS) != GROESSEN:
        abbruch("Reihenfolge oder Groesse der Bloecke weicht von (5, 3, 3, 4, 3) ab")
    gesamt = len(PLAETZE) * (len(PLAETZE) - 1) // 2
    innen = sum(m * (m - 1) // 2 for m in GROESSEN)
    unsichtbar = sum((GROESSEN[j] - 1) * (GROESSEN[k] - 1) for j, k in PAARE)
    z = {"bloecke": {d: len(BLOECKE[d]) for d in DIMS}, "korrelationen": gesamt, "innerhalb": innen,
         "zwischen": gesamt - innen, "restriktionen_M0": gesamt - innen - len(PAARE),
         "davon_fuer_delta_unsichtbar": unsichtbar, "restriktionen_M1": gesamt - innen - len(PAARE) - (len(PLAETZE) - len(DIMS)),
         "gleichgewichtsrestriktionen": len(PLAETZE) - len(DIMS)}
    if (z["zwischen"], z["restriktionen_M0"], z["restriktionen_M1"], unsichtbar) != (128, 118, 105, 66):
        abbruch("Zaehlung der Restriktionen weicht ab")
    return z


def pruefe_gueltig(ph, X, gueltig):
    """Alle 18 Fassungen gueltig (Pipeline: Standardabweichung ueber 0,01; Festlegung: ab 0,01 mit n im Nenner), sonst
    weicht die Blockstruktur ab."""
    sd = X[PLAETZE].to_numpy(float).std(axis=0)
    if list(gueltig) != PLAETZE or (sd < MIN_SD).any():
        fehlt = sorted(set(PLAETZE) - set(gueltig)) or [p for p, s in zip(PLAETZE, sd) if s < MIN_SD]
        abbruch(f"Phase {ph}: nicht alle 18 Fassungen gueltig ({', '.join(fehlt)}); Blockstruktur weicht ab")


def lies_tabelle(p, ph):
    """zugehoerigkeiten.csv im Format von entblinden.py; Spalten wie in Lauf 1, dazu ersetzt_* (A2), falls vorhanden."""
    gesucht = set(st.SPALTEN) | set(ERSETZT)
    try:
        z = pd.read_csv(p, index_col="topic", usecols=lambda c: c in gesucht, float_precision="round_trip")
    except ValueError as ex:
        abbruch(f"Phase {ph}: Spalten fehlen ({ex})")
    fehlt = [c for c in st.SPALTEN if c != "topic" and c not in z.columns]
    if fehlt:
        abbruch(f"Phase {ph}: Spalten fehlen ({', '.join(fehlt)})")
    try:
        X = z[[f"wert_{k}" for k in PLAETZE]].astype(float)
        logn = st.logn_aus(pd.to_numeric(z["n"], errors="coerce"))
    except (ValueError, TypeError) as ex:
        abbruch(f"Phase {ph}: Werte nicht numerisch ({ex})")
    except st.Abbruch as ex:
        abbruch(f"Phase {ph}: " + str(ex).replace("Abbruch: ", "", 1))
    X.columns = PLAETZE
    ersetzt = None
    if all(c in z.columns for c in ERSETZT):
        ersetzt = {p: int(pd.to_numeric(z[f"ersetzt_{p}"], errors="coerce").fillna(0).sum()) for p in PLAETZE}
    return X, logn, z[KONFIG + ["margin", "dominant"]], ersetzt


def lade_echt(zg, zweck):
    """Beide Phasen; jeder Lesezugriff steht vorher mit Laufkennung im Zugriffsprotokoll."""
    daten, quellen, ersetzt = {}, {}, {}
    for ph, teile in ORDNER.items():
        p, s = zg.lies(zg.V26.joinpath(*teile, "zugehoerigkeiten.csv"), zweck, SKRIPT, lauf=LAUF)
        X, logn, gesp, ers = lies_tabelle(p, ph)
        daten[ph] = (X, logn, gesp)
        quellen[f"zugehoerigkeiten_phase{ph}"] = s
        ersetzt[ph] = ers
    return daten, quellen, ersetzt


def vorbereiten(daten):
    """Alle Pruefungen vor jeder Rechnung fuer beide Phasen, danach je Phase z-Werte und normierte Raenge."""
    if sorted(daten) != [1, 2]:
        abbruch("es werden genau die Phasen 1 und 2 erwartet")
    struktur = pruefe_struktur()
    V = {}
    for ph in (1, 2):
        X, logn, gesp = daten[ph]
        gueltig = st.pruefe_eingabe(ph, X, logn)
        basis = st.zugehoerigkeit(X, gueltig, st.struktur(V26))
        abgl = None if gesp is None else st.abgleich(ph, basis, gesp)
        pruefe_gueltig(ph, X, gueltig)
        A = X[PLAETZE].to_numpy(float)
        Z = {"pearson": z_klassisch(A), "raenge": normierte_raenge(A)}
        lam = {art: float(np.linalg.eigvalsh(korrelation(Zx))[0]) for art, Zx in Z.items()}
        for art, wert in lam.items():
            if not wert > EIGENWERT_R_MIN:
                abbruch(f"Phase {ph}: R ({art}) fast singulaer, kleinster Eigenwert {wert:.3e} (Grenze {EIGENWERT_R_MIN:g})")
        V[ph] = {"n": int(len(X)), "Z": Z, "abgleich": abgl, "kleinster_eigenwert_R": {a: wiss(w) for a, w in lam.items()},
                 "jacobi": pruefe_jacobi(korrelation(Z["pearson"]), ph)}
    return struktur, V


# ---------------------------------------------------------------- Bootstrap (Abschnitte 2 bis 4)
def ziehungen(n, seed, B):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def bootstrap(Xs, idx, art):
    """art 'M0': d_L(M0) je Ziehung; 'M1': d_L(M1); 'vergleich': beide. Verworfen: konstante Spalte oder singulaeres R*."""
    B = len(idx)
    d0, d1 = np.full(B, np.nan), np.full(B, np.nan)
    verworfen, nicht_konv = np.zeros(B, bool), np.zeros(B, bool)
    verschieden = mit_neustart = 0
    for t in range(B):
        Y = Xs[idx[t]]
        if (Y.max(axis=0) == Y.min(axis=0)).any():
            verworfen[t] = True
            continue
        Rs = korrelation(Y)
        if not np.linalg.eigvalsh(Rs)[0] > EIGENWERT_MIN:
            verworfen[t] = True
            continue
        z = Ziel(Rs)
        if art in ("M0", "vergleich"):
            d0[t] = z.wert(EINS)
        if art in ("M1", "vergleich"):
            fit = schaetze_m1(Rs, z)
            d1[t] = fit["d_L"]
            nicht_konv[t] = not fit["konvergiert"]
            verschieden += fit["starts_verschieden"]
            mit_neustart += fit["neustarts"] > 0
    return {"d0": d0, "d1": d1, "verworfen": verworfen, "nicht_konvergiert": nicht_konv, "starts_verschieden": verschieden,
            "mit_neustart": int(mit_neustart)}


def testergebnis(beob, stern, verworfen, nicht_konv=None, grund=None):
    """p = (1 + #{T* >= T}) / (B + 1) ueber die gewerteten Ziehungen (A3); abgelehnt bei p < 0,05, wenn bestimmbar."""
    if grund is not None:
        return {"statistik": r(beob, 8), "p": None, "bestimmbar": False, "grund": grund, "abgelehnt": None}
    B = len(verworfen)
    werte = np.asarray(stern, float)[~verworfen]
    nv = int(verworfen.sum())
    nk = None if nicht_konv is None else int(nicht_konv[~verworfen].sum())
    gruende = []
    if nv > ANTEIL_MAX * B:
        gruende.append(f"{nv} von {B} Ziehungen verworfen")
    if nk is not None and nk > ANTEIL_MAX * B:
        gruende.append(f"{nk} von {B} Ziehungen nicht konvergiert")
    fin = werte[np.isfinite(werte)]
    if len(fin) < len(werte) or not len(fin) or not np.isfinite(beob):
        gruende.append("nicht endliche Werte")
    p = (1 + int(np.sum(fin >= beob))) / (len(fin) + 1) if len(fin) else np.nan
    q95, q99 = np.quantile(fin, [0.95, 0.99]) if len(fin) else (np.nan, np.nan)
    bestimmbar = not gruende
    return {"statistik": r(beob, 8), "p": r(p), "q95": r(q95, 8), "q99": r(q99, 8), "ziehungen": int(B),
            "ziehungen_gewertet": int(len(fin)), "verworfen": nv, "nicht_konvergiert": nk, "bestimmbar": bestimmbar,
            "grund": "; ".join(gruende) or None, "abgelehnt": bool(p < ALPHA) if bestimmbar else None}


# ---------------------------------------------------------------- Berichtsgroessen
def je_fassung(M):
    return {p: r(M[i, BLOCK_VON[i]]) for i, p in enumerate(PLAETZE)}


def anteile(W, L):
    """w_j o lambda_j je Fassung (Summe 1 je Block)."""
    return {p: r(W[i, BLOCK_VON[i]] * L[i, BLOCK_VON[i]]) for i, p in enumerate(PLAETZE)}


def rho_tabelle(Pk):
    return {f"{DIMS[j]} mit {DIMS[k]}": r(Pk[j, k]) for j, k in PAARE}


def modellbericht(m, f_repro):
    return {"d_L": r(m["d_L"], 8), "d_L_gleichung_6": r(2.0 * m["d_L"], 8), "srmr": r(m["srmr"]), "d_G": r(m["d_G"]),
            "gewichte": je_fassung(m["W"]),
            "ladungen": je_fassung(m["L"]), "anteile": anteile(m["W"], m["L"]), "rho": rho_tabelle(m["P"]),
            "reproduktion_bollen_stine": wiss(f_repro)}


def residuen(m):
    """Abschnitt 5: Residuen zwischen den Bloecken, die zehn groessten, je Blockpaar Beitrag zu d_L und doppelt
    zentrierte Quadratsumme; zweiter informativer Partner je Paar unter dem Modell der Tabelle (A6)."""
    E, Pk, dl = m["E"], m["P"], m["d_L"]
    e = E[ZW_I, ZW_K]
    zehn = []
    for o in np.argsort(-np.abs(e), kind="stable")[:10]:
        a, b = sorted((int(ZW_I[o]), int(ZW_K[o])))
        ja, jb = int(BLOCK_VON[a]), int(BLOCK_VON[b])
        andere = [q for q in range(len(DIMS)) if q not in (ja, jb)]
        pa = bool(any(abs(Pk[ja, q]) >= PARTNER_MIN for q in andere))
        pb = bool(any(abs(Pk[jb, q]) >= PARTNER_MIN for q in andere))
        zehn.append({"paar": f"{PLAETZE[a]} mit {PLAETZE[b]}", "blockpaar": f"{DIMS[ja]} mit {DIMS[jb]}", "e": r(e[o]),
                     "vorzeichen": "positiv" if e[o] > 0 else "negativ",
                     "nahtstelle_e4": frozenset((PLAETZE[a], PLAETZE[b])) in E4_PAARE,
                     "zweiter_partner": {DIMS[ja]: pa, DIMS[jb]: pb}, "eindeutig": pa and pb})
    roh, bp = {}, {}
    for j, k in PAARE:
        Ejk = E[np.ix_(IDX[j], IDX[k])]
        name = f"{DIMS[j]} mit {DIMS[k]}"
        roh[name] = 0.5 * float(np.sum(Ejk ** 2))
        Ec = Ejk - Ejk.mean(axis=1, keepdims=True) - Ejk.mean(axis=0, keepdims=True) + Ejk.mean()
        bp[name] = {"beitrag_d_L": r(roh[name], 8), "anteil_d_L": r(roh[name] / dl) if dl > 0 else None,
                    "quadratsumme_doppelt_zentriert": r(float(np.sum(Ec ** 2)), 8),
                    "restriktionen_doppelt_zentriert": (len(IDX[j]) - 1) * (len(IDX[k]) - 1)}
    rangfolge = sorted(roh, key=lambda q: -roh[q])
    alle = {}
    for o in range(len(e)):
        a, b = sorted((int(ZW_I[o]), int(ZW_K[o])))
        alle[f"{PLAETZE[a]} mit {PLAETZE[b]}"] = r(e[o])
    return {"anzahl": int(len(e)), "max_abs": r(float(np.abs(e).max())), "alle": dict(sorted(alle.items())), "zehn_groesste": zehn,
            "nahtstellen_e4_unter_zehn": int(sum(z["nahtstelle_e4"] for z in zehn)), "blockpaare": bp,
            "rangfolge_blockpaare": rangfolge, "summe_beitraege_gleich_d_L": bool(abs(sum(roh.values()) - dl) <= 1e-12 * max(1.0, dl))}


# ---------------------------------------------------------------- Rechnung je Fassung (Pearson oder Raenge)
def rechne_fassung(Z, idx):
    """Abschnitte (2) bis (5) fuer eine Datenfassung Z (n x 18, klassische z-Werte oder normierte Raenge)."""
    R = korrelation(Z)
    ziel = Ziel(R)
    # (2) M0
    m0 = modellwerte(R, richte(gewichte(EINS, R), R), ziel.wert(EINS))
    # (3) M1, dazu die MAXVAR-Gewichte beschreibend
    th_mv = maxvar_theta(R)
    fit = schaetze_m1(R, ziel, th_mv)
    m1 = modellwerte(R, fit["W"], fit["d_L"])
    X0, X1 = transformiere(Z, R, m0["S"]), transformiere(Z, R, m1["S"])
    f0, f1 = reproduktion(X0, m0["S"]), reproduktion(X1, m1["S"])
    gut0 = f0 is not None and f0 <= TOL_BOLLEN_STINE
    gut1 = f1 is not None and f1 <= TOL_BOLLEN_STINE
    out = {"kleinster_eigenwert_R": r(float(np.linalg.eigvalsh(R)[0]), 8)}
    # (2) Test M0
    if gut0:
        b0 = bootstrap(X0, idx, "M0")
        t0 = testergebnis(m0["d_L"], b0["d0"], b0["verworfen"])
    else:
        t0 = testergebnis(m0["d_L"], None, None, grund="Transformation reproduziert Sigma(M0) nicht")
    out["M0"] = {**modellbericht(m0, f0), "test": t0}
    # (3) Test M1
    sv1 = nn1 = None
    if not fit["konvergiert"]:
        t1 = testergebnis(m1["d_L"], None, None, grund="M1 an den Daten nicht konvergiert")
    elif not gut1:
        t1 = testergebnis(m1["d_L"], None, None, grund="Transformation reproduziert Sigma(M1) nicht")
    else:
        b1 = bootstrap(X1, idx, "M1")
        t1 = testergebnis(m1["d_L"], b1["d1"], b1["verworfen"], b1["nicht_konvergiert"])
        sv1, nn1 = int(b1["starts_verschieden"]), int(b1["mit_neustart"])
    W_mv = None if th_mv is None else richte(gewichte(th_mv, R), R)
    mv = None
    if W_mv is not None:
        _, L_mv, P_mv = implizit(R, W_mv)
        mv = {"gewichte": je_fassung(W_mv), "anteile": anteile(W_mv, L_mv), "rho": rho_tabelle(P_mv),
              "groesster_eigenwert_der_kompositkorrelationen": r(float(np.linalg.eigvalsh(P_mv)[-1]))}
    out["M1"] = {**modellbericht(m1, f1), "test": t1,
                 "schaetzung": {"start_gewertet": fit["start"], "konvergiert": fit["konvergiert"],
                                "konvergenz_durch_anderen_start": fit["konvergenz_durch_anderen_start"],
                                "iterationen": fit["iterationen"], "neustarts": fit["neustarts"],
                                "maxvar_verfuegbar": fit["maxvar_verfuegbar"],
                                "je_start": {e["start"]: {"d_L": r(e["d_L"], 10), "d_L_start": r(e["d_L_start"], 10),
                                                          "konvergiert": e["konvergiert"], "iterationen": e["iterationen"],
                                                          "neustarts": e["neustarts"]}
                                             for e in fit["laeufe"]},
                                "starts_verschieden_in_den_ziehungen": sv1, "ziehungen_mit_neustart": nn1},
                 "maxvar": mv}
    # (4) Vergleich
    delta = m0["d_L"] - m1["d_L"]
    nnv = None
    if not fit["konvergiert"]:
        tv = testergebnis(delta, None, None, grund="M1 an den Daten nicht konvergiert")
    elif not gut0:
        tv = testergebnis(delta, None, None, grund="Transformation reproduziert Sigma(M0) nicht")
    else:
        bv = bootstrap(X0, idx, "vergleich")
        tv = testergebnis(delta, bv["d0"] - bv["d1"], bv["verworfen"], bv["nicht_konvergiert"])
        nnv = int(bv["mit_neustart"])
    out["vergleich"] = {"delta_d": r(delta, 8), "gleichgewichtsrestriktionen": len(PLAETZE) - len(DIMS), "test": tv,
                        "ziehungen_mit_neustart": nnv}
    # (5) Residuen
    out["residuen"] = {"M0": residuen(m0), "M1": residuen(m1)}
    return out


# ---------------------------------------------------------------- Lesarten und Erwartungen
def lesart_fassung(F):
    a, b = F["M0"]["test"]["abgelehnt"], F["M1"]["test"]["abgelehnt"]
    return "nicht bestimmbar" if a is None or b is None else LESARTEN[(a, b)]


def lesart_gesamt(je):
    gleich = je[1] == je[2]
    bestimmt = "nicht bestimmbar" not in (je[1], je[2])
    return {"je_phase": {"1": je[1], "2": je[2]}, "gilt_in_beiden_phasen": gleich if bestimmt else None,
            "berichtet": je[2], "abweichung_phase_1": None if gleich else je[1]}


def sensitivitaet(phasen):
    out, alle = {}, []
    for ph in ("1", "2"):
        P = phasen[ph]
        u = {}
        for k in ("M0", "M1", "vergleich"):
            a, b = P["pearson"][k]["test"]["abgelehnt"], P["raenge"][k]["test"]["abgelehnt"]
            u[k] = None if a is None or b is None else a == b
            alle.append(u[k])
        out[ph] = {"urteile_gleich": u, "lesart_pearson": P["lesart"]["pearson"], "lesart_raenge": P["lesart"]["raenge"]}
    out["alle_urteile_gleich"] = None if None in alle else all(alle)
    out["lesart"] = (None if out["alle_urteile_gleich"] is None else
                     "Urteile gleich" if out["alle_urteile_gleich"] else "Urteile verschieden: Hinweis auf schwere Schwaenze")
    return out


def erwartungen(phasen):
    def ab(ph, k):
        return phasen[ph]["pearson"][k]["test"]["abgelehnt"]

    def beide(werte):
        return None if None in werte else all(werte)

    res = {ph: phasen[ph]["pearson"]["residuen"]["M0"] for ph in ("1", "2")}
    return {
        "E1": {"erwartet": "M0 in beiden Phasen abgelehnt", "abgelehnt": {ph: ab(ph, "M0") for ph in ("1", "2")},
               "eingetroffen": beide([ab("1", "M0"), ab("2", "M0")])},
        "E2": {"erwartet": "M1 in Phase 2 abgelehnt (fuer Phase 1 keine Erwartung)",
               "abgelehnt": {ph: ab(ph, "M1") for ph in ("1", "2")}, "eingetroffen": ab("2", "M1")},
        "E3": {"erwartet": "p_Delta < 0,05 in beiden Phasen", "abgelehnt": {ph: ab(ph, "vergleich") for ph in ("1", "2")},
               "eingetroffen": beide([ab("1", "vergleich"), ab("2", "vergleich")])},
        "E4": {"erwartet": f"mindestens {E4_MIN} der zehn groessten Residuen von M0 je Phase an den benannten Nahtstellen",
               "treffer": {ph: res[ph]["nahtstellen_e4_unter_zehn"] for ph in ("1", "2")},
               "eingetroffen": all(res[ph]["nahtstellen_e4_unter_zehn"] >= E4_MIN for ph in ("1", "2"))},
        "E5": {"erwartet": "EO mit IP und DS mit IP tragen die groessten Beitraege zu d_L in beiden Phasen",
               "groesste_zwei": {ph: res[ph]["rangfolge_blockpaare"][:2] for ph in ("1", "2")},
               "eingetroffen": all(set(res[ph]["rangfolge_blockpaare"][:2]) == E5_BLOCKPAARE for ph in ("1", "2"))},
    }


# ---------------------------------------------------------------- Ablauf
def parameter(B):
    return {"ziehungen": int(B), "seeds": {str(k): v for k, v in SEED.items()}, "alpha": ALPHA,
            "anteil_verworfen_oder_nicht_konvergiert_hoechstens": ANTEIL_MAX, "eigenwert_min": EIGENWERT_MIN,
            "k": st.K_BASIS, "lambda": st.L_BASIS, "min_sd": MIN_SD, "toleranz_bollen_stine": TOL_BOLLEN_STINE,
            "optimierer": {"verfahren": "L-BFGS-B", "starts": ["MAXVAR", "Gleichgewichte"], **OPTIONEN},
            "partner_min": PARTNER_MIN, "rang_toleranz": RANG_TOL,
            "d_L": ("1/2 Summe ueber i < j (nach der Festlegung; Gleichung 6 bei Schuberth u. a. 2018 ergibt bei "
                    "Korrelationsmatrizen das Doppelte, ebenso Delta d und die Quantile)"),
            "neustarts": NEUSTARTS, "eigenwert_R_min": EIGENWERT_R_MIN,
            "srmr": "Wurzel des Mittels ueber 171 Elemente mit Diagonale",
            "blockreihenfolge": {d: BLOECKE[d] for d in DIMS}}


def auswerten(daten, ersetzt=None, B=B_ZIEHUNGEN):
    """daten: {Phase: (X, log n, gespeicherte Zugehoerigkeiten oder None)}. Erst alle Pruefungen beider Phasen, dann je
    Phase (2) bis (5) auf z-Werten und (6) auf Raengen; Phase 1 vor Phase 2."""
    struktur, V = vorbereiten(daten)
    ersetzt = ersetzt or {1: None, 2: None}
    erg = {"skript": SKRIPT, "lauf": LAUF, "vorabfestlegung": {"datei": VORAB, "sha256_16": VORAB_SHA16, "nachtrag_1": NACHTRAG},
           "parameter": parameter(B), "struktur": struktur, "phasen": {}}
    for ph in (1, 2):
        idx = ziehungen(V[ph]["n"], SEED[ph], B)
        P = {"topics": V[ph]["n"], "ersetzt_spalten_vorhanden": ersetzt[ph] is not None,
             "ersetzt_durch_median": ersetzt[ph], "abgleich_grundfassung": V[ph]["abgleich"],
             "kleinster_eigenwert_R": V[ph]["kleinster_eigenwert_R"], "jacobi": V[ph]["jacobi"],
             "ziehungsindizes_sha256_16": sha16(idx)}
        for art in ("pearson", "raenge"):
            P[art] = rechne_fassung(V[ph]["Z"][art], idx)
        P["lesart"] = {art: lesart_fassung(P[art]) for art in ("pearson", "raenge")}
        erg["phasen"][str(ph)] = P
    erg["lesart"] = lesart_gesamt({ph: erg["phasen"][str(ph)]["lesart"]["pearson"] for ph in (1, 2)})
    erg["sensitivitaet"] = sensitivitaet(erg["phasen"])
    erg["erwartungen"] = erwartungen(erg["phasen"])
    return erg


def umgebung():
    return {"python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
            "scipy": scipy.__version__, "system": platform.system(), "maschine": platform.machine(),
            "skript_sha256": st.sha256(Path(__file__)), "struktur_v26_sha256": st.sha256(HIER / "struktur_v26.py"),
            "zugriff_sha256": st.sha256(HIER / "zugriff.py")}


def kurzfassung(erg):
    k = {}
    for ph in ("1", "2"):
        P = erg["phasen"][ph]
        k[ph] = {art: {"p_M0": P[art]["M0"]["test"]["p"], "p_M1": P[art]["M1"]["test"]["p"],
                       "p_delta": P[art]["vergleich"]["test"]["p"], "lesart": P["lesart"][art]}
                 for art in ("pearson", "raenge")}
    k["lesart"] = erg["lesart"]
    k["erwartungen"] = {e: v["eingetroffen"] for e, v in erg["erwartungen"].items()}
    return k


VORPRUEFUNG_NAME = re.compile(r"^lauf3_vorpruefung(?:_([0-9]+))?\.json$")


def vorpruefungsdateien(zg):
    """Die Vorpruefungen in output_v26_explorativ/lauf3 als Liste (Nummer, Pfad), nach Nummer sortiert; lauf3_vorpruefung.json
    traegt die Nummer 1, lauf3_vorpruefung_<n>.json die Nummer n (ab 2). Jede andere Datei, deren Name mit
    lauf3_vorpruefung beginnt, bricht ab (Z1)."""
    o = zg.AUS / "lauf3"
    if not o.exists():
        return []
    out = []
    for q in o.iterdir():
        if not q.name.startswith("lauf3_vorpruefung"):
            continue
        m = VORPRUEFUNG_NAME.match(q.name)
        if m is None or (m.group(1) is not None and int(m.group(1)) < 2):
            abbruch(f"unerwartete Datei {q.name} in lauf3; erlaubt sind lauf3_vorpruefung.json und "
                    f"lauf3_vorpruefung_<n>.json mit n ab 2")
        out.append((1 if m.group(1) is None else int(m.group(1)), q))
    return sorted(out)


def naechste_vorpruefung(zg):
    """Name der naechsten Vorpruefung: groesste vorhandene Nummer plus 1; nichts wird ueberschrieben."""
    d = vorpruefungsdateien(zg)
    k = d[-1][0] + 1 if d else 1
    return zg.AUS / "lauf3" / ("lauf3_vorpruefung.json" if k == 1 else f"lauf3_vorpruefung_{k}.json")


def pruefe_vorpruefung(zg):
    """Nachtrag 1: Der Lauf setzt die zuletzt geschriebene Vorpruefung voraus, bestanden und mit derselben Fassung des
    Skripts; der Lesezugriff steht vorher im Zugriffsprotokoll. Gibt die Kalibrierung fuer die Ausgabe zurueck."""
    dateien = vorpruefungsdateien(zg)
    if not dateien:
        abbruch("keine Vorpruefung; der Lauf folgt erst nach bestandener Vorpruefung (Nachtrag 1)")
    letzte = dateien[-1][1]
    p, s = zg.lies(letzte, "Lauf 3: Kontrolle der bestandenen Vorprüfung vor dem Lauf (Nachtrag 1), nur Prüfwerte",
                   SKRIPT, lauf=LAUF)
    try:
        v = json.loads(Path(p).read_text(encoding="utf-8"))
    except ValueError:
        abbruch(f"{letzte.name} ist nicht lesbar")
    if not isinstance(v, dict):
        abbruch(f"{letzte.name} enthaelt kein Objekt")
    if v.get("vorpruefung") != "bestanden":
        abbruch(f"{letzte.name}: Vorpruefung nicht bestanden ({v.get('vorpruefung')})")
    if (v.get("umgebung") or {}).get("skript_sha256") != st.sha256(Path(__file__)):
        abbruch(f"{letzte.name}: Vorpruefung mit einer anderen Fassung des Skripts")
    b = v.get("b_kalibrierung") or {}
    g = b.get("gegenprobe") or {}
    c = v.get("c_teststaerke") or {}
    return {"datei": letzte.name, "sha256_16": s, "quellen_vorpruefung": v.get("quellen"),
            "kalibrierung_b": {k: b.get(k) for k in ("abgelehnt", "stichproben", "ablehnungsrate", "ablehnungsrate_ci95",
                                                     "unter_2_prozent", "bestanden")}
            | {k: g.get(k) for k in ("groesse_bollen_stine_geschaetzt", "groesse_parametrisch_geschaetzt", "q95_wahr",
                                     "q95_bollen_stine", "q95_parametrisch")},
            "teststaerke_c": {k: c.get(k) for k in ("abgelehnt", "stichproben", "ablehnungsrate")}}


def rechnen(_zg=None, _B=B_ZIEHUNGEN, _ohne_vorpruefung=False):
    """Der Lauf: ein Aufruf auf Bens Mac nach bestandener Vorpruefung. _zg, _B und _ohne_vorpruefung nur fuer den Test
    (Zugriffsmodul auf ein temporaeres Verzeichnis, weniger Ziehungen); die Ausgabe nennt B und die Vorpruefung."""
    t0 = time.time()
    zg = st.zugriffsmodul() if _zg is None else _zg
    ziel = zg.AUS / "lauf3" / "lauf3_ergebnis.json"
    if ziel.exists():
        abbruch(f"{ziel.name} liegt schon vor und wird nicht ueberschrieben")
    vp = None if _ohne_vorpruefung else pruefe_vorpruefung(zg)
    daten, quellen, ersetzt = lade_echt(zg, ZWECK_RECHNEN)
    if vp is not None:
        if vp.pop("quellen_vorpruefung") != quellen:
            abbruch("Eingaben des Laufs weichen von denen der Vorpruefung ab (Pruefsummen der Tabellen); es wird nicht gerechnet")
        vp["eingaben_wie_vorpruefung"] = True
    erg = auswerten(daten, ersetzt, B=_B)
    erg["vorpruefung"] = vp
    erg["quellen"] = quellen
    erg["umgebung"] = umgebung()
    st.schreibe(ziel, erg)
    print(json.dumps(kurzfassung(erg), ensure_ascii=False))
    print(f"Laufzeit {time.time() - t0:.0f} s")
    return erg


# ---------------------------------------------------------------- Kalibrierung und Teststaerke (Abschnitt 7.1)
def population(Rb, Pm, gew=None):
    """Sigma eines Kompositmodells: Innerblockmatrizen Rb, Kompositkorrelationen Pm (5 x 5), Gewichte je Block aus gew
    ({Block: Gewichte}), sonst gleich; jeweils auf Varianz 1 skaliert."""
    S = np.zeros((len(PLAETZE), len(PLAETZE)))
    lam = []
    for j, ix in enumerate(IDX):
        S[np.ix_(ix, ix)] = Rb[j]
        w = np.asarray((gew or {}).get(DIMS[j], np.ones(len(ix))), float)
        lam.append(Rb[j] @ (w / np.sqrt(w @ Rb[j] @ w)))
    for j, k in PAARE:
        blk = Pm[j, k] * np.outer(lam[j], lam[k])
        S[np.ix_(IDX[j], IDX[k])] = blk
        S[np.ix_(IDX[k], IDX[j])] = blk.T
    return S


def population_aus(R):
    """Population nach (b) aus einer Korrelationsmatrix: Innerblockstruktur und Kompositkorrelationen bei Gleichgewichten."""
    W0 = gewichte(EINS, R)
    return [R[np.ix_(ix, ix)].copy() for ix in IDX], W0.T @ R @ W0


def kalibrierung(Sigma, n, stichproben, B, seed, mit_m1=False):
    """Ablehnungsrate von M0 bei 5 Prozent in Stichproben aus N(0, Sigma) (Tests (b) und (c)); mit_m1: dazu
    d_L(M1) <= d_L(M0) in jeder Stichprobe (Test (e))."""
    Lc = np.linalg.cholesky(Sigma)
    rng = np.random.default_rng(seed)
    abgelehnt = unbestimmt = konv = 0
    nest = []
    for _ in range(stichproben):
        X = rng.standard_normal((n, len(PLAETZE))) @ Lc.T
        idx = rng.integers(0, n, size=(B, n))
        Z = z_klassisch(X)
        R = korrelation(Z)
        ziel = Ziel(R)
        m0 = modellwerte(R, gewichte(EINS, R), ziel.wert(EINS))
        X0 = transformiere(Z, R, m0["S"])
        if X0 is None:
            unbestimmt += 1
        else:
            b = bootstrap(X0, idx, "M0")
            t = testergebnis(m0["d_L"], b["d0"], b["verworfen"])
            unbestimmt += not t["bestimmbar"]
            abgelehnt += bool(t["abgelehnt"])
        if mit_m1:
            fit = schaetze_m1(R, ziel)
            nest.append(fit["d_L"] <= m0["d_L"])
            konv += fit["konvergiert"]
    out = {"stichproben": stichproben, "n": n, "ziehungen": B, "seed": seed, "abgelehnt": abgelehnt,
           "nicht_bestimmbar": unbestimmt, "ablehnungsrate": r(abgelehnt / stichproben)}
    if mit_m1:
        out["nestedness"] = {"erfuellt": int(sum(nest)), "von": stichproben, "M1_konvergiert": int(konv)}
    return out


def kalibrierung_m1(Sigma, n, stichproben, B, seed):
    """Zusaetzlich zu 7.1: Ablehnungsrate des M1-Tests in Stichproben aus einer Population, in der M1 exakt gilt."""
    Lc = np.linalg.cholesky(Sigma)
    rng = np.random.default_rng(seed)
    abgelehnt = unbestimmt = 0
    for _ in range(stichproben):
        X = rng.standard_normal((n, len(PLAETZE))) @ Lc.T
        idx = rng.integers(0, n, size=(B, n))
        Z = z_klassisch(X)
        R = korrelation(Z)
        fit = schaetze_m1(R)
        m1 = modellwerte(R, fit["W"], fit["d_L"])
        X1 = transformiere(Z, R, m1["S"])
        b = bootstrap(X1, idx, "M1")
        t = testergebnis(m1["d_L"], b["d1"], b["verworfen"], b["nicht_konvergiert"])
        unbestimmt += not t["bestimmbar"]
        abgelehnt += bool(t["abgelehnt"])
    return {"stichproben": stichproben, "n": n, "ziehungen": B, "seed": seed, "abgelehnt": abgelehnt,
            "nicht_bestimmbar": unbestimmt}


def gegenprobe(Sigma, n, B, seed, wahr=GEGEN_WAHR, stichproben=GEGEN_STICHPROBEN):
    """Nachtrag 1, (b2): wahre Nullverteilung von d_L aus `wahr` Stichproben aus N(0, Sigma); in `stichproben` weiteren
    Stichproben die Bollen-Stine-Verteilung (B Ziehungen) und eine parametrische Ziehung aus N(0, Sigma(M0) der
    Stichprobe) mit B Stichproben. (b2) besteht, wenn das mittlere 95-Prozent-Quantil der parametrischen Ziehung um weniger
    als 3 Prozent vom 95-Prozent-Quantil der wahren Verteilung abweicht; (b3), wenn das mittlere Mittel der
    Bollen-Stine-Verteilung um weniger als 5 Prozent vom Mittel der wahren Verteilung abweicht. Berichtet werden dazu das
    Quantil der Bollen-Stine-Verteilung und die geschaetzte Groesse beider Tests (Anteil wahrer Werte ueber dem mittleren
    Quantil)."""
    rng = np.random.default_rng(seed)
    Lc = np.linalg.cholesky(Sigma)
    p = len(PLAETZE)
    wahr_d = np.array([Ziel(korrelation(rng.standard_normal((n, p)) @ Lc.T)).wert(EINS) for _ in range(wahr)])
    q_bs, q_par, m_bs = [], [], []
    for _ in range(stichproben):
        Z = z_klassisch(rng.standard_normal((n, p)) @ Lc.T)
        R = korrelation(Z)
        m = modellwerte(R, gewichte(EINS, R), Ziel(R).wert(EINS))
        bs = bootstrap(transformiere(Z, R, m["S"]), rng.integers(0, n, size=(B, n)), "M0")["d0"]
        Lh = np.linalg.cholesky(m["S"])
        bp = [Ziel(korrelation(rng.standard_normal((n, p)) @ Lh.T)).wert(EINS) for _ in range(B)]
        q_bs.append(np.quantile(bs, 0.95))
        q_par.append(np.quantile(bp, 0.95))
        m_bs.append(float(np.mean(bs)))
    qw = float(np.quantile(wahr_d, 0.95))
    abw = float(np.mean(q_par)) / qw - 1.0
    abw_m = float(np.mean(m_bs)) / float(wahr_d.mean()) - 1.0
    return {"stichproben_wahr": wahr, "stichproben": stichproben, "n": n, "ziehungen": B, "seed": seed,
            "q95_wahr": r(qw), "q95_bollen_stine": r(float(np.mean(q_bs))), "q95_parametrisch": r(float(np.mean(q_par))),
            "mittel_wahr": r(float(wahr_d.mean())), "mittel_bollen_stine": r(float(np.mean(m_bs))),
            "groesse_bollen_stine_geschaetzt": r(float((wahr_d > np.mean(q_bs)).mean())),
            "groesse_parametrisch_geschaetzt": r(float((wahr_d > np.mean(q_par)).mean())),
            "abweichung_parametrisch": r(abw), "bestanden": bool(abs(abw) < GEGEN_TOL),
            "abweichung_mittel_bollen_stine": r(abw_m), "mittel_bestanden": bool(abs(abw_m) < GEGEN_TOL_MITTEL)}


def bewertung_b(kb, gp):
    """Nachtrag 1: (b) besteht, wenn (b1) die Rate hoechstens 9 Prozent betraegt, (b2) und (b3) der Gegenprobe bestehen
    und jede Stichprobe bestimmbar war; eine Rate unter 2 Prozent wird als Konservativitaet vermerkt. Dazu das exakte
    95-Prozent-Intervall der Rate (Clopper-Pearson)."""
    rate = kb["abgelehnt"] / kb["stichproben"]
    b1 = rate <= KAL_OBERGRENZE
    ci = binomtest(int(kb["abgelehnt"]), int(kb["stichproben"])).proportion_ci(confidence_level=0.95, method="exact")
    return {"ablehnungsrate": r(rate), "ablehnungsrate_ci95": [r(ci.low), r(ci.high)],
            "b1_hoechstens_9_prozent": bool(b1), "b2_gegenprobe": bool(gp["bestanden"]),
            "b3_mittel_bollen_stine": bool(gp["mittel_bestanden"]),
            "bestanden": bool(b1 and gp["bestanden"] and gp["mittel_bestanden"] and kb["nicht_bestimmbar"] == 0),
            "unter_2_prozent": bool(rate < KAL_BAND_07_11[0]),
            "im_band_der_fassung_vom_07_11": bool(KAL_BAND_07_11[0] <= rate <= KAL_BAND_07_11[1])}


def vorpruefung(_zg=None, _stichproben=KAL_STICHPROBEN, _B=KAL_B, _gegen=(GEGEN_WAHR, GEGEN_STICHPROBEN)):
    """Pruefungen vor jeder Rechnung auf echten Daten; Tests (b1) bis (b3), (c), (e) mit der Population aus Phase 1 (A4)
    und (f) fuer M0 an den echten Daten beider Phasen und Fassungen. Schreibt lauf3_vorpruefung.json (kein Ueberschreiben)
    und ins Zugriffsprotokoll; keine Kennzahl zu einer Behauptung. _stichproben, _B und _gegen nur fuer den Test."""
    zg = st.zugriffsmodul() if _zg is None else _zg
    if (zg.AUS / "lauf3" / "lauf3_ergebnis.json").exists():
        abbruch("lauf3_ergebnis.json liegt schon vor; die Vorpruefung gehoert vor den Lauf")
    ziel_v = naechste_vorpruefung(zg)
    daten, quellen, ersetzt = lade_echt(zg, ZWECK_VOR)
    struktur, V = vorbereiten(daten)
    Rb, Pm = population_aus(korrelation(V[1]["Z"]["pearson"]))
    S_b, S_c = population(Rb, Pm), population(Rb, Pm, {"EO": EO_GEWICHTE_C})
    kb = kalibrierung(S_b, KAL_N, _stichproben, _B, SEED_SYNTH["b"], mit_m1=True)
    gp = gegenprobe(S_b, KAL_N, _B, SEED_SYNTH["gegenprobe"], *_gegen)
    bw = bewertung_b(kb, gp)
    kc = kalibrierung(S_c, KAL_N, _stichproben, _B, SEED_SYNTH["c"])
    f = {}
    for ph in (1, 2):
        for art in ("pearson", "raenge"):
            Z = V[ph]["Z"][art]
            R = korrelation(Z)
            S0 = implizit(R, gewichte(EINS, R))[0]
            f[f"{ph}_{art}"] = wiss(reproduktion(transformiere(Z, R, S0), S0))
    f_ok = all(v is not None and v <= TOL_BOLLEN_STINE for v in f.values())
    e_ok = kb["nestedness"]["erfuellt"] == kb["stichproben"]
    offen = [t for t, ok_ in (("(b)", bw["bestanden"]), ("(e)", e_ok), ("(f)", f_ok)) if not ok_]
    out = {"vorpruefung": "bestanden" if not offen else "nicht bestanden: " + ", ".join(offen), "lauf": LAUF,
           "nachtrag_1": NACHTRAG, "struktur": struktur,
           "phasen": {str(ph): {"topics": V[ph]["n"], "abgleich_grundfassung": V[ph]["abgleich"],
                                "kleinster_eigenwert_R": V[ph]["kleinster_eigenwert_R"], "jacobi": V[ph]["jacobi"],
                                "ersetzt_spalten_vorhanden": ersetzt[ph] is not None,
                                "ersetzt_durch_median": ersetzt[ph]} for ph in (1, 2)},
           "b_kalibrierung": {**{k: v for k, v in kb.items() if k != "nestedness"}, **bw, "gegenprobe": gp},
           "c_teststaerke": kc, "e_nestedness": kb["nestedness"],
           "f_bollen_stine_M0": {"max_abweichung": f, "bis_1e-10": f_ok}, "quellen": quellen, "umgebung": umgebung()}
    out["datei"] = ziel_v.name
    st.schreibe(ziel_v, out)
    print(json.dumps(out, ensure_ascii=False))
    return out


# ---------------------------------------------------------------- Tests mit synthetischen Daten
def ersatz_population(gew=None):
    Rb = []
    for d in DIMS:
        lad = np.asarray(ERSATZ_LADUNGEN[d], float)
        M = np.outer(lad, lad)
        np.fill_diagonal(M, 1.0)
        Rb.append(M)
    Pm = np.eye(len(DIMS))
    for (a, b), v in ERSATZ_RHO.items():
        Pm[DIMS.index(a), DIMS.index(b)] = Pm[DIMS.index(b), DIMS.index(a)] = v
    return population(Rb, Pm, gew), Rb, Pm


def ziehe(S, n, rng):
    return rng.standard_normal((n, len(PLAETZE))) @ np.linalg.cholesky(S).T


def querbezug(S, paar, staerke):
    a, b = PLAETZE.index(paar[0]), PLAETZE.index(paar[1])
    S = S.copy()
    S[a, b] += staerke
    S[b, a] += staerke
    return S


def abbruchtext(f, *a, **kw):
    try:
        f(*a, **kw)
    except st.Abbruch as ex:
        return str(ex)
    return None


def synth_tabelle(S, n, rng, ph, ersetzt=None, konstant=None, kollinear=None):
    """zugehoerigkeiten.csv im Format von entblinden.py (Spalten, Reihenfolge, Zusatzspalten) aus N(0, S), auf Rohskalen
    gestreckt; ersetzt=(Fassung, Anzahl) setzt Werte auf den Median und markiert sie; konstant macht eine Fassung fast
    konstant (Standardabweichung 1e-4); kollinear=(a, b) setzt a = 2 b + 1 (R singulaer); die Zugehoerigkeiten sind mit
    der Schicht gerechnet."""
    A = ziehe(S, n, rng) * np.linspace(0.5, 3.0, len(PLAETZE)) + np.linspace(-1.0, 4.0, len(PLAETZE))
    X = pd.DataFrame(A, index=[f"T{ph}_{i:03d}" for i in range(n)], columns=PLAETZE)
    fl = pd.DataFrame(0, index=X.index, columns=PLAETZE)
    if ersetzt:
        p, k = ersetzt
        med = float(X[p].median())
        X.iloc[:k, PLAETZE.index(p)] = med
        fl.iloc[:k, PLAETZE.index(p)] = 1
    if konstant:
        X[konstant] = 0.5 + 1e-4 * rng.standard_normal(n)
    if kollinear:
        X[kollinear[0]] = 2.0 * X[kollinear[1]] + 1.0
    basis = st.zugehoerigkeit(X, st.gueltige(X), st.struktur(V26))
    zt = pd.concat([pd.Series(rng.integers(20, 400, n), index=X.index, name="n"), X.add_prefix("wert_"),
                    fl.add_prefix("ersetzt_"), basis], axis=1)
    zt["dominant_v25"] = basis["dominant"]
    zt["gewechselt"] = 0
    zt["stabil_im_multiversum"] = 1
    return zt.rename_axis("topic")


def baue_baum(zg, wurzel, tabellen):
    """Temporaerer Projektbaum mit den beiden Tabellen; das Zugriffsmodul zeigt fuer den Test dorthin."""
    wurzel = Path(wurzel)
    for ph, df in tabellen.items():
        o = wurzel.joinpath(*ORDNER[ph])
        o.mkdir(parents=True, exist_ok=True)
        df.to_csv(o / "zugehoerigkeiten.csv")
    zg.V26, zg.AUS = wurzel, wurzel / "output_v26_explorativ"
    zg.PROT = zg.AUS / "zugriffsprotokoll.jsonl"
    return zg.AUS / "lauf3" / "lauf3_ergebnis.json"


def protokollzeilen(zg):
    return [json.loads(z) for z in zg.PROT.read_text(encoding="utf-8").splitlines()] if zg.PROT.exists() else []


def test(n_stichproben=KAL_STICHPROBEN, B_kal=KAL_B):
    t_start = time.time()
    ok = []

    def pruef(name, bed, info=None):
        ok.append((name + ("" if info is None else f" [{info}]"), bool(bed)))

    rng = np.random.default_rng(SEED_SYNTH["allgemein"])
    z = pruefe_struktur()
    pruef("Struktur: 153 Korrelationen, 25 innerhalb, 128 zwischen, 118 und 105 Restriktionen, 66 fuer Delta unsichtbar",
          (z["korrelationen"], z["innerhalb"], z["zwischen"], z["restriktionen_M0"], z["restriktionen_M1"],
           z["davon_fuer_delta_unsichtbar"]) == (153, 25, 128, 118, 105, 66))
    S_b, Rb, Pm = ersatz_population()
    S_c = population(Rb, Pm, {"EO": EO_GEWICHTE_C})
    S_d = querbezug(S_b, PAAR_D, QUER_D)
    pruef("Ersatzpopulationen (b), (c), (d) positiv definit",
          min(np.linalg.eigvalsh(S)[0] for S in (S_b, S_c, S_d)) > 0.01, r(min(np.linalg.eigvalsh(S)[0] for S in (S_b, S_c, S_d))))

    # (a) Freiheitsgrade
    R_allg = korrelation(rng.standard_normal((80, len(PLAETZE))) @ rng.uniform(-1, 1, (len(PLAETZE), len(PLAETZE))))
    r0, _ = jacobi_rang(innen_aus(R_allg), rng.uniform(-0.6, 0.6, len(PAARE)), EINS, False)
    r1, _ = jacobi_rang(innen_aus(R_allg), rng.uniform(-0.6, 0.6, len(PAARE)), rng.uniform(0.2, 1.5, len(PLAETZE)), True)
    pruef("(a) Rang der Jacobi-Matrix an einer allgemeinen Stelle 35 und 48 (118 und 105 Freiheitsgrade)",
          (r0, r1) == (35, 48), f"{r0}, {r1}")
    jb = pruefe_jacobi(S_b)
    pruef("(a) an der Ersatzpopulation: 35 und 48, deutliche Luecke im Singulaerwertspektrum",
          jb["M1"]["groesster_singulaerwert_ausserhalb"] < 1e-12 < jb["M1"]["kleinster_singulaerwert_im_rang"],
          f"{jb['M1']['kleinster_singulaerwert_im_rang']} gegen {jb['M1']['groesster_singulaerwert_ausserhalb']}")
    r1g, _ = jacobi_rang(innen_aus(S_b), [Pm[j, k] for j, k in PAARE], EINS, True)
    pruef("(a) M1 auch bei Gleichgewichten mit 48 freien Richtungen", r1g == 48, r1g)
    R_bd = np.where(ZWISCHEN, 0.0, S_b)
    pruef("(a) entartete Stelle (alle Kompositkorrelationen 0) bricht ab",
          "Rang der Jacobi-Matrix 35 und 35" in (abbruchtext(pruefe_jacobi, R_bd) or ""))

    # Kompositmodell, Gradient, MAXVAR
    X = ziehe(S_c, 146, rng)
    Z = z_klassisch(X)
    R = korrelation(Z)
    ziel = Ziel(R)
    th = rng.uniform(0.3, 1.5, len(PLAETZE))
    f, g = ziel(th)
    h = 1e-6
    gn = np.array([(ziel.wert(th + h * e) - ziel.wert(th - h * e)) / (2 * h) for e in np.eye(len(PLAETZE))])
    pruef("Gradient analytisch gleich numerisch", np.abs(g - gn).max() <= 1e-7 * max(1.0, np.abs(g).max()),
          wiss(np.abs(g - gn).max()))
    W0 = gewichte(EINS, R)
    _, dm = st.z_und_dim(X, st.spalten(PLAETZE))
    pruef("M0: Kompositkorrelationen gleich den Korrelationen der Dimensionswerte der Pipeline (Mittel der z-Werte)",
          np.abs(W0.T @ R @ W0 - np.corrcoef(dm, rowvar=False)).max() < 1e-12)
    m0 = modellwerte(R, W0, ziel.wert(EINS))
    pruef("SRMR zum Quadrat mal 171 gleich 2 d_L", abs(m0["srmr"] ** 2 * 171 - 2 * m0["d_L"]) < 1e-12)
    zb = Ziel(S_b)
    mb = modellwerte(S_b, gewichte(EINS, S_b), zb.wert(EINS))
    pruef("M0 an der eigenen Population: d_L, SRMR und d_G gleich 0", max(mb["d_L"], mb["srmr"], mb["d_G"]) < 1e-12)
    fit_c = schaetze_m1(S_c)
    w_wahr = np.asarray(EO_GEWICHTE_C) / np.sqrt(np.asarray(EO_GEWICHTE_C) @ Rb[0] @ np.asarray(EO_GEWICHTE_C))
    pruef("M1 an Population (c): d_L gleich 0 und die ungleichen EO-Gewichte zurueckgewonnen",
          fit_c["d_L"] < 1e-12 and np.abs(fit_c["W"][IDX[0], 0] - w_wahr).max() < 1e-5 and fit_c["konvergiert"],
          f"d_L {wiss(fit_c['d_L'])}, Abstand {wiss(np.abs(fit_c['W'][IDX[0], 0] - w_wahr).max())}")
    pruef("M0 an Population (c): d_L groesser 0", Ziel(S_c).wert(EINS) > 1e-4, r(Ziel(S_c).wert(EINS)))
    th_mv = maxvar_theta(R)
    Wm = richte(gewichte(th_mv, R), R)
    lm = np.linalg.eigvalsh(Wm.T @ R @ Wm)[-1]
    gestoert = [np.linalg.eigvalsh((lambda Wp: Wp.T @ R @ Wp)(gewichte(th_mv + 0.05 * rng.standard_normal(len(PLAETZE)), R)))[-1]
                for _ in range(200)]
    pruef("MAXVAR: groesster Eigenwert der Kompositkorrelationen maximal (gegen 200 Stoerungen und Gleichgewichte)",
          max(gestoert) <= lm + 1e-12 and np.linalg.eigvalsh(W0.T @ R @ W0)[-1] <= lm + 1e-12)
    fit = schaetze_m1(R, ziel)
    m1 = modellwerte(R, fit["W"], fit["d_L"])
    vz = all(float(W[IDX[j], j] @ R[np.ix_(IDX[j], IDX[j])] @ np.ones(len(IDX[j]))) > 0 for W in (W0, Wm, fit["W"])
             for j in range(len(DIMS)))
    pruef("Vorzeichenregel: jedes Komposit korreliert positiv mit dem Gleichgewichtskomposit", vz)
    su = [sum(anteile(m["W"], m["L"])[p] for p in BLOECKE[d]) for m in (m0, m1) for d in DIMS]
    pruef("Anteile w o lambda summieren je Block zu 1 (M0 und M1)", max(abs(s - 1) for s in su) < 1e-5)
    pruef("M1: beide Starts konvergiert, gleicher Endwert", all(e["konvergiert"] for e in fit["laeufe"]) and not fit["starts_verschieden"])
    t1 = time.time()
    tiefer, versch = 0, 0
    Zb = z_klassisch(ziehe(S_b, 146, rng))
    for _ in range(100):
        Rs = korrelation(Zb[rng.integers(0, 146, 146)])
        zs = Ziel(Rs)
        fs = schaetze_m1(Rs, zs)
        versch += fs["starts_verschieden"]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            multi = min(minimize(zs, rng.uniform(-1.0, 2.0, len(PLAETZE)), jac=True, method="L-BFGS-B",
                                 options=OPTIONEN).fun for _ in range(20))
        tiefer += multi < fs["d_L"] - TOL_STARTS * max(1.0, fs["d_L"])
    pruef("zusaetzlich: zwei Starts finden in 100 Ziehungen kein hoeheres Minimum als 20 Zufallsstarts",
          tiefer == 0, f"tiefer {tiefer}, Starts verschieden {versch}; {time.time() - t1:.0f} s")
    res0 = residuen(m0)
    Ec = [m0["E"][np.ix_(IDX[j], IDX[k])] for j, k in PAARE]
    dz = max(np.abs((E_ - E_.mean(axis=1, keepdims=True) - E_.mean(axis=0, keepdims=True) + E_.mean()).sum(axis=ax)).max()
             for E_ in Ec for ax in (0, 1))
    pruef("Residuen: Beitraege der Blockpaare summieren zu d_L, doppelt zentrierte Zeilen und Spalten summieren zu 0, 66 Restriktionen",
          res0["summe_beitraege_gleich_d_L"] and dz < 1e-12 and res0["anzahl"] == 128
          and sum(v["restriktionen_doppelt_zentriert"] for v in res0["blockpaare"].values()) == 66)
    Xt = np.round(X, 1)
    pruef("Raenge: Korrelation der normierten Raenge gleich Spearman (mit Bindungen)",
          np.abs(korrelation(normierte_raenge(Xt)) - spearmanr(Xt).statistic).max() < 1e-12)
    t_ = testergebnis(1.0, np.array([0.0, 1.0, 2.0, 3.0]), np.zeros(4, bool))
    v21, v20 = np.zeros(2000, bool), np.zeros(2000, bool)
    v21[:21], v20[:20] = True, True
    pruef("p-Wert (1 + Zahl) / (B + 1); ueber 1 Prozent verworfen nicht bestimmbar, 1 Prozent noch bestimmbar",
          abs(t_["p"] - 0.8) < 1e-12 and not testergebnis(0.5, np.ones(2000), v21)["bestimmbar"]
          and testergebnis(0.5, np.ones(2000), v20)["bestimmbar"])
    nk = np.zeros(2000, bool)
    nk[:21] = True
    pruef("ueber 1 Prozent nicht konvergiert nicht bestimmbar",
          not testergebnis(0.5, np.ones(2000), np.zeros(2000, bool), nk)["bestimmbar"])
    pruef("Lesart je Phase: vier Faelle und nicht bestimmbar",
          [lesart_fassung({"M0": {"test": {"abgelehnt": a}}, "M1": {"test": {"abgelehnt": b}}})
           for a, b in ((False, False), (True, False), (True, True), (False, True), (None, True))]
          == ["global nicht widerlegt", "Gewichtsproblem", "Uebertragungs- oder Zuordnungsproblem", "Grenzfall der Teststaerke",
              "nicht bestimmbar"])
    lg = lesart_gesamt({1: "Gewichtsproblem", 2: "Uebertragungs- oder Zuordnungsproblem"})
    pruef("Lesart gesamt: bei Abweichung Phase 2 berichtet, Phase 1 als Abweichung",
          lg["berichtet"] == "Uebertragungs- oder Zuordnungsproblem" and lg["abweichung_phase_1"] == "Gewichtsproblem"
          and not lg["gilt_in_beiden_phasen"] and lesart_gesamt({1: "x", 2: "x"})["gilt_in_beiden_phasen"]
          and lesart_gesamt({1: "nicht bestimmbar", 2: "nicht bestimmbar"})["gilt_in_beiden_phasen"] is None)
    alt_opt = dict(OPTIONEN)
    try:
        OPTIONEN["maxiter"] = 10
        f_kurz = schaetze_m1(R, Ziel(R))
        OPTIONEN["maxiter"] = 1
        f_eins = schaetze_m1(R, Ziel(R))
    finally:
        OPTIONEN.clear()
        OPTIONEN.update(alt_opt)
    lauf_ = lambda d, k: {"d_L": d, "konvergiert": k}  # noqa: E731
    a_ = [auswahl([lauf_(1.0, False), lauf_(1.0 + 5e-9, True)]), auswahl([lauf_(1.0, False), lauf_(1.0 + 5e-8, True)]),
          auswahl([lauf_(1.0, True), lauf_(1.2, False)])]
    pruef("A9: Ein anderer konvergierter Start bis TOL_STARTS ueber dem besten bestaetigt die Konvergenz, darueber nicht; "
          "gewertet bleibt der kleinere Wert",
          a_[0][1] and a_[0][2] and a_[0][0]["d_L"] == 1.0 and not a_[1][1] and a_[2][1] and not a_[2][2] and a_[2][3])
    pruef("A9: Neustarts vom erreichten Punkt retten einen zu kurzen Lauf (maxiter 10); bei maxiter 1 bleibt er nicht "
          "konvergiert, d_L(M1) <= d_L(M0)",
          f_kurz["konvergiert"] and f_kurz["neustarts"] >= 1 and abs(f_kurz["d_L"] - fit["d_L"]) <= 1e-9
          and not f_eins["konvergiert"] and f_eins["d_L"] <= ziel.wert(EINS),
          f"Neustarts {f_kurz['neustarts']}, Abstand {wiss(abs(f_kurz['d_L'] - fit['d_L']))}; maxiter 1: konvergiert "
          f"{f_eins['konvergiert']}")

    # (b) Kalibrierung nach Nachtrag 1 und (e) Nestedness
    t1 = time.time()
    kb = kalibrierung(S_b, KAL_N, n_stichproben, B_kal, SEED_SYNTH["b"], mit_m1=True)
    gp = gegenprobe(S_b, KAL_N, B_kal, SEED_SYNTH["gegenprobe"])
    bw = bewertung_b(kb, gp)
    vermerk = ", unter 2 Prozent: Konservativitaet, berichtet" if bw["unter_2_prozent"] else ""
    pruef(f"(b) Kalibrierung an der Ersatzpopulation nach Nachtrag 1: (b1) Ablehnungsrate von M0 hoechstens 9 Prozent "
          f"({n_stichproben} Stichproben, n = {KAL_N}, B = {B_kal}), (b2) parametrische Gegenprobe trifft das "
          f"95-Prozent-Quantil, (b3) Bollen-Stine das Mittel der wahren Nullverteilung", bw["bestanden"],
          f"{kb['abgelehnt']} von {n_stichproben}{vermerk}, Intervall {bw['ablehnungsrate_ci95']}; "
          f"q95 wahr {gp['q95_wahr']}, Bollen-Stine {gp['q95_bollen_stine']}, "
          f"parametrisch {gp['q95_parametrisch']}; Mittel wahr {gp['mittel_wahr']}, Bollen-Stine {gp['mittel_bollen_stine']}; "
          f"Groesse geschaetzt {gp['groesse_bollen_stine_geschaetzt']} und {gp['groesse_parametrisch_geschaetzt']}; "
          f"{time.time() - t1:.0f} s")
    kbx = lambda a: {"abgelehnt": a, "stichproben": 200, "nicht_bestimmbar": 0}  # noqa: E731
    gja, gnein2, gnein3 = ({"bestanden": True, "mittel_bestanden": True}, {"bestanden": False, "mittel_bestanden": True},
                           {"bestanden": True, "mittel_bestanden": False})
    ci2 = bewertung_b(kbx(2), gja)["ablehnungsrate_ci95"]
    pruef("Nachtrag 1: (b) besteht bei 2 und 18 von 200 mit Gegenprobe, nicht bei 19 von 200, nicht ohne (b2) oder (b3); "
          "unter 2 Prozent wird vermerkt; Intervall nach Clopper-Pearson",
          bewertung_b(kbx(2), gja)["bestanden"] and bewertung_b(kbx(2), gja)["unter_2_prozent"]
          and bewertung_b(kbx(18), gja)["bestanden"] and not bewertung_b(kbx(19), gja)["bestanden"]
          and not bewertung_b(kbx(10), gnein2)["bestanden"] and not bewertung_b(kbx(10), gnein3)["bestanden"]
          and abs(ci2[0] - 0.001213) < 1e-5 and abs(ci2[1] - 0.035655) < 1e-5, ci2)
    pruef(f"(e) Nestedness: d_L(M1) <= d_L(M0) in jeder der {n_stichproben} Stichproben",
          kb["nestedness"]["erfuellt"] == n_stichproben, f"{kb['nestedness']['erfuellt']}, konvergiert {kb['nestedness']['M1_konvergiert']}")
    # (c) Teststaerke
    t1 = time.time()
    kc = kalibrierung(S_c, KAL_N, n_stichproben, B_kal, SEED_SYNTH["c"])
    pruef("(c) Teststaerke an der Ersatzpopulation, EO-Gewichte (0,85; 0,45; 0,25; 0,25; 0,25): Rate berichtet, ueber der Rate unter (b)",
          kc["abgelehnt"] > kb["abgelehnt"] and kc["nicht_bestimmbar"] == 0, f"{kc['abgelehnt']} von {n_stichproben}, {time.time() - t1:.0f} s")
    # zusaetzlich: reines Gewichtsproblem (Population (c)) bei n = 2.000 ergibt die Lesart Gewichtsproblem
    t1 = time.time()
    idx_c = ziehungen(N_D, SEED_SYNTH["m1"], 200)
    Fc = rechne_fassung(z_klassisch(ziehe(S_c, N_D, np.random.default_rng(SEED_SYNTH["m1"]))), idx_c)
    pruef("zusaetzlich, Population (c), n = 2.000, B = 200: M0 abgelehnt, Vergleich abgelehnt, M1 nicht abgelehnt",
          Fc["M0"]["test"]["abgelehnt"] is True and Fc["vergleich"]["test"]["abgelehnt"] is True
          and Fc["M1"]["test"]["abgelehnt"] is False,
          f"p {Fc['M0']['test']['p']}, {Fc['vergleich']['test']['p']}, {Fc['M1']['test']['p']}; {time.time() - t1:.0f} s")
    t1 = time.time()
    km = kalibrierung_m1(S_c, KAL_N, 40, 200, SEED_SYNTH["m1"] + 1)
    pruef("zusaetzlich: M1-Test, wo M1 gilt (Population (c), 40 Stichproben, n = 146, B = 200): hoechstens 6 Ablehnungen",
          km["abgelehnt"] <= 6 and km["nicht_bestimmbar"] == 0, f"{km['abgelehnt']} von 40; {time.time() - t1:.0f} s")
    # (d) zusaetzlicher Querbezug
    t1 = time.time()
    rng_d = np.random.default_rng(SEED_SYNTH["d"])
    Xd = ziehe(S_d, N_D, rng_d)
    Fd = rechne_fassung(z_klassisch(Xd), rng_d.integers(0, N_D, size=(B_kal, N_D)))
    pruef(f"(d) Querbezug 0,30 zwischen {PAAR_D[0]} und {PAAR_D[1]}, n = 2.000: M1 abgelehnt, M0 ebenso",
          Fd["M1"]["test"]["abgelehnt"] is True and Fd["M0"]["test"]["abgelehnt"] is True,
          f"p {Fd['M0']['test']['p']}, {Fd['M1']['test']['p']}; {time.time() - t1:.0f} s")
    pruef("(d) groesstes Residuum unter M0 und M1 am eingesetzten Paar",
          Fd["residuen"]["M0"]["zehn_groesste"][0]["paar"] == f"{PAAR_D[0]} mit {PAAR_D[1]}"
          and Fd["residuen"]["M1"]["zehn_groesste"][0]["paar"] == f"{PAAR_D[0]} mit {PAAR_D[1]}")
    # (f) Bollen-Stine
    fs = [Fd["M0"]["reproduktion_bollen_stine"], Fd["M1"]["reproduktion_bollen_stine"],
          Fc["M0"]["reproduktion_bollen_stine"], Fc["M1"]["reproduktion_bollen_stine"],
          reproduktion(transformiere(Z, R, m0["S"]), m0["S"]), reproduktion(transformiere(Z, R, m1["S"]), m1["S"])]
    pruef("(f) Bollen-Stine: Korrelationsmatrix von X* gleich Sigma bis 1e-10 (M0 und M1, drei Datensaetze)",
          all(v is not None and v <= TOL_BOLLEN_STINE for v in fs), wiss(max(fs)))

    # (g) synthetische Zugehoerigkeitstabellen, Ende zu Ende mit Zugriffsprotokoll im temporaeren Verzeichnis
    zg = st.zugriffsmodul()
    alt = (zg.V26, zg.AUS, zg.PROT)
    rng_t = np.random.default_rng(SEED_SYNTH["tabellen"])
    T1 = synth_tabelle(S_b, 146, rng_t, 1, ersetzt=("DI4", 3))
    T2 = synth_tabelle(S_c, 256, rng_t, 2)
    try:
        with tempfile.TemporaryDirectory() as tmp:
            t1 = time.time()
            ziel = baue_baum(zg, Path(tmp) / "ok", {1: T1, 2: T2})
            vp_fake = {"vorpruefung": "bestanden", "umgebung": {"skript_sha256": st.sha256(Path(__file__))},
                       "b_kalibrierung": {"abgelehnt": 2, "stichproben": 200, "ablehnungsrate": 0.01,
                                          "ablehnungsrate_ci95": [0.0012, 0.0357], "unter_2_prozent": True, "bestanden": True,
                                          "gegenprobe": {"groesse_bollen_stine_geschaetzt": 0.02}},
                       "c_teststaerke": {"abgelehnt": 29, "stichproben": 200, "ablehnungsrate": 0.145},
                       "quellen": {f"zugehoerigkeiten_phase{ph}": st.sha256(ziel.parents[2].joinpath(*ORDNER[ph], "zugehoerigkeiten.csv"))[:16]
                                   for ph in (1, 2)}}
            t_ = abbruchtext(rechnen, _zg=zg, _B=40)
            pruef("(g) rechnen ohne Vorpruefung bricht ab, bevor eine Tabelle gelesen wird",
                  t_ is not None and "keine Vorpruefung" in t_ and not protokollzeilen(zg), (t_ or "")[:80])
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung.json", {**vp_fake, "vorpruefung": "nicht bestanden: (b)"})
            t_ = abbruchtext(rechnen, _zg=zg, _B=40)
            pruef("(g) rechnen nach nicht bestandener Vorpruefung bricht ab (gelesen nur die Vorpruefung)",
                  t_ is not None and "nicht bestanden" in t_ and [e["phase"] for e in protokollzeilen(zg)] == [None], (t_ or "")[:80])
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung_2.json", {**vp_fake, "umgebung": {"skript_sha256": "0" * 64}})
            t_ = abbruchtext(rechnen, _zg=zg, _B=40)
            pruef("(g) rechnen nach Vorpruefung mit anderer Fassung des Skripts bricht ab (die zuletzt geschriebene gilt)",
                  t_ is not None and "anderen Fassung" in t_ and "lauf3_vorpruefung_2.json" in t_, (t_ or "")[:80])
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung_3.json",
                        {**vp_fake, "quellen": {**vp_fake["quellen"], "zugehoerigkeiten_phase2": "0" * 16}})
            t_ = abbruchtext(rechnen, _zg=zg, _B=40)
            pruef("(g) rechnen bricht ab, wenn die Tabellen andere Pruefsummen haben als in der Vorpruefung (vor jeder Rechnung)",
                  t_ is not None and "weichen von denen der Vorpruefung ab" in t_ and not ziel.exists()
                  and [e["phase"] for e in protokollzeilen(zg)] == [None, None, None, 1, 2], (t_ or "")[:80])
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung_4.json", vp_fake)
            with contextlib.redirect_stdout(io.StringIO()):
                erg = rechnen(_zg=zg, _B=40)
            log = protokollzeilen(zg)[5:]
            text = ziel.read_text(encoding="utf-8") if ziel.exists() else ""
            gel = json.loads(text) if text else {}
            pruef("(g) Ende zu Ende nach bestandener Vorpruefung: Ergebnis geschrieben, drei Lesezugriffe mit Laufkennung "
                  "(Vorpruefung, Phase 1, Phase 2), Kalibrierung in der Ausgabe",
                  bool(gel) and len(log) == 3 and all(e.get("lauf") == LAUF and e.get("skript") == SKRIPT for e in log)
                  and [e["phase"] for e in log] == [None, 1, 2] and gel["vorpruefung"]["datei"] == "lauf3_vorpruefung_4.json"
                  and gel["vorpruefung"]["kalibrierung_b"]["abgelehnt"] == 2 and gel["vorpruefung"]["eingaben_wie_vorpruefung"]
                  and "quellen_vorpruefung" not in gel["vorpruefung"], f"{time.time() - t1:.0f} s")
            sch = gel["phasen"]["1"]["pearson"]["M1"]["schaetzung"]
            pruef("(g) Ausgabe: Neustarts je Start und Zahl der Ziehungen mit Neustart (M1-Test und Vergleich)",
                  all("neustarts" in e for e in sch["je_start"].values()) and sch["ziehungen_mit_neustart"] is not None
                  and gel["phasen"]["1"]["pearson"]["vergleich"]["ziehungen_mit_neustart"] is not None
                  and "konvergenz_durch_anderen_start" in sch)
            pruef("(g) Ausgabe: d_L nach Gleichung 6 gleich 2 d_L, Kennzeichen der Ersetzungsspalten, kleinster Eigenwert von R",
                  all(abs(gel["phasen"][ph][art][m]["d_L_gleichung_6"] - 2 * gel["phasen"][ph][art][m]["d_L"]) <= 2e-8
                      for ph in ("1", "2") for art in ("pearson", "raenge") for m in ("M0", "M1"))
                  and all(gel["phasen"][ph]["ersetzt_spalten_vorhanden"] for ph in ("1", "2"))
                  and all(gel["phasen"][ph]["kleinster_eigenwert_R"]["pearson"] > EIGENWERT_R_MIN for ph in ("1", "2")))
            pruef("(g) Ausgabe: Abgleich exakt, Jacobi 35 und 48, Lesarten, Sensitivitaet, Erwartungen, Umgebung",
                  all(gel["phasen"][ph]["abgleich_grundfassung"]["dominant_gleich"] for ph in ("1", "2"))
                  and all(gel["phasen"][ph]["jacobi"]["M1"]["freiheitsgrade"] == 105 for ph in ("1", "2"))
                  and set(gel["erwartungen"]) == {"E1", "E2", "E3", "E4", "E5"} and "alle_urteile_gleich" in gel["sensitivitaet"]
                  and gel["lesart"]["berichtet"] in set(LESARTEN.values()) | {"nicht bestimmbar"}
                  and gel["umgebung"]["skript_sha256"] == st.sha256(Path(__file__)) and gel["parameter"]["ziehungen"] == 40)
            pruef("(g) Ersetzungen aus ersetzt_* gezaehlt (DI4: 3)", gel["phasen"]["1"]["ersetzt_durch_median"]["DI4"] == 3
                  and sum(gel["phasen"]["2"]["ersetzt_durch_median"].values()) == 0)
            pruef("(g) keine Werte je Topic in der Ausgabe", not any(f'"{t}"' in text for t in list(T1.index) + list(T2.index)))
            pruef("(g) kein Geviertstrich in der Ausgabe", chr(0x2014) not in text)
            pruef("(g) Ausgabe gleich der zurueckgegebenen Rechnung",
                  json.loads(json.dumps(erg, ensure_ascii=False)) == gel)
            t_ = abbruchtext(rechnen, _zg=zg, _B=40)
            pruef("(g) zweiter Aufruf bricht ab, ohne zu lesen", t_ is not None and "liegt schon vor" in t_ and len(protokollzeilen(zg)) == 8)
            pruef("(g) Vorpruefung nach dem Lauf bricht ab", "Vorpruefung gehoert vor den Lauf" in (abbruchtext(vorpruefung, _zg=zg) or ""))
            # Vorpruefung auf einem frischen Baum (kleine Zahl von Stichproben)
            ziel_v = baue_baum(zg, Path(tmp) / "vor", {1: T1, 2: T2})
            with contextlib.redirect_stdout(io.StringIO()):
                vp = vorpruefung(_zg=zg, _stichproben=10, _B=50, _gegen=(200, 3))
                vp2 = vorpruefung(_zg=zg, _stichproben=10, _B=50, _gegen=(200, 3))
            dat_v = sorted(q.name for q in ziel_v.parent.iterdir()) if ziel_v.parent.exists() else []
            gel_v = json.loads((ziel_v.parent / "lauf3_vorpruefung.json").read_text(encoding="utf-8")) if dat_v else {}
            pruef("(g) Vorpruefung: Status, Kennzeichen von (b1) bis (b3), je zwei Lesezugriffe, schreibt nur ihre Datei, "
                  "die zweite ohne Ueberschreiben",
                  vp["vorpruefung"].startswith(("bestanden", "nicht bestanden")) and len(protokollzeilen(zg)) == 4
                  and dat_v == ["lauf3_vorpruefung.json", "lauf3_vorpruefung_2.json"] and vp2["datei"] == "lauf3_vorpruefung_2.json"
                  and gel_v.get("vorpruefung") == vp["vorpruefung"] and vp["f_bollen_stine_M0"]["bis_1e-10"]
                  and vp["e_nestedness"]["erfuellt"] == 10 and "gegenprobe" in vp["b_kalibrierung"]
                  and "b3_mittel_bollen_stine" in vp["b_kalibrierung"] and vp["nachtrag_1"] == NACHTRAG
                  and vp["umgebung"]["skript_sha256"] == st.sha256(Path(__file__)), vp["vorpruefung"])
            # Z1: Dateinamen der Vorpruefung
            baue_baum(zg, Path(tmp) / "fremd", {1: T1, 2: T2})
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung_2.json", {**vp_fake, "vorpruefung": "nicht bestanden: (b)"})
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung_alt.json", vp_fake)
            t_r, t_v = abbruchtext(rechnen, _zg=zg, _B=5), abbruchtext(vorpruefung, _zg=zg, _stichproben=2, _B=5, _gegen=(20, 2))
            pruef("(g) eine fremde Datei lauf3_vorpruefung_alt.json bricht rechnen und vorpruefung ab, bevor eine Tabelle gelesen wird",
                  t_r is not None and "unerwartete Datei" in t_r and t_v is not None and "unerwartete Datei" in t_v
                  and not protokollzeilen(zg), (t_r or "")[:80])
            baue_baum(zg, Path(tmp) / "luecke", {1: T1, 2: T2})
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung.json", vp_fake)
            st.schreibe(zg.AUS / "lauf3" / "lauf3_vorpruefung_3.json", {**vp_fake, "vorpruefung": "nicht bestanden: (e)"})
            t_ = abbruchtext(rechnen, _zg=zg, _B=5)
            pruef("(g) Nummer mit Luecke: die naechste Vorpruefung erhaelt die groesste Nummer plus 1, das Tor liest die hoechste",
                  naechste_vorpruefung(zg).name == "lauf3_vorpruefung_4.json" and t_ is not None
                  and "lauf3_vorpruefung_3.json: Vorpruefung nicht bestanden" in t_, (t_ or "")[:80])
            baue_baum(zg, Path(tmp) / "liste", {1: T1, 2: T2})
            (zg.AUS / "lauf3").mkdir(parents=True, exist_ok=True)
            (zg.AUS / "lauf3" / "lauf3_vorpruefung.json").write_text("[1, 2]", encoding="utf-8")
            t_ = abbruchtext(rechnen, _zg=zg, _B=5)
            pruef("(g) eine Vorpruefung ohne Objekt bricht ab, bevor eine Tabelle gelesen wird",
                  t_ is not None and "kein Objekt" in t_ and [e["phase"] for e in protokollzeilen(zg)] == [None], (t_ or "")[:80])
            # Determinismus
            daten = {1: (T1[[f"wert_{p}" for p in PLAETZE]].set_axis(PLAETZE, axis=1), st.logn_aus(T1["n"]), None),
                     2: (T2[[f"wert_{p}" for p in PLAETZE]].set_axis(PLAETZE, axis=1), st.logn_aus(T2["n"]), None)}
            a1, a2 = auswerten(daten, B=15), auswerten(daten, B=15)
            pruef("(g) gleiche Eingabe, gleiche Ausgabe", json.dumps(a1, sort_keys=True) == json.dumps(a2, sort_keys=True))
            # Abbrueche vor jeder Rechnung
            def doppelt(T):
                T = T.copy()
                T.index = [T.index[0], T.index[0]] + list(T.index[2:])
                return T.rename_axis("topic")

            def setze(spalte, i, wert):
                def f_(T):
                    T = T.copy()
                    T.iloc[i, T.columns.get_loc(spalte)] = wert
                    return T
                return f_

            def plus(spalte, i, d):
                def f_(T):
                    T = T.copy()
                    T.iloc[i, T.columns.get_loc(spalte)] = T.iloc[i, T.columns.get_loc(spalte)] + d
                    return T
                return f_

            def anders_dominant(T):
                T = T.copy()
                alt_ = T.iloc[4, T.columns.get_loc("dominant")]
                T.iloc[4, T.columns.get_loc("dominant")] = next(c for c in KONFIG if c != alt_)
                return T

            T_konst = synth_tabelle(S_b, 146, np.random.default_rng(SEED_SYNTH["tabellen"] + 1), 1, konstant="DS3")
            T_koll = synth_tabelle(S_b, 146, np.random.default_rng(SEED_SYNTH["tabellen"] + 2), 1, kollinear=("DS1", "IP1"))
            faelle = [("fehlende Spalte", lambda T: T.drop(columns=["wert_DI3"]), "Spalten fehlen"),
                      ("Spalte topic fehlt", lambda T: T.reset_index(drop=True), "Spalten fehlen"),
                      ("nicht endlicher Wert", setze("wert_EO2", 5, np.nan), "nicht endliche Fassungswerte"),
                      ("doppeltes Topic", doppelt, "Topics nicht eindeutig"),
                      ("weniger als 30 Topics", lambda T: T.iloc[:29], "zu wenige Topics"),
                      ("n = 0", setze("n", 3, 0), "Phase 1: Topicgroesse n"),
                      ("gespeicherte Zugehoerigkeit um 1e-6 verschoben", plus("m_ws", 7, 1e-6), "weicht von der gespeicherten ab"),
                      ("dominante Konfiguration geaendert", anders_dominant, "weicht von der gespeicherten ab"),
                      ("Fassung fast konstant (Blockstruktur)", lambda T: T_konst, "nicht alle 18 Fassungen gueltig"),
                      ("R singulaer (DS1 = 2 IP1 + 1)", lambda T: T_koll, "fast singulaer")]
            for i, (name, aendere, erwartet) in enumerate(faelle):
                ziel_f = baue_baum(zg, Path(tmp) / f"fall{i}", {1: aendere(T1), 2: T2})
                t_ = abbruchtext(rechnen, _zg=zg, _B=5, _ohne_vorpruefung=True)
                pruef(f"(g) Abbruch vor jeder Rechnung: {name}", t_ is not None and erwartet in t_ and not ziel_f.exists(),
                      (t_ or "kein Abbruch")[:90])
            ziel_p2 = baue_baum(zg, Path(tmp) / "fall_p2", {1: T1, 2: setze("wert_IP1", 9, np.inf)(T2)})
            t_ = abbruchtext(rechnen, _zg=zg, _B=5, _ohne_vorpruefung=True)
            pruef("(g) Abbruch, wenn erst Phase 2 verletzt ist (vor jeder Rechnung)",
                  t_ is not None and "Phase 2" in t_ and not ziel_p2.exists())
            ohne, mit = Path(tmp) / "ohne_ersetzt.csv", Path(tmp) / "mit_ersetzt.csv"
            T1.drop(columns=ERSETZT).to_csv(ohne)
            T1.to_csv(mit)
            pruef("(g) ohne Spalten ersetzt_*: kein Abbruch, Zaehlung null (Kennzeichen in der Ausgabe); mit Spalten gezaehlt",
                  lies_tabelle(ohne, 1)[3] is None and lies_tabelle(mit, 1)[3]["DI4"] == 3)
    finally:
        zg.V26, zg.AUS, zg.PROT = alt
    for name, b in ok:
        print(("OK    " if b else "FEHLER") + "  " + name)
    print(f"{sum(b for _, b in ok)} von {len(ok)} Tests bestanden ({time.time() - t_start:.0f} s; Python "
          f"{platform.python_version()}, numpy {np.__version__}, scipy {scipy.__version__}, pandas {pd.__version__}, "
          f"{platform.system()} {platform.machine()})")
    return all(b for _, b in ok)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("modus", choices=["rechnen", "vorpruefung", "test"])
    ap.add_argument("--laufkennung", default=None, help="fuer rechnen Pflicht: L3-20261107")
    a = ap.parse_args()
    if a.modus == "rechnen":
        if a.laufkennung != LAUF:
            abbruch(f"rechnen verlangt --laufkennung {LAUF} (Schutz vor einem versehentlichen Lauf)")
        rechnen()
    elif a.modus == "vorpruefung":
        vorpruefung()
    else:
        sys.exit(0 if test() else 1)


if __name__ == "__main__":
    main()
