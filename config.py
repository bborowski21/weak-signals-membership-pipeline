
from pathlib import Path


BASE_DIR = Path(__file__).parent
PIPELINE_VERSION = "2.8"

DATA_PATH = BASE_DIR.parent / "wos_qc_phase2_2016_2025.csv"

PHASE_YEAR_MIN = 2016
PHASE_YEAR_MAX = 2025

WOS_COLUMNS = {
    "year":         "Publication Year",
    "authors":      "Author Full Names",
    "authors_short":"Authors",
    "orcids":       "ORCIDs",
    "affiliations": "Affiliations",
    "addresses":    "Addresses",
    "source":       "Source Title",
    "doctype":      "Document Type",
    "wos_cat":      "WoS Categories",
    "author_kw":    "Author Keywords",
    "keywords_plus":"Keywords Plus",
    "times_cited":  "Times Cited, WoS Core",
    "funding_orgs": "Funding Orgs",
    "cited_refs":   "Cited References",
    "rtw":          "RTW",
    "ctw":          "CTW",
}

OUTPUT_DIR = BASE_DIR / "output"


SBERT_MODEL = "all-MiniLM-L6-v2"
# Revision des Modells auf dem Hugging Face Hub (Commit), mit der der berichtete Lauf gerechnet ist.
# Sie unterscheidet sich von der Vorgängerrevision c9745ed1 (06.03.2025) nur in der Modellkarte.
# None lädt den jeweils neuesten Stand.
SBERT_MODEL_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"

UMAP_N_COMPONENTS = 15
UMAP_N_NEIGHBORS = 15
UMAP_MIN_DIST = 0.0
UMAP_METRIC = "cosine"

HDBSCAN_MIN_CLUSTER_SIZE = 25
HDBSCAN_MIN_SAMPLES = 8
HDBSCAN_CLUSTER_METHOD = "eom"

CTFIDF_TOP_N_WORDS = 15


CURRENT_YEAR = 2026

Y_MIN = 2000
Y_MAX = 2025
Y_CUTOFF = 2025

REVIEW_ABSENCE_ALPHA = 5
# Mittelwert der Glättung von DS3 (review_absence), Stärke jeweils 2 * alpha:
#   "phase_share"  Standard ab v2.4 und Stand des Manuskripts: Review-Anteil der Phase über alle
#                  Topics, p0 = Summe r / Summe n; DS3 = 1 - (r + 2 alpha p0) / (n + 2 alpha).
#   "symmetric"    0,5; DS3 = 1 - (r + alpha) / (n + 2 alpha). Formel bis v2.3.1 (dort noch ohne
#                  gezählte Reviews, siehe CHANGELOG v2.4 unter „Behoben“).
REVIEW_ABSENCE_PRIOR = "phase_share"

# ---------------------------------------------------------------------------
# Rechenregeln, die sich zwischen dem berichteten Lauf und neuen Feldern unterscheiden (Pruefbericht zum Scan vom
# 21.12.2026). Hier stehen die Werte des berichteten Laufs; fuer neue Felder setzen der Treiber und der Phasenschalter
# die Werte aus phasenschalter/phasen.py (NEUE_RECHENREGELN).
# ---------------------------------------------------------------------------
REF_BASISPAARE = None               # None: Basislinie aus 200 Paaren von 500 Dokumenten, Topics ohne Referenzen 0;
                                    # sonst Zahl direkt gezogener Paare, Topics ohne Referenzen ohne Wert
REF_TOPICPAARE = None               # None: hoechstens 200 Paare je Topic; sonst alle Paare, hoechstens so viele gezogene
TOPIC_GUETE_STOPPWOERTER = None     # None: Begriffe der Topic-Guete mit Fuellwoertern; "english": ohne, wie in Schritt 1
DI3_OHNE_LAENDER = "adressen"       # "adressen": Laender aus den Adressen, wenn die Laenderliste fehlt; "leer": kein DI3
BEGRIFFE_GLEICHSTAND = "wie_bisher" # "alphabetisch": gleiche Gewichte in den Begriffslisten nach dem Begriff geordnet
BEGRIFFE_WOERTLICH = False          # True: "null" und "nan" bleiben beim Abgleich der Phasen Begriffe
# Bens Entscheidungen vom 22.12.2026 vor dem Hauptlauf
DS1_SPANNE = "feld"                 # "feld": DS1 misst das mittlere Jahr eines Topics an Y_MIN bis Y_MAX; "phase": am ersten
                                    # und letzten Jahr der Phase. Zugehoerigkeiten aendern sich nur, wo DS1 sonst ausfiele
ZITATIONEN_OHNE_LAUFENDES_JAHR = False   # True: Die Sensitivitaet rechnet IP2 und DI4 zusaetzlich ohne die Publikationen aus
                                    # CURRENT_YEAR, die noch kaum zitiert sind
# Korrekturen vom 23.12.2026 (Pruefbericht Nr. 25, 27 und 28)
NULLMODELL_P = "anteil"             # "anteil": p-Werte der Nullmodelle als Anteil der Replikate. "mit_beobachtung": der
                                    # beobachtete Wert zaehlt mit, (1 + Zahl) / (1 + Replikate); Klassenanteile als ganze
                                    # Topic-Zahlen verglichen; dazu die Zahl der Tests je Phase und p nach Holm
EXTVAL_MIN_TOPICS = None            # None: Muster der externen Validierung in jeder Phase. Zahl: mit weniger Topics heisst
                                    # das Muster "not determinable", ohne berechenbare erwartete Korrelation "not computable";
                                    # dazu Intervalle der Korrelationen aus einem Bootstrap ueber Topics in eigener Datei
EXTVAL_BOOTSTRAP = 2000             # Ziehungen fuer diese Intervalle
EXTVAL_BOOTSTRAP_SEED = 7
UEBERGAENGE_ZUFALL = False          # True: step06 schreibt den Vergleich mit dem Zufall in eine eigene Datei (erwartete Zahl
                                    # gegenseitig bester Paare, gleiche Konfiguration bei zufaelliger Paarung)
UEBERGAENGE_ZUFALL_MATRIZEN = 2000  # gezogene Matrizen zufaelliger Aehnlichkeiten
UEBERGAENGE_ZUFALL_PERMUTATIONEN = 10000

# ---------------------------------------------------------------------------
# Indikatorsatz: die 18 Plaetze von V2.6 (ab Pipeline V2.7 der einzige Satz).
# Jeder Platz traegt eine eingefrorene Fassung (v26_entwicklung/optimismus_phase1.AUSWAHL_E9,
# Tag v2.6-frozen). Schritt 2 (phasenschalter/schritt2_18.py) rechnet die Fassungen und die
# Zugehoerigkeiten. Die Auswertungen ab Schritt 3 lesen je Phase INDICATOR_FILE: Topics mal
# 18 Plaetze, Werte nach Ersetzung fehlender Werte durch den Median der Phase (die Spalten
# wert_<Platz> aus zugehoerigkeiten.csv; Stufe "ergebnis" von phasenschalter/felder_lauf.py).
# Gelesen wird ueber indikatoren.lade().
# ---------------------------------------------------------------------------
INDICATOR_FILE = "indicators_18.csv"
# genaues Wiedereinlesen der Werte (wie schritt2_18.py)
INDICATOR_READ_KWARGS = {"float_precision": "round_trip"}

INDICATOR_FASSUNG = {
    "EO1": "EO1_A1", "EO2": "EO2_A1", "EO3": "EO3_A1", "EO4": "EO4_R3B", "EO5": "EO5_A1",
    "PE1": "PE1_BEST", "PE2": "PE2_BEST", "PE3": "PE3_BEST",
    "DS1": "DS1_BEST", "DS2": "DS2_A3", "DS3": "DS3_BEST",
    "DI1": "DI1_A1", "DI2": "DI2_A1", "DI3": "DI3_BEST", "DI4": "DI4_A4",
    "IP1": "IP1_BEST", "IP2": "IP2_A4", "IP3": "IP3_A1",
}

# ---------------------------------------------------------------------------
# Label rule (since V2.8): which indicators decide a topic's dominant configuration. All eighteen indicators are computed
# and reported for every topic under both rules.
#   "2.8"  Twelve indicators. Epistemic openness (EO1 to EO5) and the diversity of Keywords Plus (IP3) stay out of the
#          memberships, because the paper examines whether weak signals are open; IP3 correlates with openness and would
#          let it in through the back door. IP3 also leaves the dimension impact potential and is reported on its own.
#   "2.7"  All eighteen indicators, openness as a fourth core dimension. Reproduces pipeline V2.7 digit for digit.
# The rule was changed after the results of V2.7 were known; the paper says so and reports both versions.
# ---------------------------------------------------------------------------
LABEL_RULE = "2.8"
LABEL_RULES = {
    "2.8": {"core": ["Wahrnehmbarkeit", "Entwicklungsphase", "Diffusion"],
            "impact": ["IP1", "IP2"], "emergent": ["DS1", "IP1", "IP2"]},
    "2.7": {"core": ["Epistemische Offenheit", "Wahrnehmbarkeit", "Entwicklungsphase", "Diffusion"],
            "impact": ["IP1", "IP2", "IP3"], "emergent": ["DS1", "IP1", "IP2", "IP3"]},
}
if LABEL_RULE not in LABEL_RULES:
    raise ValueError(f"LABEL_RULE {LABEL_RULE!r} is unknown; choose one of {', '.join(LABEL_RULES)}")

INDICATOR_DIMENSIONS = {
    "Epistemische Offenheit": ["EO1", "EO2", "EO3", "EO4", "EO5"],
    "Wahrnehmbarkeit":        ["PE1", "PE2", "PE3"],
    "Entwicklungsphase":      ["DS1", "DS2", "DS3"],
    "Diffusion":              ["DI1", "DI2", "DI3", "DI4"],
    "Wirkungspotenzial":      list(LABEL_RULES[LABEL_RULE]["impact"]),
}
# Indicators that are computed and reported but belong to no dimension (IP3 under rule 2.8, none under rule 2.7)
INDICATORS_WITHOUT_DIMENSION = [p for p in ("IP1", "IP2", "IP3") if p not in INDICATOR_DIMENSIONS["Wirkungspotenzial"]]
# Dimensions whose mean is the core of the memberships (schicht18.KERN)
LABEL_CORE = list(LABEL_RULES[LABEL_RULE]["core"])

# Welche Plaetze ausser der Zuordnung der Publikationen auch die Repraesentation selbst nutzen (fuer das Schema der
# Pipeline, FigS1): EO3 und EO5 rechnen mit den Einbettungen der Dokumente, PE2 mit dem reduzierten Raum
# (v26_entwicklung/backtest_kandidaten.py). Alle uebrigen Plaetze brauchen nur die Zuordnung und die Felder der Datensaetze.
INDICATOR_AUS_EINBETTUNGEN = ["EO3", "EO5"]
INDICATOR_AUS_REDUZIERTEM_RAUM = ["PE2"]

# Indicators of the membership in Emergent (column m_ec); under rule 2.7 the same four as entblinden.EC
EC_SUBINDICATORS = list(LABEL_RULES[LABEL_RULE]["emergent"])

DIM_NAMES = list(INDICATOR_DIMENSIONS.keys())

DIM_SHORT_CODES = {
    "Epistemische Offenheit": "EO",
    "Wahrnehmbarkeit":        "WN",
    "Entwicklungsphase":      "EP",
    "Diffusion":              "DI",
    "Wirkungspotenzial":      "WP",
}
DIM_SHORT_LIST = [DIM_SHORT_CODES[d] for d in DIM_NAMES]


EFA_MIN_VARIANCE = 0.01
EFA_PARALLEL_N_ITER = 200
EFA_KMO_MIN = None                  # None: Faktorenanalyse in jeder Phase (berichteter Lauf); Zahl: unter diesem KMO nur der
                                    # KMO, keine Faktoren und keine Ladungen (Bens Entscheidung vom 22.12.2026)


MEMBERSHIP_SIGMOID_K = 1.0
MEMBERSHIP_LAMBDA_WP = 0.5


# ---------------------------------------------------------------------------
# Namen der vier Konfigurationen. Festlegung vom 17.12.2026: ueberall "Emergent" (frueher
# "Emerging Concept") und "Complement" (frueher "Latent" oder "Latent/Mixed"), in Abbildungen,
# Tabellen, Berichten und Ausgaben. Die Spalten der Datendateien heissen weiter m_ws, m_trend,
# m_ec, m_latent (so schreibt sie Schritt 2).
# Seit dem 29.12.2026 heisst die vierte Konfiguration im Paper "Settled". Abbildungen (rp_style.CLASS_EN), Datendateien
# und Tabellen des Supplements zeigen diesen Namen; in den Ergebnisdateien der Laeufe bleibt der Schluessel "Complement".
# ---------------------------------------------------------------------------
SIGNAL_NAMES = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Complement"}
# Kurzformen fuer die Uebergangsmatrix zwischen zwei Phasen (step06)
SIGNAL_SHORT = {"m_ws": "WS", "m_trend": "Trend", "m_ec": "Emergent", "m_latent": "Complement"}

SIGNAL_COLORS = {
    SIGNAL_NAMES["m_ws"]: "#E74C3C",
    SIGNAL_NAMES["m_ec"]: "#F39C12",
    SIGNAL_NAMES["m_trend"]: "#3498DB",
    SIGNAL_NAMES["m_latent"]: "#95A5A6",
}

DIM_COLORS = {
    "Epistemische Offenheit": "#E74C3C",
    "Wahrnehmbarkeit": "#3498DB",
    "Entwicklungsphase": "#2ECC71",
    "Diffusion": "#F39C12",
    "Wirkungspotenzial": "#9B59B6",
}

FIG_DPI = 300


SENSITIVITY_MIN_CLUSTER_GRID     = [15, 20, 25, 30, 40]
SENSITIVITY_MIN_SAMPLES_GRID     = [5, 8, 12]
SENSITIVITY_MIN_TOPIC_SIZE_GRID  = [5, 10, 15, 20]
SENSITIVITY_N_NEIGHBORS_GRID     = [10, 15, 30]

SENSITIVITY_ALPHA_GRID = [2, 5, 10]

SENSITIVITY_HYBRID_ALPHA_GRID = [0.4, 0.6, 0.8]

SENSITIVITY_SIGMOID_K_GRID = [0.5, 1.0, 2.0]
SENSITIVITY_LAMBDA_GRID    = [0.3, 0.5, 0.7]

SENSITIVITY_SEEDS = [0, 1, 7, 42, 2026]
SENSITIVITAET_WIEDERFINDEN = False  # True: Tabellen zur Einheitenbildung und zu den Startwerten kennzeichnen die Einstellung des
                                    # Laufs als Kontrolle und nennen den ARI nur ueber Publikationen, die beide Zuordnungen
                                    # einem Topic geben, deren Anteil und den Anteil wiedergefundener Topics
SENSITIVITAET_JACCARD_MIN = 0.75    # ab dieser Ueberlappung (Jaccard) gilt ein Topic als wiedergefunden; wie die Voreinstellung
                                    # recover von clusterboot (R-Paket fpc), dort auf Bootstrap-Stichproben bezogen
WIEDERKEHR_STARTWERTE = list(range(101, 121))   # Startwerte von UMAP fuer die Analyse wiederkehr (step05_sensitivity), die nur
                                                # auf Wunsch laeuft; andere als die der Tabelle zu den Startwerten

SENSITIVITY_ABLATION_SET = "ALL"

SENSITIVITY_PHASE_SPLITS = [2014, 2015, 2016, 2017, 2018, 2019, 2020]

SENSITIVITY_INDEXING_CUTOFF_MONTHS = 12

EXTERNAL_VALIDATION_AGGREGATION = "median"

EXTVAL_CONVERGENT_MIN = 0.50
EXTVAL_DISCRIMINANT_MAX = 0.30

# Erwartetes Muster der externen Validierung (Schritt 3b) je Platz. Uebertragen aus v2.5 ueber die
# Plaetze: EO2 disziplinaere Entropie, DI3 geografische und DI1 Autoren-Konzentration, DS1 zeitliche
# Neuheit, IP3 Feldbreite, EO1 Keyword-Volatilitaet, DS3 Review-Abwesenheit. Nicht genannte Plaetze
# gelten als neutral.
EXTVAL_EXPECTED_PROFILE = {
    "RTW": {"EO2": "convergent", "DI3": "discriminant", "DI1": "discriminant", "DS1": "discriminant",
            "IP3": "neutral", "EO1": "neutral"},
    "CTW": {"IP3": "convergent", "DI3": "discriminant", "DI1": "discriminant", "DS1": "discriminant",
            "EO2": "neutral", "DS3": "neutral"},
}
