# Changelog

Ältere Versionen sind über die Git-Tags `v1.2` bis `v2.2` dokumentiert.

## v2.8.0

Stand des Papers (in Vorbereitung). Es berichtet den Lauf H-20270101 für zwei Felder, Quantum Computing und photonische integrierte
Schaltungen, dazu die Läufe Z-20270101, C-20270101, G-20270101, K-20270101, F-20270101 und F-20270101-C. Topics und Indikatorwerte
stammen aus den Läufen vom Dezember 2026 mit v2.7.0.

Das Etikett der Topics entsteht aus zwölf statt achtzehn Indikatoren. Die epistemische Offenheit (EO1 bis EO5) und IP3 zählen nicht
mehr mit, weil das Paper prüft, ob Weak Signals offen sind. Alle achtzehn Indikatoren werden weiter gerechnet und berichtet. Die
Änderung fiel, nachdem die Ergebnisse von v2.7.0 bekannt waren. Daten, Phasen, Topics und Indikatorwerte bleiben gleich.

### Neu

- **`config.LABEL_RULE`**: „2.8“ (Standard) oder „2.7“. Mit „2.7“ liefert der Code jede Zahl von v2.7.0. Die Regel steht in jedem
  Ergebnis von Schritt 2 und im Stand der Schritte; Ergebnisse nach einer anderen Regel weist der Treiber zurück.
- **Eine Stelle für das Etikett:** `schicht18.py` rechnet Zugehörigkeiten, Margin und Varianten für Schritt 2, die Sensitivität und
  alle Auswertungen. Vorher stand die Regel auch in `v26_entwicklung/entblinden.py`; der Test vergleicht beide.
- **IP3 ohne Dimension:** `config.INDICATORS_WITHOUT_DIMENSION`, `indikatoren.namen()` nennt immer alle achtzehn.
- **Zwanzig Varianten**, die jede ein Etikett ändern können: zwei andere Gewichte des Wirkungspotenzials, zwölfmal ein Indikator
  weniger, ohne die eingeschränkt geprüften, auf die Topicgröße bereinigt, mit Offenheit, mit IP3, die Regel von v2.7.0 und das
  geometrische Mittel (kein Ausgleich zwischen den Merkmalen). Die Steilheit k gehört nicht mehr dazu, weil sie kein Etikett ändert.
- **Clusterungen mit Werten:** Die Analysen `wiederkehr` und `uebergaenge` teilen sich ihre Clusterungen. Je Startwert bleiben die
  achtzehn Indikatorwerte je Topic und die Zuordnung gespeichert (`sensitivitaet/clusterungen/`), damit sich ein anderes Etikett
  ohne neuen Lauf zählen lässt.
- **`felder_lauf.py --satzwerte-von <Lauf>`**: Schritt 2 übernimmt die Satzwerte von EO4 aus einem fertigen Lauf.
- **Messfehler von einer halben Standardabweichung** als weitere Stufe in `perturbation_experiment.py`.
- **`auswertungen/zerlege_nullmodell.py`** paart nur Dimensionen, die in das Etikett eingehen (Regel 2.8: elf Modelle statt sechzehn).
- **`auswertungen/main_findings.py`**: die Zahlen hinter den Hauptbefunden aus den Tabellen fertiger Läufe: Profile der
  Konfigurationen, Offenheit, Stabilität von Topics und Etikett, robuste Weak Signals. Der Plan des Papers liegt daneben
  (`main_findings_paper.json`). Test: `auswertungen/test_main_findings.py`.
- **`paper_figures_core.py`** zeichnet daraus die Abbildungen 2 bis 5 des Papers. Die Namen der robusten Topics liest es aus einer
  eigenen Datei, die nicht zum Repo gehört. Test: `test_paper_figures_core.py`.
- **Fünfjahresfenster:** das Feld `quantum_fenster` in `phasenschalter/phasen.json`.
- **Datendateien des Supplements:** `check_data_files.py` rechnet das neue Etikett nach und trägt die Regel im Kopf; IP3 steht dort
  ohne Dimension. Indikatorwerte stehen dort mit neun statt sechs Nachkommastellen: Mit sechs kippte in PIC ein fast gleicher Rang in
  einer Variante.

### Geändert

- Die vierte Konfiguration heißt in Abbildungen, Datendateien und Tabellen Settled (vorher Complement), ihre Spalte in den
  Datendateien des Supplements `m_settled`. In den Ergebnisdateien der Läufe bleibt der Schlüssel Complement, intern `m_latent`.
- Neue Fassung `FigC1_stability_and_settings`: Topics, die unter anderen Einstellungen des Topicmodells und bei verschobenen
  Grenzen wieder entstehen. `FigT1_transitions_and_expectation` zeigt zusätzlich die Erwartung des Hauptlaufs,
  `Fig2_margin_and_noise` den Anteil unter den Nullmodellen. Kein Ergebnis ändert sich.
- **Datendateien des Supplements:** ohne die führenden Begriffe der Topics (nur noch mit `build_supplement.py --begriffe`), mit
  der Zahl der Publikationen je Topic und mit einer README, die jede Spalte erklärt. Neu liegt ihnen `check_data_files.py` bei:
  Es rechnet Dimensionswerte, Zugehörigkeiten und Margin aus den Indikatorwerten nach, mit `--variants` auch die Varianten des
  Etiketts, und braucht nur die Standardbibliothek. Die Werte der Dateien bleiben gleich. Test: `test_datendateien.py`.

## v2.7.0

Stand des Papers (in Vorbereitung). Es berichtet den Lauf H-20261222 für zwei Felder, Quantum Computing und photonische
integrierte Schaltungen, dazu die Läufe K-20261222, C-20261222, G-20261223, U-20261223, Z-20261226 und V-20261228. v2.5.2
bleibt der Stand der früheren Auswertung mit sechzehn Indikatoren. Eine Version v2.6 gibt es nur als Tags der Entwicklung
(`v2.6-plan`, `v2.6-frozen`).

### Neu

- **Achtzehn Indikatoren** auf fünf Dimensionen. Sieben stammen unverändert aus v2.5.2, elf sind neu; ausgewählt sind sie
  in V2.6 nach einem vorab festgelegten Prüfprogramm (`v26_entwicklung/`), mit einer unabhängigen zweiten Umsetzung
  (`v26_zweitumsetzung/`). `schicht18.py` rechnet Dimensionswerte, Zugehörigkeiten und Margin.
- **Felder und Phasen aus einer Tabelle** (`phasenschalter/phasen.json`) statt zweier fest eingebauter Phasen. Der Treiber
  `phasenschalter/felder_lauf.py` rechnet ein Feld vom Export bis zu den Datendateien, vermerkt zu jedem Schritt
  Einstellungen und Prüfsummen, überspringt Erledigtes und hält an, wenn Daten oder Phasen nicht mehr passen.
- **Phasenwahl** (`phasenschalter/phasenwahl.py`): Joinpoint-Regression auf den Publikationen je Jahr, Zahl der Bruchjahre
  über eine Folge von Tests, Intervalle für Bruchjahre und Wachstumsraten.
- **Robustheit:** Monte-Carlo-Bänder (`monte_carlo_baender.py`), Topics mit 20 anderen Startwerten, Übergänge über diese
  Clusterungen (`uebergaenge_clusterungen.py`), verschobene Phasengrenzen (`grenzverschiebung.py`). Auswertungen an
  fertigen Läufen liegen in `auswertungen/`.
- **Abbildungen über Felder** (`paper_figures_felder.py`), mit Prüfung des Layouts beim Speichern.
- **Erfundenes Beispiel** (`phasenschalter/beispiel.py`) mit vier Phasen und mit einer Phase. `phasenschalter/test_kette.py`
  rechnet daran die ganze Kette, ohne lizenzierte Daten und ohne Sprachmodelle.
- **Datendateien des Supplements:** Eignung der Faktorenanalyse je Phase, Zitationsindikatoren ohne das laufende Jahr,
  Rangkorrelationen mit den zwei Breitenmaßen.
- **README** auf Englisch, für Lesende des Papers.

### Geändert

- Die vierte Konfiguration heißt Complement (vorher Latent). In den Datendateien des Supplements heißt ihre Spalte
  `m_complement`; intern bleibt `m_latent`.
- Neue Rechenregeln für neue Felder, unter anderem: Basislinie der Referenzkohärenz aus 200.000 Paaren, p-Werte der
  Nullmodelle nie 0, Ladungen erst ab einem KMO von 0,6, DS1 an der Spanne der Phase. Tabelle in
  `phasenschalter/LIESMICH.md`. Der Lauf von v2.5.2 rechnet weiter nach seinen Regeln.
- Ältere Skripte außerhalb des Ablaufs liegen in `archiv_v25/`.

### Nach dem Lauf umgesetzt, ohne Wirkung auf eine Zahl (Prüfbericht vom 21.12.2026)

- Nr. 26: Das Jahr der Lieferung gilt in der Sensitivität immer als unvollständig; der Bericht nennt es so.
- Nr. 35: Test der ganzen Kette (siehe oben).
- Nr. 36: Phasenwahl und Sensitivität von Hand nachgerechnet; `phasenschalter/eingebaute_fehler.py` baut 31 Fehler ein,
  die Tests bemerken jeden.
- Nr. 38: Das Supplement verbindet seine Tabellen über die Nummer des Topics und hält an, wenn sie nicht zusammenpassen.
  Seine README nennt ausgelassene Indikatoren und ersetzte Werte.
- Nr. 42: Vor der Rechnung der Satzwerte prüft das Skript die Modelldatei und die Satzliste.
- Nr. 44: Weicht die Wiederholung der Einheitenbildung ab, steht es in der Schlussmeldung des Treibers.

### Noch nicht umgestellt

- `run_phase_boundary_stability.py`, `make_figS16.py`, `run_step02c_phases.py` und `make_table_s3.py` sind auf die zwei
  Phasen von v2.5.2 zugeschnitten.

## v2.5.2

Stand des Manuskripts. Nur Benennung; keine Rechnung und keine Zahl ändert sich, der berichtete Lauf (v2.5) gilt
unverändert.

### Geändert

- **Emergent statt Emerging Concept.** Die zweite Konfiguration heißt wie im Manuskript Emergent, ihr Formelzeichen
  `m_emergent`. Geändert ist nur, was Lesende sehen:
  - `rp_style.py`: Anzeigename in `CLASS_EN`, damit in allen Abbildungen (Legenden, Achsen, Paneltitel).
  - `paper_figures_rp.py`: Zonenbeschriftung in Abbildung P3 („emergent precondition“).
  - `make_table_s3.py`: Spalte „Dominant configuration“ von Tabelle S3.
  - `build_supplement.py`: Spalte `configuration` der Datendateien und Spalte `m_emergent` statt `m_ec` in
    `topic_memberships.csv`; alle Werte bleiben gleich.
- Schlüssel und Spalten im Code und in den Laufausgaben bleiben (`Emerging Concept` in `CLASS_ORDER`, `m_ec` in
  `signal_memberships.csv`), damit Code und Laufausgaben zum berichteten Lauf passen.
- `README.md`, `CITATION.cff` (Version, Abstract), `berichteter_lauf/README.md`.

### Unverändert

- Alle Rechnungen und alle Zahlen. Die Abbildungen des Manuskripts sind mit diesem Stand aus dem Laufordner von v2.5
  gerendert; bis auf die Beschriftungen aus v2.5.1 und v2.5.2 sind sie pixelgleich mit dem Lauf.

## v2.5.1

Stand des Manuskripts. Nur Benennung und Dokumentation; keine Rechnung und keine Zahl ändert sich, der berichtete
Lauf (v2.5) gilt unverändert.

### Geändert

- **TF-IDF statt c-TF-IDF für die führenden Begriffe aus Schritt 1.** `compute_topic_keywords` passt den
  TF-IDF-Vektorisierer auf den einzelnen Publikationen an, die IDF zählt also Publikationen, und wendet ihn auf die
  verketteten Titel und Abstracts eines Topics an (15 Begriffe je Topic in `topic_keywords.csv`). Das ist kein
  klassenbasiertes c-TF-IDF, dessen IDF über die Topics läuft; ein solches rechnet nur `step03c_topic_quality.py`
  für Kohärenz und Diversität. Das Manuskript benennt beide Listen so; die Dokumentation zieht nach:
  - `build_supplement.py`: Docstring und Beschreibung der Spalte `keywords_top3` in der README der Datendateien;
    die Datendateien selbst bleiben bytegleich.
  - `paper_figures_rp.py`: Abbildung S1 (`FigS1_model_interface`) beschriftet den Kasten mit den 15 Begriffen je
    Topic mit „TF-IDF“ statt „c-TF-IDF“.
  - `README.md`: Cosine-Quelle der Betriebsart ohne `--with-sbert`; Zitation auf v2.5.1, Versions-DOI von v2.5.
  - `CITATION.cff`: Abstract.
- Bezeichner im Code bleiben (`CTFIDF_TOP_N_WORDS`, `cosine_source = "ctfidf"`, Ausgaben von Schritt 1 und 1b),
  damit Code und Laufausgaben zum berichteten Lauf passen.
- `berichteter_lauf/README.md`: welche Skripte sich seit dem Lauf v2.5 nur in Texten unterscheiden.

### Unverändert

- Alle Rechnungen. Abbildung S1 ist eine Konzeptabbildung ohne Daten; im Manuskript ist sie mit dieser Fassung
  gerendert, alle anderen Abbildungen stammen aus dem Lauf v2.5.

## v2.5

Stand des Manuskripts. EO1 (`keyword_volatility`) und DS2 (`terminological_instability`) messen den Wandel der
Author Keywords jetzt als gewichtete Jaccard-Distanz ihrer relativen Häufigkeiten, und nicht bestimmbare Werte von
EO1, DS2 und IP2 (`citation_momentum`) erhalten den Median der Phase. Der im Manuskript berichtete Lauf ist mit
diesem Stand gerechnet: ein Neulauf vom 30.09.2026 ab Schritt 2 in beiden Varianten von DS3, auf den unverändert
übernommenen Einheiten des vollständigen Neulaufs vom 29./30.09.2026 (Datenaufbereitung, Schritte 1, 1b, 2b und 3c,
Reproduzierbarkeitsprüfung). Topics und gegenseitig beste Paare bleiben dieselben; Indikatorwerte, Memberships und
die Zahlen ab Schritt 2 weichen von v2.4.1 ab. Wie der Lauf entstand und wie er sich wiederholen lässt, beschreibt
`berichteter_lauf/README.md`.

### Geändert: EO1 und DS2 (`step02_indicators.py`)

- **EO1:** gewichtete Jaccard-Distanz (Ruzicka) zwischen den relativen Häufigkeiten aller Author Keywords der
  frühen und der späten Hälfte eines Topics (getrennt am Median-Jahr), 1 − Σ min / Σ max. Bis v2.4.1 die
  Jaccard-Distanz der 20 häufigsten Keywords beider Hälften als Mengen.
- **DS2:** dieselbe Distanz für jedes Paar aufeinanderfolgender Jahre, gemittelt. Bis v2.4.1 die 15 häufigsten
  Keywords je Jahr als Mengen.
- **Nicht bestimmbare Werte.** Verglichen wird nur, wenn beide Seiten Keywords haben. Nicht bestimmbar sind EO1 bei
  weniger als vier Publikationen oder einer Hälfte ohne Keywords, DS2 bei weniger als drei Publikationsjahren oder
  ohne ein Jahrespaar mit Keywords auf beiden Seiten, IP2 bei weniger als vier Publikationen oder einer leeren
  Hälfte. `compute_all_indicators` setzt dafür den Median der Phase ein (0,5, falls in der Phase kein Wert
  bestimmbar ist) und nennt die betroffenen Topics. Bis v2.4.1 galten feste Werte: Eine Seite ohne Keywords zählte
  als vollständiger Wechsel (1,0), die übrigen Fälle erhielten 0,5.
- **Anlass** (Systemcheck vom 30.09.2026): Die Auswahl der häufigsten Keywords hing bei Gleichständen an der Grenze
  von der Reihenfolge der Datensätze ab, und fehlende Keywords auf einer Seite gingen als vollständiger Wechsel ein.
  Die gewichtete Distanz nutzt alle Keywords mit ihrer Häufigkeit, braucht weder Grenze noch Regel für Gleichstände
  und vergleicht nur, was auf beiden Seiten vorliegt.
- Neu sind `keyword_counts` und `weighted_jaccard_distance` (Summen mit `math.fsum`, unabhängig von der Reihenfolge
  der Keywords). `compute_keyword_volatility` hat keinen Parameter `top_n` mehr; `extract_keywords` und
  `jaccard_distance` bleiben erhalten, Schritt 2 ruft sie nicht mehr auf.
- Geprüft auf künstlichen Daten (Eigenschaften der Distanz, Randfälle, die übrigen 13 Indikatoren bitgleich) und im
  berichteten Lauf.

### Wirkung auf den berichteten Lauf (Variante prior, Phase 1 und Phase 2)

- Die übrigen 13 Indikatoren sind bitgleich mit dem Lauf vom 29./30.09.2026. EO1 ändert sich bei 125 von 146 und
  250 von 256 Topics, DS2 bei 133 und 240, IP2 bei einem Topic (Phase 2, T22: keine Publikation nach dem
  Median-Jahr). Den Median der Phase erhalten EO1 bei 3 und 2 Topics, DS2 bei 8 und 6.
- Dominante Konfiguration (Weak Signal, Emerging Concept, Trend, Latent): 42, 40, 21, 43 statt 36, 45, 22, 43 in
  Phase 1 und 68, 56, 51, 81 statt 66, 61, 51, 78 in Phase 2; 14 und 32 Topics wechseln. Margin unter 0,10 haben
  73 von 146 und 145 von 256 Topics.
- Von den 105 gegenseitig besten Paaren wechseln 68 die dominante Konfiguration (bisher 74).

### Geändert: Dokumentation und Belege

- `make_table_s3.py`: Beschriftung von Tabelle S3 wie im Supplement. Die führenden Begriffe kommen aus
  `topic_keywords.csv` von Schritt 1, einer TF-IDF-Gewichtung, die auf den Publikationen angepasst und auf die
  verketteten Titel und Abstracts des Topics angewandt ist, nicht aus einem klassenbasierten c-TF-IDF; Docstring
  entsprechend. Aus dem Laufordner der Variante prior bytegleich mit Tabelle S3 des Supplements.
- `output_phase_boundary/phase_boundary_stability.json` aus dem berichteten Lauf.
- `README.md` (Zitation, berichteter Lauf, Versionierung), `berichteter_lauf/README.md` (Entstehung des Laufs
  v2.5, Wiederholung mit diesem Stand), `CITATION.cff`, `RELEASE_v2.5.md`.

### Unverändert

- Alle übrigen Skripte. Der Lauf v2.5 rechnete mit einer Kopie von v2.4.1, in der nur `step02_indicators.py`
  geändert war, in der Fassung von v2.5.
- `reproduzierbarkeit_phase1.json`, `reproduzierbarkeit_phase2.json` und `topic_quality_results.json` gelten
  weiter, weil der Lauf die Einheiten des Laufs vom 29./30.09.2026 übernimmt.
- `requirements.lock.txt`: Der Lauf v2.5 lief in derselben Umgebung; deren 64 Distributionen entsprechen der Datei.

## v2.4.1

Korrekturen aus dem Systemcheck vom 30.09.2026. Keine Zahl im Manuskript ändert sich. Berichtigt sind die
Reihenfolge der Faktorkorrelationen und die Kommunalitäten der EFA (Laufdateien von Schritt 3 und
Abbildung `FigA4_factor_correlations`, Panel A), zwei Rechenwege der Sensitivitätsanalyse, die erst bei
einem neuen Lauf von Schritt 5 wirken, und drei Stellen ohne Wirkung auf den berichteten Lauf. Neu im
Repo sind die Skripte, mit denen die Abbildungen, Tabelle S3 und die Klassenanteile unter den
Nullmodellen des Manuskripts entstanden sind, sowie der Treiber des berichteten Laufs. Schritt 3 (EFA)
des berichteten Laufs ist mit diesem Stand neu gerechnet; zu den übrigen Schritten siehe
„Berichtigung zu v2.4“ unten.

### Behoben

- **EFA: Faktorkorrelationen in falscher Reihenfolge** (`step03_efa_pca.py`). factor_analyzer 0.5.1
  sortiert nach der Oblimin-Rotation die Spalten der Mustermatrix nach erklärter Varianz um, die
  Faktorkorrelationen `phi_` aber nicht; `run_efa` beschriftete `phi_` trotzdem mit F1 bis Fk der
  Mustermatrix. Φ wird jetzt in die Reihenfolge der Musterspalten gebracht, über die Permutation, für die
  Muster mal Φ die Strukturmatrix ergibt. Betroffen waren `efa_phi_4f.csv` und `efa_phi_5f.csv` in
  Phase 1 und `efa_phi_5f.csv` in Phase 2 sowie Panel A von `FigA4_factor_correlations`; Phase 2 mit vier
  Faktoren war zufällig richtig. Mustermatrizen, Faktorzahlen und die größten Beträge der
  Faktorkorrelationen in den Lösungen der Abbildung (0,35 und 0,19) bleiben gleich.
- **EFA: Kommunalitäten bei obliquer Rotation** (`step03_efa_pca.py`). `get_communalities()` liefert die
  Zeilensumme der quadrierten Musterladungen; bei korrelierten Faktoren ist die Kommunalität
  diag(P Φ P'). Die gemeinsame Varianz der vier Lösungen steigt dadurch um 1,1 bis 4,2 Prozentpunkte
  (Phase 1 mit fünf Faktoren von 56,6 auf 60,8 Prozent). Ein Heywood-Fall (h² > 1) wird gemeldet, im
  berichteten Lauf bei `temporal_novelty` in Phase 1.
- **Ablation der Emerging-Concept-Subindikatoren** (`step02_memberships.py`, `step05_sensitivity.py`).
  Die Ablation entfernte einen der vier Subindikatoren von m_ec (DS1, IP1, IP2, IP3) nur aus seiner
  Dimension, nicht aus der Emerging-Concept-Membership; `compute_memberships` hat dafür den optionalen
  Parameter `ec_subindicators`. Bei einem neuen Lauf von Schritt 5 sinkt rho_m_ec der vier EC-Zeilen in
  `sensitivity_ablation.csv` von 1,0 auf 0,88 bis 0,92 (Phase 1) und 0,86 bis 0,93 (Phase 2); rho_min,
  die im Supplement berichtete Größe, bleibt in allen Zeilen gleich.
- **Endjahrtest** (`step05_sensitivity.py`) setzte den rohen CAGR in die Spalte `growth_rate` statt des
  transformierten IP1; jetzt (g + 0,5)/1,5, auf [0, 1] gekappt, wie in Schritt 2. Im berichteten Lauf
  ergibt der Test dieselben Wechsel (5 und 17).
- **Drei Stellen ohne Wirkung auf den berichteten Lauf** (`step02_indicators.py`, `step05_sensitivity.py`,
  `generate_ws_topic_tables.py`, `standardisation_variants.py`): Der Filter „Mindeststreuung 0,01“ prüfte
  die Standardabweichung der z-Werte, die nach der Standardisierung 1 ist, und schloss damit nur
  konstante Indikatoren aus; er prüft jetzt die Rohwerte wie `EFA_MIN_VARIANCE`. `extract_keywords`
  verwirft leere Einträge („a; b;“). DS3 bricht unter pandas 3 nicht mehr ab, wenn einem Topic der
  Dokumenttyp fehlt. Im berichteten Lauf: kleinste Roh-Standardabweichung 0,034 und 0,043, keine leeren
  Keyword-Einträge, jedes Topic mit Dokumenttyp.

### Geändert

- `paper_figures_rp.py` und `rp_style.py`: die Fassung, mit der die Abbildungen des Manuskripts gebaut
  sind; sie lag bis v2.4 außerhalb des Repos. Gegenüber v2.4: Auswahl- und Dateinamen von `Fig4` und
  `Fig5` wie im Manuskript, neu `FigS1_model_interface`, Konfigurationsnamen wie im Manuskript (Weak
  Signal, Emerging Concept, Trend, Latent), Abstand der Panelkennungen in Punkten, Option `--run-dir`;
  dazu vom 30.09.: die Margin-Achse von `Fig2` und `Fig5` folgt den Daten, die Paneltitel von `FigA8a`
  brechen nicht mehr mitten im Wort ab, die Farbskala von `FigA6` heißt „Dimension score (mean of
  z-standardised indicators)“. `FigA9` behält die Geometrie aus v2.4 (140 × 110 mm). Geprüft auf den
  Laufdateien: `FigA9` ist pixelgleich mit dem Bau aus v2.4, alle anderen Abbildungen sind pixelgleich
  mit der bisher außerhalb gepflegten Fassung (ausgenommen `FigA1`, die Topiczuordnungen je Publikation
  braucht).
- `build_supplement.py`: Spalte `configuration` mit den Namen des Manuskripts, Option `--run-dir`,
  Dimensionsscores in der README der Datendateien als Mittel z-standardisierter Indikatoren beschrieben.
- `requirements.txt`: Bereiche auf die Major-Versionen des berichteten Laufs (numpy 2, pandas 3,
  sentence-transformers 5); neu pillow und tabulate (Schritt 3b und 5 schreiben Markdown-Tabellen);
  gestrichen spacy, nltk, statsmodels, plotly, tqdm und pyyaml, die kein Modul importiert. Python ab 3.11.
- `run_all_phases.py`: Der Hilfetext nennt eine gültige Schritt-ID (`5.2` statt `5a.2`).
  `generate_synthetic_artifacts.py`: Die Ausgabe nennt 16 statt 17 Indikatoren.
- `README.md`: Ablauf des berichteten Laufs, rho_t über `step02b_run_with_kati.py`, Beschreibung von
  Schritt 0 und 0a, Aufruf des Smoke-Tests, Repository-Struktur mit den Skripten außerhalb des
  berichteten Laufs, Installation ohne spacy, Zitation auf v2.4.1.

### Hinzugefügt

- `nullmodel_class_shares.py`: Klassenanteile unter den beiden Nullmodellen mit 95-Prozent-Intervall und
  zweiseitigem p-Wert, wie im Robustheitsabschnitt des Manuskripts berichtet; aus dem Laufordner
  bytegleich mit `klassenanteile_null.csv` des berichteten Laufs.
- `make_table_s3.py`: Tabelle S3 des Supplements (die drei führenden c-TF-IDF-Begriffe je Topic mit der
  dominanten Konfiguration) aus `topic_keywords.csv` und `signal_memberships.csv`; aus dem Laufordner
  der Variante prior bytegleich mit der Tabelle im Supplement.
- `berichteter_lauf/`: der Treiber `neulauf_voll.py`, mit dem der berichtete Lauf gerechnet ist
  (unverändert, Prüfsumme wie im Laufprotokoll), mit einer README zu Stufen, Aufruf und Ordnerannahmen.

### Berichtigung zu v2.4

- „Der im Manuskript berichtete Lauf ist mit diesem Stand gerechnet“ gilt für 46 der 51 Skripte, die das
  Laufprotokoll `herkunft.json` erfasst. Fünf Dateien wurden nach dem Lauf geändert (SHA-256, die ersten
  16 Stellen, Lauf gegen Tag v2.4):
  - `config.py` (`08285b26e762e0dc` gegen `80f284447f659d39`): der Standard von `REVIEW_ABSENCE_PRIOR`,
    den im Lauf der Treiber je Variante setzte, und die nachgetragene Revision des Sprachmodells;
  - `step01_topic_modeling.py` (`afd6470917e837bd` gegen `75e89c77bb97f688`): lädt das Modell in dieser
    Revision; der Lauf lud all-MiniLM-L6-v2 ohne festgelegte Revision;
  - `step03_efa_pca.py` (`8bd95d1afd02fd69` gegen `619f67f6395cf13c`): der Aufsatz für scikit-learn 1.8,
    den im Lauf der Treiber vorschaltete, steht seit v2.4 in der Datei;
  - `build_supplement.py` (`c2a00198f9b8cdc5` gegen `f4716fd2b2dccf4c`): Dateinamen ohne S-Nummern, Inhalt
    bytegleich;
  - `pruefe_reproduzierbarkeit.py` (`18013a1d4353be2f` gegen `58318fee940e12bf`): Optionen `--dir` und
    `--out`, neutral formuliertes Urteil. Die Belegdateien `reproduzierbarkeit_phase1.json` und
    `reproduzierbarkeit_phase2.json` im Tag v2.4 sind mit dieser Fassung auf den Einheiten des
    berichteten Laufs geschrieben.
- Die Robustheitszahlen in den Einträgen zu v2.4 stammen, wie dort vermerkt, aus dem Lauf vom 21.05.2026,
  nicht aus dem berichteten Lauf; dessen Werte stehen in seinen Ausgabedateien und im Manuskript.

## v2.4

Stand des Manuskripts. v2.4 behebt die Zählung der Reviews in DS3 (unten unter „Behoben“),
stellt die Glättung von DS3 auf den Review-Anteil der Phase um und hält die Laufumgebung samt
Revision des Sprachmodells fest. Der im Manuskript berichtete Lauf ist mit diesem Stand gerechnet
(vollständiger Neulauf vom 29./30.09.2026, Schritt 1 bis Schritt 6 samt Robustheitsexperimenten).
Seine Zahlen weichen von v2.3.1 ab, auch auf der Topic-Ebene (146 und 256 statt 146 und 265
Topics, 105 statt 101 gegenseitig beste Paare). Zahlen, die in den Einträgen unten beim Hinzufügen
einzelner Skripte genannt sind, stammen aus dem Lauf vom 21.05.2026.

### Geändert: Standard der Glättung von DS3

- `REVIEW_ABSENCE_PRIOR` in `config.py` steht jetzt auf `"phase_share"`: DS3 = 1 − (r + 2α·p₀)/(n + 2α)
  mit p₀ = Σr/Σn, dem Review-Anteil der Phase über alle Topics (im berichteten Lauf 2,04 und
  3,22 Prozent), bei unveränderter Stärke 2α = 10. Der symmetrische Prior (Mittelwert 0,5) zieht
  jedes Topic zur Hälfte, obwohl nur 2 bis 3 Prozent der Publikationen Reviews sind; DS3 bliebe
  damit auch nach der korrigierten Zählung an die Topicgröße gebunden (Spearman mit log n 0,90 und
  0,77 gegen 0,12 und −0,01 unter `"phase_share"`, Korrelation mit PE1 −0,75 und −0,63 gegen
  −0,16 und −0,01; Phase 1 und Phase 2). `"symmetric"` bleibt als Option erhalten.

### Hinzugefügt

- `paper_figures.py`: eigenständige Publikationsfassung aller Abbildungen als Kopie neben der
  Pipeline. Liest ausschließlich vorhandene Artefakte (output_phase1/2, output_cross_phase) und
  schreibt nach `figures_paper/` (gitignored) PNG 300 dpi plus Vektor-PDF. Designlinie wie das
  überarbeitete Sankey: englische Beschriftung (Dimensionsnamen provisorisch, finale Terminologie
  beim Kick-off), keine eingebetteten Titel, keine Em-Dashes, Low-n-Dämpfung in der
  Shift-Heatmap (Zellen mit n < 3 grau). Neu darin: `signature_scatter`, die drei
  Cross-Phase-Signaturen aus Thesis-Abschnitt 3.3 auf der Zerlegung (σ_sem, σ_lex) mit
  empirischen Terzilgrenzen (hoch: ≥ oberes Terzil, niedrig: strikt < unteres Terzil; auf den
  101 SBERT-Paaren: stabil 17, Concept Drift 4, semantisch instabil 34). Die Pipeline-Skripte
  selbst bleiben unverändert.


- **Abbildungssatz für die Zeitschrifteneinreichung**: `rp_style.py` (Stilmodul) und
  `paper_figures_rp.py` (22 Abbildungen plus drei Parkplatz-Abbildungen). Eigenständige Fassung
  neben `paper_figures.py`; die Pipeline-Skripte bleiben unverändert. Zielbreiten 90 / 140 / 190 mm,
  Export je Abbildung als Vektor-PDF mit eingebetteter Schrift, TIFF (RGB, LZW, 600 dpi), PNG
  (Sichtprobe, 300 dpi) und Graustufenprobe, dazu `manifest.csv` und `palette.json`. Vier
  Klassenfarben mit Zweitkodierung über Marker, Linientyp und Schraffur, damit Farbe nie
  alleiniger Informationsträger ist; Phasenvergleiche monochrom. Schreibt nach `figures_rp/`
  (gitignored).
- **Robustheitsexperimente** als eigenständige Skripte, alle drei lesen ausschließlich abgeleitete
  Artefakte aus `output_phase1/` und `output_phase2/` und rechnen mit dem unveränderten
  Pipeline-Code (`step02_indicators.compute_dimension_scores`, `step02_memberships.compute_memberships`):
  - `perturbation_experiment.py`: additives Normalrauschen je Indikator mit Standardabweichung
    s · SD_j, Stufen s = 2 / 5 / 10 / 20 Prozent, 1.000 Replikate je Stufe und Phase, Seed 20260903.
    Kennzahlen: Kipprate des Argmax gesamt, je Margin-Klasse und je Baseline-Konfiguration,
    Übergangsmatrix, Kippwahrscheinlichkeit und häufigste Ausweichklasse je Topic, mittlere
    absolute Membership-Verschiebung, Spearman je Membership. Bei 10 Prozent Rauschen kippt die
    dominante Konfiguration in 6,9 Prozent (Phase 1) und 7,3 Prozent (Phase 2) der
    Topic-Replikat-Paare; kein Topic mit Margin ≥ 0,10 kippt in Phase 1.
  - `nullmodel_experiment.py`: zwei Nullmodelle mit exakt erhaltener Randverteilung jedes
    Indikators. N1 permutiert jede der 16 Indikatorspalten unabhängig, N2 verschiebt alle
    Indikatoren einer Dimension mit derselben Permutation. 1.000 Replikate, Seed 20260904.
    Kennzahlen unter anderem mittlere Within-Dimension-Korrelation (real 0,227 und 0,223 gegen
    0,066 und 0,049 permutiert) und die Korrelation zwischen Weak-Signal- und
    Emerging-Concept-Membership.
  - `standardisation_variants.py`: Vergleich dreier Standardisierungsvarianten der 16 Indikatoren
    (Code-Referenz, robust-z vor der Dimensionsaggregation, robust-z ohne zweite Standardisierung).
    Die Argmax-Übereinstimmung mit der Referenz liegt bei 86,3 und 84,2 Prozent.
- `build_supplement.py`: erzeugt die Supplement-Tabellen S1 bis S4 (Indikatorkorrelationen je
  Phase, Dimensionsscores, Memberships, Indikatorwerte) nach `supplement_rp/` (gitignored).
  Enthält ausschließlich abgeleitete Größen, keine Rohdaten und keine bibliographischen Angaben.

- **Schalter für den Prior von DS3** (`REVIEW_ABSENCE_PRIOR` in `config.py`, Parameter `prior` in
  `compute_review_absence`): `"phase_share"` (Standard ab v2.4, siehe oben) oder `"symmetric"`
  (Mittelwert 0,5, DS3 = 1 − (r + α)/(n + 2α), die Formel bis v2.3.1). Das α-Gitter der
  Sensitivitätsanalyse wirkt in beiden Fällen als Stärke 2α.
- **Revision des Sprachmodells festgeschrieben**: `SBERT_MODEL_REVISION` in `config.py`, der Commit
  `1110a243fdf4706b3f48f1d95db1a4f5529b4d41` von all-MiniLM-L6-v2 auf dem Hugging Face Hub
  (01.06.2026); `compute_embeddings` in `step01_topic_modeling.py` lädt das Modell in dieser
  Revision. Gegenüber der Vorgängerrevision `c9745ed1` (06.03.2025) ist nur die Modellkarte
  geändert, Gewichte, Konfiguration und Tokenizer sind gleich.
- `step06_cross_phase_transitions.py` (Schritt 6): Übergänge der dominanten Konfiguration über die
  gegenseitig besten Paare, als CSV und JSON nach `output_cross_phase/`.
- `run_phase_boundary_stability.py`: verschiebt die Phasengrenze über 2014 bis 2020 und vergleicht
  jede Aufteilung gegen einen unter denselben Einstellungen neu gerechneten Referenzschnitt
  (Supplement-Tabelle S6 und Abbildung S16); `make_figS16.py` zeichnet die Abbildung aus den
  Ausgabedateien, ohne hart eingetragene Zahlen.
- `pruefe_reproduzierbarkeit.py`: hält HDBSCAN und UMAP getrennt gegen die gespeicherten Ausgaben
  eines Laufs und zeigt so, in welchem Schritt ein Neulauf abweicht.
- `requirements.lock.txt`: die 64 Distributionen der Laufumgebung des berichteten Laufs
  (Python 3.12.7, macOS arm64), einschließlich factor_analyzer 0.5.1.
- `analyse_konfidenz.py` sowie `RELEASE_v2.3.md` und `RELEASE_v2.3.1.md`: Nachrechnung der drei
  Kippbedingungen zur Match-Konfidenz aus `topic_matches_full.csv` und die Release-Notizen der
  beiden Vorgängerversionen.
- `CITATION.cff`: Zitationsangaben (Titel, Autor mit ORCID, Lizenz, Version) für GitHub und Zenodo.

### Geändert

- `plot_migration_sankey` in `step04b_cross_phase_viz.py` durch eine Publikationsfassung ersetzt.
  Vorher: zwei Bänder je Klassenpaar (klar + schraffiert „knapp“), Deckkraft je Band nach
  Match-Cosine, quellseitige Stapelung nach Bandgröße. Bei 73 von 101 knappen Migrationen
  dominierte die Schraffur, das Cosine-Encoding ist auf der SBERT-Skala uninformativ, und die
  Stapelung erzeugte Kreuzungen direkt am Knoten. Jetzt: ein aggregiertes Band je Klassenpaar,
  Stapelung quellseitig nach Zielklasse und zielseitig nach Quellklasse (minimale Kreuzungen),
  einheitliche Deckkraft mit weißen Trennkanten, n an Knoten und an Bändern ab n = 3 (beide
  Enden), englische Beschriftung ohne eingebetteten Titel, zusätzlich Vektor-PDF
  (`migration_sankey.pdf`). Die klar/knapp-Zählung (Margin < 0.10) bleibt in stdout-Bericht und
  Rückgabewert erhalten. Matching und Zahlen unverändert; die Migrationsmatrix wurde unabhängig
  gegen `topic_matches_mutual.csv` und `signal_memberships.csv` verifiziert (Zeilensummen
  30/32/12/27, Spaltensummen 23/10/18/50, Diagonale 38/101).

- `.gitignore`: `figures_rp/` und `supplement_rp/` ergänzt, damit die generierten Abbildungs- und
  Supplement-Artefakte lokal bleiben; dazu alle Ausgabeordner über `output_*/*` und alle
  `*.npy`-Dateien. Einzige Ausnahme ist `output_phase_boundary/phase_boundary_stability.json`.
- `build_supplement.py`: Die Datendateien heißen jetzt wie im Supplement des Manuskripts,
  `indicator_correlations_phase1.csv` und `_phase2.csv`, `topic_dimension_scores.csv`,
  `topic_memberships.csv` und `topic_indicators.csv`, ohne die Vorsilben S1 bis S4; die S-Nummern
  bezeichnen im Supplement Tabellen und Abbildungen. Der Inhalt ist unverändert (byte-gleich
  gegen die Ausgabe der Vorgängerfassung geprüft).
- `paper_figures_rp.py`: FigA6 und FigA7 nehmen die Spaltenbreiten, FigA9 die Topiczahlen der
  Legende aus den Daten statt der fest eingetragenen 146 und 265. FigA9 wird auf 140 × 110 mm
  gebaut, damit die Achsenbeschriftung vollständig steht. In Abbildung 1 steht der Trend beim
  Wirkungspotenzial bei 3,5 statt 2,7, über der Skalenmitte und unter Emerging Concept.
- `pruefe_reproduzierbarkeit.py`: Optionen `--dir` (Ordner mit `model_results.pkl`) und `--out`;
  reproduzieren beide Stufen exakt, ist das Urteil jetzt neutral formuliert statt auf eine
  Abweichung des Stabilitätslaufs bezogen.
- Belegdateien auf den berichteten Lauf gezogen: `output_phase_boundary/phase_boundary_stability.json`,
  `reproduzierbarkeit_phase1.json`, `reproduzierbarkeit_phase2.json` und `topic_quality_results.json`.
- `README.md`: Zitation, Konfiguration, Installation und Versionierung auf v2.4.

### Behoben

- **DS3 (Review-Absenz, in der Thesis EP3) zählte keine Reviews.** `compute_review_absence` in
  `step02_indicators.py` verglich `Document Type` mit `"Review"`; die aufbereiteten KATI-Daten
  führen die Typen klein (`review`). Die Zählung war in allen Topics null und der Indikator damit
  eine reine Funktion der Topicgröße, 1 − α/(n_t + 2α). Der Vergleich ist jetzt unabhängig von der
  Schreibweise und erkennt mehrteilige Angaben (`Review; Early Access` im WoS-Export,
  `early access article|review` bei KATI). Im Analysekorpus stehen 418 (Phase 1) und 1.351
  (Phase 2) Reviews, davon 289 und 861 in Topics. Betroffen sind alle vorliegenden Ausgaben ab
  Schritt 2, auch die des Laufs vom 21.05.2026; der im Manuskript berichtete Lauf ist mit v2.4
  neu gerechnet.
- `clean_doctype` in `prepare_kati_data.py` übernahm den ersten Eintrag der KATI-Typenliste; bei
  `early access article|review` ging der Typ Review verloren (Phase 2: 35 Records der Lieferung,
  davon 10 im Analysekorpus). „early access article“ gilt jetzt als Status, nicht als Typ.
  Wirksam erst nach erneuter Aufbereitung mit `python prepare_kati_data.py --force`.
- `step03_efa_pca.py` läuft mit scikit-learn ab 1.8. factor_analyzer 0.5.1 ruft
  `check_array(force_all_finite=...)`; scikit-learn hat den Parameter in 1.6 umbenannt und in 1.8
  entfernt. Ein Aufsatz übersetzt das Schlüsselwort, wenn der alte Name fehlt. Muster, Phi und
  Kommunalitäten sind damit bitgleich mit scikit-learn 1.5 ohne Aufsatz. factor_analyzer stand in
  `requirements.txt`, fehlte aber in der Laufumgebung und in `requirements.lock.txt`.

## v2.3.1

Patch auf v2.3. Eine erneute Prüfung hat gezeigt, dass v2.3 die Abweichung dokumentiert, sie in
zwei Punkten aber selbst neu aufstellte. Dieser Patch schließt die Lücken und präzisiert drei
Formulierungen des v2.3-Eintrags (unten im v2.3-Abschnitt als „Präzisierung v2.3.1“ markiert).

### Behoben

- `run_all_phases.py` ruft `step01b` jetzt mit `--with-sbert` auf. Zuvor erzeugte der vollständige
  Orchestrator-Lauf weiterhin c-TF-IDF-Matches und legte sie neben die SBERT-basierte
  Sensitivitätsdatei aus `step05`, also exakt die Mischlage, die v2.3 als Ursache beschreibt.
- Die `topic_matches`-CSVs und `sensitivity_hybrid_alpha.csv` tragen eine neue Spalte
  `cosine_source` (`sbert_centroid` oder `ctfidf`). Die Provenienz steht damit in den Artefakten
  selbst statt nur in einer Textzeile des Diagnostikberichts, und Ausgaben der beiden Betriebsmodi
  bleiben auch nach dem Lauf unterscheidbar. Beide repo-internen Konsumenten
  (`step04b_cross_phase_viz.py`, `generate_ws_topic_tables.py`) greifen spaltenbasiert zu und sind
  von der zusätzlichen Spalte unberührt.
- Der Diagnostikbericht verwendet kein Konfidenz-Vokabular mehr: „Score-Schwelle (deskriptiv)“
  statt „Konfidenzschwelle“, „Matches unter Score-Schwelle (Review-Kandidaten)“ statt „Unsichere
  Matches“. Begründung im v2.3-Eintrag: Der Hybrid-Score misst Ähnlichkeit, nicht Korrektheit.
- Der Fallback-Hinweis bei angefordertem, aber nicht ladbarem SBERT ist von `[info]` auf
  `[WARNUNG]` angehoben und nennt die resultierende `cosine_source`.
- README: Die dort gelistete Konstante `HYBRID_ALPHA` existierte in `config.py` nicht (das
  Cosine-Gewicht liegt als `DEFAULT_ALPHA` in `step01b`); korrigiert. Neuer Abschnitt „Zwei
  Betriebsmodi des Cross-Phase-Matchings“ erklärt beide Modi und ihre Artefakt-Kennzeichnung.

### Bewusst nicht enthalten (wartet auf das Kick-off mit den Ko-Autoren)

Kanonischer Default bzw. Pflichtparameter für `use_sbert` (eine Frage der künftigen
Repo-Ausrichtung, ehrlich ein v2.4- oder v3.0-Schritt mit Ankündigung), die Frage, ob eine
Review-Triage-Liste je Match ins Paper gehört, die englische Paper-Terminologie sowie die
Umstellung der Visualisierungs-Konsumenten auf einen getrennten SBERT-Ausgabeordner.

## v2.3

### Behoben: Cross-Phase-Matching lief auf einer anderen Cosine-Quelle als dokumentiert

**Sachverhalt.** `step01b_cross_phase_matching.py` stellt die semantische Komponente des
Hybrid-Scores über das Opt-in-Flag `--with-sbert` ein. Ohne dieses Flag verwendet das Skript den
Kosinus der c-TF-IDF-Keyword-Vektoren statt des Kosinus der SBERT-Topic-Zentroide. Die
Sensitivitätsanalyse in `step05_sensitivity.py` ruft dieselbe Funktion über
`hybrid_alpha_sensitivity_cross_phase(..., use_sbert: bool = True)` auf und verließ sich auf diesen
Default. Derselbe Parameter hatte damit bei zwei Aufrufern zwei verschiedene Werte.

Die dem Thesis-Stand (Tag `v2.2`) zugrunde liegenden Läufe des Cross-Phase-Matchings wurden ohne
`--with-sbert` gestartet. Sie verwenden daher c-TF-IDF, während die zugehörige Methodendokumentation
die semantische Ähnlichkeit als Kosinus der SBERT-Zentroide definiert. Die Sensitivitätsanalyse folgt
der Definition, der Hauptlauf nicht.

*Präzisierung v2.3.1:* Die Masterarbeit ist an dieser Stelle intern uneinheitlich, nicht einseitig
falsch. Kapitel 3 (Gl. 3.1/3.2) definiert die semantische Ähnlichkeit über SBERT-Zentroide, der
Implementierungsanhang D beschreibt das Matching dagegen ausdrücklich „auf Basis der
c-TF-IDF-Repräsentationen“ und dokumentiert damit korrekt, was tatsächlich lief.

**Auswirkung.** Beide Varianten wurden auf identischer Datengrundlage nachgerechnet:

| Kenngröße | c-TF-IDF | SBERT-Zentroid |
|---|---|---|
| Mutual-Best-Paare | 99 | 101 |
| Schnittmenge beider Mengen | 82 | 82 |
| mean Hybrid (mutual) | 0,3624 | 0,6590 |
| stärkstes Paar | 0,758 | 0,852 |
| Best-Matches unter Schwelle 0,25 | 63 von 146 | 0 von 146 |
| Korrelation der beiden Score-Komponenten | +0,957 | +0,426 |

Die letzte Zeile ist der methodisch erhebliche Punkt: Unter c-TF-IDF messen semantische und
lexikalische Komponente des Hybrid-Scores nahezu dasselbe, weil beide auf denselben Top-15-Keywords
beruhen. Die Gewichtung der beiden Komponenten verliert damit ihre Bedeutung.

Nicht betroffen sind alle phasenintern berechneten Größen: Topic-Modelle, die 16 Indikatoren,
robust-z-Transformation, Memberships, EFA, externe Validierung, OAT-Sensitivität und
Zitations-Kohärenz. Diese Schritte greifen nicht auf das Cross-Phase-Matching zu.

**Änderungen.**

- `step01b_cross_phase_matching.py`: Der Diagnostikbericht unterscheidet nun drei Fälle statt zwei.
  Bisher lautete das Label in jedem Nicht-SBERT-Fall „c-TF-IDF (Fallback)“, unabhängig davon, ob
  SBERT angefordert und das Laden fehlgeschlagen war oder ob SBERT nie angefordert wurde. Genau diese
  fehlende Unterscheidung machte die Abweichung über mehrere Läufe hinweg unauffällig.
- `step01b_cross_phase_matching.py`: Läuft das Skript ohne SBERT, weist es auf stdout ausdrücklich
  darauf hin, dass die semantische Komponente nicht der Methodendefinition entspricht.
- `step05_sensitivity.py`: Der Aufruf setzt `use_sbert=True` explizit, statt sich auf den Default zu
  verlassen. Kommentar am Aufrufort erklärt, warum.
- `.gitignore`: Ergänzt um `output_cross_phase*/`, damit auch abweichend benannte Ausgabeordner
  ausgeschlossen bleiben. Zuvor griffen nur `*.csv` und `*.log`, sodass etwa
  `match_diagnostics.txt` aus einem solchen Ordner versehentlich eingecheckt werden konnte.

**Konfidenzschwelle: ersatzlos gestrichen statt neu kalibriert.** Die Schwelle von 0,25 war auf der
c-TF-IDF-Skala kalibriert, auf der 95 Prozent aller Topic-Paare einen Kosinus von exakt null tragen.
Sie auf der SBERT-Skala neu zu bestimmen setzt voraus, dass ein niedriger Score auf einen falschen
Match hindeutet. Das trifft nicht zu:

- Unter den zehn schwächsten Zeilenmaxima auf der SBERT-Skala stehen fachlich korrekte Zuordnungen,
  darunter P1#6 (berry phase) auf P2#9 (holonomic, nonadiabatic holonomic), P1#32 (hidden subgroup
  problem) auf P2#135 (quantum query, boolean functions) und P1#41 (entanglement concentration) auf
  P2#231 (entanglement witnesses). Ohne Fachurteil nachvollziehbar ist P1#103 (mutually unbiased,
  specker, kochen) auf P2#212 (contextuality, contextual, ks): „ks“ steht für Kochen-Specker.
- Der Margin, also der Abstand vom besten zum zweitbesten Treffer, liefert ebenfalls keinen Beleg
  für eine Trennung: Spearman gegen das Zeilenmaximum liegt bei 0,783, und die Wertebereiche der als
  richtig und als falsch beurteilten Paare überlappen vollständig. *Präzisierung v2.3.1:* Bei der
  geringen Zahl beurteilter Fälle ist das Fehlen eines Belegs die korrekte Lesart, nicht der Nachweis
  des Gegenteils.

*Präzisierung v2.3.1 zur Herkunft der Beurteilungen:* Die Richtig/Falsch-Einschätzungen der
schwächsten Matches stammen aus einer unverblindeten Einzeldurchsicht (KI-gestützt, n = 10) und sind
kein Ersatz für eine fachliche Doppelkodierung. Für die zentrale Aussage genügt bereits ein einzelner
belegbar korrekter Match am unteren Ende; der eindeutigste Fall (P1#103 „mutually unbiased, specker,
kochen“ auf P2#212 „contextuality, ks“, wobei „ks“ für Kochen-Specker steht) ist aus den
Schlüsselwörtern selbst ablesbar. Die Einzelbewertung von P1#24 (fullerene auf Dy/single-molecule
magnets) ist dagegen unsicher, da Dy-endohedrale Metallofullerene eine etablierte SMM-Forschungslinie
sind.

Der Hybrid-Score misst Ähnlichkeit, nicht Korrektheit. Ein Maß je Match, das Konfidenz behauptet,
ist deshalb nicht belegbar, unabhängig von seiner Berechnung. Die Diagnostik weist die Zahl unsicherer
Matches weiterhin aus, aber als deskriptive Angabe zur gewählten Schwelle, nicht als Gütemaß.

**Stattdessen: Auswertung auf der Zerlegung.** Die drei Cross-Phase-Signaturen sind in der
Methodendokumentation auf dem Wertepaar aus semantischer und lexikalischer Ähnlichkeit definiert,
nicht auf dem Hybrid-Score. Auf der c-TF-IDF-Skala ist die Concept-Drift-Zelle bei Terzilteilung
leer (0 von 99 Mutual-Paaren), auf der SBERT-Skala besetzt (4 von 101; bei Mediansplit 3 gegen 7).
Die Signaturschicht wird erst auf dem methodenkonformen Repräsentationsraum auswertbar.

**Hinweis zur Reproduzierbarkeit.** Tag `v2.2` bleibt unverändert der Stand, auf dem die Masterarbeit
beruht, einschließlich des dort verwendeten Aufrufs ohne `--with-sbert`. Wer die Zahlen der Arbeit
reproduzieren möchte, verwendet `v2.2` und startet `step01b` ohne das Flag. Wer methodenkonform zur
dokumentierten Definition rechnen möchte, verwendet `v2.3` mit `--with-sbert`.
