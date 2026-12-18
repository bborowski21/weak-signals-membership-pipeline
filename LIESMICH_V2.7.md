# Pipeline V2.7: Auswertung mit den 18 Indikatoren

Stand 17.12.2026, 21:20 Uhr. Dieser Ordner ist eine Kopie des Codes von V2.6 (115 Dateien, ohne Ausgaben und ohne Git-Verlauf). V2.6 bleibt unverändert. Seit dem 18.12. ist entschieden: Dieser Ordner wird Arbeitskopie des bestehenden Repos auf dem Zweig `v2.7`; `main` bleibt beim Stand von V2.6. In V2.7 wird die Auswertung ab Schritt 3 auf die 18 Indikatoren von V2.6 umgestellt. Umgestellt und geprüft sind sieben Stufen der Auswertung; Sensitivität, Phasengrenze und Citation-Topic-Profil stehen noch aus (siehe unten).

## Was sich gegenüber V2.6 ändert

- **Indikatorsatz:** `config.py` kennt nur noch die 18 Plätze (EO1 bis IP3) mit ihren Fassungen, den fünf Dimensionen, den vier Plätzen der Konfiguration Emergent (DS1, IP1, IP2, IP3) und dem erwarteten Muster der externen Validierung. Gelesen wird die Indikatormatrix über `indikatoren.py`.
- **Schritt 1 und Schritt 2 bleiben wie in V2.6.** Schritt 2 (`phasenschalter/schritt2_18.py`) rechnet die 18 Fassungen und die Zugehörigkeiten mit der Batterie von V2.6. Der synthetische Test bestätigt, dass die Änderung an `config.py` ihn nicht berührt.
- **Übergabe an die Auswertung:** `ergebnis18.py` legt je Phase `indicators_18.csv` in den Ergebnisordner (Topics mal 18 Plätze, fehlende Werte durch den Median der Phase ersetzt), dazu Dimensionswerte und Zugehörigkeiten aus Schritt 2.
- **Zugehörigkeiten in den Auswertungen:** `schicht18.py` enthält die Zugehörigkeitsschicht von V2.6, wörtlich aus `v26_entwicklung/entblinden.py`. Die Menge der gültigen Plätze einer Phase (Standardabweichung der Rohwerte über 0,01) wird an der unveränderten Matrix bestimmt und gilt für alle Varianten dieser Phase.
- **Beliebig viele Phasen:** Die umgestellten Skripte arbeiten mit den Phasen und Paaren der Phasentabelle statt mit festen zwei Phasen.
- **Phasen aus dem Korpus:** `phasenschalter/phasenwahl.py` bestimmt die Bruchpunkte im Publikationsverlauf eines Feldes und damit die Phasen (Stand 18.12.: Quantum Computing 2002, 2007 und 2017, PIC 2000). Beschreibung in `phasenschalter/LIESMICH.md`.
- **Namen der Konfigurationen:** überall Weak Signal, Emergent, Trend und Complement. Die Namen stehen an einer Stelle (`config.SIGNAL_NAMES`, `config.SIGNAL_SHORT`); Abbildungen, Tabellen und Berichte nehmen sie von dort. Die Spalten der internen Datendateien heißen weiter `m_ws`, `m_trend`, `m_ec` und `m_latent`; in den Datendateien des Supplements heißen die zweite und die vierte `m_emergent` und `m_complement` (Bens Entscheidung vom 17.12.). In der Topic Emergence Map bleibt LATENT der Name eines Quadranten der Karte.
- **Abbildungen des Manuskripts** (`paper_figures_rp.py`): Eine Abbildung, die scheitert, hält die übrigen nicht mehr auf; am Ende nennt das Skript die gescheiterten und endet mit Rückgabe 1. Die Skala der Detailradare (FigA8) bleibt fest wie im berichteten Lauf, solange die gezeigten Topics hineinpassen; sonst wird sie für beide Phasen gemeinsam erweitert. Hat eine Phase kein Topic mit Kipprisiko, entfällt in ihrem Feld von Fig5 die Zeile zur höchsten Margin.

## Stufen des Treibers

Aufruf im Pipelineordner: `python phasenschalter/felder_lauf.py --feld <Feld> --lauf <Laufkennung> [--nur <Stufen>]`

| Stufe | Inhalt | Stand |
|---|---|---|
| daten, einheiten, saat, schritt2 | Aufbereitung, Schritt 1, Abgleich der Phasen, Schritt 2 mit den 18 Fassungen | wie V2.6 |
| ergebnis | Ergebnisse von Schritt 2 in den Ergebnisordner jeder Phase | neu |
| efa | EFA und PCA je Phase | umgestellt, Gegenprobe bestanden |
| validierung | externe Validierung gegen RTW und CTW je Phase | umgestellt, Gegenprobe bestanden |
| abbildungen | Abbildungen je Phase | umgestellt, Gegenprobe bestanden |
| kreuz | Übergänge und Abbildungen je Paar benachbarter Phasen | umgestellt, Gegenprobe bestanden |
| robustheit | Perturbation, Nullmodelle, Klassenanteile, Standardisierungsvarianten | umgestellt, Gegenprobe bestanden |
| manuskript | Abbildungen des Manuskripts je Paar benachbarter Phasen, in `figures_rp_<Paar>` | umgestellt, Gegenprobe bestanden |
| supplement | Datendateien des Supplements, einmal je Feld über alle Phasen, in `supplement_rp` | umgestellt, Gegenprobe bestanden |

Scheitert in den Stufen ab `efa` ein Schritt, laufen die übrigen weiter; am Ende nennt der Treiber die gescheiterten Schritte. `--erneut` rechnet genannte Stufen der Auswertung noch einmal und überschreibt ihre Dateien. Die Stufe `manuskript` braucht die Stufen `efa`, `kreuz` und `robustheit`.

## Noch nicht umgestellt

- **Sensitivität:** `step05_sensitivity.py`, `step05b_artifacts.py`, `step05c_cross_phase_sensitivity.py`, `run_phase_sensitivity.py`. Die zehn Analysen hängen an Namen und Funktionen der 16 Indikatoren von v2.5.2 (etwa `review_absence`, `growth_rate`, `disciplinary_entropy`, `field_breadth`) und an den zwei Phasen des berichteten Laufs. Sieben der 16 sind unter den 18 geblieben (PE1 bis PE3, DS1, DS3, DI3, IP1); die Analyse zu alternativen Datenfeldern variiert zwei Indikatoren, die es nicht mehr gibt (`disciplinary_entropy`, `field_breadth`). Die Zuordnung jeder Analyse zu den 18 Plätzen steht mit Bens Entscheidungen vom 17.12. in `Publikation/Analysen/Pipeline_V2.7/Zuordnung_Sensitivitaet_18.md`: Die Parameter der Zugehörigkeiten und das Weglassen einzelner Indikatoren entfallen (das Multiversum von V2.6 ersetzt sie), die Zählung alternativer Phasengrenzen entfällt, die alternativen Datenfelder gehen auf EO2 und IP3 über; die übrigen Analysen bleiben. Der Kern des Umbaus ist gebaut und am Testmaterial geprüft (Stand 17.12., 21:35 Uhr): `phasenschalter/rechner18.py` rechnet die 18 Fassungen für eine beliebige Zuordnung der Dokumente, `step05_sensitivity.py` hat den Einstieg `analysen()`, Schritt 2 hat die Schalter `--sensitivitaet` und `--satzwerte-von` (Plan und Stand in `Publikation/Analysen/Pipeline_V2.7/Bauplan_Sensitivitaet_18.md`). Es fehlen noch die Stufe im Treiber, die Gegenprobe dieser Stufe und die synthetischen Tests. Die Varianten mit neuer Einheitenbildung (UMAP, HDBSCAN) rechnen nur in der Umgebung auf dem Mac; dort müssen für jede Variante alle 18 Fassungen neu aus den Dokumenten gerechnet werden (die Satzwerte für EO4 bleiben gleich).
- **Stabilität gegenüber der Phasengrenze:** `run_phase_boundary_stability.py`, dazu `make_figS16.py` (Abbildung S16 liest dessen Ergebnis). Beide hängen an den endgültigen Phasen der Felder.
- **Citation-Topic-Profil:** `run_step02c_phases.py`, `step02c_citation_topic_profile.py`. Der Schritt ist rein beschreibend und hängt nicht an den Indikatoren; er braucht die drei Spalten der Citation Topics (Macro, Meso, Micro). Die Lieferung vom 16.12. enthält sie nicht. Eine Stufe im Treiber gibt es dafür noch nicht.
- **Tabelle S3:** `make_table_s3.py` hängt nicht an den Indikatoren und trägt schon die neuen Namen. Das Skript ist auf zwei Phasen und auf die Bildunterschrift des Manuskripts zugeschnitten.
- **Ältere Skripte außerhalb des Ablaufs des berichteten Laufs** liegen unverändert im Unterordner `archiv_v25` (Bens Entscheidung vom 17.12.): `paper_figures.py`, `rerender_pub.py`, `render_efa_pub.py`, `rerender_loading_matrices.py`, `generate_ws_topic_tables.py` mit seiner Ausgabe `ws_topic_tables.tex`, `run_all.py`, `run_all_phases.py`, `run_wp1_rightedge.py`, `run_sensitivity_hparam.py`, `analyse_konfidenz.py`, `generate_synthetic_artifacts.py`. `step01c_tem_robustness.py` bleibt als Bibliothek der Sensitivität im Pipelineordner.

Die Skripte der Sensitivität, der Phasengrenze und des Archivs rechnen in V2.7 noch nicht richtig, weil `config.py` schon die 18 Plätze nennt. `step02_indicators.py` und `step02_memberships.py` bleiben als Bibliothek (sieben bestehende Indikatoren) und als Vergleich für die Gegenprobe.

## Prüfung

- **Gegenprobe** (`Publikation/Analysen/Pipeline_V2.7/gegenprobe.py`): Der unveränderte Code von V2.6 und der Code von V2.7, zurückgeschaltet auf die 16 Indikatoren und die Namen von v2.5.2, rechnen in derselben Umgebung auf Kopien der Eingaben des berichteten Laufs (`output_neulauf_v2.5`, Variante prior). Bestanden ist eine Stufe, wenn beide dieselben Dateien schreiben und jede Datei gleich ist: Daten Byte für Byte, Abbildungen Bildpunkt für Bildpunkt, PDFs bis auf den Zeitstempel. Ergebnisse liegen in `Publikation/Analysen/Pipeline_V2.7/Gegenprobe/`.
- **Letzter Lauf G-20261217-i** (Linux-Umgebung der Sitzung, Code-Stand nach Änderungsblatt 15): alle sieben Stufen bestanden, 184 Dateien, davon 155 Byte für Byte gleich und 29 PDFs gleich bis auf den Zeitstempel. Robustheit mit 1.000 Replikaten wie im berichteten Lauf.
- In den Stufen, die Zugehörigkeiten neu rechnen, setzt die Gegenprobe die Rechnung von v2.5.2 ein. Die Schicht von V2.6 summiert in anderer Reihenfolge und weicht in der 16. Stelle ab; `test_schicht18.py` misst diesen Abstand (höchstens 1e-12).
- Gegen die gespeicherten Ausgaben des berichteten Laufs sind Daten in der Linux-Umgebung bis auf Rundung gleich (EFA bis 4,6e-08). Die Abbildungen des Manuskripts weichen dort ab, weil andere Schriften geladen sind. Bytegleichheit ist nur in der Umgebung des berichteten Laufs auf dem Mac zu erwarten; dieser Lauf steht aus.
- **Tests:** `test_schicht18.py` im Pipelineordner, die übrigen in `phasenschalter/` (Aufrufe in `phasenschalter/LIESMICH.md`). Stand 17.12.: 257 Prüfungen, 0 Fehler. Seit dem 18.12. kommt `phasenschalter/test_phasenwahl.py` mit 172 Prüfungen dazu.
- **Änderungen:** Jede Änderung gegenüber V2.6 steht als Textersetzung mit Prüfsummen in `Publikation/Analysen/Pipeline_V2.7/Aenderungen/` (Blätter 01 bis 19; Blatt 15 ist das Verschieben ins Archiv, die Blätter 16 und 17 gehören zur Sensitivität, Blatt 18 bringt das Modul zur Phasenwahl, Blatt 19 ergänzt `.gitignore`).

## Offene Punkte für Ben

- Erwartetes Muster der externen Validierung je Platz bestätigen (RTW: EO2 konvergent; DI3, DI1, DS1 diskriminant. CTW: IP3 konvergent; DI3, DI1, DS1 diskriminant; EO4 und EO5 ohne Erwartung).
- FigS1 nennt jetzt „Eighteen indicators“. Die Vermerke „embeddings, for EO3 only“ und „reduced space, for PE2 only“ stammen aus der Fassung mit 16 Indikatoren; ob sie für die 18 Fassungen stimmen, ist zu prüfen.
- Einige Abbildungen des Manuskripts tragen feste Achsen, die am berichteten Lauf gewählt sind (etwa die Hochachse von Fig5 bis 0,8). Bei neuen Feldern sind sie am Ergebnis zu prüfen.
- Titel der Abbildungen aus den älteren Skripten enthalten Geviertstriche. Sie sind unverändert, damit die Gegenprobe bildgleich bleibt.
- Im Nullmodell „block“ ist der p-Wert zur Korrelation innerhalb der Dimensionen (`p_within_dim_r`) nicht deutbar: Das Modell erhält diese Korrelation, der Vergleich hängt an der letzten Stelle der Gleitkommazahl.
