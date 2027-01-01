# Phasenschalter (Fahrplan Rang 8, Stufe 1) und Schritt 2 mit den 18 Fassungen, Stand 01.01.2027

Feld und Phase sind Einträge der Tabelle `phasen.json` statt zweier fest eingebauter Phasen. Mit dem Eintrag `quantum_bisher` läuft alles wie im berichteten Lauf v2.5.2 und in V2.6. Seit dem 22.12. stehen die Felder `quantum` und `pic` der Lieferung vom Dezember 2026 in der Tabelle, mit den Phasen aus `phasenwahl.py` (Lauf H-20261222). Der Eintrag `pic_ohne_gemeinsame` ist die Kontrollrechnung K-20261222: PIC ohne die Publikationen, die auch bei Quantum Computing stehen. Die Einträge `quantum_frueher`, `quantum_spaeter`, `pic_frueher` und `pic_spaeter` gehören zum Lauf G-20261223: dieselben Daten wie `quantum` und `pic`, alle Phasengrenzen ein Jahr früher oder später; den Vergleich rechnet `grenzverschiebung.py` im Pipelineordner. Bauplan: `Publikation/Analysen/Phasenschalter/Bauplan_Phasenschalter.md`.

## Seit V2.8 (01.01.2027)

- **Regel des Etiketts:** `config.LABEL_RULE` legt fest, welche Indikatoren in die Zugehörigkeiten eingehen („2.8“: zwölf, ohne Offenheit und IP3; „2.7“: alle achtzehn wie in V2.7). Schritt 2 und die Sensitivität rechnen das Etikett über `schicht18.py` im Pipelineordner und nicht mehr über `v26_entwicklung/entblinden.py`. Die Regel steht in `schritt2_18_ergebnis.json` (`etikett`) und im Stand des Schritts. Der Treiber weist Ergebnisse zurück, die nach einer anderen Regel gerechnet sind; Ergebnisse ohne Angabe zählen als Regel 2.7.
- **`felder_lauf.py --satzwerte-von <Lauf>`** (Stufe `schritt2`): übernimmt die Satzwerte von EO4 aus einem abgeschlossenen Lauf desselben Feldes, statt das Sprachmodell noch einmal zu rechnen.
- **Gemeinsame Clusterungen:** `wiederkehr` und `uebergaenge` rechnen jeden Startwert nur einmal, wenn beide genannt sind. Je Clusterung bleiben `sensitivitaet/clusterungen/werte_<Startwert>.csv` (Zahl der Publikationen, achtzehn Indikatorwerte, Zugehörigkeiten, Margin, Etikett je Topic) und `zuordnung_<Startwert>.npz` (Topic je Publikation in der Folge der Phasendatei). So lässt sich ein anderes Etikett ohne neuen Lauf zählen.

## Dateien in diesem Ordner

- `phasen.json`, `phasen.py`: Tabelle und Lader. Der Lader prüft beim Laden: Phasen 1, 2, ... ohne Lücke, Jahre lückenlos und ohne Überschneidung, Dateien und Ordner eindeutig, Paare genau die benachbarten, DS2 A3 und IP2 A5 im Fenster ihrer Phase.
- `felder_lauf.py`: Treiber der Pipeline je Feld und Phase nach dem Muster von `berichteter_lauf/neulauf_voll.py`. Stufen: Aufbereitung, Schritt 1, Abgleich benachbarter Phasen, Referenzüberlappung, Topic-Qualität, Reproduzierbarkeit, Übernahme und Schritt 2. Schritt 2 rechnet seit dem 4.12. mit den 18 Fassungen über `schritt2_18.py`; der Schritt 2 von v2.5.2 (`run_phase_indicators`, 16 Indikatoren) entfällt. Das Ziel liegt nie in den Ordnern des berichteten Laufs oder von V2.6.
- `schritt2_18.py`: Schritt 2 mit den 18 Fassungen von V2.6 je Feld und Phase (Bauplan 18 Indikatoren): EO4-Modelllauf, die sieben bestehenden Indikatoren, die zehn Kandidaten, EO4 R3B, Zugehörigkeiten in Grundfassung und Multiversum. Gerechnet werden nur die 18. Ausgaben je Phase: `indicators_18.csv`, `dimension_scores.csv`, `signal_memberships.csv`, `zugehoerigkeiten.csv`, `multiversum_dominant.csv`, `multiversum_varianten.csv`, `schritt2_18_ergebnis.json`. Mit `--sensitivitaet` rechnet ein weiterer Teil je Phase die Sensitivität (Abschnitt „Sensitivität mit den 18 Fassungen“).
- `rechner18.py`: Rechner der Sensitivität (18.12.2026). Rechnet im Modus rechnung die 18 Fassungen und die Zugehörigkeiten für eine beliebige Zuordnung der Dokumente, mit den Bausteinen aus `schritt2_18.py`; ein Selbsttest prüft vorher, dass er mit der Zuordnung des Laufs die Ausgaben des Teils `rechnen` wiedergibt.
- `t2_schritt2.py`: T2 zu `schritt2_18.py` auf `quantum_bisher`: neuer Rechenweg gegen die V2.6-Batterie am selben Tag.
- `eingangspruefung.py`: Eingangsprüfung einer KATI-Lieferung (Fahrplan Rang 10), nur Aufbau und Umfang, vor Teil 2b und Nachtrag 1.
- `uebernahme.py`: legt eine KATI-Lieferung im Aufbau vom 17.12. unter den Namen ab, die die Aufbereitung liest, schließt nach Regeln Publikationen aus (Proceedings und Bücher, spätere Jahre, doppelte Jahre, auf Wunsch die Publikationen eines anderen Feldes) und schreibt einen Beleg mit Prüfsummen. Seit dem 22.12.2026 im Repo; entstanden am 17.12. in `Publikation/Analysen/Feldvergleich_PIC/Uebernahme_Lieferung_17_12/`.
- `beispiel.py`, `test_kette.py` (seit dem 28.12.2026): zwei erfundene Felder mit vier Phasen und mit einer Phase; der Test rechnet daran die ganze Kette vom Export bis zu den Datendateien des Supplements, mit Platzhaltern für die Sprachmodelle.
- `eingebaute_fehler.py` (seit dem 28.12.2026): baut einzeln 31 Fehler in `phasenwahl.py` und `step05_sensitivity.py` ein und zählt, wie viele die Tests bemerken.
- `pruefung/`: zwei Prüfungen der Phasenwahl an erfundenen Reihen. `simulation.py` zählt, wie oft das Verfahren die wahre Zahl der Bruchpunkte trifft; `eigenpruefung.py` prüft, ob es die Bruchpunkte eines Ergebnisses wiederfindet. Daneben liegt `phase_v26.py`, der Phasenschalter im Stand von V2.6; zwei Tests vergleichen die heutige Fassung mit ihm.
- `phasenwahl.py`: bestimmt Bruchpunkte und Phasen eines Feldes aus dem Publikationsverlauf des Korpus (Fassung 1.2 vom 23.12.2026). Siehe Abschnitt „Phasenwahl aus dem Publikationsverlauf“.
- `wiedergabe.py`: Wiedergabe der eingefrorenen V2.6-Zugehörigkeiten über den Schalter (T2).
- `alter_lauf.py`: rechnet für T2 Schritt 1 bis 2 mit dem unveränderten alten Treiber `berichteter_lauf/neulauf_voll.py` in einen neuen Ordner, in drei Aufrufen, vor jedem Aufruf die Eingaben im Zugriffsprotokoll, danach Prüfung der Meldung seines Wächters.
- `gegentest.py`: rechnet die V2.6-Batterie am selben Tag einmal über den neuen Schalter (Wiedergabe) und einmal über den alten Schalter in einer Schattenkopie und vergleicht bytegenau. So trennt er den Schalter von der Umgebung.
- `test_phasenschalter.py`, `test_wiedergabe.py`, `test_felder_lauf.py`, `test_treiber_stand.py`, `test_gegentest.py`, `test_schritt2_18.py`, `test_eingangspruefung.py`, `test_uebernahme.py`, `test_phasenwahl.py`: synthetische Tests (T1). Sie lesen keine Projektdaten und schreiben nur in temporäre Ordner. `test_schritt2_18.py` rechnet ein synthetisches Feld einmal mit der V2.6-Batterie und einmal mit `schritt2_18.py` und vergleicht wie im T2.

## Geändert außerhalb dieses Ordners

Die Originale liegen in `Publikation/Analysen/Phasenschalter/Originale/`.

- `v26_entwicklung/phase.py`: Felder aus der Tabelle (`V26_FELD`), dazu die Modi `wiedergabe`, `test` und `rechnung`. Der Modus `rechnung` gehört zu `schritt2_18.py`: Eingaben aus der Basis (`V26_BASIS`, sonst `wurzel` der Tabelle), Ausgaben unter `V26_AUSGABE` oder `<Basis>/<variante>/v26/<Laufkennung>/`, Einstellungen wie in der Bestätigung (ohne Rarefaktion, K7 und Prüfblatt), DS3 nach der Variante des Feldes. Für Felder mit eingefrorenen Ausgaben ist `V26_AUSGABE` Pflicht; deren Ordner, die Wiedergabe, die Skriptordner und die Eingaben der Phasen sind als Ausgabe verboten. Ohne `V26_FELD` verhält sich der Schalter wie bisher (T1, Teil A).
- `step02b_run_with_kati.py`, `pruefe_reproduzierbarkeit.py`: `--phase` ab 3, dann nur mit ausdrücklichen Pfaden. Für die Phasen 1 und 2 bleibt alles gleich.

## T1, synthetisch

```
python3 -I -B phasenschalter/test_phasenschalter.py
python3 -I -B phasenschalter/test_wiedergabe.py
python3 -I -B phasenschalter/test_felder_lauf.py
python3 -I -B phasenschalter/test_treiber_stand.py
python3 -I -B phasenschalter/test_gegentest.py
python3 -I -B phasenschalter/test_schritt2_18.py
python3 -I -B phasenschalter/test_eingangspruefung.py
python3 -I -B phasenschalter/test_uebernahme.py
python3 -I -B phasenschalter/test_phasenwahl.py
python3 -I -B test_schicht18.py
python3 -I -B test_sensitivitaet.py
python3 -I -B test_efa_schwelle.py
python3 -I -B test_monte_carlo_baender.py
python3 -I -B test_grenzverschiebung.py
python3 -I -B test_referenzen.py
python3 -I -B test_aufbereitung.py
python3 -I -B test_datendateien.py
python3 -I -B test_nullmodell_p.py
python3 -I -B test_externe_validierung.py
python3 -I -B test_uebergaenge.py
python3 -B phasenschalter/test_kette.py            # ganze Kette an erfundenen Feldern, mit --voll samt Sensitivitaet
python3 -I -B phasenschalter/eingebaute_fehler.py  # rund eine Viertelstunde mit --parallel 2
python3 -I -B auswertungen/test_kontrolle.py .
python3 -I -B auswertungen/test_zerlege_nullmodell.py --wurzel . --reps 300
```

## Wann ein Schritt neu rechnet (22.12.2026)

Zu jedem Schritt steht in `felder_lauf_herkunft.json` sein Stand: Argumente, Einstellungen, die Angaben der Phasentabelle und die Prüfsummen seiner Eingaben, dazu Laufkennung, Codestand und Commit. Ein späterer Aufruf vergleicht den Stand und entscheidet:

| Was sich geändert hat | Was der Treiber tut |
|---|---|
| nichts | überspringt den Schritt („schon erledigt“) |
| Phasen, Dateinamen oder Lieferung (Aufbereitung, Teilung, Bereinigung, Einheitenbildung) | hält an. Daten und Einheiten entstehen in einem Ordner nur einmal; für neue Phasen eine neue `wurzel` in die Tabelle eintragen oder `--ziel` angeben |
| Referenzliste | rechnet E.3 neu, danach die Abbildungen, die sie nutzen (4b, A.2) |
| Angaben für Schritt 2 (`neu_ab`, `kohorte_ab`, `jahre_feld`, Rechenregeln) | hält an; Schritt 2 braucht eine neue Laufkennung |
| Eingaben oder Angaben eines Schritts der Auswertung | rechnet diesen Schritt neu |
| nur der Code | überspringt und nennt am Ende die Schritte mit früherem Codestand; unter einer neuen Laufkennung rechnet die Auswertung neu |
| letzter Versuch gescheitert oder abgebrochen | rechnet neu, auch wenn ein früherer Versuch gelungen war |

- **Neue Referenzen:** Die neue Datei an die Stelle der alten legen und denselben Aufruf wiederholen.
- **Einzelne Schritte wiederholen:** `--nur einheiten,saat --erneut --schritte E.3` oder `--nur robustheit --erneut --schritte R.2`. In der Stufe `einheiten` gehen nur E.2 bis E.5.
- **Vor der Auswertung** prüft der Treiber, ob die Ergebnisse von Schritt 2 im Ergebnisordner zu Einheiten, Daten und Tabelle gehören. In der Stufe `saat` vergleicht er die Folge der Kennungen in der rohen Phasendatei mit der Topic-Zuordnung.
- **Rechenregeln** gehören zum Stand der Schritte, die sie betreffen (`REGEL_NUR` in `felder_lauf.py`). Ist die Sensitivität nach anderen Regeln gerechnet als jetzt verlangt, übernimmt der Treiber sie nicht und verlangt `--sens-lauf <neue Laufkennung>`.
- **Am Ende** stehen Hinweise: veraltete Schritte, ausgefallene Indikatoren mit Grund, Phasen ohne Faktorenanalyse mit KMO, Publikationen außerhalb der Phasen je Jahr, Lücken der Lieferung und der Referenzliste.
- **Vergleich zweier Läufe** (`--vergleich --gegen`): nicht bestanden, wenn keine Datei verglichen wurde oder einer der Läufe einen gescheiterten Schritt hat. Ein Feld ohne berichteten Lauf braucht `--gegen`.
- Ordner aus der Zeit davor haben keinen vermerkten Stand. Der Treiber sagt es und rechnet dort nichts von selbst neu.

## Rechenregeln und Angaben für neue Felder (22.12.2026)

`regeln` in der Phasentabelle wählt zwischen den Regeln des berichteten Laufs (`berichtet`) und denen für neue Felder (`2026-12`). Ohne Angabe gilt `berichtet` für Felder mit eingefrorenen Ausgaben (`quantum_bisher`) und für synthetische, sonst `2026-12`. Die Werte stehen in `phasen.NEUE_RECHENREGELN`, die Voreinstellungen des berichteten Laufs in `config.py`.

| Regel | berichteter Lauf | neue Felder |
|---|---|---|
| Referenzkohärenz, Basislinie | 200 Paare aus 500 Dokumenten | 200.000 verschiedene Paare aller Dokumente mit Referenzen, mit Standardfehler |
| Referenzkohärenz je Topic | höchstens 200 Paare | alle Paare, ab 20.000 eine Stichprobe |
| Topic ohne Referenzen | 0 | fehlender Wert |
| Begriffe der Topic-Güte | mit Füllwörtern | ohne, wie in Schritt 1 |
| DI3 ohne Länderdatei | aus den Adressen | kein Wert |
| Gleiche Gewichte bei den Begriffen | Sortierverfahren | nach dem Alphabet |
| Die Wörter „null“ und „nan“ im Abgleich der Phasen | fallen weg | bleiben Begriffe |
| DS1 (mittleres Erscheinungsjahr eines Topics) | an der Spanne des Feldes | an der Spanne der Phase |
| Faktorenanalyse | in jeder Phase | Faktoren und Ladungen ab einem KMO von 0,6, darunter nur KMO und Bartlett-Test |
| IP2 und DI4 in der Sensitivität | Zählung der jüngsten Publikationen | dazu beide Indikatoren ohne die Publikationen des laufenden Jahres |
| Mindestgröße der Topics in der Sensitivität | 5, 10, 15, 20 | 30, 40, 50 (unter 25 entsteht kein Topic) |
| Vergleich der Zuordnungen in der Sensitivität | ARI und V-Maß über alle Publikationen | dazu ARI nur über Publikationen mit Topic in beiden Zuordnungen, deren Anteil, wiedergefundene Topics; die Einstellung des Laufs ist als Kontrolle gekennzeichnet |
| p-Werte der Nullmodelle (seit dem 23.12.) | Anteil der Replikate, kann 0 sein | (1 + Zahl) / (1 + Replikate); Klassenanteile als ganze Topic-Zahlen, Zahl der Tests, p nach Holm |
| Urteil der externen Validierung (seit dem 23.12.) | nach den Schwellen in jeder Phase | „not computable“ ohne Korrelation an einem erwarteten Platz, „not determinable“ unter 80 Topics; Intervalle der Korrelationen aus einem Bootstrap über Topics |
| Übergänge gegen den Zufall (seit dem 23.12.) | keine Angabe | eigene Datei je Paar: erwartete Paare bei zufälligen Ähnlichkeiten, gleiche Konfiguration bei zufälliger Paarung |
| Aufbereitung | fehlende Zusatzdatei gibt eine leere Spalte | hält an, wenn eine Zusatzdatei fehlt oder unter 20 Prozent der Publikationen trifft; Zitationszahlen ohne Tausendertrennzeichen; Publikationen nach UID geordnet |

Angaben, die der Lader oder die Stufe `daten` für ein neues Feld prüft:

- `wurzel` beginnt mit `output_`. Nur solche Ordner schließt `.gitignore` ganz aus.
- `phasen[].v26.neu_ab` ist das erste Jahr der Phase plus drei. Eine andere Wahl braucht einen Grund in `v26.grund`.
- `phasen[].publikationen` (freiwillig): erwartete Zahl der Publikationen mit Abstract. Weicht die Teilung ab, hält der Treiber an.
- `jahre_feld` nennt das erste und das letzte Jahr der Dokumente in den Phasen. Eine andere Wahl braucht einen Grund in `jahre_feld.grund`. Beginnt die Auswertung später als die Lieferung (Quantum und PIC ab 1991), beginnt auch die erste Phase dort; die früheren Publikationen gehen in keine Rechnung ein.
- `kati.erlaubte_luecken` (freiwillig): Zusatzdateien, die fehlen dürfen; ohne Angabe nur `citation_topics`.
- `kati.beleg` (freiwillig, empfohlen): Beleg von `uebernahme.py`, Pfad unter dem Ordner von `--kati`. Der Treiber prüft, ob die Dateien noch die der Übernahme sind, und trägt deren Regeln in die Herkunft ein.

## Übernahme einer Lieferung (22.12.2026)

```
$PY -I -B phasenschalter/uebernahme.py plan --lieferung "<Ordner>" --praefix QC --tag quantum --ziel "../../Data Kati/<Ordner des Feldes>"
$PY -I -B phasenschalter/uebernahme.py lauf --lieferung "<Ordner>" --praefix QC --tag quantum --ziel "../../Data Kati/<Ordner des Feldes>" --feld quantum --lauf <Laufkennung> --beleg "../../Data Kati/<Ordner des Feldes>/beleg.json" --klasse zeitschrift --jahr-bis 2026 --zwei-jahre frueheres --laender "<Datei>" --referenzen "<Datei>" ["<weitere Datei>"]
```

`plan` öffnet keine Datei. `lauf` überschreibt nichts und schreibt nie in den Lieferordner. Endet eine Datei knapp vor oder auf 1.048.576 Zeilen, meldet das Skript, dass sie vermutlich abgeschnitten ist.

`--ohne-basis "<Basisdatei eines anderen Feldes>"` lässt zusätzlich die Publikationen weg, deren Kennung auch dort steht. Die Datei ist die schon übernommene Basis (`QC_<Tag>_01.csv`), damit für beide Felder dieselben Regeln gelten. Der Beleg nennt Datei, Prüfsumme und Zahl der entfallenen Publikationen. Gebraucht wird das für die Kontrollrechnung ohne gemeinsame Publikationen (Vorabfestlegung, Abschnitt 3; Feld `pic_ohne_gemeinsame`).

## T2, Wiedergabe am alten Material (Pipeline-Umgebung auf dem Mac)

Jede Laufkennung steht vor der Rechnung im V2.6-Protokoll. Im Pipelineordner, nacheinander (hier der zweite Durchgang W-20261204-2; der erste, W-20261204, steht mit Ergebnis im V2.6-Protokoll):

```
PY=../sbert_pipeline/.venv/bin/python
caffeinate -i $PY -I -B phasenschalter/wiedergabe.py alles --lauf W-20261204-2
caffeinate -i $PY -I -B phasenschalter/alter_lauf.py --lauf W-20261204-2 --kati "../../Data Kati" --ziel output_alt_W-20261204-2
caffeinate -i $PY -I -B phasenschalter/felder_lauf.py --feld quantum_bisher --lauf W-20261204-2 --kati "../../Data Kati" --ziel output_felder_W-20261204-2 --ohne-schwer
$PY -I -B phasenschalter/felder_lauf.py --feld quantum_bisher --lauf W-20261204-2 --ziel output_felder_W-20261204-2 --vergleich --gegen output_alt_W-20261204-2
$PY -I -B phasenschalter/felder_lauf.py --feld quantum_bisher --lauf W-20261204-2 --ziel output_felder_W-20261204-2 --vergleich --gegen output_felder_W-20261204
```

- `wiedergabe.py` rechnet je Phase Referenzen, Kandidaten, EO4 und Zugehörigkeiten und vergleicht `zugehoerigkeiten.csv`, `multiversum_dominant.csv` und `multiversum_varianten.csv` mit den eingefrorenen Dateien vom Oktober („WIEDERGABE BESTANDEN“ bei Bytegleichheit).
- `alter_lauf.py` rechnet Aufbereitung, Einheiten, Übernahme und Schritt 2 mit dem alten Treiber, `felder_lauf.py` dasselbe mit dem neuen. Beide ohne die Reproduzierbarkeitsprüfung und nur mit der Variante prior. Der alte Treiber wird aus seiner unveränderten Datei geladen; ausgelassen wird nur seine Zuordnung zu den Topics des Laufs v2.5, weil dessen Einheiten im Pipelineordner V2.6 nicht liegen.
- Der erste Vergleich ist der entscheidende: neuer gegen alten Treiber am selben Tag. Er meldet „VERGLEICH BESTANDEN“, wenn jede Datei, die beide Läufe schreiben, bytegleich ist und außer den Aufzeichnungen der Treiber keine Datei nur in einem Lauf vorkommt. Der zweite vergleicht zwei Läufe des neuen Treibers und zeigt, ob Schritt 1 in dieser Umgebung von Lauf zu Lauf gleich rechnet. Beide Vergleiche zeigen zusätzlich den Abstand zu `output_neulauf_v2.5`. Ergebnisse in `vergleich_gegen_<Ordner>.json` und `vergleich_berichteter_lauf.json`, bei Abweichung mit Kennzahlen ohne Inhalte.
- Die Befehle laufen nacheinander. Der Wächter des alten Treibers prüft, dass sich außerhalb seines Ziels nichts ändert; ein zweiter Lauf zur selben Zeit würde ihn auslösen.

## Gegentest (vor dem Commit von Stufe 1)

```
caffeinate -i $PY -I -B phasenschalter/gegentest.py --lauf W-20261204-G --original "<Publikation>/Analysen/Phasenschalter/Originale/v26_entwicklung/phase.py"
```

Bestanden, wenn je Phase die drei Referenzen der Batterie und die drei Dateien der Zugehörigkeiten aus beiden Schaltern bytegleich sind und die eingefrorenen Ordner danach unverändert. Er meldet dann „GEGENTEST BESTANDEN“. Ergebnis in `output_gegentest_<Laufkennung>/gegentest_ergebnis.json`.

Jeder Lesezugriff von Wiedergabe und Treibern auf Eingaben (KATI-Exporte, Phasendateien, eingefrorene Ausgaben, Ausgaben des berichteten Laufs) steht vorher mit Laufkennung und Feld im Zugriffsprotokoll der explorativen Auswertungen. Das Register der Bestätigung bleibt unberührt.

## Schritt 2 mit den 18 Fassungen

Für ein neues Feld läuft Schritt 2 als Stufe `schritt2` von `felder_lauf.py` (dieselbe Laufkennung, das Ziel als Basis). Einzeln, etwa nach einem Abbruch (setzt beim fehlenden Teil fort):

```
caffeinate -i $PY -I -B phasenschalter/schritt2_18.py alles --feld <Feld> --lauf <Laufkennung> --basis <Ziel von felder_lauf>
$PY -I -B phasenschalter/schritt2_18.py plan --feld <Feld> --lauf <Laufkennung> --basis <Ziel von felder_lauf>
```

Teile je Phase: `satzwerte` (EO4-Modelllauf mit `zertifiziertheit_mac.py`), `cache`, `vermerke`, `rechnen`, mit `--sensitivitaet` dazu `sensitivitaet`. Vor dem ersten Modelllauf eines Feldes schätzt eine Probe die Rechenzeit (eigene Laufkennung): `schritt2_18.py satzprobe --feld <Feld> --lauf <Laufkennung> --basis <Ziel> --abstracts 300`. Lesezugriffe stehen wie in der Wiedergabe im Zugriffsprotokoll der explorativen Auswertungen.

`indicators_18.csv` enthält die 18 Rohwerte so, wie V2.6 sie für die Zugehörigkeiten aus den Zwischendateien liest. Wer daraus nachrechnet, liest mit `float_precision="round_trip"`, sonst können sich die Werte in der letzten Stelle verschieben.

## T2 zum Schritt 2 mit den 18 Fassungen

```
caffeinate -i $PY -I -B phasenschalter/t2_schritt2.py --lauf R-<Datum>-T2 --satzprobe 300
```

Rechnet am selben Tag die Wiedergabe der V2.6-Batterie (`W-<Datum>-T2`) und den neuen Rechenweg auf `quantum_bisher` (Eingaben des berichteten Laufs, Satzwerte des eingefrorenen Modelllaufs) und vergleicht je Phase: Werte der sieben bestehenden Indikatoren, der zehn Kandidaten und von EO4 A1B und A2B (Text jeder Zelle gleich), `indicators_18.csv`, `zugehoerigkeiten.csv` (ohne die Spalten zum Wechsel gegenüber v2.5) und das Multiversum (bytegleich), dazu die eingefrorenen Ordner unverändert. Meldet „T2 SCHRITT 2 BESTANDEN“. Die Satzprobe ist nur Information: Rechenzeit des Modells und Abweichung der heutigen Satzwerte von denen vom Oktober. Ergebnis in `output_t2_schritt2_<Laufkennung>/t2_ergebnis.json`.

## Eingangsprüfung einer Lieferung (Rang 10)

Prüft nur Aufbau und Umfang: Dateien, Spalten, Zählungen, Jahre, Referenzen, Edition und Zeitstempel. Ausgegeben werden nur Zahlen, Spalten- und Dateinamen und Dokumenttypen, keine Titel, Abstracts oder UIDs. Jeder Lesezugriff steht vorher mit Laufkennung im Zugriffsprotokoll; die Laufkennung steht vorher im V2.6-Protokoll. In den Lieferordner schreibt die Prüfung nie.

```
$PY -I -B phasenschalter/test_eingangspruefung.py
$PY -I -B phasenschalter/eingangspruefung.py --lieferung "<Ordner der Lieferung>" --feld pic --lauf E-<Datum> --plan
$PY -I -B phasenschalter/eingangspruefung.py --lieferung "<Ordner der Lieferung>" --feld pic --lauf E-<Datum> --fenster <von> <bis>
$PY -I -B phasenschalter/eingangspruefung.py --lieferung "<Ordner der Lieferung>" --feld quantum --lauf E-<Datum> --fenster <von> <bis> --vergleich "../../Data Kati/Phase 1 2000-2015" --vergleich "../../Data Kati/Phase 2 2016-2025"
```

`--plan` öffnet keine Datei; es zeigt nur, welche Dateien erkannt sind. Erwartet werden je Export die zehn Dateien der Lieferung vom Mai 2026 (`<Präfix>_<Tag>_01.csv` und neun Zusatzdateien). Ergebnis in `output_eingang_<Laufkennung>/eingang_<Feld>.json` und `.md`; die letzte Zeile meldet „AUFBAU VOLLSTAENDIG“ oder „AUFBAU UNVOLLSTAENDIG“ (gesperrt durch fehlende Dateien, fehlende Spalten, unlesbare Dateien, eine Datei knapp an der Grenze von 1.048.576 Zeilen und Jahre, in denen die Referenzen weit seltener sind als in den übrigen). Werte aus Spalten zur Edition nennt die Prüfung nur, wenn sie bekannte Editionen des Web of Science sind. `--vergleich` zählt die UIDs gegen eine frühere Lieferung, gesamt und je Jahr; `--soll <JSON>` vergleicht mit erwarteten Zahlen, wenn die Lieferung welche nennt (`{"gesamt": n, "je_jahr": {"2020": n}}`). Beginnen die Dateien nicht mit `QC_`, braucht `prepare_kati_data.py` den Präfix aus der Phasentabelle (Befund „Praefix“).

## Phasenwahl aus dem Publikationsverlauf (18.12.2026)

`phasenwahl.py` zählt die Publikationen je Jahr im Korpus eines Feldes, bestimmt die Bruchpunkte im Wachstum und gibt die Phasen als Tabelle und als Abbildung aus. Verfahren, Prüfungen und Quellen stehen in `Publikation/Analysen/Phasenwahl/Phasenwahl_Modul_17_12.md`, der Stand nach Bens Entscheidungen in `Phasenwahl_Stand_18_12.md` im selben Ordner.

- Modell: stückweise linearer Verlauf auf der log-Skala für Zählwerte, Bruchpunkte an ganzen Jahren. Die Zahl der Bruchpunkte folgt aus einer Reihe von Tests mit 5 Prozent Irrtumswahrscheinlichkeit, ohne gesetzte Höchstzahl und ohne inhaltliche Mindestlänge.
- Beginn der Reihe: das erste Jahr, ab dem die Mehrheit der Publikationen ein Abstract hat (in beiden Feldern 1991).
- Letztes Jahr: Alle Jahre des Korpus gehen in die Anpassung ein (Bens Entscheidung vom 18.12.). Die Prüfung des letzten Jahres wird nur berichtet.
- Das Bruchjahr zählt zur früheren Phase.

```
$PY -I -B phasenschalter/test_phasenwahl.py
$PY -I -B phasenschalter/phasenwahl.py zaehle --korpus "<Korpusdatei des Feldes>" --jahr-spalte year --abstract-spalte abstract --typ-spalte docTypeList --feld <Feld> --aus <jahreswerte.json> --protokoll output_v26_explorativ/zugriffsprotokoll.jsonl --lauf P-<Datum> --relativ-zu .
$PY -I -B phasenschalter/phasenwahl.py waehle --jahreswerte <jahreswerte.json> --ordner <Ausgabeordner> --feld <Feld> --name "<Name des Feldes>"
$PY -I -B phasenschalter/phasenwahl.py eiche --ergebnis <phasenwahl_Feld.json> --ordner <neuer Ordner>
```

Seit Fassung 1.2 (23.12.) eicht `eiche` die Intervalle der Wachstumsraten eines Ergebnisses (Prüfbericht Nr. 33): Bei rund 36 Jahreswerten enthalten die 95-Prozent-Intervalle aus dem Resampling die wahre Rate seltener als in 95 Prozent der Fälle. Das Modul zieht 2.000 Reihen aus dem angepassten Modell (negative Binomialverteilung), passt jede mit derselben Zahl von Bruchpunkten neu an und zählt je Rate und Niveau (95, 97,5, 99, 99,5 Prozent), wie oft das Intervall die wahre Rate enthält. Geeicht heißt das kleinste Niveau, bei dem jede Rate des Feldes mindestens 95 Prozent erreicht; reicht keines, bleibt das Intervall eine Näherung mit gemessener Überdeckung. Bruchjahre, ihre Intervalle und die Prüfung des letzten Jahres bleiben unverändert. Tabelle, CSV und Bericht nennen das Intervall dann „geeicht“ oder „Näherung“. Die Ausgaben stehen in einem neuen Ordner; das Ergebnis, aus dem geeicht wurde, bleibt unverändert.

Der Test liest keine Projektdaten (215 Prüfungen). `zaehle` liest die Korpusdatei und vermerkt den Zugriff vorher im Zugriffsprotokoll; in die Ausgabe gehen nur Jahreszahlen und Zählwerte. Stand auf den Zeitschriftenbeiträgen der Lieferung vom 16.12.2026: Quantum Computing 2002, 2007 und 2017, PIC 2000. Die Felder `quantum` und `pic` der Phasentabelle nutzen diese Bruchjahre; bei PIC wird nur die Phase ab 2001 gerechnet. Eine eigene Stufe im Treiber gibt es dafür nicht.

## Sensitivität mit den 18 Fassungen (18.12.2026)

Die Sensitivität rechnet im Lauf von Schritt 2, weil nur der Phasenschalter die Dokumente, Einbettungen und Satzwerte einer Phase liest (mit Lesezugriff im Zugriffsprotokoll). Im Treiber ist sie die Stufe `sensitivitaet`:

```
caffeinate -i $PY -I -B phasenschalter/felder_lauf.py --feld <Feld> --lauf <Laufkennung> [--sens-raster klein] [--sens-nur alpha,felder]
caffeinate -i $PY -I -B phasenschalter/felder_lauf.py --feld <Feld> --lauf <Laufkennung> --nur sensitivitaet --sens-lauf <neue Laufkennung>
```

- Im Hauptlauf ruft die Stufe `schritt2` den Teil `sensitivitaet` mit; die Stufe `sensitivitaet` legt danach je Phase die Ausgaben aus `<Lauf von Schritt 2>/phase<N>/sensitivitaet/` mit Prüfsummen in den Ergebnisordner (`ergebnis18.uebernimm_sensitivitaet`) und rechnet je Paar das Gewicht im Abgleich (step05c). `--ohne-schwer` lässt den Teil je Phase aus.
- Ist Schritt 2 schon ohne die Sensitivität abgeschlossen, rechnet `--sens-lauf` einen neuen Lauf von Schritt 2 mit eigener Kennung. Er übernimmt die Satzwerte des Laufs von `--lauf` (`--satzwerte-von`, Kopie mit Prüfsumme, Lesezugriff vorher im Zugriffsprotokoll), rechnet `cache`, `vermerke` und `rechnen` neu und vergleicht `indicators_18.csv` und `signal_memberships.csv` mit dem früheren Lauf.
- `--sens-raster klein` rechnet je Parameter nur einen Wert (für Proben), `--sens-nur` wählt Analysen aus (alpha, einheiten, felder, startwerte, latenz, rechtsrand; nur auf diesem Weg wiederkehr, uebergaenge, halbierung und ds2_feld).
- `wiederkehr` (seit dem 22.12.) zählt je Topic, wie oft es mit 20 anderen Startwerten von UMAP wieder entsteht (Überlappung ab 0,75) und wie oft mit derselben stärksten Konfiguration; je Startwert rechnet sie alle 18 Indikatoren neu. Ausgaben `sensitivity_topic_recurrence.csv` (je Topic) und `sensitivity_topic_recurrence_runs.csv` (je Startwert). Sie läuft nur, wenn `--sens-nur` sie nennt. Neben einem abgeschlossenen Lauf, ohne ihn zu ändern: `schritt2_18.py alles --feld <Feld> --lauf <neue Laufkennung> --basis <Ziel von felder_lauf> --satzwerte-von <Lauf> --sensitivitaet --sens-nur wiederkehr`.
- `uebergaenge`, `halbierung` und `ds2_feld` (seit dem 23.12., Rechnungen R2 und R3) laufen wie `wiederkehr` nur, wenn `--sens-nur` sie nennt.
  - `uebergaenge` rechnet je Startwert von UMAP (dieselben 20 wie `wiederkehr`) neue Einheiten und alle 18 Indikatoren und schreibt je Clusterung `uebergaenge/clusterung_<Startwert>.npz` (Topics, stärkste Konfiguration, Margin, Zahl der Publikationen, Zentroide, 15 Begriffe), für die Zuordnung des Laufs `clusterung_lauf.npz`, dazu `sensitivity_transition_clusterings.csv`. Die Begriffe entstehen wie in Schritt 1 aus der bereinigten Phasendatei (Lesezugriff im Zugriffsprotokoll). Vor der ersten Clusterung prüft ein Selbsttest, dass die Begriffe für die Zuordnung des Laufs `topic_keywords.csv` des Laufs wiedergeben. Die Dateien enthalten Begriffe und bleiben auf dem Rechner.
  - `uebergaenge_clusterungen.py --feld <Feld> --lauf <Laufkennung> --aus <Ordner> [--vergleich <Lauf der Analyse wiederkehr>]` verbindet danach je Paar benachbarter Phasen die Clusterungen mit demselben Startwert (Verfahren von step01b, Zählung von step06) und schreibt `uebergaenge_clusterungen_<Feld>.json` und `.csv` (nur Zahlen). Selbsttest vor jeder Zählung: Mit der Zuordnung des Laufs müssen die Paare (`topic_matches_mutual.csv`, Hybridwert auf 1e-9) und die Übergangsmatrix des Laufs herauskommen; mit `--vergleich` muss die Zahl der Topics je Startwert der des anderen Laufs gleichen. Geurteilt wird für Paare, deren Phasen im Lauf beide mindestens 50 Topics haben: (a) unter den Weak Signals mit Partner hat mindestens eines einen Partner Emergent und mindestens eines einen Partner Weak Signal oder Complement, (b) der einseitige p-Wert der Paare mit gleicher Konfiguration beträgt höchstens 0,05; jede Aussage gilt als getragen, wenn sie in mindestens 90 Prozent der Clusterungen zutrifft.
  - `halbierung` teilt je Topic die Publikationen 50-mal zufällig in zwei Hälften (Startwert 1000 plus Nummer, Publikationen ohne Topic in beiden Hälften, wie K2 der Entwicklung), rechnet IP1 und PE1 je Hälfte und berichtet die mittlere Rangkorrelation, nach Spearman-Brown hochgerechnet, mit Einstufung ab 30 Topics (ab 0,75 good, ab 0,5 conditional, darunter failed). Ausgaben `sensitivity_splithalf.csv` und `sensitivity_splithalf_runs.csv`. Selbsttest: Auf allen Dokumenten müssen PE1 und IP1 des Laufs herauskommen.
  - `ds2_feld` rechnet DS2 mit dem ersten Jahr jeder Phrase aus allen früheren Phasen des Feldes und der eigenen (Lesezugriffe auf die früheren Phasendateien im Zugriffsprotokoll) und berichtet die Rangkorrelation beider Fassungen, den Anteil der als neu gezählten Phraseneinträge, die im Feld älter sind, und die Zahl der Topics mit anderer stärkster Konfiguration. Ausgaben `sensitivity_ds2_field.csv` und `sensitivity_ds2_field_topics.csv`. Selbsttest: Mit dem ersten Jahr aus der eigenen Phase muss DS2 des Laufs herauskommen. In der ersten Phase eines Feldes gibt es nichts zu rechnen.
- Die Tabelle zum Prior (`sensitivity_parameter_alpha.csv`) nennt seit dem 23.12. in `indicator_valid`, ob DS3 in der Phase zählt. Zählt DS3 nicht, bleiben die Korrelationen der Zugehörigkeiten leer; die Übernahme in den Ergebnisordner verweigert eine Tabelle ohne diese Angabe.
- Der Bericht des Teils (`sensitivitaet_ergebnis.json`) nennt Auswahl, Raster, den Selbsttest des Rechners, den Vergleich mit einem früheren Lauf und die Prüfsummen der Dateien.
- Nach den Regeln für neue Felder kommen dazu: `sensitivity_latency_indicators.csv` (IP2 und DI4 ohne das laufende Jahr, einzeln und zusammen: Rangkorrelation, Zugehörigkeiten, Zahl der Topics mit anderer Konfiguration) und `sensitivity_latency_topics.csv` (dasselbe je Topic); in den Tabellen zur Einheitenbildung und zu den Startwerten die Spalten `control` bis `median_jaccard`, erklärt in `sensitivity_report.md`. Endet eine Phase vor dem laufenden Jahr, entfällt die Rechnung ohne dieses Jahr.
- Probe am Funktionstest T-20261217 (Quantum, kein Teil des Papers): neuer Lauf T-20261218-S1 mit den Satzwerten von T-20261217, am 18.12. auf dem Mac in rund fünf Minuten. In allen drei Phasen besteht der Selbsttest bitgleich, die Ausgaben des Teils `rechnen` gleichen denen von T-20261217 Byte für Byte; alle sechs Analysen laufen, dazu das Gewicht im Abgleich für beide Paare. In der Lieferung vom 16.12. fehlt die Spalte Research Areas, die Zeile zu EO2 mit dem alternativen Feld bleibt deshalb leer (mit Vermerk); eine Phase mit zwei Topics liefert keine Rangkorrelationen.

## Grenzen

- In V2.7 auf die 18 Fassungen umgestellt (Stand 18.12.): EFA/PCA, externe Validierung, Visualisierungen, Übergänge, Nullmodelle, Abbildungen, Supplement und Sensitivität. Offen sind die Abbildung zur Phasengrenze und das Citation-Topic-Profil (`LIESMICH_V2.7.md`).
- Andere Phasen für dieselben Daten brauchen eigene Einträge in der Tabelle mit eigener `wurzel`; die übernommenen Dateien der Lieferung lassen sich dafür weiter nutzen.
