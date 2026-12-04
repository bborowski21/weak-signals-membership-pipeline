# Phasenschalter (Fahrplan Rang 8, Stufe 1), Stand 4.12.2026

Feld und Phase sind Einträge der Tabelle `phasen.json` statt zweier fest eingebauter Phasen. Mit dem Eintrag `quantum_bisher` läuft alles wie im berichteten Lauf v2.5.2 und in V2.6. Neue Felder (Quantum Computing und PIC mit den Phasen aus den Bruchpunkten) kommen nach Teil 2b und Nachtrag 1 in die Tabelle. Bauplan: `Publikation/Analysen/Phasenschalter/Bauplan_Phasenschalter.md`.

## Dateien in diesem Ordner

- `phasen.json`, `phasen.py`: Tabelle und Lader. Der Lader prüft beim Laden: Phasen 1, 2, ... ohne Lücke, Jahre lückenlos und ohne Überschneidung, Dateien und Ordner eindeutig, Paare genau die benachbarten, DS2 A3 und IP2 A5 im Fenster ihrer Phase.
- `felder_lauf.py`: Treiber der Pipeline je Feld und Phase nach dem Muster von `berichteter_lauf/neulauf_voll.py`. Stufen: Aufbereitung, Schritt 1, Abgleich benachbarter Phasen, Referenzüberlappung, Topic-Qualität, Reproduzierbarkeit, Übernahme und Schritt 2. Das Ziel liegt nie in den Ordnern des berichteten Laufs oder von V2.6.
- `wiedergabe.py`: Wiedergabe der eingefrorenen V2.6-Zugehörigkeiten über den Schalter (T2).
- `alter_lauf.py`: rechnet für T2 Schritt 1 bis 2 mit dem unveränderten alten Treiber `berichteter_lauf/neulauf_voll.py` in einen neuen Ordner, in drei Aufrufen, vor jedem Aufruf die Eingaben im Zugriffsprotokoll, danach Prüfung der Meldung seines Wächters.
- `gegentest.py`: rechnet die V2.6-Batterie am selben Tag einmal über den neuen Schalter (Wiedergabe) und einmal über den alten Schalter in einer Schattenkopie und vergleicht bytegenau. So trennt er den Schalter von der Umgebung.
- `test_phasenschalter.py`, `test_wiedergabe.py`, `test_felder_lauf.py`, `test_gegentest.py`: synthetische Tests (T1). Sie lesen keine Projektdaten und schreiben nur in temporäre Ordner.

## Geändert außerhalb dieses Ordners

Die Originale liegen in `Publikation/Analysen/Phasenschalter/Originale/`.

- `v26_entwicklung/phase.py`: Felder aus der Tabelle (`V26_FELD`), dazu die Modi `wiedergabe` und `test`. Ohne `V26_FELD` verhält sich der Schalter wie bisher (T1, Teil A).
- `step02b_run_with_kati.py`, `pruefe_reproduzierbarkeit.py`: `--phase` ab 3, dann nur mit ausdrücklichen Pfaden. Für die Phasen 1 und 2 bleibt alles gleich.

## T1, synthetisch

```
python3 -I -B phasenschalter/test_phasenschalter.py --original "<Publikation>/Analysen/Phasenschalter/Originale/v26_entwicklung/phase.py"
python3 -I -B phasenschalter/test_wiedergabe.py --skripte v26_entwicklung
python3 -I -B phasenschalter/test_felder_lauf.py
python3 -I -B phasenschalter/test_gegentest.py --skripte v26_entwicklung --original "<Publikation>/Analysen/Phasenschalter/Originale/v26_entwicklung/phase.py"
```

## T2, Wiedergabe am alten Material (Pipeline-Umgebung auf dem Mac)

Jede Laufkennung steht vor der Rechnung im V2.6-Protokoll. Im Pipelineordner, nacheinander (hier der zweite Durchgang W-20261204-2; der erste, W-20261204, steht mit Ergebnis im V2.6-Protokoll):

```
cd ~/Desktop/Masterthesis_Claude/"Masterthesis - Weak Signals in Foresight"/F3_Prototyp/Weak_Signal_Membership_Pipeline_V2.6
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
caffeinate -i $PY -I -B phasenschalter/gegentest.py --lauf W-20261204-G --original ~/Desktop/Masterthesis_Claude/Publikation/Analysen/Phasenschalter/Originale/v26_entwicklung/phase.py
```

Bestanden, wenn je Phase die drei Referenzen der Batterie und die drei Dateien der Zugehörigkeiten aus beiden Schaltern bytegleich sind und die eingefrorenen Ordner danach unverändert. Er meldet dann „GEGENTEST BESTANDEN“. Ergebnis in `output_gegentest_<Laufkennung>/gegentest_ergebnis.json`.

Jeder Lesezugriff von Wiedergabe und Treibern auf Eingaben (KATI-Exporte, Phasendateien, eingefrorene Ausgaben, Ausgaben des berichteten Laufs) steht vorher mit Laufkennung und Feld im Zugriffsprotokoll der explorativen Auswertungen. Das Register der Bestätigung bleibt unberührt.

## Grenzen

- Stufe 2 folgt nach dem 17.12.: EFA/PCA, externe Validierung, Visualisierungen, Sensitivität, Phasengrenze, Übergänge, Nullmodelle, Abbildungen und Supplement.
- Für neue Felder ist noch kein V2.6-Modus festgelegt; das regeln Teil 2b und Nachtrag 1.
