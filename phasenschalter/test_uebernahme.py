#!/usr/bin/env python3
# Synthetischer Test fuer uebernahme.py. Liest keine Projektdaten, schreibt nur in einen temporaeren Ordner.
# Aufruf im Pipelineordner: python3 -I -B phasenschalter/test_uebernahme.py
# Am Ende liest die Aufbereitung der Pipeline (prepare_kati_data.py) die uebernommenen Dateien (braucht pandas).
import hashlib
import importlib.util
import json
import subprocess
import sys
import tempfile
from pathlib import Path

hier = Path(__file__).resolve().parent
aufbereitung = str(hier.parent / "prepare_kati_data.py")
ablage = tempfile.TemporaryDirectory(prefix="t1_uebernahme_")
tmp = Path(ablage.name).resolve()
lief, wurzel = tmp / "lieferung", tmp / "wurzel"
lief.mkdir()
wurzel.mkdir()
prot = wurzel / "zugriffsprotokoll.jsonl"
prot.write_text("", encoding="utf-8")
py = [sys.executable, "-I", "-B", str(hier / "uebernahme.py")]

KOPF = "title,UID,year,doi,Nref,timescited,docTypeList,abstract\n"
Z1 = '"Geheimtitel, mit Komma",WOS:1,2001,10.1/a,2,5,Article,"Geheimtext mit ""Zitat"" und Komma, ja"\n'
Z2 = "Geheimtitel,WOS:2,2001,,1,0,Proceedings Paper,Geheimtext zwei\n"
Z3 = "Geheimtitel,WOS:3,2002,,0,1,Article|Proceedings Paper,\n"
Z4 = "Geheimtitel,WOS:4,2002,,3,2,Book Chapter,Geheimtext vier\n"
Z5 = 'Geheimtitel,WOS:5,2016,10.1/e,1,0,Early Access Article|Article,"Geheimtext fuenf\nzweite Zeile im Abstract"\n'
Z6 = "Geheimtitel,WOS:6,2027,,0,0,Article,Geheimtext sechs\n"
Z7a = "Geheimtitel,WOS:7,2020,10.1/g,4,9,Review,Geheimtext sieben\n"
Z7b = "Geheimtitel,WOS:7,2019,10.1/g,4,9,Review,Geheimtext sieben\n"
Z8 = "Geheimtitel,WOS:8,2026,,1,1,Article,Geheimtext acht mit Umlaut \u00e4 und Ersatzzeichen \ufffd"      # ohne Zeilenumbruch am Ende
BASIS = KOPF + Z1 + Z2 + Z3 + Z4 + Z5 + Z6 + Z7a + Z7b + Z8
DATEIEN = {
    "XX_GeneralData.csv": BASIS,
    "XX_Journals.csv": "title,UID,doi,year,journal\n" + "".join("Geheimtitel,WOS:%d,,2001,Geheimjournal %d\n" % (i, i) for i in (1, 3, 5, 7, 8)),
    "XX_AutoKey.csv": "uid,year,autotagList\n" + "".join("WOS:%d,2001,%s\n" % (i, "GEHEIMPLUS|ZWEI" if i in (1, 5) else "") for i in range(1, 9)),
    "XX_ManKey.csv": "uid,year,manualtagList\n" + "".join("WOS:%d,2001,%s\n" % (i, "geheimwort" if i in (1, 2, 7) else "") for i in range(1, 9)),
    "XX_WoSCat.csv": "uid,title,year,TC,RTW,CTW,topicNameL\n" + "".join("WOS:%d,Geheimtitel,2001,1,2,3,Physics|Optics\n" % i for i in range(1, 9)),
    "XX_Affiliation.csv": "uid,adrCount,adrList,orgList\n" + "".join('WOS:%d,1,"Geheimstr, Ort, Land",Geheimorg\n' % i for i in (1, 2, 5, 7)),
    "XX_Authors.csv": "uid,year,Nauthor,author,orcid\n" + "".join('WOS:%d,2001,2,"Geheimname, %s",%s\n' % (i, n, o) for i in (1, 5, 7, 8)
                                                                  for n, o in (("A", "0000-0001-2345-6789"), ("B", ""))),
    "XX_CitNW.csv": "pub,ref,UID,UID_ref\n" + "p1,r1,WOS:1,WOS:91\np1,r2,WOS:1,WOS:92\np7,r3,WOS:7,WOS:93",
}
for name, inhalt in DATEIEN.items():
    (lief / name).write_bytes(inhalt.encode("utf-8"))
TEIL_B = tmp / "XX_CitNW_2016_2020.csv"
TEIL_B.write_bytes("UID_ref,UID,year,pub,ref\nWOS:93,WOS:7,2019,p7,r3\nWOS:94,WOS:7,2019,p7,r4\nWOS:95,WOS:8,2026,p8,r5\n".encode("utf-8"))

n = 0
fehler = []


def pruefe(name, ist, soll=True):
    global n
    n += 1
    if ist != soll:
        fehler.append("%s: ist %r, soll %r" % (name, ist, soll))


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def eintraege():
    return [json.loads(x) for x in prot.read_text(encoding="utf-8").splitlines()]


NAMEN = {"XX_GeneralData.csv": "QC_T1_01.csv", "XX_Journals.csv": "QC_T1 journals.csv", "XX_AutoKey.csv": "QC_T1_auto KW.csv",
         "XX_ManKey.csv": "QC_T1_manual KW.csv", "XX_WoSCat.csv": "QC_T1 WoS Categories.csv", "XX_Affiliation.csv": "QC_T1 Adress Org.csv",
         "XX_Authors.csv": "QC_T1 Authors ORCID.csv", "XX_CitNW.csv": "QC_T1 References.csv"}
grund = ["--lieferung", str(lief), "--praefix", "XX", "--tag", "T1"]
lauf = ["--feld", "neu", "--lauf", "T", "--protokoll", str(prot), "--wurzel", str(wurzel)]

# ---------------------------------------------------------------- plan oeffnet nichts
z1 = tmp / "ziel_ohne_regeln"
r = subprocess.run(py + ["plan"] + grund + ["--ziel", str(z1)], capture_output=True, text=True)
pruefe("plan: Rueckgabe", r.returncode, 0)
pruefe("plan: acht Zeilen", len(r.stdout.strip().splitlines()), 8)
pruefe("plan: nichts angelegt", z1.exists(), False)
pruefe("plan: kein Protokolleintrag", len(eintraege()), 0)

# ---------------------------------------------------------------- ohne Regeln: reine Kopie
b1 = tmp / "beleg_ohne_regeln.json"
r = subprocess.run(py + ["lauf"] + grund + ["--ziel", str(z1), "--beleg", str(b1)] + lauf, capture_output=True, text=True)
pruefe("ohne Regeln: Rueckgabe", r.returncode, 0)
pruefe("ohne Regeln: Zielnamen", sorted(p.name for p in z1.iterdir()), sorted(NAMEN.values()))
for q, z in NAMEN.items():
    pruefe("ohne Regeln: bytegleich " + q, sha(z1 / z), sha(lief / q))
B1 = json.loads(b1.read_text(encoding="utf-8"))
pruefe("ohne Regeln: Beleg nennt acht Dateien, alle bytegleich", [e["bytegleich"] for e in B1["dateien"]], [True] * 8)
pruefe("ohne Regeln: Regeln im Beleg", B1["regeln"], {"klasse": "alle", "jahr_bis": None, "zwei_jahre": "erstes"})
eb = next(e for e in B1["dateien"] if e["art"] == "basis")
pruefe("ohne Regeln: Basis gelesen und geschrieben", (eb["datensaetze_gelesen"], eb["datensaetze_geschrieben"], eb["regeln_wirksam"]), (9, 9, False))
pruefe("ohne Regeln: Kennungen", (eb["kennungen_gelesen"], eb["kennungen_geschrieben"], eb["kennungen_mit_mehreren_zeilen"]), (8, 8, 1))
pruefe("ohne Regeln: Klassen", {k: v for k, v in eb["zaehlung"].items() if k.startswith("klasse_")}, {"klasse_buch": 1, "klasse_proceedings": 2, "klasse_zeitschrift": 6})
er = next(e for e in B1["dateien"] if e["art"] == "referenzen")
pruefe("ohne Regeln: Referenzen Datenzeilen", (er["datenzeilen"], er["genau_zwei_hoch_20_zeilen"]), (3, False))
ej = next(e for e in B1["dateien"] if e["art"] == "journals")
pruefe("ohne Regeln: Journals Datenzeilen", ej["datenzeilen"], 5)
P = eintraege()
pruefe("ohne Regeln: acht Protokolleintraege", len(P), 8)
pruefe("Protokoll: Felder", sorted(P[0]), sorted(["zeit_utc", "datei", "groesse", "sha256", "zweck", "skript", "phase", "lauf", "feld"]))
pruefe("Protokoll: Dateien in der Reihenfolge des Lesens", [x["datei"] for x in P],
       ["../lieferung/XX_%s.csv" % a for a in ("GeneralData", "Journals", "AutoKey", "ManKey", "WoSCat", "Affiliation", "Authors", "CitNW")])
pruefe("Protokoll: Lauf, Feld, Skript", {(x["lauf"], x["feld"], x["skript"]) for x in P},
       {("T", "neu", "phasenschalter/uebernahme.py")})
pruefe("Protokoll: Pruefsummen der Quellen", [x["sha256"] for x in P], [sha(lief / q) for q in NAMEN])
pruefe("Lieferordner unveraendert", {p.name: sha(p) for p in lief.iterdir()}, {q: hashlib.sha256(DATEIEN[q].encode("utf-8")).hexdigest() for q in DATEIEN})

# ---------------------------------------------------------------- pruefe
r = subprocess.run(py + ["pruefe", "--beleg", str(b1), "--ziel", str(z1)], capture_output=True, text=True)
pruefe("pruefe: wie im Beleg", (r.returncode, "UEBERNAHME WIE IM BELEG" in r.stdout), (0, True))

# ---------------------------------------------------------------- nichts wird ueberschrieben
r = subprocess.run(py + ["lauf"] + grund + ["--ziel", str(z1), "--beleg", str(tmp / "beleg_x.json")] + lauf, capture_output=True, text=True)
pruefe("zweiter Lauf ins selbe Ziel bricht ab", r.returncode != 0 and "existiert schon" in (r.stdout + r.stderr))
pruefe("zweiter Lauf: kein Protokolleintrag, kein Beleg", (len(eintraege()), (tmp / "beleg_x.json").exists()), (8, False))
r = subprocess.run(py + ["lauf"] + grund + ["--ziel", str(tmp / "ziel_y"), "--beleg", str(b1)] + lauf, capture_output=True, text=True)
pruefe("vorhandener Beleg bricht ab", (r.returncode != 0, (tmp / "ziel_y").exists(), len(eintraege())), (True, False, 8))
r = subprocess.run(py + ["lauf"] + grund + ["--ziel", str(lief / "unterordner"), "--beleg", str(tmp / "beleg_z.json")] + lauf, capture_output=True, text=True)
pruefe("Ziel im Lieferordner bricht ab", (r.returncode != 0, (lief / "unterordner").exists(), len(eintraege())), (True, False, 8))
r = subprocess.run(py + ["lauf", "--lieferung", str(lief), "--praefix", "YY", "--tag", "T1", "--ziel", str(tmp / "ziel_w"), "--beleg", str(tmp / "beleg_w.json")] + lauf,
                   capture_output=True, text=True)
pruefe("fehlende Quelle bricht ab", (r.returncode != 0, (tmp / "ziel_w").exists(), len(eintraege())), (True, False, 8))

# ---------------------------------------------------------------- mit Regeln und Referenzen in zwei Teilen
z2, b2 = tmp / "ziel_mit_regeln", tmp / "beleg_mit_regeln.json"
r = subprocess.run(py + ["lauf", "--lieferung", str(lief), "--praefix", "XX", "--tag", "T2", "--ziel", str(z2), "--beleg", str(b2)] + lauf
                   + ["--klasse", "zeitschrift", "--jahr-bis", "2026", "--zwei-jahre", "frueheres",
                      "--referenzen", str(lief / "XX_CitNW.csv"), str(TEIL_B)], capture_output=True, text=True)
pruefe("mit Regeln: Rueckgabe", r.returncode, 0)
aus = r.stdout
pruefe("mit Regeln: Basis genau die erwarteten Zeilen", (z2 / "QC_T2_01.csv").read_bytes(), (KOPF + Z1 + Z5 + Z7b + Z8).encode("utf-8"))
B2 = json.loads(b2.read_text(encoding="utf-8"))
eb = next(e for e in B2["dateien"] if e["art"] == "basis")
pruefe("mit Regeln: gelesen, geschrieben", (eb["datensaetze_gelesen"], eb["datensaetze_geschrieben"], eb["regeln_wirksam"], eb["bytegleich"]), (9, 4, True, False))
pruefe("mit Regeln: Kennungen", (eb["kennungen_gelesen"], eb["kennungen_geschrieben"]), (8, 4))
pruefe("mit Regeln: Zaehlung", eb["zaehlung"], {"entfaellt_jahr_nach_2026": 1, "entfaellt_klasse_buch": 1, "entfaellt_klasse_proceedings": 2,
                                                "entfaellt_weitere_zeile_der_kennung": 1, "klasse_buch": 1, "klasse_proceedings": 2, "klasse_zeitschrift": 6})
pruefe("mit Regeln: Summe geht auf", eb["datensaetze_geschrieben"] + sum(v for k, v in eb["zaehlung"].items() if k.startswith("entfaellt_")), eb["datensaetze_gelesen"])
for q, z in NAMEN.items():
    if q not in ("XX_GeneralData.csv", "XX_CitNW.csv"):
        pruefe("mit Regeln: Zusatzdatei bytegleich " + q, sha(z2 / z.replace("T1", "T2")), sha(lief / q))
pruefe("mit Regeln: Referenzen vereinigt", (z2 / "QC_T2 References.csv").read_text(encoding="utf-8"),
       "UID,UID_ref\nWOS:1,WOS:91\nWOS:1,WOS:92\nWOS:7,WOS:93\nWOS:7,WOS:94\nWOS:8,WOS:95\n")
er = next(e for e in B2["dateien"] if e["art"] == "referenzen")
pruefe("mit Regeln: Referenzteile", [(t["quelle"], t["datenzeilen"], t["geschrieben"], t["paar_schon_da"]) for t in er["teile"]],
       [("XX_CitNW.csv", 3, 3, 0), ("XX_CitNW_2016_2020.csv", 3, 2, 1)])
pruefe("mit Regeln: Paare", (er["paare_geschrieben"], er["bytegleich"], er["spalten_ziel"]), (5, False, ["UID", "UID_ref"]))
pruefe("mit Regeln: neun Protokolleintraege dazu", len(eintraege()), 17)
pruefe("mit Regeln: beide Referenzteile im Protokoll", [x["datei"] for x in eintraege()[-2:]], ["../lieferung/XX_CitNW.csv", "../XX_CitNW_2016_2020.csv"])
# pruefe erkennt eine veraenderte Zieldatei
kopie = tmp / "ziel_kopie"
kopie.mkdir()
for p in z2.iterdir():
    (kopie / p.name).write_bytes(p.read_bytes() + (b"x" if p.name.endswith("_01.csv") else b""))
r = subprocess.run(py + ["pruefe", "--beleg", str(b2), "--ziel", str(kopie)], capture_output=True, text=True)
pruefe("pruefe erkennt Abweichung", (r.returncode, "UEBERNAHME WEICHT AB" in r.stdout), (1, True))

# ---------------------------------------------------------------- ohne die Publikationen eines anderen Feldes
FREMD = tmp / "QC_T9_01.csv"
FREMD.write_bytes(("\ufeff" + KOPF + Z5 + Z6 + Z7b + "Geheimtitel,WOS:99,2020,,1,1,Article,Geheimtext neunundneunzig\n").encode("utf-8"))
z4, b4, vor = tmp / "ziel_ohne_gemeinsame", tmp / "beleg_ohne_gemeinsame.json", len(eintraege())
regeln = ["--klasse", "zeitschrift", "--jahr-bis", "2026", "--zwei-jahre", "frueheres"]
r = subprocess.run(py + ["lauf", "--lieferung", str(lief), "--praefix", "XX", "--tag", "T4", "--ziel", str(z4), "--beleg", str(b4)] + lauf
                   + regeln + ["--ohne-basis", str(FREMD)], capture_output=True, text=True)
pruefe("ohne gemeinsame: Rueckgabe", r.returncode, 0)
pruefe("ohne gemeinsame: Basis genau die erwarteten Zeilen", (z4 / "QC_T4_01.csv").read_bytes(), (KOPF + Z1 + Z8).encode("utf-8"))
aus4 = r.stdout
B4 = json.loads(b4.read_text(encoding="utf-8"))
eb = next(e for e in B4["dateien"] if e["art"] == "basis")
pruefe("ohne gemeinsame: Zaehlung", eb["zaehlung"], {"entfaellt_auch_im_anderen_feld": 2, "entfaellt_jahr_nach_2026": 1, "entfaellt_klasse_buch": 1,
                                                     "entfaellt_klasse_proceedings": 2, "entfaellt_weitere_zeile_der_kennung": 1, "klasse_buch": 1,
                                                     "klasse_proceedings": 2, "klasse_zeitschrift": 6})
pruefe("ohne gemeinsame: Summe geht auf", eb["datensaetze_geschrieben"] + sum(v for k, v in eb["zaehlung"].items() if k.startswith("entfaellt_")), eb["datensaetze_gelesen"])
pruefe("ohne gemeinsame: Regel im Beleg", B4["regeln"], {"klasse": "zeitschrift", "jahr_bis": 2026, "zwei_jahre": "frueheres",
                                                        "ohne_basis": {"datei": "QC_T9_01.csv", "sha256": sha(FREMD), "kennungen": 4}})
pruefe("ohne gemeinsame: Meldung", "Ohne die Publikationen aus QC_T9_01.csv: 2 entfallen" in aus4)
E4 = eintraege()[vor:]
pruefe("ohne gemeinsame: die andere Basis steht vor allen anderen im Protokoll", (len(E4), E4[0]["datei"], E4[0]["sha256"], E4[1]["datei"]),
       (9, "../QC_T9_01.csv", sha(FREMD), "../lieferung/XX_GeneralData.csv"))
for q, z in NAMEN.items():
    if q != "XX_GeneralData.csv":
        pruefe("ohne gemeinsame: Zusatzdatei bytegleich " + q, sha(z4 / z.replace("T1", "T4")), sha(lief / q))
pruefe("mit Regeln: ohne die Option keine Angabe im Beleg", "ohne_basis" in B2["regeln"], False)
vor = len(eintraege())
r = subprocess.run(py + ["lauf", "--lieferung", str(lief), "--praefix", "XX", "--tag", "T5", "--ziel", str(tmp / "ziel_v"), "--beleg", str(tmp / "beleg_v.json")] + lauf
                   + regeln + ["--ohne-basis", str(tmp / "QC_fehlt_01.csv")], capture_output=True, text=True)
pruefe("ohne gemeinsame: fehlende Basis des anderen Feldes bricht ab", (r.returncode != 0, "QC_fehlt_01.csv" in r.stdout + r.stderr, (tmp / "ziel_v").exists(),
                                                                       len(eintraege()) - vor), (True, True, False, 0))
kaputt = tmp / "QC_T8_01.csv"
kaputt.write_bytes(b"title,year\nGeheimtitel,2001\n")
r = subprocess.run(py + ["lauf", "--lieferung", str(lief), "--praefix", "XX", "--tag", "T6", "--ziel", str(tmp / "ziel_u"), "--beleg", str(tmp / "beleg_u.json")] + lauf
                   + regeln + ["--ohne-basis", str(kaputt)], capture_output=True, text=True)
pruefe("ohne gemeinsame: Basis ohne Kennungen bricht ab", (r.returncode != 0, "ohne Spalte uid" in r.stdout + r.stderr, (tmp / "beleg_u.json").exists()), (True, True, False))

# ---------------------------------------------------------------- Zeilengrenze
gross = tmp / "lieferung_gross"
gross.mkdir()
for q in DATEIEN:
    (gross / q).write_bytes((lief / q).read_bytes())
with open(gross / "XX_CitNW.csv", "w", encoding="utf-8") as f:
    f.write("UID,UID_ref\n" + "WOS:1,WOS:91\n" * 1048219)
b3 = tmp / "beleg_gross.json"
r = subprocess.run(py + ["lauf", "--lieferung", str(gross), "--praefix", "XX", "--tag", "T3", "--ziel", str(tmp / "ziel_gross"), "--beleg", str(b3)]
                   + lauf, capture_output=True, text=True)
B3 = {e["art"]: e["nahe_der_zeilengrenze"] for e in json.loads(b3.read_text(encoding="utf-8"))["dateien"]}
pruefe("Zeilengrenze: gemeldet und im Beleg", (r.returncode, "ACHTUNG: XX_CitNW.csv endet knapp an der Grenze" in r.stdout, B3["referenzen"],
                                               sum(map(len, B3.values()))), (0, True, ["XX_CitNW.csv"], 1))
pruefe("Zeilengrenze: kleine Dateien ohne Meldung", "ACHTUNG" in aus, False)

# ---------------------------------------------------------------- Protokoll und Pipelineordner ohne Angabe
sys.path.insert(0, str(hier))
import uebernahme  # noqa: E402
pruefe("Voreinstellung: Pipelineordner", uebernahme.V26, hier.parent)

# ---------------------------------------------------------------- keine Inhalte in Beleg und Ausgabe
for text, wo in ((b1.read_text(encoding="utf-8"), "Beleg 1"), (b2.read_text(encoding="utf-8"), "Beleg 2"), (aus, "Ausgabe"),
                 (b4.read_text(encoding="utf-8"), "Beleg 4"), (aus4, "Ausgabe 4")):
    for wort in ("Geheim", "geheim", "GEHEIM", "WOS:", "10.1/", "Physics", "0000-0001"):
        pruefe("kein Inhalt in %s: %s" % (wo, wort), wort in text, False)

# ---------------------------------------------------------------- die unveraenderte Aufbereitung liest die Uebernahme
if aufbereitung:
    try:
        import pandas as pd
    except ImportError:
        pd = None
    if pd is None:
        print("Aufbereitung nicht geprueft: pandas fehlt")
    else:
        spec = importlib.util.spec_from_file_location("prepare_kati_data", aufbereitung)
        m = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(m)
        import contextlib
        import io
        for ziel, tag, erwartet in ((z1, "T1", {"n": 7, "jahr7": 2020, "uids": ["WOS:1", "WOS:2", "WOS:4", "WOS:5", "WOS:6", "WOS:7", "WOS:8"]}),
                                    (z2, "T2", {"n": 4, "jahr7": 2019, "uids": ["WOS:1", "WOS:5", "WOS:7", "WOS:8"]})):
            dst = tmp / ("aufbereitet_%s.csv" % tag)
            with contextlib.redirect_stdout(io.StringIO()):
                m.prepare_phase(phase_dir=ziel, tag=tag, dst_path=dst, label="t")
            df = pd.read_csv(dst, dtype=str, keep_default_na=False)
            pruefe("Aufbereitung %s: Spalten" % tag, list(df.columns), m.PIPELINE_OUTPUT_COLUMNS)
            pruefe("Aufbereitung %s: Kennungen" % tag, sorted(df["UID"]), erwartet["uids"])
            pruefe("Aufbereitung %s: Jahr der Kennung mit zwei Jahren" % tag, int(df.loc[df["UID"] == "WOS:7", "Year"].iloc[0]), erwartet["jahr7"])
            pruefe("Aufbereitung %s: Journal verknuepft" % tag, sorted(df.loc[df["Source Title"] != "", "UID"]), [u for u in erwartet["uids"] if u in ("WOS:1", "WOS:3", "WOS:5", "WOS:7", "WOS:8")])
            pruefe("Aufbereitung %s: Keywords Plus" % tag, sorted(df.loc[df["Keywords Plus"] != "", "UID"]), ["WOS:1", "WOS:5"])
            pruefe("Aufbereitung %s: Author Keywords" % tag, sorted(df.loc[df["Author Keywords"] != "", "UID"]), [u for u in erwartet["uids"] if u in ("WOS:1", "WOS:2", "WOS:7")])
            pruefe("Aufbereitung %s: WoS-Kategorien" % tag, int((df["WoS Categories"] != "").sum()), erwartet["n"])
            pruefe("Aufbereitung %s: Adressen" % tag, sorted(df.loc[df["Addresses"] != "", "UID"]), [u for u in erwartet["uids"] if u in ("WOS:1", "WOS:2", "WOS:5", "WOS:7")])
            pruefe("Aufbereitung %s: Autoren" % tag, sorted(df.loc[df["Author Full Names"] != "", "UID"]), [u for u in erwartet["uids"] if u in ("WOS:1", "WOS:5", "WOS:7", "WOS:8")])
            pruefe("Aufbereitung %s: ORCID" % tag, int(df["ORCIDs"].str.contains("/").sum()), len([u for u in erwartet["uids"] if u in ("WOS:1", "WOS:5", "WOS:7", "WOS:8")]))
            pruefe("Aufbereitung %s: Abstract mit Zeilenumbruch bleibt ein Datensatz" % tag, int(df.loc[df["UID"] == "WOS:5", "Abstract"].str.contains("zweite Zeile").sum()), 1)
        print("Aufbereitung geprueft mit pandas", pd.__version__)

print("T1 Uebernahme: %d Pruefungen, %d Fehler" % (n, len(fehler)))
for f in fehler:
    print("  FEHLER", f)
ablage.cleanup()
sys.exit(1 if fehler else 0)
