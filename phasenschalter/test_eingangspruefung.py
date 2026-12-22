#!/usr/bin/env python3
"""T1 zur Eingangspruefung (eingangspruefung.py): synthetisch, liest keine Daten des Projekts, schreibt nur in einen
temporaeren Ordner.

  P1  Vollstaendige Lieferung (Praefix PIC): Urteil, alle Zaehlungen gleich den bekannten Werten des Generators
      (Datensaetze, UIDs, Dubletten, leere Abstracts, Jahre je Jahr und ausserhalb des Fensters, Dokumenttypen wie
      clean_doctype, Abdeckung und verwaiste UIDs der Zusatzdateien, Ebenen der Citation Topics, Referenzen, Edition,
      voraussichtlicher Umfang nach der Aufbereitung); Hinweis auf den Praefix.
  P2  Zugriffsprotokoll: je gelesene Datei ein Eintrag mit Laufkennung, Feld und Pruefsumme; --plan liest nichts.
  P3  Ausgaben ohne Inhalte: keine UID, kein Wort aus Titeln oder Abstracts in JSON und Bericht.
  P4  Maengel: fehlende Datei, fehlende Spalte, Datei ohne Namen der Spalte, BOM, falsche Kodierung, kaputte
      Anfuehrungszeichen, anderes Trennzeichen, unerwartete Datei; Urteil unvollstaendig, Rueckgabe 1, kein Absturz.
  P5  Zwei Exporte in einer Lieferung (Praefix QC): beide erkannt, UIDs in mehreren Exporten gezaehlt, kein Praefix-Hinweis.
  P6  Vergleich mit einer frueheren Lieferung und mit einem Soll: Zaehlungen gesamt und je Jahr.
  P7  Verweigerungen: Laufkennung, Feld, fehlender Ordner, zweite Pruefung mit derselben Kennung, Lieferung im
      Ausgabeordner, Lieferung ohne Basisdatei.
  P8  Abgeschnittene Listen (Pruefbericht vom 21.12.2026, Nr. 21): Referenzen fehlen ab einem Jahr, eine Datei endet an der
      Grenze von 1.048.576 Zeilen; beides sperrt. Spalten mit "index" oder "collection" im Namen geben keine unbekannten
      Werte aus (Nr. 41).

Aufruf (im Pipelineordner):  python3 -I -B phasenschalter/test_eingangspruefung.py [--protokoll D]
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26_ECHT = HIER.parent
ERGEBNIS = []
LAUF = "E-20991231"


def ok(bed, text):
    ERGEBNIS.append((bool(bed), " ".join(str(text).split())))
    return bed


def schreibe(p, kopf, zeilen, kodierung="utf-8", trenner=","):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding=kodierung) as f:
        w = csv.writer(f, delimiter=trenner, lineterminator="\n")
        w.writerow(kopf)
        w.writerows(zeilen)


def export(ordner, praefix, tag, uids, jahre, seed, edition=True):
    """Zehn Dateien wie in der KATI-Lieferung vom Mai 2026; gibt die bekannten Zahlen zurueck."""
    import random
    r = random.Random(seed)
    w = {"leer": set(), "jahr_ungueltig": set(), "doctypes": {}}
    basis = []
    typen = ["article", "article", "early access article|review", "review", "proceedings paper", "early access article", ""]
    for i, u in enumerate(uids):
        jahr = str(jahre[i])
        if i % 37 == 5 or i % 41 == 7:
            jahr = "" if i % 37 == 5 else "n/a"
            w["jahr_ungueltig"].add(u)
        abstract = "" if i % 13 == 3 else f"Wort{i} alpha beta gamma delta Satz{i}."
        if not abstract:
            w["leer"].add(u)
        dt = typen[i % len(typen)]
        zeile = [u, f"Titel{i} quantum widget", jahr, abstract, dt, str(r.randint(0, 99)), f"10.1/x{i}"]
        if edition:
            zeile.append(["SCI-EXPANDED", "ESCI", "CPCI-S"][i % 3])
        basis.append(zeile)
    dubletten = [basis[k] for k in (2, 9, 16)]
    kopf = ["UID", "title", "year", "abstract", "docTypeList", "timescited", "doi"] + (["edition"] if edition else [])
    schreibe(ordner / f"{praefix}_{tag}_01.csv", kopf, basis + dubletten)
    w["zeilen"] = len(basis) + len(dubletten)
    w["dubletten"] = len(dubletten)
    for i, z in enumerate(basis + dubletten):
        rest = [p.strip() for p in z[4].split("|") if p.strip()]
        echte = [p for p in rest if p.lower() != "early access article"]
        dt = (echte or rest)[0] if rest else "(leer)"
        w["doctypes"][dt] = w["doctypes"].get(dt, 0) + 1
    # voraussichtlich nach der Aufbereitung: Abstract vorhanden, erste Zeile je UID, Jahr gueltig
    gesehen, n_aufb = set(), 0
    for z in basis + dubletten:
        if z[3] and z[0] not in gesehen:
            gesehen.add(z[0])
            n_aufb += z[2] not in ("", "n/a")
    w["aufbereitet"] = n_aufb
    waisen = ["WOS:ORPHAN1", "WOS:ORPHAN2"]
    abgedeckt = [u for k, u in enumerate(uids) if k % 10 != 0]
    w["journals_abdeckung"] = round(len(abgedeckt) / len(uids), 4)
    schreibe(ordner / f"{praefix}_{tag} journals.csv", ["UID", "journal"], [[u, f"J{k % 7}"] for k, u in enumerate(abgedeckt + waisen)])
    schreibe(ordner / f"{praefix}_{tag}_auto KW.csv", ["uid", "autotagList"], [[u, "a|b"] for u in uids])
    schreibe(ordner / f"{praefix}_{tag}_manual KW.csv", ["uid", "manualtagList"], [[u, "x|y" if k % 4 else ""] for k, u in enumerate(uids)])
    schreibe(ordner / f"{praefix}_{tag} WoS Categories.csv", ["uid", "topicNameL", "RTW", "CTW"],
             [[u, "Physics, Applied|Optics", "0.5" if k % 5 else "x", "1.5"] for k, u in enumerate(uids)])
    schreibe(ordner / f"{praefix}_{tag} Adress Org.csv", ["uid", "orgList", "adrList"], [[u, "Univ A|Univ B", "Addr"] for u in uids])
    schreibe(ordner / f"{praefix}_{tag} Countries.csv", ["uid", "countryList", "countryCount"], [[u, "usa|china", "2"] for u in uids])
    ct = []
    for k, u in enumerate(uids):
        for typ in (["macro", "meso", "micro"] if k % 3 else ["macro", "meso"]):
            ct.append([u, f"T{k % 5}", typ])
    w["ebenen"] = {"macro": len(uids), "meso": len(uids), "micro": sum(1 for k in range(len(uids)) if k % 3)}
    schreibe(ordner / f"{praefix}_{tag} Citation Topics.csv", ["UID", "cTopicLabel", "type"], ct)
    au = []
    for k, u in enumerate(uids):
        for j in range(1 + k % 4):
            au.append([u, f"Autor{j}, V", "0000-0001-0000-000X" if j % 2 == 0 else ""])
    w["autoren_max"] = 4.0
    schreibe(ordner / f"{praefix}_{tag} Authors ORCID.csv", ["uid", "author", "orcid"], au)
    refs, zitierend = [], set()
    for k, u in enumerate(uids):
        if k % 6 == 0:
            continue
        zitierend.add(u)
        for j in range(2 + k % 3):
            refs.append([u, f"WOS:REF{k}_{j}"])
    refs.append([uids[1], ""])
    w["refs"] = {"zeilen": len(refs), "zitierend": len(zitierend), "leer": 1}
    schreibe(ordner / f"{praefix}_{tag} References.csv", ["UID", "UID_ref"], refs)
    return w


def baum(tmp):
    v = tmp / "pipeline"
    (v / "phasenschalter").mkdir(parents=True)
    shutil.copy2(HIER / "eingangspruefung.py", v / "phasenschalter" / "eingangspruefung.py")
    shutil.copy2(V26_ECHT / "prepare_kati_data.py", v / "prepare_kati_data.py")
    (v / "output_v26_explorativ").mkdir()
    return v


def pruefe(v, argv):
    umg = {k: val for k, val in os.environ.items() if not k.startswith(("V26_", "PYTHON"))}
    umg["PYTHONDONTWRITEBYTECODE"] = "1"
    return subprocess.run([sys.executable, "-I", "-B", "phasenschalter/eingangspruefung.py"] + argv, cwd=v, env=umg,
                          capture_output=True, text=True)


def protokoll(v, lauf):
    p = v / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
    return [json.loads(z) for z in p.read_text(encoding="utf-8").splitlines() if z.strip() and json.loads(z).get("lauf") == lauf] \
        if p.exists() else []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--protokoll", default=None)
    a = ap.parse_args()
    with tempfile.TemporaryDirectory(prefix="t1_eingang_") as t:
        tmp = Path(t).resolve()
        v = baum(tmp)
        lief = tmp / "Lieferung PIC"
        uids = [f"WOS:{k:015d}" for k in range(240)]
        jahre = [1988 + (k % 41) for k in range(240)]        # 1988 bis 2028, Fenster 1990 bis 2026
        w = export(lief, "PIC", "1990-2026", uids, jahre, 1)

        # P1 und P2: Plan liest nichts, dann die Pruefung
        r = pruefe(v, ["--lieferung", str(lief), "--feld", "pic", "--lauf", LAUF, "--plan"])
        ok(r.returncode == 0 and "Export PIC_1990-2026" in r.stdout and r.stdout.count("da    ") == 10 and not protokoll(v, LAUF),
           f"P2 --plan: zehn Dateien erkannt, kein Eintrag im Zugriffsprotokoll ({r.stdout[-200:]} {r.stderr[-200:]})")
        r = pruefe(v, ["--lieferung", str(lief), "--feld", "pic", "--lauf", LAUF, "--fenster", "1990", "2026"])
        aus = v / f"output_eingang_{LAUF}" / "eingang_pic.json"
        e = json.loads(aus.read_text(encoding="utf-8")) if aus.exists() else {}
        ok(r.returncode == 0 and e.get("urteil") == "AUFBAU VOLLSTAENDIG" and "AUFBAU VOLLSTAENDIG" in r.stdout,
           f"P1 vollstaendige Lieferung: Urteil und Rueckgabe ({r.stdout[-300:]} {r.stderr[-300:]})")
        ex = (e.get("exporte") or [{}])[0]
        b = ex.get("basis", {})
        j = b.get("jahre", {})
        soll_je = {}
        for k, u in enumerate(uids):
            if u not in w["jahr_ungueltig"]:
                soll_je[str(jahre[k])] = soll_je.get(str(jahre[k]), 0) + 1
        for k in (2, 9, 16):
            if uids[k] not in w["jahr_ungueltig"]:
                soll_je[str(jahre[k])] += 1
        ungueltig = len(w["jahr_ungueltig"]) + sum(1 for k in (2, 9, 16) if uids[k] in w["jahr_ungueltig"])
        ausserhalb = sum(n for y, n in soll_je.items() if not 1990 <= int(y) <= 2026)
        ok(b.get("datensaetze") == w["zeilen"] and b.get("eindeutige_uids") == 240 and b.get("dublette_zeilen") == 3
           and b.get("abstract_leer") == len(w["leer"]) + sum(1 for k in (2, 9, 16) if uids[k] in w["leer"]),
           f"P1 Basis: Datensaetze, UIDs, Dubletten, leere Abstracts ({b.get('datensaetze')}, {b.get('eindeutige_uids')}, "
           f"{b.get('dublette_zeilen')}, {b.get('abstract_leer')})")
        ohne = [y for y in range(1990, 2027) if str(y) not in soll_je]
        ok(j.get("je_jahr") == soll_je and j.get("ohne_gueltiges_jahr") == ungueltig and j.get("ausserhalb_des_fensters") == ausserhalb
           and j.get("min") == 1988 and j.get("max") == 2028 and j.get("jahre_ohne_datensatz") == ohne,
           f"P1 Jahre: je Jahr, ohne gueltiges Jahr, ausserhalb des Fensters ({j.get('ohne_gueltiges_jahr')}, {j.get('ausserhalb_des_fensters')})")
        ok(b.get("dokumenttypen") == w["doctypes"], f"P1 Dokumenttypen wie clean_doctype der Aufbereitung ({b.get('dokumenttypen')})")
        ok(b.get("nach_der_aufbereitung_voraussichtlich") == w["aufbereitet"],
           f"P1 voraussichtlicher Umfang nach der Aufbereitung ({b.get('nach_der_aufbereitung_voraussichtlich')} statt {w['aufbereitet']})")
        z = ex.get("zusatz", {})
        ok(z.get("journals", {}).get("abdeckung_basis") == w["journals_abdeckung"] and z.get("journals", {}).get("verwaiste_uids") == 2
           and z.get("citation_topics", {}).get("ebenen") == w["ebenen"] and z.get("autoren", {}).get("zeilen_je_uid", {}).get("max") == w["autoren_max"]
           and z.get("wos_kategorien", {}).get("gefuellt", {}).get("RTW_zahl") == round(sum(1 for k in range(240) if k % 5) / 240, 4),
           "P1 Zusatzdateien: Abdeckung, verwaiste UIDs, Ebenen der Citation Topics, Zeilen je UID, Zahlwerte")
        rf = ex.get("referenzen", {})
        ok(rf.get("zeilen") == w["refs"]["zeilen"] and rf.get("zitierende_uids") == w["refs"]["zitierend"] and rf.get("leere_referenz") == 1
           and rf.get("abdeckung_basis") == round(w["refs"]["zitierend"] / 240, 4), f"P1 Referenzen ({rf})"[:300])
        ed = ex.get("edition") or {}
        ok(ed.get("basis:edition") == {"SCI-EXPANDED": 81, "ESCI": 81, "CPCI-S": 81},
           f"P1 Edition: Spalte erkannt und gezaehlt ({ed})")
        bef = [x[1] for x in e.get("befunde", [])]
        ok(any("Praefix PIC" in x for x in bef) and any("verwaiste" in x or "ohne Datensatz in der Basisdatei" in x for x in bef)
           and any("ausserhalb des Fensters" in x for x in bef), "P1 Befunde: Praefix, verwaiste UIDs, Jahre ausserhalb")
        prot = protokoll(v, LAUF)
        shas = {hashlib.sha256(p.read_bytes()).hexdigest() for p in lief.glob("*.csv")}
        ok(len(prot) == 10 and {x["sha256"] for x in prot} == shas and all(x["feld"] == "pic" and x["skript"] == "phasenschalter/eingangspruefung.py" for x in prot),
           f"P2 Zugriffsprotokoll: zehn Eintraege mit Laufkennung, Feld und Pruefsumme ({len(prot)})")
        texte = aus.read_text(encoding="utf-8") + (aus.with_suffix(".md").read_text(encoding="utf-8") if aus.with_suffix(".md").exists() else "")
        ok("WOS:0" not in texte and "Wort1" not in texte and "Titel1" not in texte and "quantum widget" not in texte and "ORPHAN" not in texte,
           "P3 Ausgaben ohne UIDs, Titel und Abstracts")

        # P4: Maengel in einer Kopie
        m = tmp / "Lieferung defekt"
        shutil.copytree(lief, m)
        (m / "PIC_1990-2026 Countries.csv").unlink()
        txt = (m / "PIC_1990-2026_01.csv").read_text(encoding="utf-8").replace(",abstract,", ",Abstract_x,", 1)
        (m / "PIC_1990-2026_01.csv").write_text(txt, encoding="utf-8")
        txt = (m / "PIC_1990-2026 journals.csv").read_text(encoding="utf-8").replace("\n", ",\n")
        (m / "PIC_1990-2026 journals.csv").write_text(txt, encoding="utf-8")
        (m / "PIC_1990-2026_auto KW.csv").write_bytes(b"\xef\xbb\xbf" + (m / "PIC_1990-2026_auto KW.csv").read_bytes())
        (m / "PIC_1990-2026_manual KW.csv").write_bytes((m / "PIC_1990-2026_manual KW.csv").read_bytes() + b"WOS:X,caf\xe9\n")
        (m / "PIC_1990-2026 WoS Categories.csv").write_text('uid,topicNameL,RTW,CTW\nWOS:1,"offen,0.5,1\nWOS:2,a,1,1\n', encoding="utf-8")
        schreibe(m / "PIC_1990-2026 Adress Org.csv", ["uid", "orgList", "adrList"], [[u, "A", "B"] for u in uids[:5]], trenner=";")
        (m / "notizen.txt").write_text("Hinweise", encoding="utf-8")
        r = pruefe(v, ["--lieferung", str(m), "--feld", "pic", "--lauf", "E-20991231-M"])
        aus2 = v / "output_eingang_E-20991231-M" / "eingang_pic.json"
        e2 = json.loads(aus2.read_text(encoding="utf-8")) if aus2.exists() else {}
        bef = [x[1] for x in e2.get("befunde", [])]

        def da(*worte):
            return any(all(wo in x for wo in worte) for x in bef)

        ok(r.returncode == 1 and e2.get("urteil") == "AUFBAU UNVOLLSTAENDIG", f"P4 Maengel: Urteil unvollstaendig, Rueckgabe 1 ({r.stderr[-300:]})")
        for name, worte in (("fehlende Datei", ("Datei fehlt", "Countries")), ("fehlende Spalte", ("_01.csv", "abstract")),
                            ("Spalte ohne Namen", ("journals", "ohne Namen")), ("BOM", ("auto KW", "BOM")),
                            ("Kodierung", ("manual KW", "UTF-8")), ("kaputte Anfuehrungszeichen", ("WoS Categories", "nicht lesbar")),
                            ("anderes Trennzeichen", ("Adress Org", "Trennzeichen")), ("unerwartete Datei", ("unerwartete Datei", "notizen.txt"))):
            ok(da(*worte), f"P4 erkannt: {name}")

        # P5: zwei Exporte (QC) in einer Lieferung, mit Ueberschneidung
        z5 = tmp / "Lieferung QC"
        u1, u2 = uids[:150], uids[120:]
        export(z5 / "Teil A", "QC", "1990-2008", u1, [1990 + k % 19 for k in range(150)], 2, edition=False)
        export(z5 / "Teil B", "QC", "2009-2026", u2, [2009 + k % 18 for k in range(120)], 3, edition=False)
        r = pruefe(v, ["--lieferung", str(z5), "--feld", "qc", "--lauf", LAUF])
        e5 = json.loads((v / f"output_eingang_{LAUF}" / "eingang_qc.json").read_text(encoding="utf-8")) \
            if (v / f"output_eingang_{LAUF}" / "eingang_qc.json").exists() else {}
        bef = [x[1] for x in e5.get("befunde", [])]
        ok(r.returncode == 0 and len(e5.get("exporte", [])) == 2 and e5.get("exporte_zusammen", {}).get("in_mehreren_exporten") == 30
           and e5.get("exporte_zusammen", {}).get("eindeutige_uids") == 240 and not any("Praefix" in x for x in bef)
           and any("Edition mit Marcus klaeren" in x for x in bef),
           f"P5 zwei Exporte: beide erkannt, 30 UIDs in beiden, kein Praefix-Hinweis, Edition offen ({e5.get('exporte_zusammen')})")

        # P6: Vergleich mit einer frueheren Lieferung und Soll
        alt = tmp / "Lieferung alt"
        ua = uids[50:200] + [f"WOS:ALT{k}" for k in range(20)]
        ja = [jahre[50 + k] for k in range(150)] + [2000] * 20
        ja[0] = jahre[50] + 1
        wa = export(alt, "QC", "alt", ua, ja, 4, edition=False)
        alt_2000_fehlt = sum(1 for k in range(20) if f"WOS:ALT{k}" not in wa["jahr_ungueltig"])
        soll = tmp / "soll.json"
        sj = dict(soll_je)
        sj["2000"] = sj.get("2000", 0) + 7
        soll.write_text(json.dumps({"gesamt": w["zeilen"], "je_jahr": sj}), encoding="utf-8")
        r = pruefe(v, ["--lieferung", str(lief), "--feld", "pic", "--lauf", "E-20991231-V", "--vergleich", str(alt), "--soll", str(soll)])
        e6 = json.loads((v / "output_eingang_E-20991231-V" / "eingang_pic.json").read_text(encoding="utf-8")) \
            if (v / "output_eingang_E-20991231-V" / "eingang_pic.json").exists() else {}
        vg = e6.get("vergleich", {})
        ok(vg.get("uids_frueher") == 170 and vg.get("in_beiden") == 150 and vg.get("nur_frueher") == 20 and vg.get("nur_jetzt") == 90
           and vg.get("jahr_geaendert") == 1
           and vg.get("je_jahr_im_frueheren_fenster", {}).get("2000", {}).get("frueher_fehlt_jetzt") == alt_2000_fehlt,
           f"P6 Vergleich mit der frueheren Lieferung: gesamt, je Jahr, geaenderte Jahre ({ {k: vg.get(k) for k in ('uids_frueher', 'in_beiden', 'nur_frueher', 'nur_jetzt', 'jahr_geaendert')} })")
        s6 = e6.get("soll", {})
        ok(s6.get("gesamt", {}).get("gleich") is True and list(s6.get("je_jahr", {}).get("abweichend", {})) == ["2000"],
           f"P6 Soll: gesamt gleich, ein Jahr abweichend erkannt ({s6})")
        prot = protokoll(v, "E-20991231-V")
        ok(len(prot) == 11 and sum("Vergleich" in x["zweck"] for x in prot) == 1,
           "P6 Zugriffsprotokoll: auch die Basisdatei der frueheren Lieferung vorher eingetragen")

        # P7: Verweigerungen
        leer = tmp / "Lieferung leer"
        leer.mkdir()
        (leer / "liesmich.txt").write_text("x", encoding="utf-8")
        innen = v / f"output_eingang_E-20991231-I" / "Lieferung"
        shutil.copytree(lief, innen)
        for name, argv, erwartet in (
                ("Laufkennung", ["--lieferung", str(lief), "--feld", "pic", "--lauf", "e-1"], "--lauf"),
                ("Feld", ["--lieferung", str(lief), "--feld", "p i c", "--lauf", "E-20991231-X"], "--feld"),
                ("fehlender Ordner", ["--lieferung", str(tmp / "fehlt"), "--feld", "pic", "--lauf", "E-20991231-X"], "nicht gefunden"),
                ("zweite Pruefung", ["--lieferung", str(lief), "--feld", "pic", "--lauf", LAUF], "schon ein Ergebnis"),
                ("Lieferung im Ausgabeordner", ["--lieferung", str(innen), "--feld", "pic", "--lauf", "E-20991231-I"], "ineinander"),
                ("ohne Basisdatei", ["--lieferung", str(leer), "--feld", "pic", "--lauf", "E-20991231-L"], "Keine Basisdatei")):
            r = pruefe(v, argv)
            ok(r.returncode != 0 and erwartet in (r.stdout + r.stderr), f"P7 verweigert: {name} ({(r.stdout + r.stderr)[-150:]})")
        ok(not any(p.name.startswith("output_") or p.suffix in (".json", ".md") for p in lief.iterdir()),
           "P7 der Lieferordner bleibt ohne neue Dateien")
        # P8: abgeschnittene Referenzliste, Zeilengrenze, Werte in Spalten mit "index" im Namen
        sys.path.insert(0, str(HIER))
        import eingangspruefung as ep
        import pandas as pd
        lief8 = tmp / "Lieferung gekappt"
        u8 = [f"WOS:{k:015d}" for k in range(900)]
        j8 = [2001 + k % 26 for k in range(900)]                 # 2001 bis 2026, je Jahr 34 oder 35
        export(lief8, "QC", "k", u8, j8, 5)
        schreibe(lief8 / "QC_k References.csv", ["UID", "UID_ref"],
                 [[u, f"WOS:R{k}"] for k, (u, j) in enumerate(zip(u8, j8)) if j <= 2019 or k % 9 == 0])
        kw = (lief8 / "QC_k_manual KW.csv")
        schreibe(kw, ["uid", "manualtagList", "indexTerms"], [[u, "x|y", f"geheimbegriff{k % 40}"] for k, u in enumerate(u8)])
        r = pruefe(v, ["--lieferung", str(lief8), "--feld", "qc", "--lauf", "E-20991231-K"])
        aus8 = v / "output_eingang_E-20991231-K" / "eingang_qc.json"
        e8 = json.loads(aus8.read_text(encoding="utf-8")) if aus8.exists() else {}
        rf = (e8.get("exporte") or [{}])[0].get("referenzen", {})
        bef = [x for x in e8.get("befunde", []) if x[0] == "sperrt"]
        ok(r.returncode == 1 and rf.get("jahre_mit_wenig_referenzen") == list(range(2020, 2027)) and len(bef) == 1
           and "decken die Jahre 2020 bis 2026 kaum ab" in bef[0][1],
           f"P8 Referenzen ab 2020 fast ohne Eintrag: gesperrt, Jahre genannt ({bef})")
        je = rf.get("je_jahr_publikationen_und_mit_referenzen", {})
        # 2004 und 2017 haben im Generator keine Abstracts und fehlen deshalb
        ok(sorted(je) == [str(y) for y in range(2001, 2027) if y not in (2004, 2017)] and je["2001"][0] == je["2001"][1] and je["2026"][1] < je["2026"][0] / 2,
           f"P8 Abdeckung je Jahr im Ergebnis (2001: {je.get('2001')}, 2026: {je.get('2026')}, {len(je)} Jahre)")
        texte = aus8.read_text(encoding="utf-8") + aus8.with_suffix(".md").read_text(encoding="utf-8") + r.stdout
        ed = (e8.get("exporte") or [{}])[0].get("edition") or {}
        ok("geheimbegriff" not in texte and ed.get("manual_kw:indexTerms") == {"(andere Werte)": 900, "(verschiedene andere Werte)": 40}
           and set(ed.get("basis:edition", {})) == {"SCI-EXPANDED", "ESCI", "CPCI-S"},
           f"P8 Spalte indexTerms: nur Zahlen, keine Begriffe; bekannte Editionen weiter mit Namen ({ed.get('manual_kw:indexTerms')})")
        ok(ep.zaehle_editionen(pd.Series(["SCI-EXPANDED|CPCI-S", "ssci; ESCI", "Quantum widget", ""]))
           == {"SCI-EXPANDED": 1, "CPCI-S": 1, "ssci": 1, "ESCI": 1, "(andere Werte)": 2, "(verschiedene andere Werte)": 2},
           "P8 Listen von Editionen getrennt gezaehlt")
        ok([ep.nahe_zeilengrenze(n) for n in (1048576, 1048575, 1048219, 1047576, 1047575, 1048577, 2480387)]
           == [True, True, True, True, False, False, False], "P8 Zeilengrenze: auch die Liste vom Mai (1.048.219 Zeilen) faellt auf")
        ok(ep.jahre_kurz([2016, 2017, 2018, 2021]) == "2016 bis 2018, 2021" and ep.jahre_kurz([]) == "" and ep.jahre_kurz([1999]) == "1999",
           "P8 Jahre in Kurzform")
        je, duenn = ep.referenzen_je_jahr(pd.Series([1980] * 5 + [2000] * 40 + [2001] * 40 + [2002] * 40),
                                          pd.Series([False] * 5 + [True] * 38 + [False] * 2 + [True] * 25 + [False] * 15 + [True] * 10 + [False] * 30))
        ok(duenn == [2002] and je["1980"] == [5, 0], "P8 wenige Publikationen und maessige Luecken sperren nicht, ein Anteil unter der Haelfte schon")
        with open(lief8 / "QC_k References.csv", "w", encoding="utf-8") as f:
            f.write("UID,UID_ref\n")
            f.write("".join(f"{u8[k % 900]},R{k}\n" for k in range(1048576 - 357)))
        r = pruefe(v, ["--lieferung", str(lief8), "--feld", "qc", "--lauf", "E-20991231-G"])
        ok(r.returncode == 1 and "QC_k References.csv endet nach 1048219 Datensaetzen, knapp an der Grenze von 1048576 Zeilen" in r.stdout
           and "kaum ab" not in r.stdout, f"P8 Datei an der Zeilengrenze: gesperrt, auch bei voller Abdeckung ({r.stdout[-260:]})")
    fehler = [t for bb, t in ERGEBNIS if not bb]
    text = "\n".join([f"T1 Eingangspruefung: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler"]
                     + [("ok     " if bb else "FEHLER ") + t for bb, t in ERGEBNIS]) + "\n"
    if a.protokoll:
        Path(a.protokoll).write_text(text, encoding="utf-8")
    print(text, end="")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
