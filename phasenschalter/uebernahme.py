#!/usr/bin/env python3
# uebernahme.py: legt die Dateien einer KATI-Lieferung im Aufbau vom 17.12.2026 unter den Namen ab, die die Aufbereitung
# der Pipeline liest (prepare_kati_data.prepare_phase: QC_<Tag>_01.csv und Zusatzdateien). Die Pipeline bleibt unveraendert.
#
#   <Praefix>_GeneralData.csv  ->  QC_<Tag>_01.csv
#   <Praefix>_Journals.csv     ->  QC_<Tag> journals.csv
#   <Praefix>_AutoKey.csv      ->  QC_<Tag>_auto KW.csv
#   <Praefix>_ManKey.csv       ->  QC_<Tag>_manual KW.csv
#   <Praefix>_WoSCat.csv       ->  QC_<Tag> WoS Categories.csv
#   <Praefix>_Affiliation.csv  ->  QC_<Tag> Adress Org.csv
#   <Praefix>_Authors.csv      ->  QC_<Tag> Authors ORCID.csv
#   <Praefix>_CitNW.csv        ->  QC_<Tag> References.csv      (oder mehrere Teile mit --referenzen: Vereinigung ueber
#                                                                 das Paar UID, UID_ref; geschrieben nur diese zwei Spalten)
#   --laender, --citation-topics (falls nachgeliefert)  ->  QC_<Tag> Countries.csv, QC_<Tag> Citation Topics.csv
#
# "QC_" ist dabei der feste Anfang der Dateinamen, den die Aufbereitung erwartet; das Feld steht im Tag.
# Ohne Regeln ist die Uebernahme eine reine Kopie (jede Zieldatei bytegleich zur Quelle). Regeln wirken nur auf die
# Basisdatei und lassen jede behaltene Zeile bytegleich:
#   --klasse zeitschrift     Publikationen mit einem Proceedings- oder Buchtyp in der Typenliste entfallen
#   --jahr-bis JJJJ          Publikationen mit spaeterem Jahr entfallen
#   --zwei-jahre frueheres   steht eine Kennung mit mehreren Jahren in der Basis, bleibt nur die Zeile mit dem fruehesten
#   --ohne-basis DATEI       Publikationen, deren Kennung auch in dieser Basisdatei eines anderen Feldes steht, entfallen; die
#                            Datei ist die schon uebernommene Basis (QC_<Tag>_01.csv), damit fuer beide Felder dieselben Regeln
#                            gelten. Fuer die Kontrollrechnung ohne gemeinsame Publikationen (Vorabfestlegung, Abschnitt 3)
# Zusatzdateien werden nie gefiltert; die Aufbereitung verknuepft sie ueber die Kennung mit der Basis.
#
# Entstanden am 17.12.2026 ausserhalb der Pipeline (Uebernahme_Lieferung_17_12); seit dem Pruefbericht vom 21.12.2026 (Nr. 10)
# gehoert das Skript zum Repo. Fuer ein neues Feld den Beleg in den KATI-Ordner legen und in der Phasentabelle unter kati.beleg
# nennen (Pfad unter dem Ordner von --kati): Der Treiber prueft dann, ob die Dateien die der Uebernahme sind, und traegt die
# Regeln in die Herkunft ein. Endet eine Datei knapp vor oder auf 1.048.576 Zeilen, meldet das Skript es.
#
# Es wird nichts Inhaltliches gerechnet. Ausgegeben und im Beleg gespeichert werden nur Zahlen, Dateinamen, Pruefsummen,
# Jahre und Dokumentklassen. Jeder Lesezugriff steht vorher im Zugriffsprotokoll. In den Lieferordner wird nie geschrieben,
# vorhandene Zieldateien werden nie ueberschrieben. Nur Standardbibliothek. Aufruf mit python3 -I -B.
#
# Aufruf im Pipelineordner:
#   python3 -I -B phasenschalter/uebernahme.py plan --lieferung <Ordner> --praefix PIC --tag PIC_1970-2026 --ziel <Ordner>
#   python3 -I -B phasenschalter/uebernahme.py lauf --lieferung <Ordner> --praefix PIC --tag PIC_1970-2026 --ziel <Ordner>
#           --feld pic --lauf <Laufkennung> --beleg <Datei .json>
#           [--klasse zeitschrift] [--jahr-bis 2026] [--zwei-jahre frueheres] [--ohne-basis <Datei>] [--referenzen <Datei> ...]
#           [--laender <Datei>] [--citation-topics <Datei>] [--protokoll <zugriffsprotokoll.jsonl>] [--wurzel <Pipelineordner>]
#   python3 -I -B phasenschalter/uebernahme.py pruefe --beleg <Datei .json> --ziel <Ordner>
import argparse
import csv
import hashlib
import json
import os
import sys
import time
from collections import Counter
from pathlib import Path

SKRIPT = "phasenschalter/uebernahme.py"
V26 = Path(__file__).resolve().parent.parent
ZEILENGRENZE = 1 << 20          # Zeilen eines Tabellenblatts; so endeten schon zwei Referenzlisten des Projekts
ZEILENGRENZE_NAEHE = 1000
ARTEN = (("basis", "GeneralData", "QC_{tag}_01.csv"), ("journals", "Journals", "QC_{tag} journals.csv"),
         ("auto_kw", "AutoKey", "QC_{tag}_auto KW.csv"), ("manual_kw", "ManKey", "QC_{tag}_manual KW.csv"),
         ("wos_kategorien", "WoSCat", "QC_{tag} WoS Categories.csv"), ("adressen", "Affiliation", "QC_{tag} Adress Org.csv"),
         ("autoren", "Authors", "QC_{tag} Authors ORCID.csv"), ("referenzen", "CitNW", "QC_{tag} References.csv"))
ZUSATZ = (("laender", "QC_{tag} Countries.csv"), ("citation_topics", "QC_{tag} Citation Topics.csv"))
KODIERUNG = dict(encoding="utf-8", errors="surrogateescape", newline="")


class Abbruch(SystemExit):
    pass


def jetzt():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def pruefsumme(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def protokolliere(a, pfad, sha, zweck):
    p = Path(pfad).resolve()
    e = {"zeit_utc": jetzt(), "datei": os.path.relpath(p, Path(a.wurzel).resolve()), "groesse": p.stat().st_size, "sha256": sha,
         "zweck": zweck, "skript": SKRIPT, "phase": None, "lauf": a.lauf, "feld": a.feld}
    with open(a.protokoll, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def klasse_von(wert):
    """Wie in der Bestandsaufnahme (vertiefung.klasse_von): Klasse aus der Typenliste, Early Access ist kein Typ."""
    typen = [t.strip().lower() for t in (wert or "").split("|") if t.strip() and t.strip().lower() != "early access article"]
    if not typen:
        return "ohne typ"
    if any("proceeding" in t for t in typen):
        return "proceedings"
    if any("book" in t or "chapter" in t for t in typen):
        return "buch"
    return "zeitschrift"


class Zeilen:
    """Reicht dem CSV-Leser Zeile um Zeile und merkt sich die rohen Zeilen des laufenden Datensatzes."""

    def __init__(self, f):
        self.f, self.roh = f, []

    def __iter__(self):
        return self

    def __next__(self):
        z = self.f.readline()
        if z == "":
            raise StopIteration
        self.roh.append(z)
        return z


def datensaetze(pfad):
    """Liefert (Felder, rohe Zeilen) je Datensatz; die rohen Zeilen ergeben aneinandergehaengt wieder die Datei."""
    csv.field_size_limit(2 ** 31 - 1)
    with open(pfad, "r", **KODIERUNG) as f:
        z = Zeilen(f)
        for felder in csv.reader(z, skipinitialspace=True):
            roh, z.roh = z.roh, []
            yield felder, roh


def ganz(s):
    try:
        return int(str(s).strip())
    except ValueError:
        return None


def ziele(a):
    lief, ziel = Path(a.lieferung), Path(a.ziel)
    plan = []
    for art, name, muster in ARTEN:
        if art == "referenzen" and a.referenzen:
            quellen = [Path(x) for x in a.referenzen]
        else:
            quellen = [lief / f"{a.praefix}_{name}.csv"]
        plan.append((art, quellen, ziel / muster.format(tag=a.tag)))
    for art, muster in ZUSATZ:
        q = getattr(a, art, None)
        if q:
            plan.append((art, [Path(q)], ziel / muster.format(tag=a.tag)))
    return plan


def zeige_plan(a):
    """Oeffnet keine Datei: zeigt nur, was wohin kaeme."""
    for art, quellen, ziel in ziele(a):
        for q in quellen:
            print(f"{art:15s} {q.name:28s} {'da' if q.is_file() else 'FEHLT':5s} -> {ziel.name}{' (Ziel existiert schon)' if ziel.exists() else ''}")
    return 0


def nahe_zeilengrenze(n):
    """Endet eine Datei mit n Datenzeilen knapp vor oder auf der Zeilengrenze? Dann ist sie vermutlich abgeschnitten."""
    return ZEILENGRENZE - ZEILENGRENZE_NAEHE <= n <= ZEILENGRENZE


def kopiere(quelle, ziel):
    """Bytegleiche Kopie; zaehlt dabei die Datenzeilen (ohne Kopfzeile)."""
    umbrueche, letztes = 0, b"\n"
    with open(quelle, "rb") as f, open(ziel, "xb") as g:
        for b in iter(lambda: f.read(1 << 20), b""):
            umbrueche += b.count(b"\n")
            letztes = b[-1:]
            g.write(b)
    zeilen = umbrueche + (0 if letztes == b"\n" else 1)
    return {"datenzeilen": max(zeilen - 1, 0), "genau_zwei_hoch_20_zeilen": zeilen - 1 == 1 << 20}


def spalten(kopf):
    return {c.strip().strip('"').lstrip("\ufeff").strip().lower(): i for i, c in enumerate(kopf)}


def kennungen(pfad):
    """Alle Kennungen einer Basisdatei (fuer --ohne-basis)."""
    it = datensaetze(pfad)
    kopf, _ = next(it)
    i = spalten(kopf).get("uid")
    if i is None:
        raise Abbruch("Basisdatei des anderen Feldes ohne Spalte uid: " + Path(pfad).name)
    return {felder[i].strip() for felder, _ in it if len(felder) == len(kopf)} - {""}


def uebernimm_basis(a, quelle, ziel, fremd=None):
    """Schreibt die Basisdatei; ohne Regeln bytegleich, mit Regeln ohne die ausgeschlossenen Datensaetze. fremd: Kennungen
    eines anderen Feldes, die entfallen; gezaehlt wird nur, was nach den uebrigen Regeln geblieben waere."""
    regeln = a.klasse != "alle" or a.jahr_bis is not None or a.zwei_jahre != "erstes" or fremd is not None
    it = datensaetze(quelle)
    kopf, kopf_roh = next(it)
    idx = spalten(kopf)
    for noetig in ("uid", "year", "doctypelist"):
        if noetig not in idx:
            raise Abbruch(f"Basisdatei ohne Spalte {noetig}")
    # erster Durchgang: Zeilen je Kennung und fruehestes Jahr
    zeilen_je, fruehestes = Counter(), {}
    for felder, _ in it:
        if len(felder) != len(kopf):
            continue
        u, j = felder[idx["uid"]].strip(), ganz(felder[idx["year"]])
        zeilen_je[u] += 1
        if j is not None and (u not in fruehestes or j < fruehestes[u]):
            fruehestes[u] = j
    z = Counter()
    behalten_fuer = set()
    kennungen_aus = set()
    with open(ziel, "x", **KODIERUNG) as g:
        g.write("".join(kopf_roh))
        for felder, roh in datensaetze(quelle):
            if z["gelesen"] == 0 and z["kopf"] == 0:
                z["kopf"] = 1
                continue
            z["gelesen"] += 1
            if len(felder) != len(kopf):
                z["abweichende_feldzahl_unveraendert_behalten"] += 1
                g.write("".join(roh))
                z["geschrieben"] += 1
                continue
            u, j = felder[idx["uid"]].strip(), ganz(felder[idx["year"]])
            kl = klasse_von(felder[idx["doctypelist"]])
            z["klasse_" + kl] += 1
            grund = None
            if a.klasse == "zeitschrift" and kl != "zeitschrift":
                grund = "entfaellt_klasse_" + kl
            elif a.jahr_bis is not None and j is not None and j > a.jahr_bis:
                grund = "entfaellt_jahr_nach_%d" % a.jahr_bis
            elif a.zwei_jahre == "frueheres" and zeilen_je[u] > 1:
                if j != fruehestes.get(u) or u in behalten_fuer:
                    grund = "entfaellt_weitere_zeile_der_kennung"
                else:
                    behalten_fuer.add(u)
            if grund is None and fremd is not None and u in fremd:
                grund = "entfaellt_auch_im_anderen_feld"
            if grund:
                z[grund] += 1
                continue
            g.write("".join(roh))
            z["geschrieben"] += 1
            kennungen_aus.add(u)
    del z["kopf"]
    return {"regeln_wirksam": regeln, "datensaetze_gelesen": z["gelesen"], "datensaetze_geschrieben": z["geschrieben"],
            "kennungen_gelesen": len(zeilen_je), "kennungen_geschrieben": len(kennungen_aus),
            "kennungen_mit_mehreren_zeilen": sum(1 for n in zeilen_je.values() if n > 1),
            "zaehlung": {k: v for k, v in sorted(z.items()) if k not in ("gelesen", "geschrieben")}}


def uebernimm_referenzteile(quellen, ziel):
    """Vereinigt mehrere Teile der Referenzliste ueber das Paar (UID, UID_ref). Geschrieben werden nur diese zwei Spalten;
    step02b_run_with_kati liest genau sie. Ein Paar, das in mehreren Teilen steht, wird einmal geschrieben."""
    csv.field_size_limit(2 ** 31 - 1)
    gesehen = set()
    teile = []
    with open(ziel, "x", **KODIERUNG) as g:
        w = csv.writer(g, lineterminator="\n")
        w.writerow(["UID", "UID_ref"])
        for q in quellen:
            z = Counter()
            with open(q, "r", **KODIERUNG) as f:
                r = csv.reader(f, skipinitialspace=True)
                kopf = [c.strip().strip('"').lstrip("\ufeff").strip() for c in next(r)]
                if "UID" not in kopf or "UID_ref" not in kopf:
                    raise Abbruch("Referenzteil ohne die Spalten UID und UID_ref: " + q.name)
                iu, ir = kopf.index("UID"), kopf.index("UID_ref")
                for row in r:
                    if not row:
                        continue
                    z["datenzeilen"] += 1
                    if len(row) != len(kopf):
                        z["abweichende_feldzahl_weggelassen"] += 1
                        continue
                    u, ref = row[iu].strip(), row[ir].strip()
                    if not u or not ref:
                        z["ohne_kennung_weggelassen"] += 1
                        continue
                    h = hashlib.blake2b((u + "\t" + ref).encode("utf-8", "surrogateescape"), digest_size=10).digest()
                    if h in gesehen:
                        z["paar_schon_da"] += 1
                        continue
                    gesehen.add(h)
                    w.writerow([u, ref])
                    z["geschrieben"] += 1
            teile.append({"quelle": q.name, "datenzeilen": z["datenzeilen"], "geschrieben": z["geschrieben"], "paar_schon_da": z["paar_schon_da"],
                          "abweichende_feldzahl_weggelassen": z["abweichende_feldzahl_weggelassen"],
                          "ohne_kennung_weggelassen": z["ohne_kennung_weggelassen"],
                          "genau_zwei_hoch_20_zeilen": z["datenzeilen"] == 1 << 20})
    return {"teile": teile, "paare_geschrieben": len(gesehen), "spalten_ziel": ["UID", "UID_ref"]}


def lauf(a):
    plan = ziele(a)
    lief, ziel = Path(a.lieferung).resolve(), Path(a.ziel).resolve()
    if ziel == lief or lief in ziel.parents or ziel in lief.parents:
        raise Abbruch("Ziel und Lieferordner muessen getrennt sein")
    fehlend = [q.name for _, quellen, _ in plan for q in quellen if not q.is_file()]
    andere = Path(a.ohne_basis) if a.ohne_basis else None
    if andere is not None and not andere.is_file():
        fehlend.append(andere.name)
    if fehlend:
        raise Abbruch("Quelle fehlt: " + ", ".join(fehlend))
    vorhanden = [z.name for _, _, z in plan if z.exists()]
    if vorhanden:
        raise Abbruch("Ziel existiert schon, nichts geschrieben: " + ", ".join(vorhanden))
    beleg = Path(a.beleg)
    if beleg.exists():
        raise Abbruch("Beleg existiert schon, nichts geschrieben: " + beleg.name)
    ziel.mkdir(parents=True, exist_ok=True)
    erg = {"lauf": a.lauf, "feld": a.feld, "zeit_utc": jetzt(), "praefix": a.praefix, "tag": a.tag,
           "regeln": {"klasse": a.klasse, "jahr_bis": a.jahr_bis, "zwei_jahre": a.zwei_jahre}, "dateien": []}
    fremd = None
    if andere is not None:
        s = pruefsumme(andere)
        protokolliere(a, andere, s, "Kennungen eines anderen Feldes (Uebernahme ohne gemeinsame Publikationen)")
        fremd = kennungen(andere)
        erg["regeln"]["ohne_basis"] = {"datei": andere.name, "sha256": s, "kennungen": len(fremd)}
    for art, quellen, z in plan:
        shas = []
        for q in quellen:
            s = pruefsumme(q)
            protokolliere(a, q, s, f"Uebernahme der Lieferung ({art})")
            shas.append(s)
        e = {"art": art, "quelle": [q.name for q in quellen], "quelle_sha256": shas, "quelle_bytes": [q.stat().st_size for q in quellen],
             "ziel": z.name}
        if art == "basis":
            e.update(uebernimm_basis(a, quellen[0], z, fremd))
        elif len(quellen) > 1:
            if art != "referenzen":
                raise Abbruch("mehrere Teile gibt es nur fuer die Referenzen")
            e.update(uebernimm_referenzteile(quellen, z))
        else:
            e.update(kopiere(quellen[0], z))
        e["ziel_sha256"], e["ziel_bytes"] = pruefsumme(z), z.stat().st_size
        e["bytegleich"] = len(quellen) == 1 and e["ziel_sha256"] == shas[0]
        erg["dateien"].append(e)
        print(f"{art:15s} -> {z.name}: {e['ziel_bytes']} Bytes, {'bytegleich' if e['bytegleich'] else 'veraendert'}")
        zahlen = ([(t["quelle"], t["datenzeilen"]) for t in e["teile"]] if "teile" in e
                  else [(quellen[0].name, e.get("datenzeilen", e.get("datensaetze_gelesen", 0)))])
        e["nahe_der_zeilengrenze"] = [q for q, n in zahlen if nahe_zeilengrenze(n)]
        for q in e["nahe_der_zeilengrenze"]:
            print(f"ACHTUNG: {q} endet knapp an der Grenze von {ZEILENGRENZE} Zeilen; vermutlich abgeschnitten")
    beleg.parent.mkdir(parents=True, exist_ok=True)
    beleg.write_text(json.dumps(erg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    b = next(e for e in erg["dateien"] if e["art"] == "basis")
    print(f"Basis: {b['datensaetze_gelesen']} Datensaetze gelesen, {b['datensaetze_geschrieben']} geschrieben; Beleg {beleg.name}")
    if fremd is not None:
        print(f"Ohne die Publikationen aus {andere.name}: {b['zaehlung'].get('entfaellt_auch_im_anderen_feld', 0)} entfallen")
    return 0


def pruefe(a):
    """Vergleicht die Zieldateien mit dem Beleg (Pruefsummen); liest die Zieldateien nur als Bytes."""
    erg = json.loads(Path(a.beleg).read_text(encoding="utf-8"))
    ok = True
    for e in erg["dateien"]:
        z = Path(a.ziel) / e["ziel"]
        gut = z.is_file() and pruefsumme(z) == e["ziel_sha256"]
        ok &= gut
        print(f"{e['art']:15s} {e['ziel']}: {'wie im Beleg' if gut else 'ABWEICHUNG'}")
    print("UEBERNAHME WIE IM BELEG" if ok else "UEBERNAHME WEICHT AB")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="befehl", required=True)
    for name in ("plan", "lauf"):
        p = sub.add_parser(name)
        for n in ("--lieferung", "--praefix", "--tag", "--ziel"):
            p.add_argument(n, required=True)
        p.add_argument("--referenzen", nargs="*", default=[])
        p.add_argument("--laender", default=None)
        p.add_argument("--citation-topics", dest="citation_topics", default=None)
        if name == "lauf":
            for n in ("--feld", "--lauf", "--beleg"):
                p.add_argument(n, required=True)
            p.add_argument("--protokoll", default=str(V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"))
            p.add_argument("--wurzel", default=str(V26))
            p.add_argument("--klasse", choices=("alle", "zeitschrift"), default="alle")
            p.add_argument("--jahr-bis", dest="jahr_bis", type=int, default=None)
            p.add_argument("--zwei-jahre", dest="zwei_jahre", choices=("erstes", "frueheres"), default="erstes")
            p.add_argument("--ohne-basis", dest="ohne_basis", default=None)
    p = sub.add_parser("pruefe")
    for n in ("--beleg", "--ziel"):
        p.add_argument(n, required=True)
    a = ap.parse_args()
    if a.befehl != "pruefe" and (not a.tag.strip() or any(c in a.tag for c in "/\\")):
        raise Abbruch("Tag unzulaessig")
    return {"plan": zeige_plan, "lauf": lauf, "pruefe": pruefe}[a.befehl](a)


if __name__ == "__main__":
    sys.exit(main())
