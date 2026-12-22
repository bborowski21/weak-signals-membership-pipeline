#!/usr/bin/env python3
"""Eingangspruefung einer KATI-Lieferung (Fahrplan Rang 10): nur Aufbau und Umfang der Lieferung, vor Teil 2b und
Nachtrag 1 (Projektprotokoll, 04.12. (5): Felder, Edition, Zaehlungen, Jahre, Referenzen, Abzugstag). Die Nachtraege nennen
spaeter, was vor ihnen angesehen wurde; deshalb rechnet die Pruefung nichts Inhaltliches (keine Texte, keine Einheiten,
keine Indikatoren) und gibt nur Zahlen, Spaltennamen, Dateinamen und Dokumenttypen aus, keine Titel, Abstracts oder UIDs.

Erwartet wird je Export der Aufbau, den prepare_kati_data.prepare_phase liest (<Praefix>_<Tag>_01.csv und neun Zusatzdateien
mit denselben Spalten wie in der Lieferung vom Mai 2026). Geprueft werden:
  Dateien      vorhanden, fehlend, unerwartet; Groesse, Zeitstempel (Hinweis auf den Abzugstag), SHA-256, Kodierung, BOM
  Spalten      je Datei die von der Pipeline gelesenen Spalten; fehlende sperren die Aufbereitung, weitere nur Hinweis
  Basisdatei   Datensaetze, eindeutige UIDs, Dubletten, leere Abstracts, Jahre (je Jahr, ausserhalb des Fensters, ohne Jahr),
               Dokumenttypen (wie clean_doctype der Aufbereitung), Feldabdeckung, voraussichtlicher Umfang nach der Aufbereitung
  Zusatzdateien Abdeckung der Basis-UIDs, verwaiste UIDs, Zeilen je UID, Anteil gefuellter Werte
  Zeilengrenze eine Datei, die knapp vor oder auf 1.048.576 Zeilen endet, ist vermutlich abgeschnitten (sperrt)
  Referenzen   Zeilen, zitierende UIDs, Abdeckung, Referenzen je UID; Abdeckung je Jahr unter den Publikationen mit Abstract:
               Jahre weit unter den uebrigen deuten auf eine abgeschnittene Liste (sperrt)
  Edition      Spalten, deren Namen auf Edition oder Datenbank deuten, mit Zaehlung der bekannten Editionen; andere Werte nur als
               Zahl, weil sie Begriffe aus Datensaetzen sein koennen; ohne solche Spalte Hinweis zur Klaerung
  Vergleich    mit --vergleich: UIDs gegen eine fruehere Lieferung (nur Basisdateien), gesamt und je Jahr
  Soll         mit --soll: erwartete Zahlen (gesamt, je Jahr) gegen die Basisdatei
Jeder Lesezugriff steht vorher mit Laufkennung und Feld im Zugriffsprotokoll der explorativen Auswertungen
(output_v26_explorativ/zugriffsprotokoll.jsonl). Mit --plan nur die Inventur nach Dateinamen, ohne eine Datei zu oeffnen.
Die Pruefung schreibt nie in den Lieferordner, nur nach output_eingang_<Laufkennung>/.

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/eingangspruefung.py --lieferung "<Ordner>" --feld <Name> --lauf E-JJJJMMTT --plan
  python3 -I -B phasenschalter/eingangspruefung.py --lieferung "<Ordner>" --feld <Name> --lauf E-JJJJMMTT
          [--fenster 1990 2026] [--vergleich "<fruehere Lieferung>" ...] [--soll <JSON>]
Ergebnis: output_eingang_<Laufkennung>/eingang_<Feld>.json und eingang_<Feld>.md; Urteil zum Aufbau in der letzten Zeile.
"""
import argparse
import codecs
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26 = HIER.parent
PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
LAUF_MUSTER = r"[A-Z]+-\d{8}(-[A-Za-z0-9]+)?"
FELD_MUSTER = r"[A-Za-z0-9_]+"
BASIS = re.compile(r"^(?P<praefix>[^_/]+)_(?P<tag>.+)_01\.csv$")

# Dateien je Export und die Spalten, die die Pipeline liest (prepare_kati_data.prepare_phase, step02b_run_with_kati)
ERWARTET = {
    "basis": ("{p}_{t}_01.csv", ["UID", "title", "year", "abstract", "docTypeList", "timescited", "doi"]),
    "journals": ("{p}_{t} journals.csv", ["UID", "journal"]),
    "auto_kw": ("{p}_{t}_auto KW.csv", ["uid", "autotagList"]),
    "manual_kw": ("{p}_{t}_manual KW.csv", ["uid", "manualtagList"]),
    "wos_kategorien": ("{p}_{t} WoS Categories.csv", ["uid", "topicNameL", "RTW", "CTW"]),
    "adressen": ("{p}_{t} Adress Org.csv", ["uid", "orgList", "adrList"]),
    "laender": ("{p}_{t} Countries.csv", ["uid", "countryList", "countryCount"]),
    "citation_topics": ("{p}_{t} Citation Topics.csv", ["UID", "cTopicLabel", "type"]),
    "autoren": ("{p}_{t} Authors ORCID.csv", ["uid", "author", "orcid"]),
    "referenzen": ("{p}_{t} References.csv", ["UID", "UID_ref"]),
}
ZAHLSPALTEN = {"RTW", "CTW", "countryCount", "timescited"}
EDITION = re.compile(r"edition|collection|database|datenbank|index|source_?db", re.I)
# Editionen des Web of Science, Kuerzel und Namen; nur diese Werte gibt die Pruefung aus
EDITIONEN = {x.lower() for x in (
    "SCI-EXPANDED", "SCIE", "SCI", "SSCI", "AHCI", "A&HCI", "ESCI", "CPCI-S", "CPCI-SSH", "ISTP", "ISSHP", "BKCI-S", "BKCI-SSH",
    "BSCI", "BHCI", "CCR-EXPANDED", "IC", "WOS", "WOSCC", "Web of Science Core Collection", "Science Citation Index Expanded",
    "Science Citation Index", "Social Sciences Citation Index", "Arts & Humanities Citation Index",
    "Emerging Sources Citation Index", "Conference Proceedings Citation Index - Science",
    "Conference Proceedings Citation Index - Social Science & Humanities", "Book Citation Index - Science",
    "Book Citation Index - Social Sciences & Humanities")}
ZEILENGRENZE = 1 << 20         # Zeilen eines Tabellenblatts; so endeten schon zwei Referenzlisten des Projekts
ZEILENGRENZE_NAEHE = 1000
JAHR_MIN_PUBLIKATIONEN = 20    # Abdeckung der Referenzen je Jahr erst ab so vielen Publikationen beurteilen
IGNORIERT = {".DS_Store", "Thumbs.db", "desktop.ini"}


class Abbruch(SystemExit):
    pass


def jetzt():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def utc(ts):
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(ts))


def protokolliere(pfad, sha, zweck, lauf, feld):
    """Vor dem Lesen: Eintrag ins Zugriffsprotokoll der explorativen Auswertungen (Format wie wiedergabe.protokolliere).
    Die Pruefsumme wird vorher in einem eigenen Durchgang gebildet, der nur Bytes zaehlt."""
    p = Path(pfad).resolve()
    e = {"zeit_utc": jetzt(), "datei": os.path.relpath(p, V26.resolve()), "groesse": p.stat().st_size, "sha256": sha,
         "zweck": zweck, "skript": "phasenschalter/eingangspruefung.py", "phase": None, "lauf": lauf, "feld": feld}
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with open(PROTOKOLL, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())


def pruefsumme(p):
    """SHA-256 fuer den Eintrag ins Zugriffsprotokoll (wie phase.lies: Pruefsumme vor dem Eintrag, Lesen danach)."""
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def bytes_pruefen(p):
    """Zeilenumbrueche, BOM und Kodierung aus den Bytes (nach dem Eintrag; gibt keine Inhalte aus)."""
    zeilen, anfang, utf8 = 0, b"", True
    dec = codecs.getincrementaldecoder("utf-8")()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            if not anfang:
                anfang = b[:3]
            zeilen += b.count(b"\n")
            if utf8:
                try:
                    dec.decode(b)
                except UnicodeDecodeError:
                    utf8 = False
    if utf8:
        try:
            dec.decode(b"", final=True)
        except UnicodeDecodeError:
            utf8 = False
    return {"zeilenumbrueche": zeilen, "bom": anfang == b"\xef\xbb\xbf", "utf8": utf8}


def normuid(s):
    return s.strip().strip('"').strip() if isinstance(s, str) else s


def lies_csv(p):
    """Wie prepare_kati_data._read_kati_csv, aber alles als Text: Spaltennamen ohne Leerraum, Spalten 'Unnamed' getrennt."""
    import pandas as pd
    df = pd.read_csv(p, skipinitialspace=True, dtype=str, keep_default_na=False, encoding="utf-8")
    roh = [str(c) for c in df.columns]
    df.columns = [c.strip().strip('"') for c in roh]
    unnamed = [c for c in df.columns if c.startswith("Unnamed")]
    df = df.loc[:, [c for c in df.columns if not c.startswith("Unnamed")]]
    return df, unnamed


def gefuellt(s):
    return s.astype(str).str.strip().replace({"nan": "", "None": ""}).ne("")


def anteil(n, m):
    return None if not m else round(n / m, 4)


def nahe_zeilengrenze(n):
    """Endet eine Datei mit n Datensaetzen knapp vor oder auf der Zeilengrenze (mit oder ohne Kopfzeile gezaehlt)?"""
    return ZEILENGRENZE - ZEILENGRENZE_NAEHE <= n <= ZEILENGRENZE


def zaehle_editionen(spalte):
    """Zaehlt bekannte Editionen; andere Werte nur als Zahl, ohne sie zu nennen. Listen mit | oder ; werden getrennt."""
    bekannt, andere, verschiedene = {}, 0, set()
    for wert, n in spalte.astype(str).str.strip().value_counts().items():
        teile = [t.strip() for t in re.split(r"[|;]", wert) if t.strip()]
        if teile and all(t.lower().replace("\u2013", "-") in EDITIONEN for t in teile):
            for t in teile:
                bekannt[t] = bekannt.get(t, 0) + int(n)
        else:
            andere += int(n)
            verschiedene.add(wert)
    if andere:
        bekannt["(andere Werte)"] = andere
        bekannt["(verschiedene andere Werte)"] = len(verschiedene)
    return bekannt


def referenzen_je_jahr(jahr, mit_referenz):
    """Anteil der Publikationen mit Referenzen je Jahr. Rueckgabe ({Jahr: [Publikationen, davon mit Referenzen]}, auffaellige
    Jahre): Jahre mit genug Publikationen, deren Anteil unter der Haelfte des oberen Viertels liegt."""
    import pandas as pd
    t = pd.DataFrame({"jahr": pd.to_numeric(jahr, errors="coerce"), "ref": mit_referenz}).dropna(subset=["jahr"])
    g = t.groupby(t["jahr"].astype(int))["ref"].agg(["size", "sum"])
    je = {str(y): [int(z["size"]), int(z["sum"])] for y, z in g.iterrows()}
    gross = (g["sum"] / g["size"])[g["size"] >= JAHR_MIN_PUBLIKATIONEN]
    grenze = 0.5 * float(gross.quantile(0.75)) if len(gross) else 0.0
    return je, [int(y) for y, a in gross.items() if a < grenze]


def jahre_kurz(jahre):
    """[2016, 2017, 2018, 2021] gibt '2016 bis 2018, 2021'."""
    aus, start, vor = [], None, None
    for y in list(jahre) + [None]:
        if start is not None and (y is None or y != vor + 1):
            aus.append(str(start) if start == vor else f"{start} bis {vor}")
            start = None
        if start is None:
            start = y
        vor = y
    return ", ".join(aus)


def quantile(werte):
    import numpy as np
    if not len(werte):
        return None
    q = np.quantile(np.asarray(werte, dtype=float), [0, 0.5, 0.9, 1])
    return {"min": float(q[0]), "median": float(q[1]), "p90": float(q[2]), "max": float(q[3]),
            "mittel": round(float(np.mean(werte)), 3)}


def clean_doctype_funktion():
    """clean_doctype aus prepare_kati_data, damit die Zaehlung der Aufbereitung folgt."""
    sys.path.insert(0, str(V26))
    import prepare_kati_data as pk
    return pk.clean_doctype


# ---------------------------------------------------------------- Inventur

def inventur(ordner):
    """Exporte im Ordner (rekursiv) nach Basisdateien; dazu alle uebrigen Dateien. Oeffnet keine Datei."""
    ordner = Path(ordner)
    alle = sorted(p for p in ordner.rglob("*") if p.is_file() and p.name not in IGNORIERT and not p.name.startswith("._"))
    exporte, zugeordnet = [], set()
    for p in alle:
        m = BASIS.match(p.name)
        if not m:
            continue
        pr, tg = m.group("praefix"), m.group("tag")
        dateien = {}
        for art, (muster, _) in ERWARTET.items():
            q = p.parent / muster.format(p=pr, t=tg)
            dateien[art] = q if q.is_file() else None
            if q.is_file():
                zugeordnet.add(q)
        exporte.append({"ordner": p.parent, "praefix": pr, "tag": tg, "dateien": dateien})
    unerwartet = [p for p in alle if p not in zugeordnet]
    return exporte, unerwartet, alle


def dateiinfo(p, ordner):
    st = p.stat()
    return {"datei": os.path.relpath(p, ordner), "bytes": st.st_size, "geaendert_utc": utc(st.st_mtime)}


# ---------------------------------------------------------------- Pruefung eines Exports

def pruefe_export(ex, ordner, lauf, feld, fenster, befunde):
    import pandas as pd
    clean_doctype = clean_doctype_funktion()
    erg = {"praefix": ex["praefix"], "tag": ex["tag"], "ordner": os.path.relpath(ex["ordner"], ordner) or ".",
           "dateien": {}, "spalten": {}}
    name = f"{ex['praefix']}_{ex['tag']}"
    if ex["praefix"] != "QC":
        befunde.append(("hinweis", f"{name}: Praefix {ex['praefix']}; prepare_kati_data liest bisher nur QC_<Tag>, "
                                   "die Aufbereitung braucht den Praefix aus der Phasentabelle"))
    tabellen = {}
    for art, (muster, noetig) in ERWARTET.items():
        p = ex["dateien"][art]
        if p is None:
            erg["dateien"][art] = {"vorhanden": False, "erwartet": muster.format(p=ex["praefix"], t=ex["tag"])}
            befunde.append(("sperrt", f"{name}: Datei fehlt: {muster.format(p=ex['praefix'], t=ex['tag'])}"))
            continue
        info = dateiinfo(p, ordner)
        sha = pruefsumme(p)
        protokolliere(p, sha, f"Eingangspruefung: Aufbau und Umfang ({art})", lauf, feld)
        b = bytes_pruefen(p)
        info.update({"vorhanden": True, "sha256": sha, "zeilenumbrueche": b["zeilenumbrueche"], "bom": b["bom"],
                     "utf8": b["utf8"]})
        if b["bom"]:
            befunde.append(("hinweis", f"{name}: {p.name} beginnt mit einer BOM; der erste Spaltenname wird dann nicht erkannt"))
        if not b["utf8"]:
            info["lesbar"] = False
            befunde.append(("sperrt", f"{name}: {p.name} ist nicht in UTF-8 kodiert"))
            erg["dateien"][art] = info
            continue
        try:
            df, unnamed = lies_csv(p)
        except Exception as fehler:  # noqa: BLE001  (Meldung ohne Inhalte: pandas nennt Zeile und Feldzahl)
            info["lesbar"] = False
            info["fehler"] = type(fehler).__name__ + ": " + str(fehler).splitlines()[0][:160]
            befunde.append(("sperrt", f"{name}: {p.name} nicht lesbar ({info['fehler']})"))
            erg["dateien"][art] = info
            continue
        info.update({"lesbar": True, "datensaetze": int(len(df)), "spalten": int(df.shape[1]),
                     "mehrzeilige_felder": b["zeilenumbrueche"] - int(len(df)) - 1 > 0})
        if nahe_zeilengrenze(len(df)):
            befunde.append(("sperrt", f"{name}: {p.name} endet nach {len(df)} Datensaetzen, knapp an der Grenze von "
                                      f"{ZEILENGRENZE} Zeilen; vermutlich abgeschnitten"))
        if df.shape[1] == 1 and any(z in df.columns[0] for z in (";", "\t", "|")):
            befunde.append(("hinweis", f"{name}: {p.name}: nur eine Spalte gelesen; anderes Trennzeichen als das Komma?"))
        fehlend = [c for c in noetig if c not in df.columns]
        weitere = [c for c in df.columns if c not in noetig]
        erg["spalten"][art] = {"gelesen": noetig, "fehlend": fehlend, "weitere": weitere, "unnamed": len(unnamed)}
        if fehlend:
            befunde.append(("sperrt", f"{name}: {p.name}: Spalten fehlen: {', '.join(fehlend)}"))
        if unnamed:
            befunde.append(("hinweis", f"{name}: {p.name}: {len(unnamed)} Spalte(n) ohne Namen (etwa ein Komma am Zeilenende)"))
        erg["dateien"][art] = info
        tabellen[art] = df
    zeiten = [v["geaendert_utc"] for v in erg["dateien"].values() if v.get("vorhanden")]
    erg["zeitstempel"] = {"frueheste_datei_utc": min(zeiten) if zeiten else None,
                          "spaeteste_datei_utc": max(zeiten) if zeiten else None,
                          "hinweis": "Zeitstempel der Dateien; den Abzugstag selbst nennt die Lieferung oder Marcus"}

    # Basisdatei
    basis = tabellen.get("basis")
    uids = set()
    if basis is not None and "UID" in basis.columns:
        u = basis["UID"].map(normuid)
        uids = set(u[u != ""])
        n = int(len(basis))
        dubletten = int(u[u != ""].duplicated().sum())
        b = {"datensaetze": n, "eindeutige_uids": len(uids), "dublette_zeilen": dubletten,
             "ohne_uid": int((u == "").sum())}
        if dubletten:
            befunde.append(("hinweis", f"{name}: {dubletten} Zeilen mit doppelter UID (die Aufbereitung behaelt die erste)"))
        if "abstract" in basis.columns:
            b["abstract_leer"] = int((~gefuellt(basis["abstract"])).sum())
        jahr = pd.to_numeric(basis["year"], errors="coerce") if "year" in basis.columns else pd.Series([], dtype=float)
        if "year" in basis.columns:
            ganz = jahr.dropna()
            ganz = ganz[ganz == ganz.round()]
            je = ganz.astype(int).value_counts().sort_index()
            b["jahre"] = {"min": int(je.index.min()) if len(je) else None, "max": int(je.index.max()) if len(je) else None,
                          "ohne_gueltiges_jahr": int(n - len(ganz)), "je_jahr": {str(k): int(v) for k, v in je.items()}}
            if fenster:
                aus = int(((ganz < fenster[0]) | (ganz > fenster[1])).sum())
                b["jahre"]["ausserhalb_des_fensters"] = aus
                b["jahre"]["fenster"] = list(fenster)
                fehlende = [y for y in range(fenster[0], fenster[1] + 1) if y not in je.index]
                b["jahre"]["jahre_ohne_datensatz"] = fehlende
                if aus:
                    befunde.append(("hinweis", f"{name}: {aus} Datensaetze ausserhalb des Fensters {fenster[0]} bis {fenster[1]}"))
                if fehlende:
                    befunde.append(("hinweis", f"{name}: Jahre ohne Datensatz im Fenster: {', '.join(map(str, fehlende))}"))
        if "docTypeList" in basis.columns:
            dt = basis["docTypeList"].map(clean_doctype).replace("", "(leer)").value_counts()
            b["dokumenttypen"] = {str(k): int(v) for k, v in dt.items()}
        b["feldabdeckung"] = {c: anteil(int(gefuellt(basis[c]).sum()), n) for c in basis.columns
                              if c in ("title", "abstract", "doi", "docTypeList", "year")}
        if "timescited" in basis.columns:
            b["feldabdeckung"]["timescited_zahl"] = anteil(int(pd.to_numeric(basis["timescited"], errors="coerce").notna().sum()), n)
        if {"abstract", "UID"} <= set(basis.columns):
            behalten = basis[gefuellt(basis["abstract"])].assign(_u=lambda d: d["UID"].map(normuid))
            behalten = behalten.drop_duplicates(subset="_u")
            mit_jahr = int(pd.to_numeric(behalten["year"], errors="coerce").notna().sum()) if "year" in behalten.columns else None
            b["nach_der_aufbereitung_voraussichtlich"] = mit_jahr
        erg["basis"] = b

    # Zusatzdateien: Abdeckung der Basis-UIDs, verwaiste UIDs, Zeilen je UID, gefuellte Werte
    erg["zusatz"] = {}
    for art in ERWARTET:
        if art in ("basis", "referenzen") or art not in tabellen:
            continue
        df = tabellen[art]
        sp = "UID" if "UID" in df.columns else ("uid" if "uid" in df.columns else None)
        if sp is None:
            continue
        u = df[sp].map(normuid)
        eigene = set(u[u != ""])
        z = {"zeilen": int(len(df)), "uids": len(eigene), "abdeckung_basis": anteil(len(eigene & uids), len(uids)),
             "verwaiste_uids": len(eigene - uids)}
        je = u[u != ""].value_counts()
        z["zeilen_je_uid"] = quantile(je.values) if len(je) else None
        z["gefuellt"] = {}
        for c in ERWARTET[art][1]:
            if c in (sp,) or c not in df.columns:
                continue
            if c in ZAHLSPALTEN:
                z["gefuellt"][c + "_zahl"] = anteil(int(pd.to_numeric(df[c], errors="coerce").notna().sum()), len(df))
            elif c == "orcid":
                z["gefuellt"]["orcid_ab_10_zeichen"] = anteil(int(df[c].astype(str).str.strip().str.len().ge(10).sum()), len(df))
            else:
                z["gefuellt"][c] = anteil(int(gefuellt(df[c]).sum()), len(df))
        if art == "citation_topics" and "type" in df.columns:
            z["ebenen"] = {str(k): int(v) for k, v in df["type"].astype(str).str.strip().str.lower().value_counts().items()}
        if z["verwaiste_uids"]:
            befunde.append(("hinweis", f"{name}: {ERWARTET[art][0].format(p=ex['praefix'], t=ex['tag'])}: "
                                       f"{z['verwaiste_uids']} UIDs ohne Datensatz in der Basisdatei"))
        erg["zusatz"][art] = z

    # Referenzen
    ref = tabellen.get("referenzen")
    if ref is not None and {"UID", "UID_ref"} <= set(ref.columns):
        u, r = ref["UID"].map(normuid), ref["UID_ref"].map(normuid)
        zitierend = set(u[u != ""])
        je = u[(u != "") & (r != "")].value_counts()
        erg["referenzen"] = {"zeilen": int(len(ref)), "zitierende_uids": len(zitierend), "leere_referenz": int((r == "").sum()),
                             "abdeckung_basis": anteil(len(zitierend & uids), len(uids)),
                             "zitierende_ohne_basis": len(zitierend - uids),
                             "referenzen_je_uid": quantile(je.values) if len(je) else None}
        if basis is not None and {"UID", "year"} <= set(basis.columns):
            b1 = basis.assign(_u=basis["UID"].map(normuid))
            b1 = b1[(b1["_u"] != "") & (gefuellt(b1["abstract"]) if "abstract" in b1.columns else True)].drop_duplicates("_u")
            mit = b1["_u"].isin(set(u[(u != "") & (r != "")]))
            je_jahr, duenn = referenzen_je_jahr(b1["year"], mit)
            erg["referenzen"]["je_jahr_publikationen_und_mit_referenzen"] = je_jahr
            erg["referenzen"]["jahre_mit_wenig_referenzen"] = duenn
            if duenn:
                befunde.append(("sperrt", f"{name}: Referenzen decken die Jahre {jahre_kurz(duenn)} kaum ab (Anteil unter der "
                                          "Haelfte der uebrigen Jahre); Liste vermutlich unvollstaendig"))
            if not mit.any():
                befunde.append(("sperrt", f"{name}: keine Publikation der Basisdatei hat Referenzen"))

    # Edition: Spalten, deren Name auf Edition oder Datenbank deutet
    ed = {}
    for art, df in tabellen.items():
        for c in df.columns:
            if EDITION.search(c):
                ed[f"{art}:{c}"] = zaehle_editionen(df[c])
    erg["edition"] = ed or None
    if not ed:
        befunde.append(("klaeren", f"{name}: keine Spalte zur Edition oder Datenbank; Edition mit Marcus klaeren"))
    return erg, uids, basis


def vergleich_frueher(ordner_alt, uids_neu, jahr_neu, lauf, feld):
    """UIDs gegen eine fruehere Lieferung (nur deren Basisdateien), gesamt und je Jahr; nur Zahlen."""
    import pandas as pd
    alt_u, alt_j, dateien = set(), {}, []
    for o in ordner_alt:
        exporte, _, _ = inventur(o)
        for ex in exporte:
            p = ex["dateien"]["basis"]
            sha = pruefsumme(p)
            protokolliere(p, sha, "Eingangspruefung: Vergleich der UIDs mit der frueheren Lieferung", lauf, feld)
            df, _ = lies_csv(p)
            u = df["UID"].map(normuid)
            j = pd.to_numeric(df["year"], errors="coerce") if "year" in df.columns else pd.Series([None] * len(df))
            for uu, jj in zip(u, j):
                if uu:
                    alt_u.add(uu)
                    if jj == jj and uu not in alt_j:
                        alt_j[uu] = int(jj)
            dateien.append({"datei": p.name, "sha256": sha[:16], "datensaetze": int(len(df))})
    beide = alt_u & uids_neu
    erg = {"dateien": dateien, "uids_frueher": len(alt_u), "uids_jetzt": len(uids_neu), "in_beiden": len(beide),
           "nur_frueher": len(alt_u - uids_neu), "nur_jetzt": len(uids_neu - alt_u)}
    jahre = sorted(set(alt_j.values()))
    if jahre:
        je = {}
        for y in range(jahre[0], jahre[-1] + 1):
            fr = {x for x, jj in alt_j.items() if jj == y}
            jt = {x for x, jj in jahr_neu.items() if jj == y}
            je[str(y)] = {"frueher": len(fr), "jetzt": len(jt), "frueher_fehlt_jetzt": len(fr - uids_neu)}
        erg["je_jahr_im_frueheren_fenster"] = je
        erg["jahr_geaendert"] = sum(1 for x in beide if x in jahr_neu and x in alt_j and jahr_neu[x] != alt_j[x])
    return erg


def vergleich_soll(soll, basis_erg):
    erg = {}
    if "gesamt" in soll:
        erg["gesamt"] = {"soll": soll["gesamt"], "ist": basis_erg.get("datensaetze"),
                         "gleich": soll["gesamt"] == basis_erg.get("datensaetze")}
    if "je_jahr" in soll:
        ist = basis_erg.get("jahre", {}).get("je_jahr", {})
        abw = {str(y): {"soll": s, "ist": ist.get(str(y), 0)} for y, s in soll["je_jahr"].items() if ist.get(str(y), 0) != s}
        erg["je_jahr"] = {"jahre": len(soll["je_jahr"]), "abweichend": abw}
    return erg


# ---------------------------------------------------------------- Bericht

def bericht_md(erg):
    z = [f"# Eingangspruefung {erg['feld']} ({erg['lauf']})", "",
         f"Lieferung: `{erg['lieferung']}`; geprueft {erg['zeit_utc']}; nur Aufbau und Umfang.", "",
         f"**Urteil zum Aufbau: {erg['urteil']}**", ""]
    for art, text in erg["befunde"]:
        z.append(f"- {art}: {text}")
    z.append("")
    for ex in erg["exporte"]:
        z.append(f"## Export {ex['praefix']}_{ex['tag']} (Ordner `{ex['ordner']}`)")
        z.append("")
        z.append("| Datei | vorhanden | Datensaetze | Spalten fehlend | geaendert (UTC) |")
        z.append("|---|---|---|---|---|")
        for art, d in ex["dateien"].items():
            fehl = ", ".join(ex["spalten"].get(art, {}).get("fehlend", [])) or "-"
            z.append(f"| {art} | {'ja' if d.get('vorhanden') else 'nein'} | {d.get('datensaetze', '-')} | {fehl} | "
                     f"{d.get('geaendert_utc', '-')} |")
        b = ex.get("basis")
        if b:
            j = b.get("jahre", {})
            z += ["", f"Basis: {b['datensaetze']} Datensaetze, {b['eindeutige_uids']} eindeutige UIDs, "
                      f"{b['dublette_zeilen']} Dubletten, {b.get('abstract_leer', '-')} ohne Abstract; Jahre {j.get('min')} bis "
                      f"{j.get('max')}, ohne gueltiges Jahr {j.get('ohne_gueltiges_jahr')}; nach der Aufbereitung voraussichtlich "
                      f"{b.get('nach_der_aufbereitung_voraussichtlich')} Datensaetze."]
        rf = ex.get("referenzen")
        if rf:
            z += ["", f"Referenzen: {rf['zeilen']} Zeilen, Abdeckung der Basis {rf['abdeckung_basis']}, Jahre mit wenig Referenzen: "
                      f"{jahre_kurz(rf.get('jahre_mit_wenig_referenzen') or []) or 'keine'}."]
        z.append("")
    if erg.get("vergleich"):
        v = erg["vergleich"]
        z += [f"Vergleich mit der frueheren Lieferung: frueher {v['uids_frueher']}, jetzt {v['uids_jetzt']}, in beiden "
              f"{v['in_beiden']}, nur frueher {v['nur_frueher']}, nur jetzt {v['nur_jetzt']}.", ""]
    return "\n".join(z) + "\n"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lieferung", required=True)
    ap.add_argument("--feld", required=True)
    ap.add_argument("--lauf", required=True)
    ap.add_argument("--plan", action="store_true", help="nur Inventur nach Dateinamen, ohne eine Datei zu oeffnen")
    ap.add_argument("--fenster", nargs=2, type=int, default=None)
    ap.add_argument("--vergleich", action="append", default=[])
    ap.add_argument("--soll", default=None, help="JSON mit erwarteten Zahlen: {\"gesamt\": n, \"je_jahr\": {\"2020\": n}}")
    a = ap.parse_args()
    lauf, feld = a.lauf.strip(), a.feld.strip()
    if not re.fullmatch(LAUF_MUSTER, lauf):
        raise Abbruch("--lauf in der Form E-JJJJMMTT (Laufkennung aus dem V2.6-Protokoll)")
    if not re.fullmatch(FELD_MUSTER, feld):
        raise Abbruch("--feld nur mit Buchstaben, Ziffern und Unterstrich")
    ordner = Path(a.lieferung).expanduser().resolve()
    if not ordner.is_dir():
        raise Abbruch(f"Lieferordner nicht gefunden: {ordner}")
    if a.fenster and a.fenster[0] > a.fenster[1]:
        raise Abbruch("--fenster: erstes Jahr nach dem letzten")
    aus = V26 / f"output_eingang_{lauf}"
    if ordner == aus.resolve() or aus.resolve() in ordner.parents or ordner in aus.resolve().parents:
        raise Abbruch("Lieferordner und Ausgabeordner duerfen nicht ineinander liegen")
    exporte, unerwartet, alle = inventur(ordner)
    if a.plan:
        print(f"Inventur {ordner.name}: {len(alle)} Dateien, {len(exporte)} Export(e)")
        for ex in exporte:
            print(f"  Export {ex['praefix']}_{ex['tag']} in {os.path.relpath(ex['ordner'], ordner) or '.'}:")
            for art, p in ex["dateien"].items():
                print(f"    {'da    ' if p else 'FEHLT '} {art:16s} {p.name if p else ERWARTET[art][0].format(p=ex['praefix'], t=ex['tag'])}"
                      + (f"  {p.stat().st_size} Bytes, {utc(p.stat().st_mtime)}" if p else ""))
        for p in unerwartet:
            print(f"  unerwartet: {os.path.relpath(p, ordner)} ({p.stat().st_size} Bytes)")
        if not exporte:
            print("  keine Basisdatei <Praefix>_<Tag>_01.csv gefunden")
        return 0
    if (aus / f"eingang_{feld}.json").exists():
        raise Abbruch(f"Fuer {feld} gibt es unter {aus.name} schon ein Ergebnis; eine neue Pruefung braucht eine neue Laufkennung")
    import pandas as pd
    if not exporte:
        raise Abbruch("Keine Basisdatei <Praefix>_<Tag>_01.csv in der Lieferung; Aufbau mit --plan ansehen")
    befunde = []
    erg = {"feld": feld, "lauf": lauf, "lieferung": str(ordner), "zeit_utc": jetzt(), "fenster": a.fenster,
           "python": sys.version.split()[0], "pandas": pd.__version__, "exporte": [],
           "unerwartete_dateien": [dateiinfo(p, ordner) for p in unerwartet]}
    for p in unerwartet:
        befunde.append(("hinweis", f"unerwartete Datei: {os.path.relpath(p, ordner)}"))
    uids_alle, jahr_alle = set(), {}
    for ex in exporte:
        e, uids, basis = pruefe_export(ex, ordner, lauf, feld, a.fenster, befunde)
        erg["exporte"].append(e)
        uids_alle |= uids
        if basis is not None and {"UID", "year"} <= set(basis.columns):
            for uu, jj in zip(basis["UID"].map(normuid), pd.to_numeric(basis["year"], errors="coerce")):
                if uu and jj == jj and uu not in jahr_alle:
                    jahr_alle[uu] = int(jj)
    if len(exporte) > 1:
        summe = sum(e.get("basis", {}).get("eindeutige_uids", 0) for e in erg["exporte"])
        erg["exporte_zusammen"] = {"eindeutige_uids": len(uids_alle), "summe_je_export": summe,
                                   "in_mehreren_exporten": summe - len(uids_alle)}
    if a.vergleich:
        alt = [Path(o).expanduser().resolve() for o in a.vergleich]
        for o in alt:
            if not o.is_dir():
                raise Abbruch(f"Vergleichsordner nicht gefunden: {o}")
        erg["vergleich"] = vergleich_frueher(alt, uids_alle, jahr_alle, lauf, feld)
    if a.soll:
        soll = json.loads(Path(a.soll).read_text(encoding="utf-8"))
        if len(erg["exporte"]) == 1:
            erg["soll"] = vergleich_soll(soll, erg["exporte"][0].get("basis", {}))
        else:
            gesamt = {"datensaetze": len(uids_alle), "jahre": {"je_jahr": {}}}
            for x in jahr_alle.values():
                gesamt["jahre"]["je_jahr"][str(x)] = gesamt["jahre"]["je_jahr"].get(str(x), 0) + 1
            erg["soll"] = vergleich_soll(soll, gesamt)
        s = erg["soll"]
        if not s.get("gesamt", {}).get("gleich", True) or s.get("je_jahr", {}).get("abweichend"):
            befunde.append(("hinweis", "Zahlen weichen vom Soll ab (siehe soll)"))
    sperrt = [t for k, t in befunde if k == "sperrt"]
    erg["befunde"] = befunde
    erg["urteil"] = "AUFBAU VOLLSTAENDIG" if not sperrt else "AUFBAU UNVOLLSTAENDIG"
    aus.mkdir(parents=True, exist_ok=True)
    (aus / f"eingang_{feld}.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    (aus / f"eingang_{feld}.md").write_text(bericht_md(erg), encoding="utf-8")
    for k, t in befunde:
        print(f"  {k}: {t}")
    print(f"EINGANGSPRUEFUNG {feld}: {erg['urteil']} ({len(befunde)} Befunde, davon {len(sperrt)} sperrend); "
          f"Ergebnis {os.path.relpath(aus / f'eingang_{feld}.json', V26)}")
    return 0 if not sperrt else 1


if __name__ == "__main__":
    sys.exit(main())
