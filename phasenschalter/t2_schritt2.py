#!/usr/bin/env python3
"""T2 zum Schritt 2 mit den 18 Fassungen (schritt2_18.py) auf quantum_bisher: neuer Rechenweg gegen die V2.6-Batterie am
selben Tag (Bauplan 18 Indikatoren vom 4.12.2026, Pruefung).

Ablauf:
  1. Wiedergabe der V2.6-Batterie ueber den Phasenschalter am selben Tag: wiedergabe.py alles --lauf W-<Datum>[-<Zusatz>]
     (Laufkennung aus der des T2 abgeleitet). Der Gegentest vom 4.12.2026 (W-20261204-G) hat gezeigt, dass dieser Weg
     am selben Tag bytegleich mit dem alten Schalter rechnet. Ihr Vergleich mit Oktober ist hier nur Nebenergebnis.
  2. Neuer Rechenweg: schritt2_18.py alles --feld quantum_bisher --lauf R-... --ausgabe output_t2_schritt2_<Lauf>/rechnung
     --satzwerte-eingefroren (Satzwerte des eingefrorenen Modelllaufs wie in der Wiedergabe), Eingaben aus dem
     berichteten Lauf; mit --satzprobe N zusaetzlich die Probe des Modelllaufs je Phase (nur zur Information).
  3. Vergleich je Phase. Entscheidend: die Werte der sieben bestehenden Indikatoren, der zehn Kandidaten und von EO4 A1B
     und A2B in den Zwischendateien (Text jeder Zelle gleich), indicators_18.csv (die 18 Rohwerte so, wie V2.6 sie aus
     den Zwischendateien liest: gleich wert_<Platz> in zugehoerigkeiten.csv der Wiedergabe, wo nichts ersetzt ist, leer,
     wo ersetzt), zugehoerigkeiten.csv (alle Spalten ausser
     dominant_v25 und gewechselt, Text jeder Zelle gleich), multiversum_dominant.csv und multiversum_varianten.csv
     (bytegleich); dazu die eingefrorenen Ordner unveraendert (Groesse und Zeitstempel jeder Datei) und beide Laeufe ohne
     Fehler. Zur Information: Zwischenspeicher, Vermerke und Hedges ohne Vermerke bytegleich.

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/t2_schritt2.py --lauf R-20261205-T2 [--satzprobe 300]
Ergebnis: output_t2_schritt2_<Lauf>/t2_ergebnis.json (nur Pruefsummen, Zaehlungen und Abweichungen).
"""
import argparse
import csv
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26 = HIER.parent
sys.path.insert(0, str(HIER))
import phasen  # noqa: E402
import schritt2_18 as s18  # noqa: E402

FELD = "quantum_bisher"
PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"
EINGEFROREN = ["output_neulauf_v2.5", "output_v26_entwicklung", "output_v26_bestaetigung", "output_v26_entblinden",
               "output_v26_zertifiziertheit", "output_v26_seeds"]
NUR_V25 = ["dominant_v25", "gewechselt"]
BYTEGLEICH = ["multiversum_dominant.csv", "multiversum_varianten.csv"]


class Abbruch(SystemExit):
    pass


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def stand():
    """Groesse und Zeitstempel jeder Datei der eingefrorenen Ordner (ohne die Dateien zu lesen), wie im Gegentest."""
    res = {}
    for name in EINGEFROREN:
        d = V26 / name
        if d.is_dir():
            for p in d.rglob("*"):
                if p.is_file():
                    st = p.stat()
                    res[str(p.relative_to(V26))] = [st.st_size, st.st_mtime_ns]
    return res


# ---------------------------------------------------------------- Vergleich je Phase

def zellen(pfad):
    with open(pfad, newline="", encoding="utf-8") as f:
        z = list(csv.reader(f))
    return z[0], z[1:]


def spalten(pfad, namen):
    """Index (erste Spalte) und die genannten Spalten als Text je Zelle; fehlende Spalten als None."""
    kopf, zeilen = zellen(pfad)
    return [z[0] for z in zeilen], {n: ([z[kopf.index(n)] for z in zeilen] if n in kopf else None) for n in namen}


def _zahl(x):
    try:
        return float(x) if x != "" else float("nan")
    except ValueError:
        return None


def abweichung(a, b):
    """Zahl der verschiedenen Zellen und groesste Abweichung (Zahlen) zweier Listen gleicher Laenge."""
    anders = [(x, y) for x, y in zip(a, b) if x != y]
    d = [abs(_zahl(x) - _zahl(y)) for x, y in anders if _zahl(x) is not None and _zahl(y) is not None]
    return {"zellen_anders": len(anders), "max_abweichung": max(d) if d else None}


def gleiche_spalten(A, B, namen):
    """Text jeder Zelle der genannten Spalten in A und B gleich (gleicher Index)."""
    ia, sa = spalten(A, namen)
    ib, sb = spalten(B, namen)
    z = {"index_gleich": ia == ib, "spalten": {}}
    for n in namen:
        if sa[n] is None or sb[n] is None:
            z["spalten"][n] = {"vorhanden": [sa[n] is not None, sb[n] is not None]}
        elif sa[n] != sb[n]:
            z["spalten"][n] = abweichung(sa[n], sb[n]) if len(sa[n]) == len(sb[n]) else {"laengen": [len(sa[n]), len(sb[n])]}
    z["gleich"] = z["index_gleich"] and not z["spalten"]
    return z


def vergleich_phase(A, B):
    """A: Phasenordner der Wiedergabe (backtest/, kandidaten/, entblinden/), B: Phasenordner des neuen Rechenwegs."""
    A, B = Path(A), Path(B)
    e = {"entscheidend": {}, "information": {}}
    try:
        e["entscheidend"]["backtest/referenz.csv (sieben bestehende)"] = gleiche_spalten(
            A / "backtest" / "referenz.csv", B / "backtest" / "referenz.csv", s18.BESTEHENDE)
        e["entscheidend"]["kandidaten/referenz.csv (zehn Kandidaten)"] = gleiche_spalten(
            A / "kandidaten" / "referenz.csv", B / "kandidaten" / "referenz.csv", s18.KANDIDATEN)
        e["entscheidend"]["kandidaten/eo4/referenz.csv (EO4 A1B, A2B)"] = gleiche_spalten(
            A / "kandidaten" / "eo4" / "referenz.csv", B / "kandidaten" / "eo4" / "referenz.csv", s18.EO4_TEILE)
        # indicators_18.csv: Rohwerte so, wie V2.6 sie fuer die Zugehoerigkeiten aus den Zwischendateien liest; gleich den
        # Werten wert_<Platz> in zugehoerigkeiten.csv der Wiedergabe, wo nichts ersetzt ist, leer, wo ersetzt
        ib, b18 = spalten(B / "indicators_18.csv", s18.FASSUNGEN)
        plaetze = [f[:3] for f in s18.FASSUNGEN]
        ia, a_zug = spalten(A / "entblinden" / "zugehoerigkeiten.csv", [f"{v}_{p}" for p in plaetze for v in ("wert", "ersetzt")])
        z18 = {"index_gleich": ia == ib, "spalten": {}}
        for f, p in zip(s18.FASSUNGEN, plaetze):
            soll = (None if a_zug[f"wert_{p}"] is None else
                    [("" if e_ == "1" else w_) for w_, e_ in zip(a_zug[f"wert_{p}"], a_zug[f"ersetzt_{p}"])])
            if b18[f] is None or soll is None or b18[f] != soll:
                z18["spalten"][f] = (abweichung(soll, b18[f]) if b18[f] is not None and soll is not None
                                     and len(soll) == len(b18[f]) else {"fehlt": True})
        z18["gleich"] = z18["index_gleich"] and not z18["spalten"]
        e["entscheidend"]["indicators_18.csv"] = z18
        # zugehoerigkeiten.csv ohne die Spalten zum Wechsel gegenueber v2.5
        ka, za = zellen(A / "entblinden" / "zugehoerigkeiten.csv")
        kb, zb = zellen(B / "zugehoerigkeiten.csv")
        behalten = [i for i, k in enumerate(ka) if k not in NUR_V25]
        za = [[z[i] for i in behalten] for z in za]
        ka = [ka[i] for i in behalten]
        zz = {"kopf_gleich": ka == kb, "zeilen": [len(za), len(zb)]}
        if ka == kb and len(za) == len(zb):
            anders = {k: abweichung([z[i] for z in za], [z[i] for z in zb]) for i, k in enumerate(ka)
                      if [z[i] for z in za] != [z[i] for z in zb]}
            zz["spalten_anders"] = anders
            zz["gleich"] = not anders
        else:
            zz["gleich"] = False
        e["entscheidend"]["zugehoerigkeiten.csv (ohne dominant_v25, gewechselt)"] = zz
        for name in BYTEGLEICH:
            a, b = A / "entblinden" / name, B / name
            e["entscheidend"][name] = {"gleich": a.is_file() and b.is_file() and sha(a) == sha(b),
                                       "sha16": [sha(a)[:16] if a.is_file() else None, sha(b)[:16] if b.is_file() else None]}
    except (OSError, IndexError, ValueError) as fehler:
        e["entscheidend"]["lesbar"] = {"gleich": False, "fehler": str(fehler)[:300]}
    # Information: Zwischenspeicher, Vermerke, Hedges ohne Vermerke
    info = {"bytegleich": 0, "anders": [], "fehlt": []}
    paare = [(A / "kandidaten" / "_cache" / f.name, B / "kandidaten" / "_cache" / f.name)
             for f in sorted((A / "kandidaten" / "_cache").glob("*")) if f.is_file()]
    paare += [(A / "zertifiziertheit" / "saetze_vermerk.npy", B / "zertifiziertheit" / "saetze_vermerk.npy"),
              (A / "kandidaten" / "eo4" / "a2_bereinigt.npz", B / "kandidaten" / "eo4" / "a2_bereinigt.npz")]
    for a, b in paare:
        rel = str(a.relative_to(A))
        if not (a.is_file() and b.is_file()):
            info["fehlt"].append(rel)
        elif sha(a) == sha(b):
            info["bytegleich"] += 1
        else:
            info["anders"].append(rel)
    e["information"]["zwischenstaende"] = info
    e["gleich"] = all(z.get("gleich") for z in e["entscheidend"].values())
    return e


# ---------------------------------------------------------------- Ablauf

def zugriffe(lauf):
    if not PROTOKOLL.exists():
        return {}
    zaehl = {}
    for z in PROTOKOLL.read_text(encoding="utf-8").splitlines():
        if z.strip():
            e = json.loads(z)
            if e.get("lauf") == lauf:
                zaehl[e.get("skript")] = zaehl.get(e.get("skript"), 0) + 1
    return zaehl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lauf", required=True)
    ap.add_argument("--satzprobe", type=int, default=0)
    a = ap.parse_args()
    lauf = a.lauf.strip()
    m = re.fullmatch(r"R-(\d{8}(-[A-Za-z0-9]+)?)", lauf)
    if not m:
        raise Abbruch("--lauf in der Form R-JJJJMMTT-<Zusatz> (Laufkennung aus dem V2.6-Protokoll)")
    wlauf = "W-" + m.group(1)
    F = phasen.lade().feld(FELD)
    G, Wv = V26 / f"output_t2_schritt2_{lauf}", V26 / "output_v26_wiedergabe" / wlauf
    if G.exists() or Wv.exists():
        raise Abbruch(f"Laufkennung {lauf} oder {wlauf} ist schon vergeben; eine neue waehlen und vorher im V2.6-Protokoll "
                      "eintragen")
    (G / "logs").mkdir(parents=True)
    t0 = time.time()

    def log(text):
        print(text, flush=True)
        with open(G / "t2.log", "a", encoding="utf-8") as f:
            f.write(f"{s18.jetzt()} {text}\n")

    import felder_lauf as fl
    erg = {"lauf": lauf, "wiedergabe": wlauf, "feld": FELD, "start_utc": s18.jetzt(), "umgebung": fl.umgebung_erfassen(),
           "schritte": {}}
    vorher = stand()
    log(f"T2 Schritt 2 mit 18 Fassungen, {lauf}: {len(vorher)} Dateien in den eingefrorenen Ordnern erfasst")

    log(f"1. Wiedergabe der V2.6-Batterie am selben Tag ({wlauf})")
    r = subprocess.run([sys.executable, "-I", "-B", str(HIER / "wiedergabe.py"), "alles", "--lauf", wlauf], cwd=V26,
                       capture_output=True, text=True)
    (G / "logs" / "wiedergabe.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr, encoding="utf-8")
    erg["schritte"]["wiedergabe"] = {"rueckgabe": r.returncode, "sekunden": round(time.time() - t0, 1)}
    if not (Wv / "wiedergabe_ergebnis.json").exists():
        raise Abbruch("Die Wiedergabe lief nicht durch; Protokoll in " + str(G / "logs" / "wiedergabe.log"))

    log(f"2. Neuer Rechenweg ({lauf})")
    t1 = time.time()
    argv = [sys.executable, "-I", "-B", str(HIER / "schritt2_18.py"), "alles", "--feld", FELD, "--lauf", lauf,
            "--ausgabe", os.path.relpath(G / "rechnung", V26), "--satzwerte-eingefroren"]
    if a.satzprobe:
        argv += ["--satzprobe", str(a.satzprobe)]
    with open(G / "logs" / "schritt2_18.log", "w", encoding="utf-8") as f:
        p = subprocess.Popen(argv, cwd=V26, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for zeile in p.stdout:
            f.write(zeile)
            print("  " + zeile.rstrip("\n"), flush=True)
        rc = p.wait()
    erg["schritte"]["schritt2_18"] = {"rueckgabe": rc, "sekunden": round(time.time() - t1, 1)}
    if rc != 0 or not (G / "rechnung" / "schritt2_18_lauf.json").exists():
        raise Abbruch("Der neue Rechenweg lief nicht durch; Protokoll in " + str(G / "logs" / "schritt2_18.log"))

    log("3. Vergleich")
    nachher = stand()
    geaendert = sorted(k for k in set(vorher) | set(nachher) if vorher.get(k) != nachher.get(k))
    erg["eingefrorene_ordner"] = {"dateien": len(vorher), "unveraendert": not geaendert, "geaendert": geaendert[:50]}
    erg["phasen"] = {ph.p: vergleich_phase(Wv / FELD / ph.p, G / "rechnung" / ph.p) for ph in F.phasen}
    for ph in F.phasen:
        probe = G / "rechnung" / ph.p / "satzprobe" / "satzprobe.json"
        if probe.exists():
            erg["phasen"][ph.p]["information"]["satzprobe"] = json.loads(probe.read_text(encoding="utf-8"))
    erg["zugriffe"] = {lauf: zugriffe(lauf), wlauf: zugriffe(wlauf)}
    erg["bestanden"] = bool(all(e["gleich"] for e in erg["phasen"].values()) and not geaendert)
    erg["ende_utc"] = s18.jetzt()
    (G / "t2_ergebnis.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    for p, e in erg["phasen"].items():
        log(f"   {p}: " + ", ".join(f"{k} {'gleich' if v.get('gleich') else 'ANDERS'}" for k, v in e["entscheidend"].items()))
        log(f"   {p}: Zwischenstaende bytegleich {e['information']['zwischenstaende']['bytegleich']}, anders "
            f"{e['information']['zwischenstaende']['anders']}, fehlend {e['information']['zwischenstaende']['fehlt']}")
    log(f"   Eingefrorene Ordner: {len(vorher)} Dateien, {'unveraendert' if not geaendert else 'GEAENDERT'}")
    log(f"T2 SCHRITT 2 {'BESTANDEN' if erg['bestanden'] else 'NICHT BESTANDEN'} ({round(time.time() - t0)} s); Ergebnis "
        f"{os.path.relpath(G / 't2_ergebnis.json', V26)}")
    return 0 if erg["bestanden"] else 1


if __name__ == "__main__":
    sys.exit(main())
