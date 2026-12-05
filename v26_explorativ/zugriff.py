"""Gemeinsames Zugriffsprotokoll der explorativen Auswertungen nach der Bestaetigung (V2.6, Protokoll Abschnitt 2, Punkt 11).

lies(pfad, zweck, skript, lauf=None) schreibt vor jedem Lesezugriff Zeit (UTC), Datei, Groesse, SHA-256 (voll), Zweck,
Skript, Phase und, wenn angegeben, die Laufkennung (Protokoll, Validierungsrahmen (h)(2)) in output_v26_explorativ/zugriffsprotokoll.jsonl und gibt Pfad und die ersten 16 Zeichen der SHA-256 zurueck.
Nur Standardbibliothek. Laufregister und Zugriffsprotokoll der Bestaetigung bleiben unberuehrt.
"""
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path

V26 = Path(__file__).resolve().parent.parent
AUS = V26 / "output_v26_explorativ"
PROT = AUS / "zugriffsprotokoll.jsonl"


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def phase_von(p):
    s = str(p)
    if "phase2" in s or "2016_2025" in s:
        return 2
    if "phase1" in s or "2000_2015" in s:
        return 1
    return None


def lies(p, zweck, skript, lauf=None):
    p = Path(p)
    AUS.mkdir(parents=True, exist_ok=True)
    s = sha256(p)
    e = {"zeit_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "datei": str(p.relative_to(V26)),
         "groesse": p.stat().st_size, "sha256": s, "zweck": zweck, "skript": skript, "phase": phase_von(p)}
    if lauf:
        e["lauf"] = lauf
    with open(PROT, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p, s[:16]
