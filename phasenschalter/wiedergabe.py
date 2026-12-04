#!/usr/bin/env python3
"""Wiedergabe der eingefrorenen V2.6-Zugehoerigkeiten ueber den Phasenschalter (Fahrplan Rang 8, T2; Bauplan vom 4.12.2026).

Rechnet fuer ein Feld mit eingefrorenen Ausgaben (Standard quantum_bisher) je Phase den kurzen Weg zu den Zugehoerigkeiten,
mit denselben Skripten, Seeds und Schwellen wie die urspruenglichen Laeufe, aber ueber die Phasentabelle (V26_FELD) und im
Modus wiedergabe von v26_entwicklung/phase.py:

  bt_repro      backtest_phase1.py repro          Referenz der 16 Indikatoren, Gegenprobe gegen indicators_16.csv
  bk_cache      backtest_kandidaten.py cache      Zwischenspeicher der Kandidaten
  bk_repro      backtest_kandidaten.py repro      Referenzwerte der Kandidaten
  bk_k7         backtest_kandidaten.py k7         nur in Phasen mit urspruenglichem Modus Entwicklung (dort mit K7)
  zert_kopie    Satzwerte des Modelllaufs auf dem Mac (werte.npy, saetze_meta.npz, zertifiziertheit_phase<N>.json)
                aus dem eingefrorenen Ordner der Phase uebernehmen; der Modelllauf selbst wird nicht wiederholt
  ak_vermerke   auswertung_eo4_k3.py vermerke     Verlagsvermerke
  ak_eo4        auswertung_eo4_k3.py eo4          EO4 je Topic
  zugehoerigkeit                                  Zugehoerigkeiten mit den Funktionen von entblinden.py: Grundfassung,
                                                  Multiversum (Stabilitaet), Wechsel gegen v2.5; Dateien wie dort

Teilungen, Permutationen, Seeds, Kriterien, Monte-Carlo-Baender, EFA und Bericht der Bestaetigung entfallen; sie gehen
nicht in zugehoerigkeiten.csv, multiversum_dominant.csv und multiversum_varianten.csv ein.

Vergleich: Diese drei Dateien muessen bytegleich mit den eingefrorenen sein. Zur Diagnose vergleicht der Schritt auch die
Referenzdateien der Batterie mit den gespeicherten Dateien der urspruenglichen Laeufe (bytegleich, sonst groesste
Abweichung). Ergebnis: output_v26_wiedergabe/<Lauf>/wiedergabe_ergebnis.json, nur Pruefsummen und Kennzahlen.

Jeder Lesezugriff auf die Eingaben der Phasen (WoS-Export, Ausgaben des berichteten Laufs) steht vorher mit Laufkennung und
Feld im Zugriffsprotokoll der explorativen Auswertungen. Die Schritte laufen wie in bestaetigung.py mit PYTHONHASHSEED=0
(ohne -I, das die Variable abschalten wuerde, dafuer mit -B -s).

Aufruf (Pipeline-Umgebung, im Pipelineordner):
  python3 -I -B phasenschalter/wiedergabe.py plan    --lauf W-20261204
  python3 -I -B phasenschalter/wiedergabe.py alles   --lauf W-20261204     (Start, beide Phasen, Vergleich, Abschluss)
  einzeln: start, rechnen [--phase N], vergleich
"""
import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HIER = Path(__file__).resolve().parent
V26 = HIER.parent
SKRIPTE = V26 / "v26_entwicklung"
sys.path.insert(0, str(HIER))
import phasen  # noqa: E402

ZERT_DATEIEN = ("werte.npy", "saetze_meta.npz", "zertifiziertheit_{p}.json")
VERGLEICH_ENTBLINDEN = ("zugehoerigkeiten.csv", "multiversum_dominant.csv", "multiversum_varianten.csv")
GRUND = "Wiedergabe der eingefrorenen Zugehoerigkeiten ueber den Phasenschalter (Fahrplan Rang 8, T2)"


PROTOKOLL = V26 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl"


def protokolliere(pfad, zweck, lauf, feld, phase):
    """Lesezugriff ausserhalb von phase.lies (eingefrorene Ausgaben, Satzwerte) vorher ins Zugriffsprotokoll der
    explorativen Auswertungen, im Format von zugriff.lies mit Laufkennung und Feld."""
    p = Path(pfad).resolve()
    e = {"zeit_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datei": os.path.relpath(p, V26.resolve()),
         "groesse": p.stat().st_size, "sha256": sha(p), "zweck": zweck, "skript": "phasenschalter/wiedergabe.py",
         "phase": phase, "lauf": lauf, "feld": feld}
    PROTOKOLL.parent.mkdir(parents=True, exist_ok=True)
    with open(PROTOKOLL, "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    return p


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def umgebung(feld, lauf, nr):
    env = {k: v for k, v in os.environ.items() if not k.startswith("V26_")}
    env.update({"V26_FELD": feld, "V26_MODUS": "wiedergabe", "V26_LAUF": lauf, "V26_PHASE": str(nr),
                "PYTHONHASHSEED": "0", "PYTHONDONTWRITEBYTECODE": "1", "MPLBACKEND": "Agg"})
    return env


def schritte(ph):
    s = [("bt_repro", ["backtest_phase1.py", "repro"]),
         ("bk_cache", ["backtest_kandidaten.py", "cache"]),
         ("bk_repro", ["backtest_kandidaten.py", "repro"])]
    if ph.modus_original == "entwicklung":
        s.append(("bk_k7", ["backtest_kandidaten.py", "k7"]))
    s += [("zert_kopie", None),
          ("ak_vermerke", ["auswertung_eo4_k3.py", "vermerke"]),
          ("ak_eo4", ["auswertung_eo4_k3.py", "eo4"]),
          ("zugehoerigkeit", [str(HIER / "wiedergabe.py"), "_zugehoerigkeit"])]
    return s


def wurzel(lauf, feld):
    return V26 / "output_v26_wiedergabe" / lauf / feld


def stand_datei(lauf, feld, nr):
    return wurzel(lauf, feld) / f"phase{nr}" / "schritte.json"


def lies_stand(lauf, feld, nr):
    f = stand_datei(lauf, feld, nr)
    return json.loads(f.read_text(encoding="utf-8")) if f.exists() else {}


def markiere(lauf, feld, nr, name, sek):
    st = lies_stand(lauf, feld, nr)
    st[name] = {"fertig_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "sekunden": round(sek, 1)}
    f = stand_datei(lauf, feld, nr)
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, f)


def py(env, argv, cwd):
    """Ein Schritt als eigener Prozess (Umgebung der Wiedergabe, PYTHONHASHSEED=0)."""
    return subprocess.run([sys.executable, "-B", "-s"] + argv, cwd=cwd, env=env, capture_output=True, text=True)


def phs_aufruf(feld, lauf, nr, code):
    """Kleiner Aufruf von phase.py in der Umgebung der Wiedergabe (Start, Abschluss, Beschreibung)."""
    prog = ("import json, sys\nsys.path.insert(0, %r)\nimport phase as phs\n" % str(SKRIPTE)) + code
    r = subprocess.run([sys.executable, "-I", "-B", "-c", prog], cwd=V26, env=umgebung(feld, lauf, nr),
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit((r.stdout + r.stderr).strip()[-1500:])
    return r.stdout.strip()


# ---------------------------------------------------------------- Befehle

def teil_plan(feld, lauf):
    F = phasen.lade().feld(feld)
    for ph in F.phasen:
        st = lies_stand(lauf, feld, ph.nr)
        print(f"Phase {ph.nr} ({ph.jahr_min}-{ph.jahr_max}), urspruenglicher Modus {ph.modus_original}:")
        for name, argv in schritte(ph):
            z = st.get(name)
            print(f"  {'fertig' if z else 'offen ':6s}  {name:15s}  {' '.join(argv) if argv else '(Kopie)'}"
                  f"{'  ' + z['fertig_utc'] if z else ''}")
    print(phs_aufruf(feld, lauf, 1, "print(json.dumps(phs.beschreibung(), ensure_ascii=False))"))


def teil_start(feld, lauf):
    F = phasen.lade().feld(feld)
    for ph in F.phasen:
        if ph.modus_original is None or "zugehoerigkeiten" not in ph.eingefroren:
            raise SystemExit(f"{feld}, Phase {ph.nr}: keine eingefrorenen Zugehoerigkeiten in der Tabelle")
        for rel in [ph.eingefroren["zugehoerigkeiten"]] + [ph.eingefroren["zertifiziertheit"] + "/" + d.format(p=ph.p)
                                                           for d in ZERT_DATEIEN]:
            if not (V26 / rel).exists():
                raise SystemExit(f"Eingefrorene Datei fehlt: {rel}")
    out = phs_aufruf(feld, lauf, 1, f"print(json.dumps(phs.starte_lauf({GRUND!r}), ensure_ascii=False))")
    print("Lauf gestartet:", out[:400])


def zert_kopie(F, ph, lauf):
    quelle = V26 / ph.eingefroren["zertifiziertheit"]
    ziel = wurzel(lauf, F.name) / ph.p / "zertifiziertheit"
    ziel.mkdir(parents=True, exist_ok=True)
    kopiert = {}
    for d in ZERT_DATEIEN:
        name = d.format(p=ph.p)
        protokolliere(quelle / name, "Satzwerte des Modelllaufs auf dem Mac (Uebernahme in die Wiedergabe)", lauf, F.name,
                      ph.nr)
        shutil.copy2(quelle / name, ziel / name)
        if sha(quelle / name) != sha(ziel / name):
            raise SystemExit(f"Kopie weicht ab: {name}")
        kopiert[name] = sha(ziel / name)[:16]
    (ziel / "uebernommen.json").write_text(json.dumps({"quelle": ph.eingefroren["zertifiziertheit"], "dateien": kopiert},
                                                      ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


def teil_rechnen(feld, lauf, nur=None):
    F = phasen.lade().feld(feld)
    phs_aufruf(feld, lauf, 1, "phs.aktiver_lauf()")
    for ph in F.phasen:
        if nur is not None and ph.nr != nur:
            continue
        env = umgebung(feld, lauf, ph.nr)
        logs = wurzel(lauf, feld) / ph.p / "logs"
        logs.mkdir(parents=True, exist_ok=True)
        for name, argv in schritte(ph):
            if name in lies_stand(lauf, feld, ph.nr):
                continue
            t0 = time.time()
            if argv is None:
                rc, ausgabe = zert_kopie(F, ph, lauf), "Kopie der Satzwerte\n"
            else:
                r = py(env, argv, SKRIPTE)
                rc, ausgabe = r.returncode, r.stdout + ("\n--- stderr ---\n" + r.stderr if r.stderr else "")
            (logs / f"{name}.log").write_text(ausgabe, encoding="utf-8")
            sek = time.time() - t0
            if rc != 0:
                print(ausgabe[-3000:])
                raise SystemExit(f"FEHLER in Phase {ph.nr}, {name} (Rueckgabe {rc}, {sek:.0f} s); Protokoll in {logs}")
            markiere(lauf, feld, ph.nr, name, sek)
            print(f"Phase {ph.nr}: {name} fertig ({sek:.0f} s)", flush=True)


def teil_zugehoerigkeit():
    """Laeuft als eigener Schritt in der Umgebung der Wiedergabe; Rechnung wie entblinden.rechnen bis zu den drei Dateien."""
    import pandas as pd
    sys.path.insert(0, str(SKRIPTE))
    import optimismus_phase1 as opt
    import entblinden as eb
    phs = opt.phs
    if phs.MODUS != "wiedergabe":
        raise SystemExit("_zugehoerigkeit nur im Modus wiedergabe")
    phs.aktiver_lauf()
    labels = opt.bk.lade_labels()
    tids = sorted(set(labels[labels >= 0].tolist()))
    D = {"tids": tids, "n": pd.Series(labels[labels >= 0]).value_counts().reindex(tids), "ref": opt.tabelle("referenz")}
    zugehoerigkeiten_schreiben(D, opt, eb, phs)


def zugehoerigkeiten_schreiben(D, opt, eb, phs):
    """Die Schritte von entblinden.rechnen, die zugehoerigkeiten.csv, multiversum_dominant.csv und
    multiversum_varianten.csv bestimmen, in derselben Reihenfolge und mit denselben Funktionen."""
    import numpy as np
    import pandas as pd
    X, fehlt = eb.fassungswerte(D)
    gueltig = eb.gueltige(X)
    n = D["n"].loc[X.index]
    logn = np.log(n.astype(float))
    basis = eb.zugehoerigkeit(X, gueltig)
    f_v25 = opt.bt.REF / "signal_memberships.csv"
    v25 = pd.read_csv(phs.lies(f_v25, "Zugehoerigkeiten des berichteten Laufs v2.5 (Wechsel je Topic)"), index_col=0)
    v25_dom = v25[eb.KONFIG].idxmax(axis=1).reindex(X.index)
    dom, tab_mv, stabil, zus_mv = eb.multiversum(X, gueltig, logn, basis)
    eb.OUT.mkdir(parents=True, exist_ok=True)
    zt = pd.concat([n.rename("n"), X.add_prefix("wert_"), fehlt.add_prefix("ersetzt_").astype(int), basis], axis=1)
    zt["dominant_v25"] = v25_dom
    zt["gewechselt"] = (zt["dominant"] != zt["dominant_v25"]).astype(int)
    zt["stabil_im_multiversum"] = stabil.astype(int)
    zt.rename_axis("topic").to_csv(eb.OUT / "zugehoerigkeiten.csv")
    dom.rename_axis("topic").to_csv(eb.OUT / "multiversum_dominant.csv")
    tab_mv.to_csv(eb.OUT / "multiversum_varianten.csv", index=False)
    print(json.dumps({"phase": phs.PHASE, "topics": int(len(X)), "gueltige_fassungen": gueltig,
                      "besetzung": {c: int((basis["dominant"] == c).sum()) for c in eb.KONFIG}}, ensure_ascii=False))


def _abweichung(a, b):
    """Groesste Abweichung zweier CSV-Dateien gleicher Form (Zahlenspalten), sonst Beschreibung des Unterschieds."""
    import numpy as np
    import pandas as pd
    x, y = pd.read_csv(a, index_col=0), pd.read_csv(b, index_col=0)
    if x.shape != y.shape or list(x.columns) != list(y.columns) or not x.index.equals(y.index):
        return {"form": [list(x.shape), list(y.shape)], "spalten_gleich": list(x.columns) == list(y.columns)}
    zahl = [c for c in x.columns if pd.api.types.is_numeric_dtype(x[c]) and pd.api.types.is_numeric_dtype(y[c])]
    text = [c for c in x.columns if c not in zahl]
    d = np.nanmax(np.abs(x[zahl].to_numpy(float) - y[zahl].to_numpy(float))) if zahl else 0.0
    return {"max_abweichung": float(d), "nan_gleich": bool((x[zahl].isna().values == y[zahl].isna().values).all()),
            "textspalten_gleich": bool(all(x[c].astype(str).equals(y[c].astype(str)) for c in text))}


def teil_vergleich(feld, lauf):
    F = phasen.lade().feld(feld)
    W = wurzel(lauf, feld)
    erg = {"lauf": lauf, "feld": feld, "tabelle_sha256": phasen.lade().sha256[:16], "phasen": {}}
    for ph in F.phasen:
        st = lies_stand(lauf, feld, ph.nr)
        fehlt = [n for n, _ in schritte(ph) if n not in st]
        if fehlt:
            raise SystemExit(f"Phase {ph.nr}: Schritte fehlen noch: {', '.join(fehlt)}")
        eing = V26 / ph.eingefroren["zugehoerigkeiten"]
        e = {"schritte_sekunden": {k: v["sekunden"] for k, v in st.items()}, "dateien": {}}
        for name in VERGLEICH_ENTBLINDEN:
            a, b = W / ph.p / "entblinden" / name, eing.parent / name
            protokolliere(b, "Vergleich mit der eingefrorenen Datei (Pruefsumme, bei Abweichung Werte)", lauf, feld, ph.nr)
            sa, sb = sha(a), sha(b)
            z = {"wiedergabe": sa[:16], "eingefroren": sb[:16], "bytegleich": sa == sb}
            if sa != sb:
                z["abweichung"] = _abweichung(a, b)
            e["dateien"][name] = z
        # Diagnose: Referenzdateien der Batterie gegen die urspruenglichen Laeufe
        orig = ({"backtest": "output_v26_entwicklung/backtest_phase1", "kandidaten": "output_v26_entwicklung/kandidaten_phase1"}
                if ph.modus_original == "entwicklung" else
                {"backtest": "output_v26_bestaetigung/phase2/backtest", "kandidaten": "output_v26_bestaetigung/phase2/kandidaten"})
        diag = {}
        for teil, rel in (("backtest", "referenz.csv"), ("kandidaten", "referenz.csv"), ("kandidaten", "eo4/referenz.csv")):
            a, b = W / ph.p / teil / rel, V26 / orig[teil] / rel
            if a.exists() and b.exists():
                protokolliere(b, "Diagnose: Referenzdatei des urspruenglichen Laufs", lauf, feld, ph.nr)
                sa, sb = sha(a), sha(b)
                diag[f"{teil}/{rel}"] = {"bytegleich": sa == sb, **({} if sa == sb else {"abweichung": _abweichung(a, b)})}
            else:
                diag[f"{teil}/{rel}"] = {"vorhanden": [a.exists(), b.exists()]}
        e["diagnose_referenzen"] = diag
        e["bestanden"] = all(z["bytegleich"] for z in e["dateien"].values())
        erg["phasen"][ph.p] = e
    erg["bestanden"] = all(e["bestanden"] for e in erg["phasen"].values())
    f = W.parent / "wiedergabe_ergebnis.json"
    f.write_text(json.dumps(erg, ensure_ascii=False, indent=1), encoding="utf-8")
    zus = {"bestanden": erg["bestanden"], **{p: e["bestanden"] for p, e in erg["phasen"].items()}}
    phs_aufruf(feld, lauf, 1, "phs.schliesse_lauf(%r, phs.V26 / %r)" % (zus, str(f.relative_to(V26))))
    print(json.dumps(erg, ensure_ascii=False, indent=1))
    print("WIEDERGABE BESTANDEN" if erg["bestanden"] else "WIEDERGABE NICHT BESTANDEN")
    return 0 if erg["bestanden"] else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("teil", choices=["plan", "start", "rechnen", "vergleich", "alles", "_zugehoerigkeit"])
    ap.add_argument("--lauf", default=None)
    ap.add_argument("--feld", default="quantum_bisher")
    ap.add_argument("--phase", type=int, default=None)
    a = ap.parse_args()
    if a.teil == "_zugehoerigkeit":
        teil_zugehoerigkeit()
        return 0
    if not a.lauf:
        raise SystemExit("--lauf W-JJJJMMTT angeben (Laufkennung aus dem V2.6-Protokoll)")
    if a.teil == "plan":
        teil_plan(a.feld, a.lauf)
    elif a.teil == "start":
        teil_start(a.feld, a.lauf)
    elif a.teil == "rechnen":
        teil_rechnen(a.feld, a.lauf, a.phase)
    elif a.teil == "vergleich":
        return teil_vergleich(a.feld, a.lauf)
    else:
        teil_start(a.feld, a.lauf)
        teil_rechnen(a.feld, a.lauf)
        return teil_vergleich(a.feld, a.lauf)
    return 0


if __name__ == "__main__":
    sys.exit(main())
