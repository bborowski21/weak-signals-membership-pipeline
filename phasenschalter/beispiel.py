#!/usr/bin/env python3
"""Erfundenes Beispiel fuer die ganze Kette der Pipeline V2.7: zwei Felder ohne einen einzigen lizenzierten Datensatz.

  bsp_vier  vier Phasen (1991 bis 2002, 2003 bis 2007, 2008 bis 2017, 2018 bis 2026), wie Quantum Computing im Paper
  bsp_eins  eine Phase (2001 bis 2026), wie die photonischen integrierten Schaltungen

Jede Publikation gehoert zu einem erfundenen Topic mit eigenem Wortschatz oder zu keinem. Titel, Abstracts, Autoren, Adressen,
Referenzen und Zitationen sind Zufallszahlen und Kunstwoerter; die Spalten heissen wie im Export, den die Pipeline einliest. Die
Ergebnisse sagen deshalb nichts ueber Forschung aus. Sie zeigen, dass die Kette von den Rohdaten bis zum Supplement durchlaeuft.

Aufruf (im Pipelineordner):
  python3 -I -B phasenschalter/beispiel.py <neuer Ordner> [--ersatz]
schreibt dort kati/ (die erfundenen Exporte), tabelle.json (die Phasentabelle) und nennt den Aufruf des Treibers.
--ersatz legt dazu ersatz/ an: kleine Platzhalter fuer sentence_transformers, gensim, torch und transformers samt Satzmodell. Damit laeuft
die Kette ohne Modelle und ohne Netz (so rechnet test_kette.py). Ohne --ersatz braucht sie die echten Pakete und das Satzmodell
pedropei/sentence-level-certainty in ../Modelle/ (siehe LIESMICH_V2.7.md).
"""
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

VIER = [(1991, 2002), (2003, 2007), (2008, 2017), (2018, 2026)]
EINS = [(2001, 2026)]
FUNK = ("the of and in to a is for with that this we on are by as an be from can it which have has been at these using their "
        "our between such also or was were more than into both may").split()
GEWICHT = np.array([1.0 / (i + 1.5) ** 0.75 for i in range(len(FUNK))])
GEWICHT /= GEWICHT.sum()
HEDGE = ["may", "might", "suggest", "likely", "possibly", "appear", "perhaps", "could"]
LAENDER = ["USA", "CHN", "DEU", "JPN", "GBR", "FRA", "CAN", "ITA", "ESP", "AUS", "KOR", "NLD"]

ERSATZ = {
    "sentence_transformers/__init__.py": '''"""Platzhalter: Vektor eines Textes aus Hashwerten seiner Woerter (ohne englische Funktionswoerter)."""
import hashlib, re
import numpy as np
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS as _S
_V = {}
def _wort(w):
    if w not in _V:
        s = int.from_bytes(hashlib.sha256(("z|" + w).encode()).digest()[:8], "little")
        _V[w] = np.random.default_rng(s).normal(size=384)
    return _V[w]
class SentenceTransformer:
    def __init__(self, name, revision=None):
        self.device = "platzhalter"
    def encode(self, texte, show_progress_bar=False, batch_size=64, normalize_embeddings=True):
        X = np.zeros((len(texte), 384), dtype=np.float64)
        for i, t in enumerate(texte):
            w = [x for x in re.findall(r"[a-z][a-z0-9]+", t.lower()) if x not in _S]
            if w:
                X[i] = np.sum([_wort(x) for x in w], axis=0)
        n = np.linalg.norm(X, axis=1, keepdims=True); n[n == 0] = 1
        return (X / n).astype(np.float32)
''',
    "gensim/__init__.py": "",
    "gensim/corpora/__init__.py": "",
    "gensim/corpora/dictionary.py": "class Dictionary:\n    def __init__(self, texte):\n        self.num_docs = len(texte)\n",
    "gensim/models/__init__.py": '''"""Platzhalter fuer CoherenceModel: Kohaerenz aus dem gemeinsamen Vorkommen in Dokumenten (NPMI, UMass)."""
import numpy as np
class CoherenceModel:
    def __init__(self, topics, texts, dictionary, coherence, topn):
        self.t, self.c, self.n = [list(x)[:topn] for x in topics], coherence, len(texts)
        vok = sorted({w for x in self.t for w in x}); self.pos = {w: i for i, w in enumerate(vok)}
        B = np.zeros((len(texts), len(vok)), dtype=np.float32)
        for d, x in enumerate(texts):
            for w in set(x):
                j = self.pos.get(w)
                if j is not None: B[d, j] = 1
        self.co = B.T @ B
    def get_coherence_per_topic(self):
        aus = []
        for x in self.t:
            idx = [self.pos[w] for w in x]; s = []
            for a in range(1, len(idx)):
                for b in range(a):
                    i, j = idx[a], idx[b]; c = self.co[i, j]
                    if self.c == "u_mass":
                        s.append(np.log((c + 1) / max(self.co[j, j], 1)))
                    else:
                        pij = c / self.n + 1e-12; pi, pj = self.co[i, i] / self.n, self.co[j, j] / self.n
                        s.append(np.log(pij / (pi * pj)) / -np.log(pij))
            aus.append(float(np.mean(s)) if s else float("nan"))
        return aus
''',
    "torch/__init__.py": '''"""Platzhalter fuer das Satzmodell: nur, was zertifiziertheit_mac.py braucht."""
import contextlib
long = "long"
class _T:
    def __init__(self, data, dtype=None):
        self.data = data
def tensor(data, dtype=None):
    return _T(data, dtype)
def no_grad():
    return contextlib.nullcontext()
_n = [1]
def get_num_threads():
    return _n[0]
def set_num_threads(n):
    _n[0] = n
''',
    "transformers/__init__.py": '''"""Platzhalter fuer das Satzmodell: ein Wert zwischen 1 und 6 aus den Kennungen der Woerter."""
import numpy as np
class _Tok:
    pad_token_id = 0
    def encode(self, s, add_special_tokens=True, max_length=60, truncation=True):
        return ([101] + [1000 + sum(map(ord, x)) % 5000 for x in s.split()] + [102])[:max_length]
class AutoTokenizer:
    @staticmethod
    def from_pretrained(p):
        return _Tok()
class _Out:
    def __init__(self, a):
        self.a = a
    def cpu(self):
        return self
    def numpy(self):
        return self.a
class _Modell:
    def eval(self):
        return self
    def __call__(self, x):
        a = np.asarray(x.data, dtype=np.float64)
        return (_Out(((a.sum(axis=1) % 97) / 97 * 5 + 1).astype(np.float32).reshape(-1, 1)),)
class AutoModelForSequenceClassification:
    @staticmethod
    def from_pretrained(p, num_labels=1):
        return _Modell()
''',
}
MODELLDATEIEN = ("config.json", "pytorch_model.bin", "special_tokens_map.json", "tokenizer_config.json", "vocab.txt")


def eintrag(name, phasen):
    """Eintrag der Phasentabelle, nach denselben Rechenregeln wie die Felder des Papers."""
    ph = [{"nr": i + 1, "jahre": [a, b], "label": f"Phase {i + 1} ({a}-{b})", "daten_roh": f"{name}_phase{i + 1}_{a}_{b}.csv",
           "daten_bereinigt": f"{name}_phase{i + 1}_{a}_{b}_clean.csv", "ausgabe": f"output_phase{i + 1}",
           "v26": {"neu_ab": a + 3, "kohorte_ab": max(a, b - 4)}} for i, (a, b) in enumerate(phasen)]
    paare = [{"von": i, "nach": i + 1, "ausgabe": "output_cross_phase" if len(ph) == 2 else f"output_cross_phase_{i}{i + 1}"} for i in range(1, len(ph))]
    return {"beschreibung": "erfundenes Beispiel (phasenschalter/beispiel.py)", "synthetisch": True, "wurzel": f"output_{name}", "variante": "prior",
            "regeln": "2026-12", "jahre_feld": {"y_min": phasen[0][0], "y_max": phasen[-1][1], "y_cutoff": phasen[-1][1], "current_year": 2026},
            "kati": {"art": "je_feld", "ordner": name, "tag": name, "refs": f"QC_{name} References.csv"}, "phasen": ph, "paare": paare}


def _schreibe(p, kopf, zeilen):
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kopf)
        w.writerows(zeilen)


def lieferung(kati, name, jahre, aktiv, seed, refs_bis=None):
    """Schreibt die zehn Dateien eines Exports. jahre: Jahr -> Zahl der Publikationen; aktiv(jahr) -> Topics, aus denen gezogen wird."""
    rng = np.random.default_rng(seed)
    z = {k: [] for k in ("basis", "jour", "auto", "man", "kat", "adr", "land", "aut", "ref", "ct")}
    geteilt = [f"common{chr(97 + i // 26)}{chr(97 + i % 26)}" for i in range(120)]
    groesse, i = {}, 0
    for jahr in sorted(jahre):
        ts = aktiv(jahr)
        p = np.array([groesse.setdefault(t, float(rng.lognormal(0, 0.35))) for t in ts])
        p /= p.sum()
        for _ in range(jahre[jahr]):
            i += 1
            uid = f"WOS:{seed:03d}{i:09d}"
            t = int(rng.choice(ts, p=p)) if rng.random() > 0.14 else -1
            # Wortschatz eines Topics: Der Kern bleibt, ein Teil wechselt alle sechs Jahre
            eig = ([f"t{t}k{chr(97 + k)}" for k in range(16)] + [f"t{t}e{jahr // 6}n{chr(97 + k)}" for k in range(8)] if t >= 0
                   else [f"einzel{int(rng.integers(0, 6000))}x" for _ in range(24)])
            saetze = []
            for _s in range(int(rng.integers(4, 9))):
                inhalt = list(rng.choice(eig, int(rng.integers(5, 8)))) + list(rng.choice(geteilt, int(rng.integers(2, 5))))
                rng.shuffle(inhalt)
                w = []
                for x in inhalt:
                    if rng.random() < 0.75:
                        w.append(str(rng.choice(FUNK, p=GEWICHT)))
                    w.append(str(x))
                if rng.random() < 0.3:
                    w.insert(1, str(rng.choice(HEDGE)))
                if rng.random() < 0.2:
                    w = ["results", "show", "that"] + w
                saetze.append(" ".join(w).capitalize() + ".")
            text = " ".join(saetze) if rng.random() > 0.04 else ""
            typ = "review" if rng.random() < 0.035 else str(rng.choice(["article"] * 4 + ["early access article|article"]))
            tc = int(rng.negative_binomial(0.8, 1 / (1 + 2.2 * max(2026.3 - jahr, 0.05) * (1.6 if t % 5 == 0 else 1.0))))
            z["basis"].append([uid, "On the " + " ".join(rng.choice(eig, 5)) + " of " + " ".join(rng.choice(geteilt, 2)), jahr, text, typ, tc, f"10.9999/{seed}.{i}"])
            z["jour"].append([uid, f"Journal {(max(t, 0) * 3 + int(rng.integers(0, 7))) % 40}"])
            z["auto"].append([uid, "|".join(str(x).upper() for x in rng.choice(eig[:14] + geteilt[:20], int(rng.integers(3, 7)), replace=False))])
            if rng.random() > 0.2:
                z["man"].append([uid, "|".join(str(x) for x in rng.choice(eig[:12] + geteilt[20:40], int(rng.integers(2, 5)), replace=False))])
            z["kat"].append([uid, "|".join(rng.choice([f"Category {k}" for k in range(16)][(t % 9):(t % 9) + 6], int(rng.integers(1, 4)), replace=False)),
                             round(float(rng.normal(1 + 0.03 * (t % 7), .3)), 3), round(float(rng.normal(1 + 0.04 * (t % 5), .3)), 3)])
            land = [str(x) for x in rng.choice(LAENDER[(t % 6):(t % 6) + 6], int(rng.integers(1, 3)), replace=False)]
            z["land"].append([uid, "|".join(land), len(land)])
            orte = rng.choice(np.arange((max(t, 0) * 2) % 40, (max(t, 0) * 2) % 40 + 9), 2, replace=False)
            z["adr"].append([uid, "|".join(f"Univ {int(x)}" for x in orte),
                             "|".join(f"Univ {k}, Dept Phys, City, CA {90000 + int(rng.integers(0, 999))} USA" if x == "USA" else f"Univ {k}, City, {x.title()}"
                                      for k, x in enumerate(land))])
            if rng.random() > 0.01:
                for _a in range(int(rng.integers(1, 6))):
                    z["aut"].append([uid, f"Autor{int(rng.integers(0, 70)) + 60 * max(t, 0)}, V",
                                     "0000-0002-0000-%04d" % int(rng.integers(0, 9999)) if jahr >= 2010 and rng.random() < .4 else ""])
            if refs_bis is None or jahr <= refs_bis:
                for _r in range(int(rng.integers(12, 40))):
                    z["ref"].append([uid, f"R:t{max(t, 0)}:{int(rng.integers(0, 220))}" if rng.random() < .45 else f"R:x:{int(rng.integers(0, 60000))}"])
            for e in ("macro", "meso", "micro"):
                z["ct"].append([uid, f"{e} {t % 4}", e])
    dateien = {"basis": (f"QC_{name}_01.csv", ["UID", "title", "year", "abstract", "docTypeList", "timescited", "doi"]),
               "jour": (f"QC_{name} journals.csv", ["UID", "journal"]), "auto": (f"QC_{name}_auto KW.csv", ["uid", "autotagList"]),
               "man": (f"QC_{name}_manual KW.csv", ["uid", "manualtagList"]), "kat": (f"QC_{name} WoS Categories.csv", ["uid", "topicNameL", "RTW", "CTW"]),
               "adr": (f"QC_{name} Adress Org.csv", ["uid", "orgList", "adrList"]), "land": (f"QC_{name} Countries.csv", ["uid", "countryList", "countryCount"]),
               "aut": (f"QC_{name} Authors ORCID.csv", ["uid", "author", "orcid"]), "ref": (f"QC_{name} References.csv", ["UID", "UID_ref"]),
               "ct": (f"QC_{name} Citation Topics.csv", ["UID", "cTopicLabel", "type"])}
    for k, (datei, kopf) in dateien.items():
        _schreibe(Path(kati) / name / datei, kopf, z[k])
    return i


def verteile(summe, a, b, g):
    """Publikationen je Jahr mit Wachstum g, zusammen rund `summe`."""
    w = np.array([(1 + g) ** (y - a) for y in range(a, b + 1)])
    return {y: int(k) for y, k in zip(range(a, b + 1), np.maximum(1, np.round(w / w.sum() * summe)).astype(int))}


def baue(ziel, ersatz=False):
    """Legt das Beispiel in einem neuen Ordner an. Rueckgabe: Zahl der Publikationen je Feld und die Umgebung fuer den Treiber."""
    ziel = Path(ziel).resolve()
    if ziel.exists() and any(ziel.iterdir()):
        raise SystemExit(f"{ziel} ist nicht leer; bitte einen neuen Ordner nennen")
    ziel.mkdir(parents=True, exist_ok=True)
    j = {}
    for (a, b), n, g in zip(VIER, (420, 1150, 1570, 1570), (0.30, 0.12, 0.03, 0.10)):
        j.update(verteile(n, a, b, g))
    j[2026] = int(j[2026] * 0.8)                          # das letzte Jahr ist nicht vollstaendig erfasst
    topics = lambda y: list(range(0, 6)) if y <= 2002 else list(range(2, 24)) if y <= 2007 else list(range(8, 38)) if y <= 2017 else list(range(18, 48))   # noqa: E731
    e = verteile(1250, 2001, 2026, 0.05)
    e[2026] = int(e[2026] * 0.8)
    zahl = {"bsp_vier": lieferung(ziel / "kati", "bsp_vier", j, topics, 71),
            "bsp_eins": lieferung(ziel / "kati", "bsp_eins", e, lambda y: list(range(0, 24)), 72)}
    (ziel / "tabelle.json").write_text(json.dumps({"version": 1, "felder": {"bsp_vier": eintrag("bsp_vier", VIER), "bsp_eins": eintrag("bsp_eins", EINS)}},
                                                  ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    umgebung = {"V26_PHASENTABELLE": str(ziel / "tabelle.json")}
    if ersatz:
        for datei, text in ERSATZ.items():
            p = ziel / "ersatz" / datei
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_text(text, encoding="utf-8")
        m = ziel / "ersatz" / "Modelle" / "sentence-level-certainty"
        m.mkdir(parents=True)
        for f in MODELLDATEIEN:
            (m / f).write_text("platzhalter " + f, encoding="utf-8")
        umgebung.update({"PYTHONPATH": str(ziel / "ersatz"),
                         "SATZMODELL_SHA16": hashlib.sha256((m / "pytorch_model.bin").read_bytes()).hexdigest()[:16]})
    return zahl, umgebung


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    if len(a) != 1 or set(sys.argv[1:]) - {a[0], "--ersatz"}:
        print(__doc__)
        return 2
    zahl, umg = baue(a[0], "--ersatz" in sys.argv)
    ziel = Path(a[0]).resolve()
    print("Erfundene Publikationen: " + ", ".join(f"{k} {n}" for k, n in zahl.items()))
    if "--ersatz" in sys.argv:
        print(f"Das Satzmodell der Platzhalter liegt in {ziel / 'ersatz' / 'Modelle'}; der Ordner gehoert neben den Pipelineordner.")
    print("Treiber, je Feld (im Pipelineordner):")
    for f in zahl:
        print("  " + " ".join(f"{k}='{v}'" for k, v in umg.items()) + f" python3 -B phasenschalter/felder_lauf.py --feld {f} --lauf B-20260101 "
              f"--kati '{ziel / 'kati'}' --sens-raster klein")
    return 0


if __name__ == "__main__":
    sys.exit(main())
