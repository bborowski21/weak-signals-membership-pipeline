#!/usr/bin/env python3
"""T1 zu den Eingaben und Begriffen (Pruefbericht zum Scan vom 21.12.2026, Nr. 6, 8, 20, 40 und 43): synthetisch, liest
keine Daten des Projekts und schreibt nur in einen temporaeren Ordner.

  V1  prepare_phase ohne streng: Verhalten des berichteten Laufs (fehlende Zusatzdatei gibt leere Spalte, Folge der Basis)
  V2  mit streng: fehlende oder kaum treffende Zusatzdateien brechen ab, ausser sie sind erlaubt; Deckung im Beiblatt
  V3  Zitationszahlen mit Tausendertrennzeichen, leere und unlesbare Werte
  V4  Ausgabe nach UID geordnet: derselbe Export in anderer Reihenfolge gibt dieselbe Datei
  V5  DI3 ohne Laenderliste, mit Adressen aus den USA, Topic ohne Laenderangabe
  V6  Begriffe "null" und "nan" in Supplement, Abbildungen, Tabelle S3 und Abgleich der Phasen
  V7  Begriffe je Topic in Schritt 1: Gleichstand nach dem Alphabet, ohne Schalter wie bisher
  V8  Topic-Guete ohne Fuellwoerter, ohne Schalter wie bisher

Aufruf (im Pipelineordner, braucht numpy, pandas, scikit-learn, matplotlib):  python3 -I -B test_aufbereitung.py
"""
import contextlib
import csv
import io
import json
import sys
import tempfile
import types
from pathlib import Path

import numpy as np
import pandas as pd

HIER = Path(__file__).resolve().parent
sys.path.insert(0, str(HIER))
ERGEBNIS = []


def ok(bed, text):
    ERGEBNIS.append((bool(bed), text))
    print(("ok     " if bed else "FEHLER ") + text)


def still(f, *a, **k):
    """Aufruf ohne Konsole; Rueckgabe (Ergebnis, Text, Abbruchmeldung)."""
    aus, erg, meldung = io.StringIO(), None, None
    with contextlib.redirect_stdout(aus):
        try:
            erg = f(*a, **k)
        except SystemExit as ex:
            meldung = str(ex)
    return erg, aus.getvalue(), meldung


def schreibe(p, kopf, zeilen):
    with open(p, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(kopf)
        w.writerows(zeilen)


def lieferung(d, n=200, ohne=(), zitationen=None, folge=None, typen=None, zusatz_uids=None):
    """Export mit n erfundenen Publikationen; folge: Reihenfolge der Basis, zusatz_uids: andere Kennungen je Zusatzdatei."""
    d.mkdir(parents=True, exist_ok=True)
    uids = [f"X:{i:04d}" for i in range(n)]
    z = zitationen or {}
    basis = [[f"titel {i}", u, 2001 + i % 10, "", z.get(i, i % 50), (typen or {}).get(i, "Article"), f"abstract {i}"]
             for i, u in enumerate(uids)]
    schreibe(d / "QC_t_01.csv", ["title", "UID", "year", "doi", "timescited", "docTypeList", "abstract"],
             [basis[i] for i in (folge if folge is not None else range(n))])
    dateien = {"journals": (" journals.csv", ["UID", "journal"], ["J"]), "auto_kw": ("_auto KW.csv", ["uid", "autotagList"], ["A|B"]),
               "manual_kw": ("_manual KW.csv", ["uid", "manualtagList"], ["c|d"]),
               "wos_kategorien": (" WoS Categories.csv", ["uid", "topicNameL", "RTW", "CTW"], ["Optics", 1, 2]),
               "adressen": (" Adress Org.csv", ["uid", "orgList", "adrList"], ["Uni", "Str, Ort, CA 94305 USA"]),
               "laender": (" Countries.csv", ["uid", "countryList", "countryCount"], ["USA", 1]),
               "citation_topics": (" Citation Topics.csv", ["UID", "cTopicLabel", "type"], ["CT", "macro"]),
               "autoren": (" Authors ORCID.csv", ["uid", "author", "orcid"], ["Autor, A", ""])}
    for name, (endung, kopf, werte) in dateien.items():
        if name not in ohne:
            schreibe(d / f"QC_t{endung}", kopf, [[u] + werte for u in (zusatz_uids or {}).get(name, uids)])


def teil_v1_v4(w):
    import prepare_kati_data as pk
    ruf = lambda d, ziel, **k: still(pk.prepare_phase, phase_dir=d, tag="t", dst_path=w / ziel, label="Probe", **k)
    lies = lambda ziel: pd.read_csv(w / ziel, dtype=str, keep_default_na=False)
    folge = np.random.default_rng(1).permutation(200)
    lieferung(w / "a", ohne=("laender", "citation_topics"), folge=folge, zitationen={3: "1,234"})
    _, text, m = ruf(w / "a", "a_alt.csv")
    d = lies("a_alt.csv")
    ok(m is None and (d["Country List"] == "").all() and list(d["UID"]) == [f"X:{i:04d}" for i in folge]
       and d.set_index("UID").loc["X:0003", "Times Cited, WoS Core"] == "0" and not (w / "a_alt_deckung.json").exists(),
       "V1 ohne streng: fehlende Laender als leere Spalte, Folge der Basis, \"1,234\" als 0, kein Beiblatt")
    _, _, m = ruf(w / "a", "a_neu.csv", streng=["citation_topics"])
    ok(m and "Zusatzdateien fehlen: QC_t Countries.csv" in m and "Citation" not in m and "erlaubte_luecken" in m
       and not (w / "a_neu.csv").exists(), "V2 streng: fehlende Laenderdatei bricht ab, bevor etwas geschrieben ist")
    _, text, m = ruf(w / "a", "a_neu.csv", streng=["citation_topics", "laender"])
    d, b = lies("a_neu.csv"), json.loads((w / "a_neu_deckung.json").read_text(encoding="utf-8"))
    ok(m is None and b["fehlende_dateien"] == ["laender", "citation_topics"] and b["publikationen_mit_abstract"] == 200
       and set(b["deckung"].values()) == {1.0} and len(b["deckung"]) == 6, f"V2 erlaubte Luecken: Aufbereitung laeuft, Beiblatt nennt sie ({b['deckung']})")
    fremd = [f"Y:{i:04d}" for i in range(200)]
    lieferung(w / "b", zusatz_uids={"wos_kategorien": fremd[:170] + [f"X:{i:04d}" for i in range(30)], "autoren": fremd[:150] + [f"X:{i:04d}" for i in range(50)]})
    _, _, m = ruf(w / "b", "b.csv", streng=["citation_topics"])
    ok(m and "QC_t WoS Categories.csv (15.0 Prozent)" in m and "Authors" not in m and not (w / "b.csv").exists(),
       "V2 Zusatzdatei trifft 15 Prozent der Publikationen: Abbruch; 25 Prozent genuegen")
    # Zitationen
    zahlen, n = pk.lies_zitationen(pd.Series(["7", "1,234", "1.234", "12.345.678", "1 234", "12.0", "", "nan", "abc", "-3", "1.5", "0"]))
    ok(zahlen.fillna(-1).tolist() == [7, 1234, 1234, 12345678, 1234, 12, -1, -1, -1, -1, -1, 0]
       and n == {"mit_trennzeichen": 4, "leer": 2, "unlesbar": 3}, f"V3 Zitationszahlen lesen ({n})")
    lieferung(w / "c", zitationen={3: "1,234", 5: "2.345", 9: ""})
    _, text, m = ruf(w / "c", "c.csv", streng=["citation_topics"])
    t = lies("c.csv").set_index("UID")["Times Cited, WoS Core"]
    ok(m is None and t["X:0003"] == "1234" and t["X:0005"] == "2345" and t["X:0009"] == "0" and t["X:0011"] == "11"
       and "2 mit Tausendertrennzeichen, 1 leer, 0 unlesbar" in text, "V3 Trennzeichen entfallen, eine leere Zahl von 200 zaehlt als 0 und ist gemeldet")
    lieferung(w / "c2", zitationen={3: "", 4: "k. A.", 5: ""})
    _, _, m = ruf(w / "c2", "c2.csv", streng=["citation_topics"])
    ok(m and "3 von 200 Publikationen ohne lesbare Zitationszahl" in m and not (w / "c2.csv").exists(), "V3 mehr als ein Prozent ohne Zahl: Abbruch")
    # Reihenfolge
    lieferung(w / "d1")
    lieferung(w / "d2", folge=folge)
    ruf(w / "d1", "d1.csv", streng=[])
    ruf(w / "d2", "d2.csv", streng=[])
    ok((w / "d1.csv").read_bytes() == (w / "d2.csv").read_bytes() and list(lies("d1.csv")["UID"]) == sorted(lies("d1.csv")["UID"]),
       "V4 derselbe Export in anderer Reihenfolge: bytegleiche Ausgabe, nach UID geordnet")
    x, y = lies("d2.csv").set_index("UID"), pd.read_csv(w / "d2" / "QC_t_01.csv", dtype=str).set_index("UID")
    ok((x["Title"] == y.loc[x.index, "title"]).all() and (x["Times Cited, WoS Core"] == y.loc[x.index, "timescited"]).all()
       and (x["Year"] == y.loc[x.index, "year"]).all(), "V4 Titel, Jahr und Zitationen bleiben bei ihrer Kennung")
    lieferung(w / "e", typen={1: "Article|Proceedings Paper", 2: "Book Chapter", 3: "Early Access Article|Review"})
    with open(w / "e" / "QC_t_01.csv", "a", encoding="utf-8") as f:
        f.write("titel 7,X:0007,1999,,7,Article,abstract 7\n")
    ruf(w / "e", "e.csv", streng=[])
    b = json.loads((w / "e_deckung.json").read_text(encoding="utf-8"))
    ok(b["proceedings_oder_buch"] == 2 and b["uids_mit_mehreren_jahren"] == 1, "V2 Beiblatt zaehlt Proceedings und Buecher in der Basis und Kennungen mit mehreren Jahren")


def teil_v5():
    import config
    import step02_indicators as s2
    df = pd.DataFrame({"Country List": ["USA; CHINA", "USA", "", "", "", ""],
                       "Addresses": ["A, B, CA 94305 USA; C, D, Peoples R China", "A, B, MA 02139 USA", "A, B, TX 78712 USA", "A, B, NY 10027 USA", "", ""]})
    lab = np.array([0, 0, 1, 1, 2, 2])
    alt = config.DI3_OHNE_LAENDER
    config.DI3_OHNE_LAENDER = "leer"
    mit, ohne = s2.compute_geographic_concentration(df, [0, 1, 2], lab), s2.compute_geographic_concentration(df.assign(**{"Country List": ""}), [0, 1, 2], lab)
    config.DI3_OHNE_LAENDER = "adressen"
    wie, aus = s2.compute_geographic_concentration(df, [0, 1, 2], lab), s2.compute_geographic_concentration(df.assign(**{"Country List": ""}), [0, 1, 2], lab)
    config.DI3_OHNE_LAENDER = alt
    ok(abs(mit[0] - wie[0]) < 1e-12 and np.isnan(mit[1]) and all(np.isnan(v) for v in ohne.values()),
       f"V5 neue Regel: ohne Laenderliste kein DI3, ein Topic ohne Angabe ohne Wert ({mit})")
    ok(alt == "adressen" and wie[1] == 1.0 and aus[1] == 1.0 and abs(aus[0] - (4 / 9 + 1 / 9)) < 1e-12,
       f"V5 bisheriger Weg: Topic ohne Angabe 1; Adressen mit Bundesstaat und Postleitzahl zaehlen als USA ({aus})")


def teil_v6(w):
    import build_supplement as bs
    import config
    import indikatoren
    import make_table_s3 as s3
    import step01b_cross_phase_matching as m
    d = w / "begriffe"
    d.mkdir()
    pd.DataFrame({"topic": [0, 0, 0, 1, 1, 1], "keyword": ["null", "nan", "interferometry", "qubit", "2024", "none"],
                  "score": [0.9, 0.8, 0.7, 0.9, 0.8, 0.1 + 0.2]}).to_csv(d / "topic_keywords.csv", index=False)
    pd.DataFrame({"topic": [0, 1], "m_ws": [.9, .1], "m_ec": [.1, .2], "m_trend": [.1, .8], "m_latent": [.1, .1]}).to_csv(d / "signal_memberships.csv", index=False)
    b = indikatoren.begriffe(d)
    voll = pd.read_csv(d / "topic_keywords.csv")
    ok(b["keyword"].tolist() == ["null", "nan", "interferometry", "qubit", "2024", "none"] and (b["score"] == voll["score"]).all()
       and b["topic"].dtype == voll["topic"].dtype and voll["keyword"].isna().sum() == 2, "V6 Lesefunktion: null und nan bleiben Begriffe, Gewichte und Topics wie zuvor")
    ok(bs.keywords(d) == {0: "null, nan, interferometry", 1: "qubit, 2024, none"}, "V6 Supplement: Begriffe verkettet, kein Abbruch")
    ok(s3.zeilen_der_phase(d, 1)[0] == "0 & 1 & null, nan, interferometry & Weak Signal \\\\", "V6 Tabelle S3 druckt die Begriffe")
    config.BEGRIFFE_WOERTLICH = True
    neu = m.load_topic_keywords(d, 15)["keyword"].tolist()
    config.BEGRIFFE_WOERTLICH = False
    alt = m.load_topic_keywords(d, 15)["keyword"].tolist()
    ok("null" in neu and "nan" in neu and "null" not in alt and len(alt) == 4, "V6 Abgleich der Phasen: mit dem Schalter alle Begriffe, ohne ihn wie bisher ohne null und nan")


def teil_v7():
    import config
    for n in ("sentence_transformers", "umap", "hdbscan"):      # schwere Pakete, hier nicht gebraucht
        sys.modules.setdefault(n, types.ModuleType(n))
    if not hasattr(sys.modules["sentence_transformers"], "SentenceTransformer"):
        sys.modules["sentence_transformers"].SentenceTransformer = object
    import step01_topic_modeling as s1
    woerter = ["zeta", "alpha", "mitte", "beta", "omega", "gamma", "delta"]
    df = pd.DataFrame({"text_clean": [" ".join(woerter)] * 6 + ["anderes thema hier"] * 6})
    lab = np.array([0] * 6 + [1] * 6)
    alt = config.BEGRIFFE_GLEICHSTAND
    config.BEGRIFFE_GLEICHSTAND = "alphabetisch"
    neu, _, _ = still(s1.compute_topic_keywords, df, lab, 4)
    config.BEGRIFFE_GLEICHSTAND = alt
    bisher, _, _ = still(s1.compute_topic_keywords, df, lab, 4)
    einzeln = [w for w, _ in neu[0][0]]
    ok(einzeln == sorted(einzeln) and len({round(g, 12) for _, g in neu[0][0]}) == 1, f"V7 gleiche Gewichte: nach dem Alphabet ({einzeln})")
    from sklearn.feature_extraction.text import TfidfVectorizer
    v = TfidfVectorizer(max_features=10000, min_df=3, max_df=0.85, ngram_range=(1, 2), stop_words="english", sublinear_tf=True).fit(df["text_clean"])
    zeile = v.transform([" ".join(df["text_clean"][:6])]).toarray().flatten()
    ok([w for w, _ in bisher[0][0]] == [v.get_feature_names_out()[j] for j in zeile.argsort()[-4:][::-1]], "V7 ohne Schalter: Reihenfolge des berichteten Laufs")


def teil_v8():
    import config
    for n in ("gensim", "gensim.corpora", "gensim.corpora.dictionary", "gensim.models"):
        sys.modules.setdefault(n, types.ModuleType(n))
    for modul, name in (("gensim.corpora.dictionary", "Dictionary"), ("gensim.models", "CoherenceModel")):
        if not hasattr(sys.modules[modul], name):
            setattr(sys.modules[modul], name, object)
    import step03c_topic_quality as q
    texte = ["the qubit of the gate and the error of the code"] * 5 + ["the photon of the chip and the laser of the fibre"] * 5
    lab = [0] * 5 + [1] * 5
    alt = config.TOPIC_GUETE_STOPPWOERTER
    config.TOPIC_GUETE_STOPPWOERTER = "english"
    neu = q.extract_topic_words_ctfidf(texte, lab, 4)
    config.TOPIC_GUETE_STOPPWOERTER = alt
    bisher = q.extract_topic_words_ctfidf(texte, lab, 4)
    ok(alt is None and neu == {0: ["code", "error", "gate", "qubit"], 1: ["chip", "fibre", "laser", "photon"]}, f"V8 ohne Fuellwoerter: {neu}")
    ok("the" in bisher[0] and "the" in bisher[1], f"V8 ohne Schalter: Fuellwoerter wie im berichteten Lauf ({bisher[0]})")


def main():
    with tempfile.TemporaryDirectory(prefix="t1_aufbereitung_") as t:
        w = Path(t)
        teil_v1_v4(w)
        teil_v5()
        teil_v6(w)
        teil_v7()
        teil_v8()
    fehler = [t for b, t in ERGEBNIS if not b]
    print(f"T1 Aufbereitung und Begriffe: {len(ERGEBNIS)} Pruefungen, {len(fehler)} Fehler")
    sys.exit(1 if fehler else 0)


if __name__ == "__main__":
    main()
