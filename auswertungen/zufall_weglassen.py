#!/usr/bin/env python3
# zufall_weglassen.py: Massstab fuer die Kontrollrechnung K-20261222. Wie stark aendern sich die Topics von PIC, wenn statt der 694
# gemeinsamen Publikationen ebenso viele zufaellig gewaehlte fehlen? Je Wiederholung UMAP und HDBSCAN wie im Lauf (Startwert 42) auf den
# gespeicherten Vektoren der verbleibenden Publikationen, danach dieselben vier Groessen wie in kontrolle.py. Probe vorab: Ohne die
# gemeinsamen Publikationen muss dieser Weg der Kontrollrechnung entsprechen.
# Liest Vektoren und Zuordnung des Laufs und die Zuordnung der Kontrollrechnung, vorher je ein Eintrag im Zugriffsprotokoll; schreibt nur Zahlen.
#   python3 -I -B zufall_weglassen.py <V2.7> --lauf C-20261222 --haupt <Ordner PIC> --kontrolle <Ordner> [--n 20] --aus <Ordner>
import argparse
import hashlib
import json
import os
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kontrolle as k  # noqa: E402

GROESSEN = ("ari", "ari_assigned", "share_assigned_both", "share_topics_recovered")
START = 20261222


def einheiten(emb, s5, config):
    import hdbscan
    red = s5.umap_reduktion(emb, config.UMAP_N_NEIGHBORS, s5.STARTWERT_LAUF)
    return hdbscan.HDBSCAN(min_cluster_size=config.HDBSCAN_MIN_CLUSTER_SIZE, min_samples=config.HDBSCAN_MIN_SAMPLES,
                           cluster_selection_method=config.HDBSCAN_CLUSTER_METHOD).fit_predict(red)


def zeile(art, nr, a, b):
    g, _ = k.abgleich(a, b)
    return {"art": art, "nr": nr, **{x: g[x] for x in GROESSEN}, "median_jaccard": g["median_jaccard"], "n_topics": int(len(set(b[b >= 0]))), "ohne_topic": float((b < 0).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v27")
    for n in ("--lauf", "--haupt", "--kontrolle", "--aus"):
        ap.add_argument(n, required=True)
    ap.add_argument("--n", type=int, default=20)
    x = ap.parse_args()
    v27 = Path(x.v27).resolve()
    sys.path.insert(0, str(v27))
    import config
    import step05_sensitivity as s5
    ((_, oh),), ((_, ok),) = k.phase(v27, x.haupt), k.phase(v27, x.kontrolle)
    p = oh / "model_results.pkl"
    e = {"zeit_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datei": os.path.relpath(p, v27), "groesse": p.stat().st_size,
         "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "zweck": "Vektoren und Zuordnung des Laufs (zufaellig weggelassene Publikationen)",
         "skript": "Wiederkehr_C-20261222/zufall_weglassen.py", "phase": 1, "lauf": x.lauf, "feld": "pic"}
    with open(v27 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    with open(p, "rb") as f:
        m = pickle.load(f)
    a, emb = np.asarray(m["labels"]), np.asarray(m["embeddings_sbert"])
    del m
    H, C = k.zuordnung(v27, oh, x.lauf, "pic", 1), k.zuordnung(v27, ok, x.lauf, "pic_ohne_gemeinsame", 1)
    assert np.array_equal(H.to_numpy(), a), "Vektoren und Zuordnung in anderer Folge"
    da = H.index.isin(C.index)
    weg, n = int((~da).sum()), len(a)
    kon = C.reindex(H.index[da]).to_numpy()
    print(f"{n} Publikationen, weggelassen werden jeweils {weg}", flush=True)
    # Probe: derselbe Weg ohne die gemeinsamen Publikationen
    b = einheiten(emb[da], s5, config)
    probe = {"gleich": bool(np.array_equal(b, kon)), "ari_zur_kontrollrechnung": k.ari(b, kon), "topics": int(len(set(b[b >= 0]))), "topics_kontrollrechnung": int(len(set(kon[kon >= 0])))}
    print("Probe ohne die gemeinsamen:", probe, flush=True)
    Z = [zeile("kontrolle", 0, a[da], kon), zeile("probe", 0, a[da], b)]
    for r in range(1, x.n + 1):
        bleibt = np.ones(n, bool)
        bleibt[np.random.default_rng(START + r).choice(n, size=weg, replace=False)] = False
        Z.append(zeile("zufall", r, a[bleibt], einheiten(emb[bleibt], s5, config)))
        print(f"  {r:2d}: {Z[-1]['n_topics']} Topics, ARI {Z[-1]['ari']:.3f}, wieder entstanden {100 * Z[-1]['share_topics_recovered']:.0f} %", flush=True)
    d = pd.DataFrame(Z)
    aus = Path(x.aus)
    aus.mkdir(parents=True, exist_ok=True)
    d.to_csv(aus / "zufall_weglassen.csv", index=False)
    z, c = d[d["art"] == "zufall"], d.iloc[0]
    erg = {"lauf": x.lauf, "weggelassen": weg, "wiederholungen": int(len(z)), "probe": probe,
           "groessen": {g: {"kontrolle": float(c[g]), "zufall_min": float(z[g].min()), "zufall_median": float(z[g].median()), "zufall_max": float(z[g].max()),
                            "im_bereich": bool(z[g].min() <= c[g] <= z[g].max()), "zufall_hoechstens_so_hoch": int((z[g] <= c[g]).sum())} for g in GROESSEN + ("n_topics", "ohne_topic")}}
    (aus / "zufall_weglassen.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    for g, w in erg["groessen"].items():
        print(f"{g}: Kontrollrechnung {w['kontrolle']:.3f}; zufaellig weggelassen {w['zufall_min']:.3f} bis {w['zufall_max']:.3f} (Median {w['zufall_median']:.3f}); {w['zufall_hoechstens_so_hoch']} von {len(z)} hoechstens so hoch")


if __name__ == "__main__":
    main()
