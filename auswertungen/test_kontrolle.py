# Prueft kontrolle.py an erfundenen Zuordnungen: gegen sklearn und die Funktionen der Pipeline, dazu die Abbrueche.
import json, os, subprocess, sys, tempfile
from pathlib import Path
import numpy as np, pandas as pd
hier, repo = Path(__file__).resolve().parent, sys.argv[1]
sys.path[:0] = [str(hier), repo] + sys.argv[2:3]          # drittes Argument: Ordner mit Platzhaltern fuer die Sprachmodelle
import kontrolle
from sklearn.metrics import adjusted_rand_score
import step05_sensitivity as s5
n = 0; F = []
def ok(name, ist, soll=True):
    global n; n += 1
    if ist != soll: F.append(f"{name}: ist {ist!r}, soll {soll!r}")
rng = np.random.default_rng(3)
for k in range(30):
    a, b = rng.integers(-1, 12, 400), rng.integers(-1, 9, 400)
    b = np.where(rng.random(400) < .8, np.where(a >= 9, -1, a), b)
    g, paare = kontrolle.abgleich(a, b); w = s5.wiederfinden(a, b, False)
    ok("ARI", abs(g["ari"] - adjusted_rand_score(a, b)) < 1e-12)
    ok("wie wiederfinden", all(abs(g[x] - w[x]) < 1e-12 for x in ("ari_assigned", "share_assigned_both", "share_topics_recovered", "median_jaccard")))
def baue(w, lecks=0):
    """Hauptlauf mit 5 Topics, Kontrolle ohne 40 gemeinsame Publikationen; Topic 4 besteht fast nur aus gemeinsamen."""
    w = Path(w); (w / "output_v26_explorativ").mkdir(parents=True)
    H = pd.Series(np.repeat([0, 1, 2, 3, 4, -1], [60, 50, 40, 30, 30, 90]), index=[f"W:{i}" for i in range(300)])
    weg = [f"W:{i}" for i in list(range(0, 5)) + list(range(184, 209)) + list(range(290, 300))]
    C = H.drop(weg); C[C == 4] = -1; C[C == 3] = 7; C.iloc[:3] = -1
    if lecks: C = pd.concat([C, pd.Series([0], index=["W:1"])])
    q = [f"Q:{i}" for i in range(20)] + weg
    def feld(name, phasen):
        o = w / name; o.mkdir()
        (o / "felder_lauf_herkunft.json").write_text(json.dumps({"feld": {"variante": "prior", "phasen": [{"nr": i + 1, "jahre": [1, 2]} for i in range(len(phasen))]}}))
        for i, (z, art) in enumerate(phasen):
            d = o / "prior" / f"output_phase{i+1}"; d.mkdir(parents=True)
            pd.DataFrame({"Title": "GEHEIM", "UID": z.index, "topic": z.values}).sample(frac=1, random_state=1).to_csv(d / "topic_assignments.csv", index=False)
            pd.DataFrame([{"topic": t, **{k: (.8 if k == a else .5 - .01 * j) for j, k in enumerate(kontrolle.K)}, "margin": m} for t, (a, m) in art.items()]).to_csv(d / "signal_memberships.csv", index=False)
            pd.DataFrame({"seed": [0, 1, 42], "ari": [.6, .7, 1], "n_topics": [5, 6, 5], "control": ["no", "no", "yes"], "share_assigned_both": [.9, .95, 1], "ari_assigned": [.9, .95, 1], "share_topics_recovered": [.7, .8, 1]}).to_csv(d / "sensitivity_seeds.csv", index=False)
    feld("h", [(H, {0: ("m_ws", .2), 1: ("m_ec", .05), 2: ("m_trend", .3), 3: ("m_latent", .2), 4: ("m_ws", .02)})])
    feld("k", [(C, {0: ("m_ws", .2), 1: ("m_trend", .05), 2: ("m_trend", .3), 7: ("m_latent", .2)})])
    feld("q", [(pd.Series(0, index=q[:30]), {0: ("m_ws", .2)}), (pd.Series(-1, index=q[30:]).where(lambda s: s.index != q[30], 1), {1: ("m_ws", .2)})])
    return w, len(weg)
def rufe(w):
    return subprocess.run([sys.executable, "-I", "-B", str(hier / "kontrolle.py"), str(w), "--lauf", "K-20261222", "--haupt", "h", "--kontrolle", "k", "--anderes", "q", "--aus", str(w / "aus/k.json")], capture_output=True, text=True)
with tempfile.TemporaryDirectory() as t:
    w, weg = baue(Path(t) / "a"); r = rufe(w); print(r.stdout, r.stderr[-600:])
    ok("Rueckgabe", r.returncode, 0); e = json.loads((w / "aus/k.json").read_text())
    ok("entfallen", e["entfallen"], weg); ok("Zahl", (e["hauptlauf"]["topics"], e["kontrolle"]["topics"], e["kontrolle"]["publikationen"]), (5, 4, 300 - weg))
    ok("ohne Topic", (round(e["hauptlauf"]["ohne_topic"], 4), round(e["ohne_topic_hauptlauf_verbleibende"], 4)), (.3, round(80 / 260, 4)))
    ok("gemeinsames Topic", e["gemeinsame_topics"], {"4": {"publikationen": 30, "verbleibend": 5, "wiedergefunden": False}})
    ok("wiedergefunden", (e["topics_wiedergefunden"], e["uebereinstimmung"]["share_topics_recovered"], [x["topic"] for x in e["nicht_wiedergefunden"]]), (4, .8, [4]))
    ok("Konfiguration", (e["wiedergefunden_gleiche_konfiguration"], e["klare_wiedergefunden"], e["klare_gleiche_konfiguration"], e["weak_signals_hauptlauf"], e["weak_signals_wiedergefunden"], e["weak_signals_bleiben"]), (3, 3, 3, 2, 1, 1))
    ok("Startwerte ohne die Kontrolle", e["andere_startwerte"]["ari"], [.6, .7]); ok("Protokoll", len((w / "output_v26_explorativ/zugriffsprotokoll.jsonl").read_text().splitlines()), 4)
    ok("keine Inhalte", "GEHEIM" in r.stdout + (w / "aus/k.json").read_text() + (w / "output_v26_explorativ/zugriffsprotokoll.jsonl").read_text() or "W:" in r.stdout + (w / "aus/k.json").read_text(), False)
    w, _ = baue(Path(t) / "b", lecks=1); r = rufe(w)
    ok("gemeinsame Publikation uebrig: Abbruch", (r.returncode != 0, "nicht genau die gemeinsamen" in r.stderr, (w / "aus/k.json").exists()), (True, True, False))
print(f"kontrolle.py: {n} Pruefungen, {len(F)} Fehler"); [print("  FEHLER", x) for x in F]; sys.exit(bool(F))
