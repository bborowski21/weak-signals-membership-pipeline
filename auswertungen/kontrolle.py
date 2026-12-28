#!/usr/bin/env python3
# kontrolle.py: Kontrollrechnung K-20261222 gegen den Hauptlauf (Vorabfestlegung, Abschnitt 3). PIC ohne die Publikationen, die
# auch im Korpus fuer Quantum Computing stehen. Berichtet werden Zahl der Topics, Anteil ohne Topic, Anteile der Konfigurationen und
# die Uebereinstimmung der Zuordnung der verbleibenden Publikationen mit dem Hauptlauf. Vergleichsmassstab fuer die Uebereinstimmung:
# die Laeufe des Hauptlaufs mit anderen Startwerten (sensitivity_seeds.csv).
# Liest je Publikation nur Kennung und Topic, vorher ein Eintrag im Zugriffsprotokoll. Gibt nur Zahlen aus. Braucht nur pandas.
#   python3 -I -B kontrolle.py <V2.7> --lauf K-20261222 --haupt <Ordner PIC> --kontrolle <Ordner> --anderes <Ordner Quantum> --aus <.json>
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd

K = ["m_ws", "m_ec", "m_trend", "m_latent"]
NAME = {"m_ws": "Weak Signal", "m_ec": "Emergent", "m_trend": "Trend", "m_latent": "Complement"}
JACCARD = 0.75                                    # wie config.SENSITIVITAET_JACCARD_MIN


def ari(a, b):
    """Adjusted Rand Index wie sklearn.metrics.adjusted_rand_score."""
    a, b = np.unique(a, return_inverse=True)[1], np.unique(b, return_inverse=True)[1]
    n = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(n, (a, b), 1)
    z = lambda x: float((x * (x - 1) / 2).sum())  # noqa: E731
    s, sa, sb, g = z(n), z(n.sum(axis=1)), z(n.sum(axis=0)), len(a) * (len(a) - 1) / 2
    e, m = sa * sb / g, (sa + sb) / 2
    return 1.0 if m == e else (s - e) / (m - e)


def abgleich(a, b):
    """Uebereinstimmung zweier Zuordnungen derselben Publikationen (-1: ohne Topic), Groessen wie step05_sensitivity.wiederfinden;
    dazu je Topic aus a das Topic aus b mit der groessten Ueberlappung."""
    ta, tb, beide = np.unique(a[a >= 0]), np.unique(b[b >= 0]), (a >= 0) & (b >= 0)
    s = np.zeros((len(ta), len(tb)))
    np.add.at(s, (np.searchsorted(ta, a[beide]), np.searchsorted(tb, b[beide])), 1)
    na = np.array([(a == t).sum() for t in ta], float)[:, None]
    nb = np.array([(b == t).sum() for t in tb], float)[None, :]
    j = s / (na + nb - s)
    g = {"ari": ari(a, b), "ari_assigned": ari(a[beide], b[beide]), "share_assigned_both": float(beide.sum() / (a >= 0).sum()),
         "share_topics_recovered": float((j.max(axis=1) >= JACCARD).mean()), "median_jaccard": float(np.median(j.max(axis=1)))}
    return g, {int(t): (int(tb[k]), float(j[i, k])) for i, (t, k) in enumerate(zip(ta, j.argmax(axis=1)))}


def phase(v27, ordner):
    h = json.loads((v27 / ordner / "felder_lauf_herkunft.json").read_text(encoding="utf-8"))["feld"]
    return [(p["nr"], v27 / ordner / h["variante"] / f"output_phase{p['nr']}") for p in h["phasen"]]


def zuordnung(v27, o, lauf, feld, nr):
    p = o / "topic_assignments.csv"
    e = {"zeit_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "datei": os.path.relpath(p, v27), "groesse": p.stat().st_size,
         "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "zweck": "Kennung und Topic je Publikation (Kontrollrechnung gegen den Hauptlauf)",
         "skript": "Kontrollrechnung_K-20261222/kontrolle.py", "phase": nr, "lauf": lauf, "feld": feld}
    with open(v27 / "output_v26_explorativ" / "zugriffsprotokoll.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(e, ensure_ascii=False) + "\n")
        f.flush()
        os.fsync(f.fileno())
    d = pd.read_csv(p, usecols=["UID", "topic"], dtype={"UID": str})
    assert d["UID"].notna().all() and d["UID"].is_unique, "Kennungen"
    return d.set_index("UID")["topic"]


def zahlen(o, zu):
    t = pd.read_csv(o / "signal_memberships.csv").set_index("topic")
    art = t[K].idxmax(axis=1)
    assert set(t.index) == set(zu[zu >= 0]), "Topics"
    return {"publikationen": len(zu), "topics": len(t), "ohne_topic": float((zu < 0).mean()), "besetzung": {k: int((art == k).sum()) for k in K},
            "anteile": {k: float((art == k).mean()) for k in K}, "margin_median": float(t["margin"].median()), "knapp": float((t["margin"] < .1).mean())}, t, art


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v27")
    for n in ("--lauf", "--haupt", "--kontrolle", "--anderes", "--aus"):
        ap.add_argument(n, required=True)
    x = ap.parse_args()
    v27 = Path(x.v27).resolve()
    ((_, oh),), ((_, ok),) = phase(v27, x.haupt), phase(v27, x.kontrolle)
    H, C = zuordnung(v27, oh, x.lauf, "pic", 1), zuordnung(v27, ok, x.lauf, "pic_ohne_gemeinsame", 1)
    Q = set().union(*[set(zuordnung(v27, o, x.lauf, "quantum", nr).index) for nr, o in phase(v27, x.anderes)])
    weg = set(H.index) - set(C.index)
    # Entfallen ist genau, was in beiden Korpora steht
    assert set(C.index) <= set(H.index) and weg == set(H.index) & Q and not set(C.index) & Q, "Die Kontrollrechnung laesst nicht genau die gemeinsamen Publikationen weg"
    zh, th, ah = zahlen(oh, H)
    zc, tc, ac = zahlen(ok, C)
    rest = H.reindex(C.index)
    g, paare = abgleich(rest.to_numpy(), C.to_numpy())
    anteil_weg = H[H >= 0].groupby(H[H >= 0]).apply(lambda s: float(s.index.isin(weg).mean()))
    gemeinsam = [int(t) for t in anteil_weg.index[anteil_weg >= .5]]
    ohne = [int(t) for t in th.index if t not in paare]               # nach dem Weglassen ohne jede Publikation
    gut = {t: (n, j) for t, (n, j) in paare.items() if j >= JACCARD}
    nenner = len(th)
    s = pd.read_csv(oh / "sensitivity_seeds.csv")
    s = s[s["control"].astype(str) != "yes"]
    bereich = {k: [float(s[k].min()), float(s[k].max())] for k in ("ari", "ari_assigned", "share_assigned_both", "share_topics_recovered", "n_topics")}
    gleich = [t for t, (n, _) in gut.items() if ah[t] == ac[n]]
    klar = [t for t in gut if th.at[t, "margin"] >= .1]
    erg = {"lauf": x.lauf, "hauptlauf": zh, "kontrolle": zc, "entfallen": len(weg), "ohne_topic_hauptlauf_verbleibende": float((rest < 0).mean()),
           "uebereinstimmung": g, "andere_startwerte": bereich, "mindestens_wie_andere_startwerte": {k: bool(g[k] >= bereich[k][0]) for k in ("ari", "ari_assigned", "share_assigned_both", "share_topics_recovered")},
           "topics_hauptlauf": nenner, "topics_wiedergefunden": len(gut), "gemeinsame_topics": {t: {"publikationen": int((H == t).sum()), "verbleibend": int((rest == t).sum()),
                                                                                               "wiedergefunden": t in gut} for t in gemeinsam},
           "topics_ohne_verbleibende_publikation": ohne, "wiedergefunden_gleiche_konfiguration": len(gleich),
           "klare_wiedergefunden": len(klar), "klare_gleiche_konfiguration": sum(t in gleich for t in klar),
           "weak_signals_hauptlauf": int((ah == "m_ws").sum()), "weak_signals_wiedergefunden": sum(ah[t] == "m_ws" for t in gut),
           "weak_signals_bleiben": sum(ah[t] == "m_ws" for t in gleich),
           "zugehoerigkeiten_rho": {k: float(pd.Series([th.at[t, k] for t in gut]).rank().corr(pd.Series([tc.at[n, k] for n, _ in gut.values()]).rank())) for k in K},
           "nicht_wiedergefunden": [{"topic": int(t), "art": ah[t], "margin": round(float(th.at[t, "margin"]), 3), "publikationen": int((H == t).sum()), "verbleibend": int((rest == t).sum()),
                                     "beste_ueberlappung": round(paare[t][1], 3) if t in paare else 0.0} for t in th.index if t not in gut]}
    Path(x.aus).parent.mkdir(parents=True, exist_ok=True)
    Path(x.aus).write_text(json.dumps(erg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    p = lambda w, n=1: f"{100 * w:.{n}f} %".replace(".", ",")  # noqa: E731
    z = lambda w: f"{w:.2f}".replace(".", ",")  # noqa: E731
    print(f"entfallen: {len(weg)} Publikationen, genau die gemeinsamen")
    for n, w in (("Hauptlauf", zh), ("Kontrolle", zc)):
        print(f"{n}: {w['publikationen']} Publikationen, {w['topics']} Topics, ohne Topic {p(w['ohne_topic'])}, " + ", ".join(f"{NAME[k]} {w['besetzung'][k]} ({p(w['anteile'][k], 0)})" for k in K) + f", knapp {p(w['knapp'], 0)}")
    for k, n in (("ari", "ARI ueber alle"), ("ari_assigned", "ARI ueber zugeordnete"), ("share_assigned_both", "zugeordnet in beiden"), ("share_topics_recovered", "Topics wiedergefunden")):
        print(f"{n}: {z(g[k])}; andere Startwerte {z(bereich[k][0])} bis {z(bereich[k][1])}")
    print(f"wiedergefundene Topics mit gleicher Konfiguration: {len(gleich)} von {len(gut)}; klare {erg['klare_gleiche_konfiguration']} von {len(klar)}; Weak Signals {erg['weak_signals_bleiben']} von {erg['weak_signals_wiedergefunden']}")
    print("gemeinsame Topics:", erg["gemeinsame_topics"])


if __name__ == "__main__":
    main()
