#!/usr/bin/env python3
# wiederkehr_auswertung.py: fasst die weiteren Clusterungen eines Laufs zusammen (C-20261222, C-20270101). Liest nur Ergebnisdateien je Topic und Clusterung (keine Titel,
# Abstracts, Schlagwoerter oder Kennungen) und schreibt
#   wiederkehr_je_topic.csv         je Topic: Konfiguration, Margin, stabil in allen Varianten der Regel, Wiederkehr in 20 Clusterungen, belastbar
#   wiederkehr_zusammenfassung.json je Phase: Spannen ueber die Clusterungen, Lage des Hauptlaufs darin, Wiederkehr nach Konfiguration, Margin und Groesse
# Belastbar (Regel vom 22.12.2026, vor dem Rechnen): Margin ab 0,10, in allen Varianten stabil, in mindestens 16 von 20 Clusterungen
# mit derselben Konfiguration wieder entstanden, kein Fehltreffer der Suche. The number of variants follows from the label rule of the run
# (30 under rule 2.7, 20 under rule 2.8, among them the label of V2.7); it stands in the column varianten.
#   python3 -I -B wiederkehr_auswertung.py <V2.7> --lauf C-20261222 --feld quantum=<Ordner> --feld pic=<Ordner> --fehltreffer <json> --aus <Ordner>
import argparse
import json
from pathlib import Path

import pandas as pd

M = {"m_ws": "Weak Signal", "m_ec": "Emergent", "m_trend": "Trend", "m_latent": "Complement"}


def spanne(x):
    return [round(float(v), 4) for v in (x.min(), x.median(), x.max())]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("v27")
    ap.add_argument("--lauf", required=True)
    ap.add_argument("--feld", action="append", required=True)
    ap.add_argument("--fehltreffer")
    ap.add_argument("--aus", required=True)
    a = ap.parse_args()
    ff = json.loads(Path(a.fehltreffer).read_text(encoding="utf-8")) if a.fehltreffer else {}
    zeilen, erg = [], []
    for x in a.feld:
        feld, ordner = x.split("=", 1)
        R = Path(a.v27) / ordner / "prior"
        for o in sorted((R / "v26" / a.lauf).glob("phase[0-9]*"), key=lambda p: int(p.name[5:])):
            nr = int(o.name[5:])
            je = pd.read_csv(o / "sensitivitaet" / "sensitivity_topic_recurrence.csv").set_index("topic")
            lf = pd.read_csv(o / "sensitivitaet" / "sensitivity_topic_recurrence_runs.csv")
            t = pd.read_csv(R / f"output_phase{nr}" / "signal_memberships.csv").set_index("topic")
            mv = pd.read_csv(R / f"output_phase{nr}" / "multiversum_dominant.csv").set_index("topic")
            art = t[list(M)].idxmax(axis=1)
            assert list(je.index) == list(t.index) == list(mv.index) and (je["configuration"] == art).all(), "andere Topics als im Hauptlauf"
            n, fehl = int(je["n_runs"].iloc[0]), {i for p, i, _ in ff.get(feld, []) if p == nr}
            assert (je["n_runs"] == n).all() and len(lf) == n and fehl <= set(je.index)
            klar, stabil = t["margin"] >= .10, mv.eq(art, axis=0).all(axis=1)
            wieder = je["n_same_configuration"] >= .8 * n
            f = pd.Series(je.index.isin(fehl), index=je.index)
            bel = klar & stabil & wieder & ~f
            for i in je.index:
                zeilen.append({"feld": feld, "phase": nr, "topic": i, "konfiguration": M[art[i]], "margin": round(float(t.at[i, "margin"]), 4), "publikationen": int(je.at[i, "n_publications"]),
                               "klar": int(klar[i]), "varianten": mv.shape[1], "stabil_in_allen_varianten": int(stabil[i]), "clusterungen": n, "wieder_entstanden": int(je.at[i, "n_recovered"]),
                               "davon_gleiche_konfiguration": int(je.at[i, "n_same_configuration"]), "fehltreffer_der_suche": int(f[i]), "belastbar": int(bel[i])})
            anteile = {}
            for c, name in M.items():
                h, s = float((art == c).mean()), spanne(lf[f"share_{c}"])
                anteile[name] = {"hauptlauf": round(h, 4), "clusterungen": s, "im_bereich": bool(lf[f"share_{c}"].min() - 1e-12 <= h <= lf[f"share_{c}"].max() + 1e-12)}
            sh = lf[[f"share_{c}" for c in M]]
            b1 = ((sh >= .1) & (sh.mul(lf["n_topics"], axis=0).round() >= 8)).all(axis=1)
            gleich = lambda w: round(float(je.loc[w, "n_same_configuration"].sum() / je.loc[w, "n_recovered"].sum()), 4) if je.loc[w, "n_recovered"].sum() else None
            ws, rang = art == "m_ws", lambda s: s.rank()
            mittel = {"alle": round(float(je["n_recovered"].mean() / n), 4), "Weak Signals": round(float(je.loc[ws, "n_recovered"].mean() / n), 4),
                      "uebrige Topics": round(float(je.loc[~ws, "n_recovered"].mean() / n), 4), **{f"davon {name}": round(float(je.loc[art == c, "n_recovered"].mean() / n), 4) for c, name in M.items() if c != "m_ws"}}
            erg.append({"feld": feld, "phase": nr, "topics": len(je), "varianten": mv.shape[1], "clusterungen": n, "topics_je_clusterung": spanne(lf["n_topics"]), "wieder_entstanden": spanne(lf["share_topics_recovered"]),
                        "davon_gleiche_konfiguration": spanne(lf["share_recovered_same_configuration"]), "ari": spanne(lf["ari"]), "anteile": anteile, "alle_vier_ab_10_prozent_und_8_topics": int(b1.sum()), "margin_unter_0_10": spanne(lf["share_margin_below_0_10"]),
                        "nie_wieder_entstanden": int((je["n_recovered"] == 0).sum()), "ab_16_wieder_entstanden": int((je["n_recovered"] >= .8 * n).sum()), "ab_16_gleiche_konfiguration": int(wieder.sum()),
                        "klar_und_stabil": int((klar & stabil).sum()), "davon_ab_16_gleiche_konfiguration": int((klar & stabil & wieder).sum()), "belastbar": {name: int((bel & (art == c)).sum()) for c, name in M.items()},
                        "mittlere_wiederkehr": mittel, "gleiche_konfiguration_klare_topics": gleich(klar), "gleiche_konfiguration_knappe_topics": gleich(~klar),
                        "rangkorrelation_groesse_wiederkehr": round(float(rang(je["n_publications"]).corr(rang(je["n_recovered"]))), 2)})
    aus = Path(a.aus)
    aus.mkdir(parents=True, exist_ok=True)
    d = pd.DataFrame(zeilen)
    d.to_csv(aus / "wiederkehr_je_topic.csv", index=False)
    (aus / "wiederkehr_zusammenfassung.json").write_text(json.dumps(erg, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    p = lambda s: " bis ".join(f"{100 * v:.0f}" for v in (s[0], s[2])) + f" ({100 * s[1]:.0f})"
    for e in erg:
        print(f"{e['feld']} {e['phase']}: {e['topics']} Topics, wieder entstanden {p(e['wieder_entstanden'])} %, davon gleiche Konfiguration {p(e['davon_gleiche_konfiguration'])} %, "
              f"nie {e['nie_wieder_entstanden']}, ab 16 {e['ab_16_wieder_entstanden']}, gleich ab 16 {e['ab_16_gleiche_konfiguration']}, klar+stabil {e['klar_und_stabil']} -> {e['davon_ab_16_gleiche_konfiguration']}, belastbar {e['belastbar']}")
        for name, w in e["anteile"].items():
            print(f"    {name}: Hauptlauf {100 * w['hauptlauf']:.1f} %, Clusterungen {p(w['clusterungen'])} %{'' if w['im_bereich'] else '  AUSSERHALB'}")
    for e in erg:
        if e["topics"] >= 100:
            print(f"{e['feld']} {e['phase']}: mittlere Wiederkehr {e['mittlere_wiederkehr']}; alle vier ab 10 % und 8 Topics in {e['alle_vier_ab_10_prozent_und_8_topics']} von {e['clusterungen']}; "
                  f"gleiche Konfiguration klar {e['gleiche_konfiguration_klare_topics']}, knapp {e['gleiche_konfiguration_knappe_topics']}; Groesse {e['rangkorrelation_groesse_wiederkehr']}")
    w = d[(d["konfiguration"] == "Weak Signal") & (d["klar"] == 1) & (d["stabil_in_allen_varianten"] == 1)].sort_values(["feld", "phase", "davon_gleiche_konfiguration"], ascending=[True, True, False])
    print("Klare, stabile Weak Signals (Feld, Phase, Topic: gleiche Konfiguration in x von 20)")
    for (f, ph), g in w.groupby(["feld", "phase"]):
        print(f"  {f} {ph}: " + ", ".join(f"T{r.topic} {r.davon_gleiche_konfiguration}{'*' if r.fehltreffer_der_suche else ''}" for r in g.itertuples()))


if __name__ == "__main__":
    main()
