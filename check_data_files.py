#!/usr/bin/env python3
"""check_data_files.py

Recomputes the dimension scores, the four memberships and the margin of every topic from its indicator values and
compares them with the data files.

    python3 check_data_files.py              check the files in the folder of this script
    python3 check_data_files.py FOLDER       check the files in FOLDER
    python3 check_data_files.py --variants   also recompute the variants of the memberships and print the share of
                                             topics that keep their dominant configuration (in per cent)

Needs Python 3.8 or later and no further packages. The script reads topic_indicators.csv, topic_dimension_scores.csv
and topic_memberships.csv and writes nothing. Its exit status is 0 if all values agree within 0.0001 and all dominant
configurations are the same, otherwise 1.

The calculation, separately for every phase:
  1. An indicator is used if the standard deviation of its values exceeds 0.01.
  2. Every indicator used is standardised to a mean of zero and a standard deviation of one (dividing by the number of
     topics, not by that number minus one). The score of a dimension is the mean of its standardised indicators. IP3
     belongs to no dimension.
  3. Each of the five scores is standardised again: the median is subtracted and the result divided by half the
     interquartile range (quartiles by linear interpolation). The values of DS1, IP1 and IP2 are standardised in the
     same way.
  4. Let core be the mean of the standardised scores of PE, DS and DI, let IP be the standardised score of impact
     potential, and let s(x) = 1 / (1 + exp(-k * x)). Then
         m_ws       = s(core)
         m_trend    = s(-core + lambda * IP)
         m_emergent = s(mean of the standardised DS1, IP1 and IP2)
         m_settled  = s(-(3 * core + IP) / 4)
     with k = 1 and lambda = 0.5.
  5. The dominant configuration is the one with the highest membership. The margin is the difference between the
     highest and the second-highest membership.

Twelve of the eighteen indicators therefore decide the dominant configuration. Epistemic openness (EO1 to EO5) has a
score like the other dimensions but enters no membership, and neither does IP3. An earlier version used all eighteen:
openness as a fourth part of the core, IP3 in impact potential and in m_emergent, 4 * core and 5 in m_settled. It is
one of the variants; with LABEL = "2.7" below, it is the main calculation.

To try other settings, import the function memberships() and call it with other values of k, lam, weights or omit.
"""
import argparse
import csv
import math
import sys
from pathlib import Path

TOLERANCE = 0.0001
DIMENSIONS = {
    "epistemic_openness": ["EO1", "EO2", "EO3", "EO4", "EO5"],
    "low_perceptibility": ["PE1", "PE2", "PE3"],
    "early_developmental_stage": ["DS1", "DS2", "DS3"],
    "low_diffusion": ["DI1", "DI2", "DI3", "DI4"],
    "impact_potential": [],                                       # set by the label, see below
}
# What decides the dominant configuration: the dimensions of the core, the indicators of impact potential and those of Emergent
THREE, FOUR = ["low_perceptibility", "early_developmental_stage", "low_diffusion"], list(DIMENSIONS)[:4]
LABELS = {"2.8": {"core": THREE, "impact": ["IP1", "IP2"], "emergent": ["DS1", "IP1", "IP2"]},
          "2.7": {"core": FOUR, "impact": ["IP1", "IP2", "IP3"], "emergent": ["DS1", "IP1", "IP2", "IP3"]}}
LABEL = "2.8"
INDICATORS = [i for group in DIMENSIONS.values() for i in group] + ["IP1", "IP2", "IP3"]
CONFIGURATIONS = {"m_ws": "Weak Signal", "m_trend": "Trend", "m_emergent": "Emergent", "m_settled": "Settled"}


# ---------------------------------------------------------------- calculation
def quantile(values, q):
    """Quantile with linear interpolation between neighbouring values."""
    v = sorted(values)
    position = (len(v) - 1) * q
    low = math.floor(position)
    high = min(low + 1, len(v) - 1)
    return v[low] + (v[high] - v[low]) * (position - low)


def standardise(values):
    """Mean zero, standard deviation one (n in the denominator)."""
    mean = math.fsum(values) / len(values)
    sd = math.sqrt(math.fsum((x - mean) ** 2 for x in values) / len(values))
    return [(x - mean) / (sd if sd > 0 else 1.0) for x in values]


def standardise_robustly(values):
    """Median zero, divided by half the interquartile range."""
    median = quantile(values, 0.5)
    half = max((quantile(values, 0.75) - quantile(values, 0.25)) / 2.0, 1e-9)
    return [(x - median) / half for x in values]


def indicators_used(values):
    """Indicators whose values vary: standard deviation (n - 1 in the denominator) above 0.01."""
    used = []
    for i in INDICATORS:
        v = values[i]
        mean = math.fsum(v) / len(v)
        if math.sqrt(math.fsum((x - mean) ** 2 for x in v) / (len(v) - 1)) > 0.01:
            used.append(i)
    return used


def memberships(values, k=1.0, lam=0.5, weights=None, omit=(), used=None, label=None, offsetting=True):
    """values: {indicator: list of values, one per topic}. Returns one dictionary per topic with the five dimension
    scores, the four memberships, the margin and the dominant configuration.

    label: one of LABELS, or a dictionary like its entries. With offsetting=False, s is applied to every component and
    the memberships are the (weighted) geometric means of the results, so that a strong feature can hardly offset a
    weak one; IP then has the weight lambda in m_trend, and the weights are divided by their sum."""
    label = LABELS[LABEL] if label is None else label if isinstance(label, dict) else LABELS[label]
    used = indicators_used(values) if used is None else used
    w = {i: 1.0 if weights is None else float(weights[i]) for i in INDICATORS}
    n = len(values[INDICATORS[0]])

    def weighted_mean(columns):
        total = sum(w[i] for i in columns)
        return [math.fsum(w[i] * columns[i][t] for i in columns) / total for t in range(n)]

    scores = {}
    for dimension, group in {**DIMENSIONS, "impact_potential": label["impact"]}.items():
        columns = {i: standardise(values[i]) for i in group if i in used and i not in omit}
        scores[dimension] = weighted_mean(columns) if columns else [0.0] * n
    z = {d: standardise_robustly(v) for d, v in scores.items()}
    single = {i: standardise_robustly(values[i]) for i in label["emergent"] if i not in omit}
    emergent, size = weighted_mean(single), len(label["core"])

    def s(x):
        return 1.0 / (1.0 + math.exp(-k * x))

    def log_s(x):
        return -(max(0.0, -k * x) + math.log1p(math.exp(-abs(k * x))))

    result = []
    for t in range(n):
        parts, impact = [z[d][t] for d in label["core"]], z["impact_potential"][t]
        core = math.fsum(parts) / size
        if offsetting:
            m = {"m_ws": s(core), "m_trend": s(-core + lam * impact), "m_emergent": s(emergent[t]),
                 "m_settled": s(-(size * core + impact) / (size + 1))}
        else:
            high, low = math.fsum(log_s(x) for x in parts) / size, math.fsum(log_s(-x) for x in parts) / size
            m = {"m_ws": math.exp(high), "m_trend": math.exp((low + lam * log_s(impact)) / (1 + lam)),
                 "m_emergent": math.exp(math.fsum(w[i] * log_s(single[i][t]) for i in single) / sum(w[i] for i in single)),
                 "m_settled": math.exp((size * low + log_s(-impact)) / (size + 1))}
        first, second = sorted(m.values(), reverse=True)[:2]
        row = {d: scores[d][t] for d in DIMENSIONS}
        row.update(m, margin=first - second, configuration=CONFIGURATIONS[max(m, key=m.get)])
        result.append(row)
    return result


def adjusted_for_size(values, publications):
    """Every indicator except PE1 replaced by its residuals from a linear regression on the logarithm of topic size."""
    x = [math.log(p) for p in publications]
    mean_x = math.fsum(x) / len(x)
    sxx = math.fsum((a - mean_x) ** 2 for a in x)
    result = {}
    for i, y in values.items():
        mean_y = math.fsum(y) / len(y)
        slope = 0.0 if i == "PE1" else math.fsum((a - mean_x) * (b - mean_y) for a, b in zip(x, y)) / sxx
        result[i] = list(y) if i == "PE1" else [b - mean_y - slope * (a - mean_x) for a, b in zip(x, y)]
    return result


def variants(values, publications):
    """The variants of the memberships as (name, results per topic): 20 for the label of the paper, 30 for LABEL = "2.7"."""
    used = indicators_used(values)                     # determined once, for all variants
    adjusted = adjusted_for_size(values, publications)
    new, old = LABELS["2.8"], LABELS["2.7"]
    if LABEL == "2.7":
        for k in (0.5, 1.0, 2.0):
            for lam in (0.3, 0.5, 0.7):
                yield f"k = {k:g}, lambda = {lam:g}", memberships(values, k=k, lam=lam, used=used)
        for i in INDICATORS:
            yield f"without {i}", memberships(values, omit=(i,), used=used)
        yield "twelve indicators", memberships(values, omit=("PE2", "DI1", "DI2", "DS1", "DS2", "EO3"), used=used)
        yield "openness from EO1 to EO3", memberships(values, omit=("EO4", "EO5"), used=used)
        yield "adjusted for topic size", memberships(adjusted, used=used)
        return
    for lam in (0.3, 0.7):
        yield f"lambda = {lam:g}", memberships(values, lam=lam, used=used)
    for i in [i for d in new["core"] for i in DIMENSIONS[d]] + new["impact"]:
        yield f"without {i}", memberships(values, omit=(i,), used=used)
    yield "seven indicators", memberships(values, omit=("PE2", "DI1", "DI2", "DS1", "DS2"), used=used)
    yield "adjusted for topic size", memberships(adjusted, used=used)
    yield "with openness", memberships(values, used=used, label={**new, "core": old["core"]})
    yield "with IP3", memberships(values, used=used, label={**old, "core": new["core"]})
    yield "all eighteen indicators", memberships(values, used=used, label=old)
    yield "without offsetting", memberships(values, used=used, offsetting=False)


# ---------------------------------------------------------------- files
def read(path):
    """{(phase, topic): row} in the order of the file."""
    with open(path, encoding="utf-8", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = (int(row["phase"]), int(row["topic"]))
            if key in rows:
                sys.exit(f"{path.name}: topic {key[1]} of phase {key[0]} appears twice")
            rows[key] = row
    return rows


def margin_class(margin):
    return "<0.05" if margin < 0.05 else "0.05-0.10" if margin < 0.10 else ">=0.10"


def main():
    parser = argparse.ArgumentParser(description="Compares the data files with a new calculation from the indicator values.")
    parser.add_argument("folder", nargs="?", default=Path(__file__).resolve().parent, type=Path)
    parser.add_argument("--variants", action="store_true", help="also recompute the variants of the memberships")
    a = parser.parse_args()
    ind, dim, mem = (read(a.folder / f"topic_{name}.csv") for name in ("indicators", "dimension_scores", "memberships"))
    if not set(ind) == set(dim) == set(mem):
        sys.exit("The three files do not list the same topics")
    phases = sorted({phase for phase, _ in ind})
    problems, table = 0, {}
    for phase in phases:
        topics = [key for key in ind if key[0] == phase]
        values = {i: [float(ind[key][i]) for key in topics] for i in INDICATORS}
        largest, same = 0.0, 0
        results = memberships(values)
        for key, new in zip(topics, results):
            old = [(dim[key], list(DIMENSIONS) + ["margin"]), (mem[key], list(CONFIGURATIONS) + ["margin"])]
            difference = max(abs(new[name] - float(row[name])) for row, names in old for name in names)
            largest = max(largest, difference)
            in_class = any(margin_class(new["margin"] + e) == dim[key]["margin_class"] == mem[key]["margin_class"]
                           for e in (0.0, -TOLERANCE, TOLERANCE))
            equal = dim[key]["configuration"] == mem[key]["configuration"] == new["configuration"]
            same += equal
            if difference >= TOLERANCE or not equal or not in_class:
                problems += 1
                print(f"  phase {phase}, topic {key[1]}: difference {difference:.6f}, configuration "
                      f"{mem[key]['configuration']} in the files, {new['configuration']} recomputed")
        not_used = [i for i in INDICATORS if i not in indicators_used(values)]
        print(f"phase {phase} ({ind[topics[0]]['period']}): {len(topics)} topics, largest difference {largest:.6f}, "
              f"same dominant configuration for {same}" + (f"; not used: {', '.join(not_used)}" if not_used else ""))
        if a.variants:
            for name, rows in variants(values, [float(ind[key]["publications"]) for key in topics]):
                kept = sum(x["configuration"] == y["configuration"] for x, y in zip(rows, results))
                table.setdefault(name, []).append(100 * kept / len(topics))
    if a.variants:
        print("\nShare of topics with the same dominant configuration as in the files (per cent)")
        print("variant".ljust(28) + "".join(f"phase {p}".rjust(10) for p in phases))
        for name, shares in table.items():
            print(name.ljust(28) + "".join(f"{x:.1f}".rjust(10) for x in shares))
    print(f"\n{len(ind)} topics checked, " + ("all values agree." if not problems else f"{problems} of them do not agree."))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
