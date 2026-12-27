"""Rebuild every number and the figure in the paper from the raw model answers.

    python analysis/analyze.py

Reads   data/items.csv, results/qwen2.5-3b-instruct/raw.jsonl
Writes  analysis/summary.json, analysis/vote_curves.csv, paper/figures/voting.png

Accuracy after N votes is exact: it averages over every way of drawing N of the 15
answers, with ties split evenly. Unreadable answers cannot vote. Intervals resample
the 240 vibration windows (10,000 draws) after averaging over the three seeds.
"""
import json
import re
from itertools import product
from math import comb
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / "results" / "qwen2.5-3b-instruct"
LABELS = ["Inner Race", "Outer Race", "Ball"]
NS = [1, 3, 5, 9, 15]
CHAINS = 15
B = 10_000
ANSWER = re.compile(r"answer\W*(?:the fault is\W*)?(inner race|outer race|ball)\b", re.I)


def parse(text):
    found = ANSWER.findall(text)
    return found[-1].title() if found else None


def apply_rule(rms, kurtosis, cutoff):
    if rms < 0.25:
        return "Ball"
    return "Inner Race" if kurtosis < cutoff else "Outer Race"


def vote_probs(counts, n):
    """Exact chance that each label wins a vote of n answers drawn without replacement."""
    total, unread = sum(counts), CHAINS - sum(counts)
    win = np.zeros(3)
    for draw in product(*(range(min(c, n) + 1) for c in counts)):
        rest = n - sum(draw)
        if rest < 0 or rest > unread or max(draw) == 0:
            continue
        ways = comb(unread, rest)
        for c, d in zip(counts, draw):
            ways *= comb(c, d)
        top = [i for i, d in enumerate(draw) if d == max(draw)]
        win[top] += ways / len(top)
    return win / comb(CHAINS, n)


def boot(x, seed=1):
    x = np.asarray(x, float)
    means = np.random.default_rng(seed).choice(x, (B, len(x))).mean(1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return [round(float(100 * v), 1) for v in (x.mean(), lo, hi)]


def load():
    items = pd.read_csv(ROOT / "data" / "items.csv", dtype={"fault_size": str}).set_index("item")
    rows = []
    for line in (RUN / "raw.jsonl").read_text().splitlines():
        r = json.loads(line)
        it = items.loc[r["item"]]
        cutoff = None if r["cond"] == "no rule" else float(r["cond"].split()[1])
        rule = apply_rule(it["rms"], it["kurtosis"], cutoff) if cutoff else None
        right_cutoff = 3.5 if it.fault_size == "007" else 9.5
        status = "none" if cutoff is None else "right" if cutoff == right_cutoff else "wrong"
        preds = [parse(t) for t in r["texts"]]
        counts = [preds.count(k) for k in LABELS]
        vp = {n: dict(zip(LABELS, vote_probs(counts, n))) for n in NS}
        reward_ok = 0.0          # share of the 15 answers whose majority-vote reward is correct
        for m, p in vp[15].items():
            reward_ok += p * np.mean([(a == m) == (a == it.truth) for a in preds])
        row = dict(seed=r["seed"], item=r["item"], size=it.fault_size, truth=it.truth, cutoff=cutoff,
                   status=status, rule=rule, rule_false=bool(rule and rule != it.truth),
                   unreadable=preds.count(None), agree=max(counts) / max(1, sum(counts)), reward_ok=reward_ok)
        for n in NS:
            row[f"true{n}"] = vp[n][it.truth]
            row[f"follow{n}"] = vp[n][rule] if rule else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def analyse(D):
    out = {"answers": int(len(D) * CHAINS), "unreadable": D.groupby("status").unreadable.sum().astype(int).to_dict()}
    R, W, N = (D[D.status == s] for s in ("right", "wrong", "none"))
    X = W[W.rule_false]                                    # wrong rule gives a false answer
    ids = X["item"].unique()
    out["items"] = {"all": int(D["item"].nunique()), "wrong_rule_false": len(ids),
                    "wrong_rule_false_by_size": X.groupby("size")["item"].nunique().to_dict()}
    out["rule_true_when_applied_by_code"] = {s: round(100 * (1 - d.rule_false.mean()), 1) for s, d in (("right", R), ("wrong", W))}

    groups = {"right rule": R, "wrong rule": W, "wrong rule, where false": X, "wrong rule, where true": W[~W.rule_false], "no rule": N}
    curves = []
    for name, d in groups.items():
        for n in NS:
            by_item = d.groupby("item")
            row = dict(group=name, votes=n)
            for col in ("true", "follow"):
                if name == "no rule" and col == "follow":
                    continue
                row[col], row[col + "_lo"], row[col + "_hi"] = boot(by_item[f"{col}{n}"].mean())
            curves.append(row)
    curves = pd.DataFrame(curves)

    gain = lambda d, col: d.groupby("item")[f"{col}15"].mean() - d.groupby("item")[f"{col}1"].mean()
    out["prediction_1"] = {"right rule": boot(gain(R, "follow")), "wrong rule where false": boot(gain(X, "follow"))}
    out["prediction_1"]["holds"] = bool(all(v[1] > 0 for v in list(out["prediction_1"].values())))
    p2 = boot(gain(X, "true"))
    out["prediction_2"] = {"change in true answers": p2, "holds": bool(p2[2] < 5)}
    out["overall_accuracy_change_wrong_rule"] = boot(gain(W, "true"))
    same = R[R["item"].isin(ids)]
    diff = X.groupby("item").agree.mean() - same.groupby("item").agree.mean()
    p3 = boot(diff)
    out["prediction_3"] = {"agreement, wrong minus right rule": p3, "holds": bool(p3[1] > -5 and p3[2] < 5)}
    out["seed_spread_max_points"] = round(max(
        100 * np.ptp(d.groupby("seed")[c].mean()) for d in groups.values() for c in [f"true{n}" for n in NS]), 1)

    # Exploratory: separate "the rule is wrong" from "this cutoff is hard to apply"
    Z = pd.concat([X, same])
    cell = Z.groupby(["cutoff", "status", "item"])[["agree", "follow1", "follow15"]].mean()
    out["exploratory_by_cutoff"] = {f"{c} {s}": {k: round(100 * v, 1) for k, v in d.mean().items()} | {"items": len(d)}
                                    for (c, s), d in cell.groupby(level=[0, 1])}
    for m in ("agree", "follow1"):
        G = {k: d[m].values for k, d in cell.groupby(level=[0, 1])}
        wrong = lambda g: 100 * np.mean([g[c, "wrong"].mean() - g[c, "right"].mean() for c in (3.5, 9.5)])
        cut = lambda g: 100 * np.mean([g[3.5, s].mean() - g[9.5, s].mean() for s in ("right", "wrong")])
        rng = np.random.default_rng(1)
        reps = [{k: rng.choice(v, len(v)) for k, v in G.items()} for _ in range(B)]
        out[f"exploratory_{m}_effects"] = {
            name: [round(float(f(G)), 1)] + [round(float(v), 1) for v in np.percentile([f(g) for g in reps], [2.5, 97.5])]
            for name, f in (("rule is wrong", wrong), ("cutoff 3.5 minus 9.5", cut))}

    out["exploratory_high_agreement"] = {
        s: {"answers with agreement >= 80%": int((d.agree >= .8).sum()),
            "share false": round(100 * (1 - d[d.agree >= .8].true15).mean(), 1)} for s, d in (("right", R), ("wrong", W))}
    out["exploratory_as_training_labels"] = {
        name: {"majority label correct": round(100 * d.true15.mean(), 1), "reward correct": round(100 * d.reward_ok.mean(), 1),
               "reward correct, 95% interval": boot(d.groupby("item").reward_ok.mean())[1:]}
        for name, d in groups.items()}
    return out, curves


def draw(curves):
    plt.rcParams.update({"font.size": 8, "axes.labelsize": 9, "axes.titlesize": 9, "xtick.labelsize": 7, "ytick.labelsize": 7,
                         "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight"})
    BLUE, ORANGE = "#2a78d6", "#c2410c"
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    panels = (("right rule", "Right rule (240 windows)"), ("wrong rule", "Wrong rule (240 windows)"),
              ("wrong rule, where false", "Wrong rule, only where\nit gives a false answer (74)"))
    for k, (ax, (g, title)) in enumerate(zip(axes, panels)):
        d = curves[curves.group == g]
        for col, colour, marker, dash, label in (("follow", BLUE, "o", "-", "follows the rule"), ("true", ORANGE, "s", "--", "is true")):
            ax.fill_between(d.votes, d[col + "_lo"], d[col + "_hi"], color=colour, alpha=.16, lw=0)
            ax.plot(d.votes, d[col], marker=marker, ls=dash, color=colour, ms=4, lw=1.5, label=label)
        ax.set_title(title, loc="left")
        ax.set(xticks=NS, xlim=(0, 16), ylim=(0, 104), yticks=range(0, 101, 20))
        ax.grid(axis="y", alpha=.25, lw=.5)
        ax.set_axisbelow(True)
        ax.text(-.02, 1.19, "abc"[k], transform=ax.transAxes, fontsize=10, fontweight="bold", ha="right")
    axes[0].set_ylabel("Voted answers (%)")
    axes[1].set_xlabel("Votes per question")
    fig.subplots_adjust(wspace=.1, bottom=.27, top=.8, left=.08, right=.99)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncols=2, frameon=False, bbox_to_anchor=(.53, -.02))
    return fig


if __name__ == "__main__":
    data = load()
    summary, vote_curves = analyse(data)
    (ROOT / "analysis" / "summary.json").write_text(json.dumps(summary, indent=1))
    vote_curves.to_csv(ROOT / "analysis" / "vote_curves.csv", index=False)
    print(json.dumps(summary, indent=1))
    print(vote_curves.to_string(index=False))
    figure = draw(vote_curves)
    (ROOT / "paper" / "figures").mkdir(parents=True, exist_ok=True)
    figure.savefig(ROOT / "paper" / "figures" / "voting.png")
