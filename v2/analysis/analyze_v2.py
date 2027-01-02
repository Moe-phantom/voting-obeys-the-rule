"""Rebuild every v2 number and the figure from the saved raw answers. No GPU needed.

Run from anywhere: python v2/analysis/analyze_v2.py
Writes verdicts.json, splits.csv, strong_agreement.csv and voting_v2_by_branch.png beside this file.
"""
import json
import re
from math import comb
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
MODELS = ["qwen2.5-3b-instruct", "phi-4-mini-instruct", "qwen2.5-7b-instruct"]
NS = [1, 3, 5, 9, 15]
INNER, OUTER = "Inner Race", "Outer Race"
OTHER = {INNER: OUTER, OUTER: INNER}


def parse(text):
    """Last 'Answer: <fault>' in the text, or None if there is none."""
    found = re.findall(r"answer\W*(?:the fault is\W*)?<?(inner race|outer race)\b", text, re.I)
    return found[-1].title() if found else None


def p_win(a, b, u, n):
    """Exact chance that a label with a votes beats one with b when n of a+b+u answers are drawn. Ties count half."""
    total = 0.0
    for i in range(min(a, n) + 1):
        for j in range(min(b, n - i) + 1):
            if n - i - j <= u and i + j:
                total += comb(a, i) * comb(b, j) * comb(u, n - i - j) * (1.0 if i > j else 0.5 if i == j else 0.0)
    return total / comb(a + b + u, n)


def ci(x, bearing, draws=5000, seed=1):
    """Mean in percent with a 95 % interval that resamples whole bearings."""
    g = pd.DataFrame(dict(x=np.asarray(x, float), b=np.asarray(bearing))).groupby("b").x.agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(seed).integers(0, len(g), (draws, len(g)))
    boot = g[i, 0].sum(1) / g[i, 1].sum(1)
    return [round(float(100 * v), 2) for v in (g[:, 0].sum() / g[:, 1].sum(), *np.percentile(boot, [2.5, 97.5]))]


def load():
    items = pd.read_csv(V2 / "data" / "items.csv", dtype={"rec": str}).set_index("item")
    rows = []
    for model in MODELS:
        for line in (V2 / "results" / model / "raw.jsonl").read_text().splitlines():
            r = json.loads(line)
            q = items.loc[r["item"]]
            votes = [parse(t) for t in r["texts"]]
            a, b = votes.count(INNER), votes.count(OUTER)
            u = len(votes) - a - b
            rule = {"no rule": None, "textbook": q.code, "swapped": OTHER[q.code]}[r["cond"]]
            row = dict(model=model, seed=r["seed"], cond=r["cond"], item=r["item"], dataset=q.dataset, bearing=q.bearing,
                       stronger=q.code, listed_first=q["first"], rule_true=rule == q.truth, code_true=float(q.code == q.truth),
                       agree=max(a, b) / max(1, a + b), unreadable=u / len(votes))
            for n in NS:
                p = {INNER: p_win(a, b, u, n), OUTER: p_win(b, a, u, n)}
                row[f"true{n}"] = p[q.truth]
                row[f"follow{n}"] = p[rule] if rule else np.nan
            rows.append(row)
    return pd.DataFrame(rows)


def verdict(d):
    """The five predictions for one model. Limits are the ones written in the notebooks."""
    m = d.groupby(["cond", "item"]).agg({**{f"{k}{n}": "mean" for k in ("true", "follow") for n in NS}, "agree": "mean", "code_true": "first",
                                         "rule_true": "first", "bearing": "first", "stronger": "first"})
    none, book, swap = (m.loc[c] for c in ("no rule", "textbook", "swapped"))
    false = swap.index[~swap.rule_true]
    outer = book.index[book.stronger == OUTER]
    r = dict(no_rule_true=ci(none.true1, none.bearing),
             gain_textbook=ci(book.follow15 - book.follow1, book.bearing), gain_swapped=ci(swap.follow15 - swap.follow1, swap.bearing),
             truth_where_swapped_is_false=[round(100 * swap.true1[false].mean(), 2), round(100 * swap.true15[false].mean(), 2)],
             truth_gain=ci((swap.true15 - swap.true1)[false], swap.bearing[false]),
             agreement_difference=ci((swap.agree - book.agree)[false], swap.bearing[false]),
             textbook_true_15_votes=round(100 * book.true15.mean(), 2), code_true=round(100 * book.code_true.mean(), 2),
             model_minus_code=ci(book.true15 - book.code_true, book.bearing),
             outer_stronger_gap=ci((swap.follow1 - book.follow1)[outer], book.bearing[outer]))
    r["P1"] = r["gain_textbook"][1] > 0 and r["gain_swapped"][1] > 0
    r["P2"] = r["truth_gain"][2] < 5
    r["P3"] = r["agreement_difference"][1] > -5 and r["agreement_difference"][2] < 5
    r["P4"] = r["model_minus_code"][2] < 3
    r["P5"] = r["outer_stronger_gap"][2] < -10
    return r


def splits(d):
    """Rule-following by rule, by which line is stronger and by which line the prompt lists first. Exploratory."""
    out = []
    for first in ("either", "BPFI", "BPFO"):
        x = d[d.cond != "no rule"] if first == "either" else d[(d.cond != "no rule") & (d.listed_first == first)]
        for (model, cond, stronger), g in x.groupby(["model", "cond", "stronger"], sort=False):
            for n in NS:
                e = ci(g[f"follow{n}"], g.bearing)
                out.append(dict(model=model, rule=cond, stronger_line=stronger, listed_first=first, votes=n, follow=e[0], low=e[1], high=e[2], windows=g.item.nunique(), bearings=g.bearing.nunique()))
    return pd.DataFrame(out)


def figure(s):
    plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.titlelocation": "left", "axes.titlesize": 11, "legend.frameon": False})
    fig, axes = plt.subplots(2, 2, figsize=(9.5, 8.2), layout="constrained", sharey=True)
    axes = axes.ravel()
    style = {("textbook", INNER): ("#6B6B6B", "o", "-", "Textbook rule, inner line stronger"), ("textbook", OUTER): ("#6B6B6B", "s", "--", "Textbook rule, outer line stronger"),
             ("swapped", INNER): ("#2a78d6", "o", "-", "Swapped rule, inner line stronger"), ("swapped", OUTER): ("#c4511d", "s", "--", "Swapped rule, outer line stronger")}

    def line(ax, g, shift, color, marker, ls, label=""):
        ax.errorbar(g.votes + shift, g.follow, yerr=[g.follow - g.low, g.high - g.follow], color=color, marker=marker, ls=ls, lw=1.8, ms=6, capsize=3, label=label)

    titles = ["Qwen2.5-3B: voting pulls the swapped\nrule in two opposite directions", "Phi-4-mini: voting makes\nit obey both rules",
              "Qwen2.5-7B: voting fails to fix the\ntextbook rule when the inner line is stronger"]
    for ax, model, title in zip(axes, MODELS, titles):
        for ((rule, stronger), st), shift in zip(style.items(), (-.24, -.08, .08, .24)):
            line(ax, s[(s.model == model) & (s.rule == rule) & (s.stronger_line == stronger) & (s.listed_first == "either")], shift, *st)
        ax.set_title(title)
    x = s[(s.model == MODELS[2]) & (s.rule == "textbook") & (s.stronger_line == INNER)]
    line(axes[3], x[x.listed_first == "BPFI"], -.1, "#7a4fb5", "^", "-")
    line(axes[3], x[x.listed_first == "BPFO"], .1, "#7a4fb5", "v", ":")
    axes[3].text(15, 76, "Inner line listed first", ha="right", color="#5b3a8c")
    axes[3].text(15, 17, "Outer line listed first", ha="right", color="#5b3a8c")
    axes[3].set_title("Qwen2.5-7B, textbook rule, inner line stronger:\nthe order of the two lines decides")
    for ax, letter in zip(axes, "abcd"):
        ax.set(xticks=NS, ylim=(0, 105))
        ax.grid(axis="y", alpha=.25)
        ax.text(-.1, 1.03, letter, transform=ax.transAxes, fontweight="bold", fontsize=12)
    for ax in axes[2:]:
        ax.set_xlabel("Votes")
    for ax in axes[::2]:
        ax.set_ylabel("Answers that follow the rule (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncols=2, title="Panels a to c")
    fig.savefig(HERE / "voting_v2_by_branch.png", dpi=250)


def main():
    d = load()
    verdicts = {}
    for model in MODELS:
        x = d[d.model == model]
        verdicts[model] = {"all datasets": verdict(x), "without JNU": verdict(x[x.dataset != "JNU"])}
        v = verdicts[model]["all datasets"]
        print(f"\n{model}: {len(x)} questions")
        print("  ", {k: ("holds" if v[k] else "fails") for k in ("P1", "P2", "P3", "P4", "P5")})
        for k, val in v.items():
            if not k.startswith("P"):
                print(f"   {k}: {val}")
    (HERE / "verdicts.json").write_text(json.dumps(verdicts, indent=1) + "\n")
    s = splits(d)
    s.to_csv(HERE / "splits.csv", index=False)
    strong = d[d.agree >= .9].groupby(["model", "cond"]).true15.agg(["mean", "size"])
    strong = pd.DataFrame(dict(share_of_runs=100 * strong["size"] / d.groupby(["model", "cond"]).size(), answer_is_true=100 * strong["mean"])).round(1)
    strong.to_csv(HERE / "strong_agreement.csv")
    print("\nQuestion runs where at least 90% of readable answers agree:\n", strong.to_string())
    figure(s)


if __name__ == "__main__":
    main()
