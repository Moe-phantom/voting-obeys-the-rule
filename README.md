# Voting obeys the rule, right or wrong

Does asking a language model the same question many times make it more correct, or only better at following what it was told?

We gave Qwen2.5-3B-Instruct a rule that was either right or wrong. The two versions differ in one number. Then we compared 1 vote with 15.


| | 1 vote | 15 votes |
|---|---|---|
| Right rule: answers that are true | 83.3% | 96.7% |
| Wrong rule: answers that follow it | 83.1% | 96.5% |
| Wrong rule: answers that are true, all 240 windows | 66.0% | 69.3% |
| Wrong rule: answers that are true, on the 74 windows where it gives a false answer | 21.3% | 5.6% |

![Voting strengthens the rule whether or not it is right](paper/figures/voting.png)

Voting removed the model's slips in applying the rule. That helped when the rule was right and hurt when it was wrong. The overall average still went up under the wrong rule, so it hid the damage.

The mini paper is in [`paper/main.pdf`](paper/main.pdf).

**Version 2** repeats the test on held-out bearings from four datasets with three models and no tuned cutoffs. The result is less simple: voting strengthens whatever a model already leans towards, which is not always the rule. See [`v2/`](v2/README.md). Everything below describes version 1.

## Predictions

These were written in the notebook before the run.

1. Voting raises rule-following under both rules. **Held.**
2. Where the wrong rule is false, voting does not bring back the truth. **Held.**
3. Agreement between answers does not react to a wrong rule. **Failed.** The interval (-10.5 to 1.6 points) crosses the 5-point limit. The paper explains a likely design flaw and gives an exploratory split, which needs a fresh test.

## Limits

- One 3B model, one task, one pair of rules, and six bearing recordings.
- The model scored below chance with no rule, so it had no knowledge that could have flagged a bad one.
- We did not run TTRL. The paper only checks how often its reward would have been correct on these answers.
- The rule cutoffs were chosen by looking at these same windows, on purpose. This is not a bearing-diagnosis result.

## Reproduce

Rebuild every number and the figure from the saved answers (seconds, no GPU):

```
pip install -r requirements.txt
python analysis/analyze.py
```

To sample new answers, run `notebook/voting_right_vs_wrong_rule.ipynb` on Kaggle with GPU T4 x2 and Internet turned on. No API key is needed. New answers will differ slightly from the saved ones.

## Files

| Path | What it holds |
|---|---|
| `data/items.csv` | The 240 windows: fault size, true fault, RMS, excess kurtosis |
| `results/qwen2.5-3b-instruct/raw.jsonl` | All 32,400 raw answers |
| `results/qwen2.5-3b-instruct/scores.csv`, `verdict.json`, `settings.json` | Scores, verdicts and settings written by the notebook |
| `analysis/analyze.py` | Rebuilds `summary.json`, `vote_curves.csv` and the figure |
| `notebook/` | The Kaggle notebook |
| `paper/` | Mini paper (LaTeX and PDF) |

`scores.csv` estimates vote accuracy from 400 random draws, and `analyze.py` computes it exactly, so the two can differ by about 0.2 points.

## Data and credits

The two features per window were computed from the [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter) recordings, whose own terms apply. 
