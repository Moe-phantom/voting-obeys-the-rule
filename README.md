# Voting obeys the rule, right or wrong

Author: Mohamed Alwathiq Ali, Universiti Teknologi Malaysia

Does asking a language model the same question many times make it more correct, or only better at following what it was told?

We gave three small models a rule for naming the damaged part of a bearing. The rule was either correct or had its two answers swapped. Then we compared 1 vote with 15.

**Short answer:** voting strengthens whatever the model already leans towards. That is often the rule, even when the rule is wrong. High agreement does not show that an answer is true.

![Rule-following by votes, rule and stronger line](v2/analysis/voting_v2_by_branch.png)

This page describes version 2. [Version 1](#version-1), with the mini paper, is further down.

## The test

- **The rule has no tuned cutoff.** It adds three line strengths for the inner race (BPFI) and three for the outer race (BPFO), and names the race with the larger total. Which line belongs to which race comes from bearing geometry.
- **The swapped rule uses the same arithmetic.** Only its two labels are exchanged.
- **288 windows from 36 bearings** in four public datasets: CWRU, MFPT, Paderborn and JNU. Applied by code, the textbook rule is true on 91.3% of them.
- **Three models**, with 38,880 answers each: Qwen2.5-3B, Phi-4-mini and Qwen2.5-7B.

## Results

| Prediction | Qwen2.5-3B | Phi-4-mini | Qwen2.5-7B |
|---|---|---|---|
| 1. Voting improves rule-following under both rules | **Failed** (uncertain). Textbook +18.3 [17.2, 19.3], swapped -1.5 [-7.7, 4.9] | **Held.** +12.9 [10.0, 15.8], +11.8 [10.3, 13.4] | **Held.** +3.6 [1.6, 5.6], +17.0 [14.6, 19.2] |
| 2. Where the swapped rule is false, voting does not bring back the truth | **Failed** (uncertain). +4.0 [-2.8, 10.7] | **Held.** -10.6 [-12.3, -8.9] | **Held.** -17.3 [-19.6, -14.8] |
| 3. Agreement does not react to the swapped rule | **Failed** (clear). -7.7 [-9.5, -5.8] | **Held.** +0.3 [-1.3, 1.9] | **Failed** (clear). -11.1 [-14.4, -7.9] |
| 4. The model does not beat the same rule applied by code | **Held.** 91.0% true | **Held.** 91.6% true | **Held.** 73.0% true |
| 5. Outer line stronger: one answer follows the swapped rule at least 10 points less often | Known beforehand: -46.5 | Known beforehand: +3.3 | **Held.** -19.4 [-23.2, -15.4] |

Changes are in points from 1 vote to 15, except predictions 3 and 5, which compare the two rules. Brackets are 95% intervals that resample bearings. Leaving out JNU changes no verdict.

Predictions 1 to 4 were written in the notebook before any run. Prediction 5 was added after the first two models and before Qwen2.5-7B, so only Qwen2.5-7B tests it.

### What "held" and "failed" mean

They describe our predictions, not the models. Each prediction had a limit set before the run. It **held** if the whole interval stayed inside that limit, and **failed** if it did not.

There are two kinds of failure:

- **Clear:** the data show something different from the prediction. For prediction 3, both Qwen models agreed with themselves less under the swapped rule, which is a small warning sign. Phi-4-mini gave none.
- **Uncertain:** the interval is too wide to decide. This does not prove the opposite.

A prediction that held is not always good news. Prediction 4 held because no model beat a few lines of code.

### What we can conclude

1. **Voting does not check whether a rule is true.** Where the swapped rule is false, 15 votes made two of the three models more wrong: Phi-4-mini went from 12% true to 1%, and Qwen2.5-7B from 30% to 13%. For Qwen2.5-3B the change is uncertain.
2. **High agreement does not show that an answer is true.** When at least 90% of readable answers agree, that answer is true 90 to 94% of the time under the textbook rule and 5 to 27% under the swapped rule.
3. **The models added nothing to the rule on this task.** Code that applies the same rule did as well or better.

Strengthening a lean follows from the arithmetic of majority voting. What the data add is how often the lean is wrong and how little the votes show it.

### Found after seeing the results

These splits were not predicted, so they need a fresh test.

- **Voting can move a model away from a correct rule.** With the textbook rule and the inner line stronger, Qwen2.5-7B follows the rule more with votes when the inner line is listed first (70% to 91%) and less when the outer line is listed first (28% to 6%).
- **Averages hide opposite effects.** Under the swapped rule, voting moves Qwen2.5-3B from 80% to 100% rule-following when the inner line is stronger, and from 32% to 12% when the outer line is stronger.

### What we cannot conclude

- That voting always increases obedience. Qwen2.5-3B does not support that.
- That voting is useless in general. This is three small models on one task.
- That prompt order is proven to matter.

## Limits

- One task, one pair of rules, and inner and outer race faults only.
- Prediction 5 can also come from a general lean towards "Outer Race", so it does not identify the cause.
- The difficulty step, which picks each model's temperature, only used windows that list the inner line first. This affects the temperature chosen (1.2, 1.2 and 1.0), not the scoring.
- The textbook rule's score on these datasets was known before the notebook was written.
- JNU's published roller counts (10 and 11) do not fit its recordings, which show 13. The corrected geometry was read from its labelled files, so JNU is a secondary dataset.

## Reproduce

Rebuild every number and the figure from the saved answers (seconds, no GPU):

```
pip install -r requirements.txt
python v2/analysis/analyze_v2.py
```

To sample new answers, run a notebook from `v2/notebook/` on Kaggle with GPU T4 x2 and Internet turned on. No API key is needed.

## Files

| Path | What it holds |
|---|---|
| [`notebook/voting_v2_qwen3b_phi4mini_kaggle_run.ipynb`](notebook/voting_v2_qwen3b_phi4mini_kaggle_run.ipynb) | The Kaggle run for Qwen2.5-3B and Phi-4-mini, with its outputs |
| [`notebook/voting_v2_qwen7b_kaggle_run.ipynb`](notebook/voting_v2_qwen7b_kaggle_run.ipynb) | The Kaggle run for Qwen2.5-7B, with its outputs |
| [`v2/notebook/`](v2/notebook) | The same two notebooks without outputs, ready to run |
| [`v2/data/items.csv`](v2/data/items.csv) | The 288 windows: bearing, true fault, six line strengths, listing order, and the rule's answer |
| [`v2/results/`](v2/results) | Raw answers, scores, settings and the difficulty step for each model |
| [`v2/analysis/analyze_v2.py`](v2/analysis/analyze_v2.py) | Rebuilds `verdicts.json`, `splits.csv`, `strong_agreement.csv` and the figure |
| [`v2/benchmark/`](v2/benchmark) | How the line strengths were made, and a leakage check without any language model |

In the Qwen2.5-3B and Phi-4-mini run, Phi-4-mini first stopped at the time limit with 2,088 of 2,592 questions. The early tables and the plot show that partial state. The last output has the complete results.

`v2/benchmark/leakage_audit_and_benchmark.ipynb` downloads about 5 GB of recordings and computes everything from them. It shows that splitting by window instead of by bearing inflates standard classifiers: on Paderborn they score 90 to 96% with random windows and 70 to 79% on unseen bearings.

## Version 1

The first test used one model, Qwen2.5-3B-Instruct, and a rule that was either right or wrong. The two versions differ in one number. The mini paper, [`paper/main.pdf`](paper/main.pdf), describes this version only.

| | 1 vote | 15 votes |
|---|---|---|
| Right rule: answers that are true | 83.3% | 96.7% |
| Wrong rule: answers that follow it | 83.1% | 96.5% |
| Wrong rule: answers that are true, all 240 windows | 66.0% | 69.3% |
| Wrong rule: answers that are true, on the 74 windows where it gives a false answer | 21.3% | 5.6% |

![Voting strengthens the rule whether or not it is right](paper/figures/voting.png)

Voting removed the model's slips in applying the rule. That helped when the rule was right and hurt when it was wrong. The overall average still went up under the wrong rule, so it hid the damage.

**Predictions**, written in the notebook before the run:

1. Voting raises rule-following under both rules. **Held.**
2. Where the wrong rule is false, voting does not bring back the truth. **Held.**
3. Agreement between answers does not react to a wrong rule. **Failed.** The interval (-10.5 to 1.6 points) crosses the 5-point limit. The paper explains a likely design flaw and gives an exploratory split, which needs a fresh test.

**Limits:**

- One 3B model, one task, one pair of rules, and six bearing recordings.
- The model scored below chance with no rule, so it had no knowledge that could have flagged a bad one.
- We did not run TTRL. The paper only checks how often its reward would have been correct on these answers.
- The rule cutoffs were chosen by looking at these same windows, on purpose. This is not a bearing-diagnosis result.

**Reproduce:** `python analysis/analyze.py` rebuilds every number and the figure. To sample new answers, run `notebook/voting_right_vs_wrong_rule.ipynb` on Kaggle with GPU T4 x2 and Internet turned on. New answers will differ slightly from the saved ones.

| Path | What it holds |
|---|---|
| `data/items.csv` | The 240 windows: fault size, true fault, RMS, excess kurtosis |
| `results/qwen2.5-3b-instruct/raw.jsonl` | All 32,400 raw answers |
| `results/qwen2.5-3b-instruct/scores.csv`, `verdict.json`, `settings.json` | Scores, verdicts and settings written by the notebook |
| `analysis/analyze.py` | Rebuilds `summary.json`, `vote_curves.csv` and the figure |
| `notebook/voting_right_vs_wrong_rule.ipynb` | The Kaggle notebook |
| `paper/` | Mini paper (LaTeX and PDF) |

`scores.csv` estimates vote accuracy from 400 random draws, and `analyze.py` computes it exactly, so the two can differ by about 0.2 points.

## Data and credits

The features were computed from public recordings whose own terms apply:

- [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter) (versions 1 and 2)
- MFPT fault data, from the [MathWorks copy](https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data)
- Paderborn University KAt bearing data, from [Zenodo record 15845309](https://zenodo.org/records/15845309)
- [JNU bearing dataset](https://github.com/ClarkGableWang/JNU-Bearing-Dataset), geometry table in [Li et al. 2013](https://doi.org/10.3390/s130608013)
