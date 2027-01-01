# Version 2: held-out bearings, four datasets, three models

Author: Mohamed Alwathiq Ali, Universiti Teknologi Malaysia

Version 1 found that majority voting makes a model follow its rule more closely, whether the rule is right or wrong. It used one 3B model, six recordings, and cutoffs chosen by looking at the test windows. Version 2 removes those limits.

- **No cutoff.** The rule adds three line strengths for the inner race (BPFI) and three for the outer race (BPFO), and names the race with the larger total. Which line belongs to which race comes from bearing geometry.
- **Same arithmetic for both rules.** The swapped rule is the textbook rule with its two labels exchanged.
- **288 windows from 36 bearings** in CWRU, MFPT, Paderborn and JNU. Applied by code, the textbook rule is true on 91.3% of them.
- **Three models**, 38,880 answers each: Qwen2.5-3B, Phi-4-mini and Qwen2.5-7B.

## Results

![Rule-following by votes, rule and stronger line](analysis/voting_v2_by_branch.png)

Changes are in points from 1 vote to 15, except predictions 3 and 5, which compare the two rules. Brackets are 95% intervals that resample bearings.

| Prediction | Qwen2.5-3B | Phi-4-mini | Qwen2.5-7B |
|---|---|---|---|
| 1. Voting improves rule-following under both rules | **Failed.** Textbook +18.3 [17.2, 19.3], swapped -1.5 [-7.7, 4.9] | **Held.** +12.9 [10.0, 15.8], +11.8 [10.3, 13.4] | **Held.** +3.6 [1.6, 5.6], +17.0 [14.6, 19.2] |
| 2. Where the swapped rule is false, voting does not bring back the truth | **Failed**, too uncertain. +4.0 [-2.8, 10.7] | **Held.** -10.6 [-12.3, -8.9] | **Held.** -17.3 [-19.6, -14.8] |
| 3. Agreement does not react to the swapped rule | **Failed.** -7.7 [-9.5, -5.8] | **Held.** +0.3 [-1.3, 1.9] | **Failed.** -11.1 [-14.4, -7.9] |
| 4. The model does not beat the same rule applied by code | **Held.** 91.0% true | **Held.** 91.6% true | **Held.** 73.0% true |
| 5. Outer line stronger: one answer follows the swapped rule at least 10 points less often | Known beforehand: -46.5 | Known beforehand: +3.3 | **Held.** -19.4 [-23.2, -15.4] |

Predictions 1 to 4 were written in the notebook before any run. Prediction 5 was added after the first two models and before Qwen2.5-7B, so only Qwen2.5-7B tests it. Leaving out JNU changes no verdict.

### Exploratory, found after seeing the results

- **Voting can move a model away from a correct rule.** With the textbook rule and the inner line stronger, Qwen2.5-7B follows the rule more with votes when the inner line is listed first (70% to 91%) and less when the outer line is listed first (28% to 6%).
- **Averages hide opposite effects.** Under the swapped rule, voting moves Qwen2.5-3B from 80% to 100% rule-following when the inner line is stronger, and from 32% to 12% when the outer line is stronger.
- **Strong agreement is as good as the instruction.** When at least 90% of readable answers agree, that answer is true 90 to 94% of the time under the textbook rule and 5 to 27% under the swapped rule.

Voting strengthens whatever a model already leans towards: the rule, a habit, or the order of the prompt. That follows from the arithmetic of majority voting. What the data add is how often the lean is wrong and how little the votes show it.

## Limits

- Three small models, one task, one pair of rules, and inner and outer race faults only.
- The order effect and the other splits were not predicted. They need a fresh test with both orders of every window.
- Prediction 5 can also come from a general lean towards "Outer Race", so it does not identify the cause.
- The difficulty step, which picks each model's temperature, only used windows that list the inner line first. This affects the temperature chosen (1.2, 1.2 and 1.0), not the scoring.
- The textbook rule's score on these datasets was known before the notebook was written.
- JNU's published roller counts (10 and 11) do not fit its recordings, which show 13. The corrected geometry was read from its labelled files, so JNU is a secondary dataset.

## Reproduce

Rebuild every number and the figure from the saved answers (seconds, no GPU), from the top folder:

```
pip install -r requirements.txt
python v2/analysis/analyze_v2.py
```

To sample new answers, run a notebook from `v2/notebook/` on Kaggle with GPU T4 x2 and Internet turned on. No API key is needed.

## Files

| Path | What it holds |
|---|---|
| `data/items.csv` | The 288 windows: bearing, true fault, six line strengths, listing order, and the rule's answer |
| `results/<model>/` | Raw answers, scores, settings and the difficulty step for each model |
| `analysis/analyze_v2.py` | Rebuilds `verdicts.json`, `splits.csv`, `strong_agreement.csv` and the figure |
| `notebook/voting_v2_heldout_bearings.ipynb` | Kaggle notebook for all three models |
| `notebook/voting_v2_qwen7b.ipynb` | The same test for Qwen2.5-7B alone, with prediction 5 |
| `benchmark/` | How the line strengths were made, and a leakage check without any language model |

`benchmark/leakage_audit_and_benchmark.ipynb` downloads about 5 GB of recordings and computes everything from them. `bearing_bench.py` holds the features and `bench_features.csv` the 2,298 windows. It shows that splitting by window instead of by bearing inflates standard classifiers: on Paderborn they score 90 to 96% with random windows and 70 to 79% on unseen bearings.

## Data and credits

Features were computed from recordings whose own terms apply:

- [Case Western Reserve University Bearing Data Center](https://engineering.case.edu/bearingdatacenter)
- MFPT fault data, from the [MathWorks copy](https://github.com/mathworks/RollingElementBearingFaultDiagnosis-Data)
- Paderborn University KAt bearing data, from [Zenodo record 15845309](https://zenodo.org/records/15845309)
- [JNU bearing dataset](https://github.com/ClarkGableWang/JNU-Bearing-Dataset), geometry table in [Li et al. 2013](https://doi.org/10.3390/s130608013)
