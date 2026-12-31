# Beyond Accuracy

[![Test evaluation code](https://github.com/Yanxi6/beyond-accuracy/actions/workflows/test.yml/badge.svg)](https://github.com/Yanxi6/beyond-accuracy/actions/workflows/test.yml)

**How much does a higher recall cost in false alarms?** This three-class machine learning project compares weighting, resampling and a probability cutoff on a small, imbalanced public dataset. It uses Python, scikit-learn, imbalanced-learn and XGBoost.

Random Forest had the highest accuracy among six fixed approaches at **74.3%**, yet it missed all **39** examples of the smallest class. Weighted XGBoost detected 9, with 46 false alarms. Accuracy alone tells very little about that class.

![Overall accuracy and class 2 recall for six approaches](results/accuracy-recall.png)

[Read the executed notebook](Beyond_Accuracy.ipynb) · [See the results](results/all_groups/results.csv) · [Inspect the tests](tests/test_project.py)

## Project motivation

This project grew out of my individual university coursework on the UCI Student Performance dataset. In that coursework, the baseline model ignored the smallest alcohol-consumption class entirely (0 of 6 cases in the test split). A later tuned model with a class-2 probability threshold looked promising on validation (macro F1 0.460 to 0.528), but on the fixed 100-row test split — which contained only 6 class-2 cases — it detected just one more minority case (from 2 to 3 out of 6) while doubling false alarms from 6 to 12 and lowering macro F1 from 0.479 to 0.443. Because that final test check changed both the model settings and the decision threshold together, the effect of the cutoff could not be isolated.

I therefore revisited the dataset with an independent evaluation protocol to ask: do class weighting, SMOTENC resampling and decision thresholds actually improve minority-class detection once selection is nested and comparisons use identical probabilities? The 13-attribute grouping (662 groups) and the three alcohol score bands come from my original coursework. Everything else — the nested cross-validation, same-probability outer-fold cutoff comparison, SMOTENC instead of SMOTE on one-hot columns, paired class-stratified bootstrap intervals on the *difference* between rules, sensitivity reruns and tested package structure — is a new analysis I built for this repository. It deliberately does not reuse the coursework's saved data splits or fitted models.

## Run it

The executed notebook contains all project functions and can be read independently. For a command-line run, use Python 3.13 from the project directory. On macOS or Linux, run the following commands.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python run.py
```

The test suite can run without the student data. On its first run the experiment downloads the [public ZIP](https://archive.ics.uci.edu/static/public/320/student+performance.zip) and checks the archive against the original SHA-256 digest. For an offline run, save the same outer ZIP to `data/student-performance.zip` first. The raw archive is excluded from Git. The command overwrites aggregate tables and charts under `results/` and takes about 25 seconds on the reference machine (M-series Mac). The saved outputs were generated with Python 3.13 and the exact pinned versions in `requirements.txt` (including `scipy`); different library versions can change fold-level selections on this small dataset. Use the Jupyter notebook as a standalone alternative to the scripts.

## Study design

The source contains 1,044 subject records from two schools in Portugal. The 13-column matching key in UCI's example script gives 662 groups. It is an approximation to identity. Numeric values are averaged, other non-key fields use the first value in subject order, and subject membership is retained.

The course project defines its own outcome from two ordinal ratings of reported alcohol consumption. The sum of the mean workday and weekend ratings is split into class 0 at or below 4, class 1 above 4 through 7, and class 2 above 7. The input ratings are excluded from predictors. Class counts are 461, 162 and 39. This is a retrospective, aggregate exercise with no established use in individual screening.

1. Make five stratified outer folds after grouping records. Each group is evaluated once.
2. Within each outer training portion, use three inner folds to compare six candidates. Fit scaling, optional SMOTENC and one-hot encoding separately in each training fold. Only the weighted XGBoost arm uses inverse-frequency weights.
3. Choose by inner macro F1, breaking ties by class 2 recall, then lower log loss. The three XGBoost models use identical tree settings. Settings were fixed to isolate the imbalance treatments.
4. For the selected model compare plain argmax with 46 cutoffs on inner predictions. Give class 2 priority at or above the chosen probability. Otherwise retain the most likely class. Prefer argmax on a tie, then the lower middle of the tied tested cutoffs.
5. Refit on each outer training portion. Compare both rules on identical probabilities in the corresponding outer evaluation fold. Aggregate the predictions before calculating the final metrics.

### Pipeline overview

```mermaid
flowchart TD
    A[UCI Student Performance dataset: 1,044 records] --> B[Group by 13-attribute key into 662 groups]
    B --> C[Create 3-class outcome and exclude rating columns]
    C --> D[5-fold stratified outer CV: each group tested once]
    D --> E[Inner 3-fold CV on outer training portion only]
    E --> F[Compare 6 candidates by inner macro F1 and tie-breakers]
    F --> G[Freeze model choice and cutoff from inner predictions]
    G --> H[Refit on outer training data and predict outer test fold]
    H --> I[Aggregate out-of-fold predictions across all groups]
    I --> J[Metrics and confusion matrices]
    I --> K[Paired bootstrap intervals for cutoff-rule differences]
```

Sensitivity analyses — removing the 11 ambiguous merge keys, or removing grades G1–G3 — are separate reruns of the nested cross-validation pipeline on modified inputs, not analyses of the aggregated predictions above.

## Results

| Approach | Accuracy | Macro F1 | Class 2 precision | Class 2 recall | Detected | False alarms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Majority | 69.6% | 0.274 | 0% | 0% | 0 | 0 |
| Logistic regression | 69.8% | 0.402 | 4.5% | 2.6% | 1 | 21 |
| Random Forest | 74.3% | 0.408 | 0% | 0% | 0 | 1 |
| XGBoost | 71.9% | 0.410 | 14.3% | 2.6% | 1 | 6 |
| Weighted XGBoost | 67.2% | 0.472 | 16.4% | 23.1% | 9 | 46 |
| XGBoost with SMOTENC | 67.7% | 0.437 | 14.5% | 20.5% | 8 | 47 |
| Inner selection, argmax | 69.8% | 0.460 | 14.0% | 15.4% | 6 | 37 |
| Inner selection, cutoff allowed | 69.8% | 0.474 | 18.0% | 23.1% | 9 | 41 |

The last two rows evaluate one selection procedure across all five folds. The underlying [model choices vary by fold](results/all_groups/folds.csv). The six fixed candidates give additional descriptive comparisons. Precision is recorded as zero when no example is flagged.

![Confusion matrix comparison for the selected models](results/decisions.png)

**What changed when the cutoff was allowed?** Three more class 2 groups were detected and false alarms increased by four. In two of the five outer folds, inner selection kept plain argmax rather than overriding it. The illustrative cost of five units per missed case and one per false alarm fell from 202 to 191. This assumption ignores errors between classes 0 and 1. Probabilities stayed fixed, so log loss stayed the same.

**How stable is this change?** A paired, class-stratified bootstrap with 2,000 draws gives a macro F1 change of +0.015 with a 95% interval of −0.008 to +0.043. This interval conditions on the fitted predictions and observed class sizes. It excludes retraining and record-linkage uncertainty. A reliable overall gain remains unproven.

**Does grouping matter?** Eleven match keys had more than one record in the same subject. Removing them kept all 39 class 2 groups but changed the fold-level selections. With the cutoff allowed, [detections rose from 10 to 13 and false alarms from 40 to 65](results/without_ambiguous/results.csv); macro F1 fell from 0.482 to 0.455 (change −0.026 relative to argmax, 95% interval −0.053 to +0.002). This reverses the small macro F1 gain seen in the full sample, showing that the cutoff benefit depends on the grouping assumption. The remaining groups retain their outer folds. The inner folds and fitted models can change. This sensitivity check reuses the same source data.

## Code map

| File | Purpose |
| --- | --- |
| [dataset.py](dataset.py) | Download, validate, group and create labels |
| [experiment.py](experiment.py) | Define pipelines and run nested cross-validation |
| [metrics.py](metrics.py) | Check probability inputs, calculate metrics, choose cutoffs and estimate paired uncertainty |
| [plots.py](plots.py) | Draw the two comparison figures |
| [run.py](run.py) | Execute all three experiments and export aggregate results |
| [tests/test_project.py](tests/test_project.py) | Test target boundaries, overlap checks, probability rules, estimators and reported metrics |

## Scope and grade availability

This is a fresh analysis using the public source tables. It does not reconstruct the earlier saved train, validation and test partitions. Earlier coursework explored the same underlying dataset. An independent population would be needed to evaluate generalization beyond these records. The survey is small, the matching key is approximate, and grades may be unavailable in an early prediction setting. Demographic variables may encode group differences. No row-level output, operational intervention or individual scores are published.

The [grade-removal experiment](results/without_grades/results.csv) kept all groups and folds but removed G1, G2 and G3. Under the selected rule, detections rose from 9 to 15 of 39, while false alarms also rose from 41 to 65 (precision moved from 18.0% to 18.8%) and macro F1 stayed close (0.474 vs 0.464). Fixed weighted XGBoost macro F1 also stayed close (0.472 vs 0.476). Removing grades shifts the recall–false-alarm trade-off rather than uniformly reducing detections. Removing the grades alone does not establish that the remaining inputs are available at prediction time.

## Attribution

P. Cortez, [Student Performance](https://doi.org/10.24432/C5TG7T), UCI Machine Learning Repository, 2008. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The coursework adapted the data by grouping subject records and creating three score bands. The repository applies a separate evaluation protocol to those bands.
