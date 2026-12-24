# Heart disease classification with a random forest

How much better can a model do than always guessing the most common label? I revisited my machine learning coursework to answer that question with a separate test set and a repeatable training run.

On 184 held-out rows, the random forest got **166 labels right**. Always guessing the most common training label got 102 right.

![ROC curve on the test set and permutation importance for the eleven features](results/evaluation.png)

## What the model got right and wrong

| Metric | Result |
| --- | ---: |
| Majority baseline accuracy | 55.43% |
| Random forest accuracy | 90.22% |
| Test ROC AUC | 0.9333 |
| Mean validation ROC AUC for the selected settings | 0.9323 |

| Actual label | Predicted 0 | Predicted 1 |
| --- | ---: | ---: |
| 0 | 71 | 11 |
| 1 | 7 | 95 |

The model missed 7 of the 102 positive examples and flagged 11 of the 82 negative examples. These numbers come from one split of the [included CSV](data/heart.csv). This is a coursework experiment with no external clinical validation. It should never be used for diagnosis.

## Run it locally

I used Python 3.12. Start with a clean environment.

```sh
git clone https://github.com/doganerkartum/ML-project2025.git
cd ML-project2025
python -m venv .venv
```

Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS and Linux. Then run

```sh
python -m pip install -r requirements.txt
python heart_disease_model.py
python -m unittest -v
```

The script writes [metrics.json](results/metrics.json) and [evaluation.png](results/evaluation.png) without opening a plot window. To try another split and keep the original results, run `python heart_disease_model.py --seed 7 --output results/seed-7`.

## How the experiment works

1. Split the 918 rows into 734 training and 184 test examples with seed 42. Stratification keeps the label proportions similar.
2. Fit a one-hot encoder inside each training fold. Unseen categories at prediction time are ignored.
3. Compare 12 random forest configurations using five-fold cross-validation on the training data. The best mean ROC AUC came from 100 trees, no depth cap and a minimum split size of five.
4. Refit on the training rows and evaluate on the reserved test set. Shuffle each input column ten times to see how much the score drops.

Shuffling `ST_Slope` had the biggest effect on this model's ranking. That tells us which input the model relied on most in this run. It doesn't establish a cause.

## About the data

The [original coursework report](docs/original-report.docx) describes a Kaggle heart disease dataset. The exact upstream version isn't recorded, so the numbers here refer to the checked-in file. The script keeps numeric zeros as supplied, including those in `Cholesterol`. Investigating how those values were recorded would be a useful follow-up.

The original report documents the earlier experiment. The split, encoding and scoring procedure above explain why today's results differ.
