# NeuraOne Digit Review

How many predictions would a human need to inspect to find most errors in handwritten digits? Open **output/NeuraOne-Digit-Review.html** in a browser and adjust the score threshold. You can use the dashboard offline without installing Python.

## Rebuild in Windows PowerShell

Clone the repository or extract the ZIP archive. From the project folder with Python 3.12 installed, run the following commands.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
.\.venv\Scripts\python.exe -m unittest -v
Start-Process .\output\NeuraOne-Digit-Review.html
```

On Linux or macOS use python3.12 -m venv .venv and .venv/bin/python in place of the Windows interpreter. Only package installation requires internet. Each run recreates raw and output files. Edit sample.json to change the seed, fraction or review threshold. Keep a copy of earlier results when comparing runs.

## Inputs and pipeline

The input comes from E. Alpaydin and C. Kaynak, [Optical Recognition of Handwritten Digits](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits), UCI Machine Learning Repository, [DOI 10.24432/C50P49](https://doi.org/10.24432/C50P49). The study uses the 1,797-row scikit-learn load_digits subset. The underlying dataset is attributed to its creators under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The files in this demo use a new ID column, separate labels and a new split.

[Preview 20 rows](sample/digits-20.csv) with the digit label and 64 pixels. The full dataset comes from scikit-learn at runtime. Git ignores the full raw and cleaned tables.

The Python script reads sample.json and converts the bundled dataset into two files. The pixel table comes from a CSV and a local mock HTTP endpoint supplies the label JSON. Both originate in the same dataset. The endpoint deliberately adds spaces around the labels to demonstrate cleaning. It listens only on the loopback address during import and closes afterwards. Pandas strips the spaces, parses numbers and checks one-to-one joins. NumPy checks pixel values against integers from 0 to 16. Missing pairs and duplicate IDs stop the run. The cleaned result is in output/cleaned.csv.

## Model evaluation

Logistic regression is a small linear classifier with a score for each digit. It uses the 64 pixels and excludes ID and label. The split is stratified by label, with seed 42, 1,347 training samples and 450 held out. StandardScaler is fitted inside the training pipeline. The majority classifier uses the same training and test samples.

| Measure | Result |
| --- | --- |
| Majority baseline | 10.22% accuracy |
| Logistic regression | 440 of 450 correct, 97.78% accuracy |
| Macro F1 | 0.9776 |
| Score below 0.80 | 40 flagged, including 7 errors |
| Score at least 0.80 | 410 unflagged, including 3 errors |

The confusion matrix in output/metrics.json and the dashboard uses actual digits as rows. The two most commonly confused digits were 1 and 8. Three actual eights were classified as ones and two actual ones were classified as eights. The ten mistakes make per-digit estimates uncertain. Sample-based splitting may put one writer in both sets. The scores are uncalibrated. A threshold explored on these results needs independent validation, especially for new writers or phone photos.

## SQL and dashboard

queries.sql runs three queries in SQLite. The output folder contains predictions.csv, routes.csv, digits.csv and substitutions.csv. The program compares SQL counts with pandas totals and independently checks per-digit sample counts. At 0.80 a reviewer would inspect 8.89% of cases and see 70% of mistakes. Flagging a case does not itself fix the prediction. The dashboard slider recalculates the routing counts, while the chart and confusion matrix always describe the full test set.

## Practice and disclosure

This is an AI-assisted starter project. ChatGPT generated the code, tests, dashboard and documentation and ran the evaluation. It has not been entered in a hackathon or submitted as personal work. For an original extension, compare another classifier on the same training partition, select a review threshold using only training-side validation and use a fresh set for the final comparison. Explain what you implemented and what you used AI for.

The examples exercise Python, Pandas, Machine Learning, Model Evaluation, Statistics, Data Visualisation and SQL for Analytics. Each skill has its own check and proof review. Confirm the event rules and project eligibility before using any work. The offline report does not connect to HackIndia.
