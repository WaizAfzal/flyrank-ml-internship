# Forecasting drops in search impressions

For a content team with more pages than it can review, this capstone asks which pages warrant a closer look. It builds a ranked page queue from search history and tests whether the ranking model can flag a subsequent drop. Each flagged page still needs an editor to check seasonality, migrations and changes in search demand.

**Measured result.** On the bundled FlyRank snapshot, 2,056 of 3,127 held-out pages lost more than 20% of their impressions in the following 30 days. The random forest achieved F1 **0.780**. A baseline that always chose the most common training label achieved **0.793**. This experiment provides no evidence of an F1 improvement. The original 90-day warehouse forecast has no corrected real-data score in this release.

## Run the measured example

From the repository root, create a Python 3.12 virtual environment and activate it. The example uses the existing starter CSV and runs locally without an account.

```sh
python -m venv .venv
# Windows PowerShell
.venv\Scripts\Activate.ps1
# macOS or Linux
# source .venv/bin/activate

python -m pip install -r work/requirements-capstone.txt
python -m unittest discover -s work -p test_capstone_eval.py -v
python work/capstone_eval.py
```

The last command prints aggregate results. To save a private review queue, add `--queue work/review_queue.csv`. The destination must be new. Each row contains the page and client keys for lookup, a model score and a review flag. Scores order the queue. A score of 0.8 has no verified interpretation as an 80% chance of decline.

The [executed capstone notebook](work/notebooks/capstone.ipynb) runs the same functions and displays aggregate results. To run it interactively, install JupyterLab in the same environment and launch `python -m jupyterlab work/notebooks/capstone.ipynb`.

## How the implementation works

1. **Build a forecast row.** On the starter snapshot, pandas selects three inputs available at the forecast date: impressions, clicks and sessions in the preceding 30 days. A page is eligible if it had positive impressions during that period. The label is true if the subsequent 30-day total is strictly below 80% of the previous total. A drop of exactly 20% is negative.
2. **Hold out clients.** A fixed SHA-256 rule assigns every page for a client to the same split. The model never receives IDs, outcome-period activity or columns derived from the outcome. One hundred trees, a maximum depth of eight and random seed 42 reproduce the original forest specification.
3. **Compare decisions.** A training-majority baseline and the forest classify the same held-out pages. The forest also scores those pages for retrospective human review. The evaluator exports the queue only when requested.
4. **Audit the evidence.** The [evaluator](work/capstone_eval.py), [regression tests](work/test_capstone_eval.py) and [measured aggregate results](work/outputs/capstone_starter_metrics.json) are the capstone deliverables. The shared [reference scripts](scripts/) implement FlyRank’s separate feature-preparation, scoring, model-training and reporting exercises.

## What the starter run measured

The source has 30,000 pages across 32 clients. Requiring positive previous impressions left 26,612 pages across 31 clients. The split assigned 23,485 pages from 24 clients to training and 3,127 pages from seven clients to evaluation. Decline prevalence was 60.49% in training and 65.75% in evaluation.

| Held-out metric | Training-majority baseline | Random forest |
| --- | ---: | ---: |
| Accuracy | 65.75% | 65.59% |
| Precision for decline | 65.75% | 67.28% |
| Recall for decline | 100.00% | 92.80% |
| F1 for decline | 0.7934 | 0.7800 |

The forest spared 143 stable pages a review but missed 148 declining pages that the baseline flagged. These counts refer to a single snapshot and one client split. Training and test clients share the calendar window. This run measures transfer across clients and leaves future-calendar performance open.

## Reproduce the 90-day evaluation with authorized daily data

The original capstone used DuckDB to aggregate daily warehouse Parquet by client and page. Its baseline recomputed the target from the outcome-period ratio, its activity count included outcome dates, and its exported queue scored the training set. The earlier scores and claims of lift should be retired.

The corrected daily path uses local authorized Parquet with `report_date`, `client_hash_id`, `content_hash_id` and `gsc_impressions`. Use a full set of partitions covering both windows. The example below needs data from **October 4, 2025 through June 30, 2026**, inclusive.

```sh
python work/capstone_eval.py --daily-parquet "/local/authorized/facts/month=*/*.parquet" --train-cutoff 2026-01-01 --test-cutoff 2026-04-01
```

DuckDB sums the early and recent 45-day halves of the 90 days ending at each cutoff. The label compares the next 90 days with those 90 days of history. Only eligible pages with 90 observed history days, positive historical impressions and 90 observed outcome days enter scoring. The report counts eligible pages lost to incomplete follow-up. An observed zero counts as zero. A missing day is unknown. Duplicate client/page/date records fail validation.

Training labels must have matured by the later forecast date. The later test uses held-out clients. The daily path has passed end-to-end tests on generated daily facts. A corrected warehouse estimate requires authorized daily records. Sparse histories and missing follow-up can select an unrepresentative cohort. Neither experiment establishes the effect of refreshing a page.

## Data and attribution

FlyRank supplied the internship framework and data. The repository license covers code. Keep authorized warehouse releases and real page-level review exports private. The existing starter slice has its own data-use rules. [FlyRank](https://flyrank.ai) · [Code license](LICENSE) · [Data-use rules](DATA_USE.md) · [Data dictionary](docs/data-dictionary.md)
