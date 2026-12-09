# Assessing multiview effects in MUSDP

Group 5 · Replication and cross-benchmark study

## Start here

From the extracted repository root, run this command with Python 3.12.

~~~sh
python main.py
~~~

Open **build/archive/index.html** in a browser. It contains the three research questions, figures and links to the underlying tables. This default mode uses the saved observations and the Python standard library. It requires no downloads, model fitting or edits to source paths.

The submission tag is **musdp-pipeline-v2**. To obtain that version from the [project repository](https://github.com/ncy5239/MUSDP_Replication) once published, use the following commands.

~~~sh
git clone --branch musdp-pipeline-v2 --depth 1 https://github.com/ncy5239/MUSDP_Replication.git
cd MUSDP_Replication
python main.py
~~~

## Choose a run

| Command | Work performed | Output under build/ |
|---|---|---|
| python main.py | Rebuild tables and figures from archived scores, then check slide values | archive/ |
| python main.py --verify | Also fit two seeds on ActiveMQ 5.0.0 and JRuby 1.1 and compare both MUSDP runners against their respective archives | archive/ and verification/checks.csv |
| python main.py --mode smoke | Run the raw-data pipeline on JRuby 1.1 and EQ with one seed, reduced baselines and one permutation per feature. Exercise all 12 view configurations and check 48 overlapping AEEEM scores. | smoke/ with a timestamp |
| python main.py --mode full | Recompute all releases, all baseline methods, feature importance and all AEEEM configurations, then build the report from the fresh scores | full/ with a timestamp |

The same entry function is available in Python. It returns the path of the generated report.

~~~python
from main import reproduce

report = reproduce()                  # saved observations
# report = reproduce("smoke", verify=True)
# report = reproduce("full")          # expensive, opt in explicitly
~~~

### Environment for fitting models

Use 64-bit CPython 3.12. The tested Windows environment used 3.12.16 and the package versions in [requirements.txt](requirements.txt). In PowerShell, run

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py --mode smoke --verify
~~~

On macOS or Linux, substitute .venv/bin/python for the Windows interpreter path. The standalone historical comparison plots and test suite additionally use matplotlib and pytest respectively. Neither is needed by main.py.

**Full mode is computationally intensive.** Use a suitable machine. It fits 100 seeds per release on the original benchmark, 10 feature-importance rounds with five permutations, and 100 seeds per AEEEM system for ten baselines and twelve MUSDP configurations with two labeling strategies. Fitting is serial with one numerical thread. Each fresh run uses a new directory with intermediate records under raw/. Failures stop the run to avoid presenting an incomplete experiment as complete. There is no automatic resume. Only archive mode, sample replay and smoke mode have been tested end to end.

## Report map

| Research question | Evidence and outputs |
|---|---|
| RQ1 · Can the original results be reproduced? | Original CSV → coverage.csv, release_medians.csv, summary.csv, paired_summary.csv, performance.svg and differences.svg. The four group_*.csv matrices use the separate group experiment. feature_effects.csv gives mean accuracy loss in percentage points for selected features. |
| RQ2 · Does MUSDP generalize to AEEEM? | aeeem_medians.csv includes both labels. rq2.csv compares the v1 five-view, concatenated and churn-only configurations with baselines. wins.csv counts strict paired G-mean wins over SC. |
| RQ3 · What does the view structure add? | rq3.csv reports means of system medians, changes relative to five views and exact two-sided Wilcoxon signed-rank tests. view_effects.csv gives each system's changes. |
| Presentation audit | slide_checks.csv compares saved-data calculations with slides 8, 13, 22 and 26. Reference values are transcribed from the presentation. The computed columns come from the data. |

### Coverage and interpretation

- The primary [original CSV](reproduction/original_musdp_results.csv) has 100 rounds per available cell, covering 28 releases for label 1 and 20 for label 2. Compare labels on the shared 20. All four slide 26 replication values differ from the computed label 2 medians at three decimals. See rq1.csv before quoting those numbers.
- The original demo reuses a mutable labeling array. The group implementation votes across independent copies. The group archive also has incomplete TCLP coverage. Missing observations stay blank.
- The 8,000 archived AEEEM rows cover full5, concat and only_churn for both labels plus ten baselines. The four other single views and five drop-one views have no archived observations here. Their cells are marked unavailable. Full mode recomputes all twelve configurations. Fresh results can differ from the historical run.
- The smoke test uses one round, so its tables are for execution checks only. Archive replay uses absolute tolerance 1e-10. The historical feature-stability summary averages per-round statistics, while the fresh importance utility also supplies its own median-based summaries.

## Repository guide

| Location | Purpose |
|---|---|
| main.py | Single command and callable entry point |
| data/ | 28 original release CSVs and five AEEEM ARFFs |
| algorithms/ and utilities/ | Models, preprocessing, bootstrap sampling and metrics |
| experiments/ | Individual experiment runners, formerly test/ |
| aeeem/ | Five-view loader, baselines and validation tests |
| result/ | Saved group, feature-importance and AEEEM observations |
| reproduction/ | Original CSV, numerical replay, raw orchestration and analysis |
| docs/ | [Exact system versions and provenance](docs/archive.md), [individual runners and academic-use terms](docs/experiments.md), supplementary material and interim analysis |
| build/ | Generated reports and fresh results, excluded from Git |

The archive is the reference for the submitted analysis. No pipeline mode overwrites its inputs.
