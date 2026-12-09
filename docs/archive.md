# MUSDP replication | Group 5

The final report uses [original_musdp_results.csv](../reproduction/original_musdp_results.csv) as its primary evidence. The repository includes the raw release data, model code, saved observations, analysis scripts and a small numerical replay. The snapshot tag is **musdp-pipeline-v2**.

## Rebuild the report without training

Use Python 3.12. Run the following from a terminal with Git and Python on PATH. If you have the submission ZIP, extract it and run just the last command from its root. No package installation or network access is needed for the analysis.

~~~sh
git clone --branch musdp-pipeline-v2 --depth 1 https://github.com/ncy5239/MUSDP_Replication.git
cd MUSDP_Replication
python reproduction/report.py
~~~

Open the CSV tables in a spreadsheet and the SVG figures in a browser. The script writes to **build/archive/** and checks the primary file's SHA-256, unique keys, finite scores and complete round sets. It never fits a model. Exhibit names are descriptive because final report numbering is pending.

| Report exhibit | Output | How to read it |
|---|---|---|
| Release inventory and coverage | coverage.csv | Counts by release and labeling strategy |
| Per-release performance | release_medians.csv | Median over rounds 0–99 for each of 13 metrics. Blank cells indicate missing evidence. |
| Overall performance | summary.csv | Median of release medians, with equal weight for each release. Compare the two paired rows. |
| Labeling comparison | paired_differences.csv, paired_summary.csv | Label 2 minus label 1 within release, then median difference and direction counts. Absolute differences up to 1e-10 count as ties. |
| Performance by release | performance.svg | Both labels on common 0–1 axes for AUC, G-mean, Popt and Recall at 20% LOC |
| Paired differences | differences.svg | Signed differences for the 20 shared releases |
| Group baseline comparison | group_AUC.csv, group_G_mean.csv, group_Popt.csv, group_Recall20.csv | Independent reconstruction from result/all_methods/rounds.jsonl, checked against the four archived tables. Cells require 100 distinct seeds. |
| Historical feature stability | importance_stability.csv | Mean of 10 saved round statistics per release and label, checked against all 56 rows of the archived dataset_stability.csv. The round column is the mean index (4.5). |
| AEEEM comparison | aeeem_medians.csv | Per-system and method medians from result/aeeem_raw_results.csv, 100 rounds per cell |

The primary file has 4,800 observations. Label 1 covers all 28 releases. Label 2 ends at jruby-1.5.0 and covers 20. Exclude jruby-1.7.0.preview1, all Lucene and all Wicket releases from paired analysis. No missing results are filled from the group experiment. The median of differences can differ from the difference of medians. AUC uses binary predictions. The recall_effort column is Recall@20% LOC and includes the first module reaching the budget. IFA follows the original one-based position convention.

## Replay a small sample from raw data

The check was run on Windows with CPython 3.12.16. [requirements.txt](../requirements.txt) pins the scientific packages and supporting dependencies used locally. In PowerShell, from the repository root, run

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe reproduction/check.py
~~~

On Linux or macOS use .venv/bin/python in place of the Windows interpreter path. The check limits numerical libraries to one thread and uses temporary model outputs. It runs only ActiveMQ 5.0.0 and JRuby 1.1, seeds 0 and 1, for both labels. It uses the round number as the bootstrap seed and seeds NumPy before each original demo call. The historical CSV does not record the original software environment or clustering RNG state. Numerical libraries and ill-conditioned feature selection can affect other runs.

The expected output is **104/104 original** and **32/32 group** metric comparisons within an absolute tolerance of 1e-10. The largest observed error was 9.72e-17 or less. Inspect [verified_checks.csv](../reproduction/verified_checks.csv) for the recorded run and build/verification/checks.csv for a fresh run. A mismatch returns a nonzero exit status. The sample checks the two MUSDP implementations only. It does not establish agreement for every seed, release or baseline.

## Systems and provenance

The primary input files are the 28 CSVs in [data](../data). File stems are exact release identifiers. The first 54 columns describe code, the next five describe process and the next six describe ownership. Positive defect counts become 1. AutoSpearman selects features per view before bootstrap sampling. Out-of-bag views are standardized before two-cluster fitting with lambda 1 and 10 iterations.

| System | Included versions |
|---|---|
| ActiveMQ | 5.0.0, 5.1.0, 5.2.0, 5.3.0, 5.8.0 |
| Derby | 10.2.1.6, 10.3.1.4, 10.5.1.1 |
| Groovy | 1_5_7, 1_6_BETA_1, 1_6_BETA_2 |
| HBase | 0.94.0, 0.95.0, 0.95.2 |
| Hive | 0.9.0, 0.10.0, 0.12.0 |
| JRuby | 1.1, 1.4.0, 1.5.0, 1.7.0.preview1 |
| Lucene | 2.3.0, 2.9.0, 3.0.0, 3.1 |
| Wicket | 1.3.0-beta2, 1.3.0-incubating-beta-1, 1.5.3 |

The project builds on Li et al., *Unsupervised Software Defect Prediction through Multi-view Clustering* (2025). The recorded [upstream revision](https://github.com/sdpopenprojects/MUSDP/tree/a85ab4737e3c7fbaa923e40cef589734a0b28eb2) and [benchmark source](https://zenodo.org/records/2566774) identify the starting material. The submitted tag fixes the modified code and input data. The secondary [AEEEM data](https://github.com/bharlow058/AEEEM-and-other-SDP-datasets/tree/master/dataset/AEEEM) comprise EQ, JDT, LC, ML and PDE under data/AEEEM. Their ARFF snapshots are versioned here without inferred release numbers.

## Keep the experiments separate

- [Original demo](../experiments/demo_MUSDP.py) reuses an array that labelCluster mutates across views. The original label 1 therefore follows the last view's orientation. Label 2 applies the smaller-cluster rule. Running the demo directly starts a large experiment and appends to existing results. Use the bounded check above for verification.
- [Group runner](../experiments/demo_all_methods.py) labels copies independently and votes for label 1. Its saved results include baseline methods and incomplete TCLP coverage. See [merge records](../result/all_methods/README.md) for provenance. Never substitute these MUSDP columns for the primary CSV.
- For an optional median-based reanalysis of the 10-round importance study, use the command below after installing dependencies. The current utility computes medians, so use importance_stability.csv above for the historical mean-based table. The added_deleted_lines_summary.csv and feature_summary.csv files describe feature ranks. The historical archive contains the settings and raw importance values.

~~~sh
python utilities/compare_importance.py result/MUSDP_importance_comparison_10/importance.csv build/archive/importance
~~~

[Experiment documentation](experiments.md) describes optional training runs, AEEEM tools and upstream academic-use terms. Some historical examples launch large jobs. The two reproduction commands above suffice for report generation and sample verification.

