# Reproduction results

This is the canonical merged prediction experiment: 26,373 successful
dataset/method/seed records across 28 datasets and ten methods.

- `G_mean.csv`, `AUC.csv`, `Popt.csv`, and `Recall20.csv`: median performance,
  shown only for cells with 100 distinct successful seeds.
- `*_partial.csv`: medians over all available successful seeds, including
  incomplete cells. These are not full 100-round estimates.
- `Repetitions.csv` and `successful_rounds.json`: actual coverage.
- `rounds.jsonl`: individual observations; `settings.json`: experiment settings.
- `provenance.jsonl`, `conflicts.jsonl`, `merge_manifest.json`, and
  `archive_completion_metadata.json`: source and reconciliation evidence.
- `tclp_batch_settings.json`: original configurations of the six TCLP batches
  whose observations are already included in `rounds.jsonl`. Keys match the
  historical folder names in provenance. Batch-local round indices can be
  recovered as `seed - base_seed`.
- `failures.jsonl`: retained experiment failure log (currently empty).

Both MUSDP labeling variants and seven other methods each have 100 rounds
on all 28 datasets. TCLP has 1,173 rounds: 100 on 11 datasets, 73 on
`hbase-0.94.0`, and none on the remaining 16 datasets.

Merge identity is dataset + method + seed; canonical round numbers are
normalized to seed. Existing local records take precedence over imported
records on overlapping seeds. There are 212 conflicting ManualUp/ManualDown
records; both versions are retained in `conflicts.jsonl`. This precedence
policy does not establish equivalence between machines. The imported archive
did not supply source-code, dependency-version, or dataset hashes.

The original source ZIP is retained one directory above. Historical source
paths in provenance and backup metadata have not been rewritten. The older
merged snapshot and separate TCLP batch outputs were removed only after
verifying their observations were included here. Feature importance results
are separate in `../MUSDP_importance_comparison_10/`.

To resume missing TCLP rounds, run from `code/`:

```powershell
python .\experiments\run_TCLP_original_to_completion.py
```

The worker updates this directory directly and stores new batches under
`tclp_batches/`; it does not duplicate results at the `result/` root.
