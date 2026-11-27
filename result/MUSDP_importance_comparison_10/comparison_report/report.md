# Perturbation ranking comparison

Importance = baseline accuracy - perturbed accuracy. Positive rank change means a feature ranks lower under mean replacement. Ranks are paired within dataset, round, and labeling strategy. Ties use average ranks.

See added_deleted_lines_summary.csv for Added_lines and Del_lines; feature_summary.csv includes all selected features and rank quartiles. Unselected target features have selection frequency zero and undefined ranks.

AutoSpearman runs once per full dataset before bootstrap, as in the original demos; selection frequency will therefore normally be zero or one.

Higher Spearman/Kendall correlation and top-five Jaccard overlap indicate greater stability. Correlations are undefined for constant rankings. Top-five sets include ties. No arbitrary stable/unstable cutoff is imposed.

Mean stability across rounds (interpret per-dataset reports first):

          spearman   kendall  top5_jaccard  mean_absolute_rank_change
labeling                                                             
label1    0.837287  0.740686      0.628456                   2.810346
label2    0.837634  0.741023      0.629816                   2.806750
