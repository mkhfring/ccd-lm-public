# Standing on the Shoulders of Giants? — JSS aggregate results

The [public repository](https://github.com/mkhfring/ccd-lm-public) contains the code and evaluation exports for these aggregate results. This directory excludes code pairs, individual predictions and raw teacher responses.

## Reading the results

Start with `main-results.csv` for the 15 conditions on each of three CodeNet test sets. The 135 metric values match the manuscript's main table at three decimal places. Each file has 500 positive and 500 negative pairs. SD and DD mean same and different distribution. Coverage is the fraction of valid decisions. Strict scoring counts invalid decisions as errors. FPR denotes the false positive rate. PR-AUC denotes average precision. Empty fields indicate unavailable or inapplicable values.

Use `primary-comparisons.csv` for the paired comparisons at training seeds 42, 43 and 44. Differences subtract label-only SFT-r from trace-first KD-pj within each student, test set and seed. Qwen uses answer-only loss in this comparison. The bounds are 95% intervals for paired differences within a run. Differences were calculated before rounding.

| CSV | Contents | Source in eval/ or manuscript |
| --- | --- | --- |
| main-results | Natural decision rule by condition, seed 42 for tuned models | metrics.csv, round2_qwen3_4b.csv |
| primary-comparisons | 18 paired comparisons | seed_contrasts.csv, G-seed rows |
| decision-rules | Valid counts and strict F1 by rule. Token statistics appear once per condition and test. F1 is left blank when no decision was valid. | metrics.csv |
| label-first | Label-first KD minus SFT-r, including validation-tuned decisions | a1_lf_seeds.csv |
| qwen-filtering | SFT-a on all pairs and SFT-r on retained pairs | r22_seeds.csv |
| qwen-q32 | Alternative teacher, natural rules | r17_r11_metrics.csv |
| decoding | Seed 42, baseline, repetition penalty 1.1 and frequency penalty 0.1 | a2_rp110_runs.csv, a2b_fp010_runs.csv |
| hard-negatives | Change in FPR from original to hard negatives | round2_hardneg.csv |
| xlcost | Qwen base and three paired seeds on 1,200 pairs | xlcost_metrics.csv, a3_xlcost_seeds.csv |
| c4 | Java–Python results by seed, epoch and cutoff, transcribed from the JSS C4 table. Original run exports were unavailable. | Manuscript, tab:c4 |
| clcdsa-aizu | Exploratory Java–Python SD subset only, 97 pairs across three problems. Average precision uses scored pairs. | CLCDSA exploratory aggregate JSON |

Prompt codes are paper (study prompt), gp (guided prompt), train (training prompt) and dash (no prompt). Decision rules are gen_paper (original parser), gen_lenient (lenient parser), force (forced conclusion), direct (direct scoring) and cls (classifier). AO denotes answer-only loss. Capped outputs reached the generation limit.

The label-first intervals use the archived evaluation export. Bootstrap endpoints can vary with draw order. The project README documents this for the earlier IST tables. The JSS label-first table reports means across seeds.

For additional analyses see eval/pr_auc.csv, eval/prevalence.csv, eval/round2_thresholds.csv and the contrast files in eval/. The existing table and figure scripts are in paper/. They use the project exports. This extract alone cannot rerun training or inference.