# Reproduce the CS-433 submission

Run from the repository root on Linux with uv, a GPU and a fresh nanochat cache.

~~~bash
NPROC=1 bash runs/experiment.sh
~~~

The runner prepares the catalog data and fixed tokenizer, scores SFT examples, trains the three stages, evaluates the final checkpoint and writes submission/. It compares the packaged validation scores and compute with the original checkpoint. The recorded run scored 36.91% using 1.099e18 training FLOPs. The consolidated runner has not been tested end to end on the cluster.

Use NPROC for the GPU count. Set NANOCHAT_BASE_DIR to choose a cache, TEAM_NAME for the data card and SUBMISSION_DIR for a new output directory if submission/ exists. PACKAGE_ONLY=1 skips training when the original checkpoint, tokenizer and manifests are in the cache.

## Rebuild the paper on CPU

With uv and Tectonic installed, run the following command from the repository root.

~~~bash
uv run report/reproduce.py
~~~

This writes report/main.pdf from the saved records. The [course template](https://github.com/epfml/ML_course/tree/main/projects/project1/latex-example-paper) supplies IEEEtran. Replace the author fields in main.tex before submission. To compile just the LaTeX archive, run `tectonic main.tex` in the extracted directory.

## Analysis files

The tables are typeset manually. Check them against these outputs if the inputs change.

- build_figures.py reads results/ and experiments/. It checks unique problem IDs and subset accuracies, generates five PDF figures, experiment_inventory.csv and analysis.json. The inventory covers the 80 registered experiments. Other evaluations, including intermediate checkpoints, live in results/.
- analysis.json gives paired transitions and percentile intervals from 10,000 resamples within subsets, seed 433. The same problem index is used for both models. Intervals exclude training randomness and validation selection. Math diagnostics use null extracted answers, and the probe table uses step zero of curriculum_adaptive_sampling.jsonl with the scored rows matched to audit fingerprints.
- code_errors.py compares the parsed top-level definitions with data/val/code_val.jsonl without executing generated code. The constant case is mbpp_easy/339 in results/rl_ast_functions_mixed40_outputs.jsonl.
- account_compute.py writes compute.json using named branches and parent-cost subtraction. This estimates exploration from saved records and cannot capture unlogged restarts.

## FLOP check

Run python -m scripts.check_flops --depth 12 --head-dim 128 at the default length and again with --max-seq-len 1024. On CPU, prefill differences were -2.05% and -7.31% respectively. The latter exceeds the course threshold. At 1024 the dense CPU attention count exceeds the triangular estimate by 4 * 12 * 768 * 1024 * 1023 / 2 FLOPs. Training and decode matched. No course estimator or recorded ledger was changed.
