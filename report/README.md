# Model and report reproduction

## Evaluate checkpoint 1012

Download [DAH_submission.tar.gz (656 MB)](https://drive.google.com/file/d/13GoUFPEn5wq7coUzHKE-k1emkX9WXNO3/view?usp=sharing) to the repository root. Run the following commands on Linux with a GPU and `uv`. Extract into a clean checkout to avoid overwriting an existing `submission/` directory.

```bash
uv sync --frozen --extra gpu
source .venv/bin/activate
tar -xzf DAH_submission.tar.gz
python -m scripts.evaluate --submission submission/
```

We obtained the same scores before and after packaging. The final score is the mean of the four subset accuracies.

| Arithmetic | GSM8K easy | Mathematical Python | MBPP easy | Overall |
|---:|---:|---:|---:|---:|
| 70.00% | 26.53% | 50.00% | 1.10% | **36.91%** |

The SHA-256 of `submission/policy/model_001012.pt` is `dbbfdd0c0fcc17c00ba59b23d076f504da268adff1a583909a509897cc36e52a`.

## Train from scratch

From the repository root, use a fresh cache and a separate output directory so the downloaded model stays intact.

```bash
NANOCHAT_BASE_DIR="$HOME/.cache/nanochat-rebuild" SUBMISSION_DIR=submission_rebuilt NPROC=1 TEAM_NAME=DAH bash runs/experiment.sh
```

[The training script](../runs/experiment.sh) prepares the data and tokenizer, scores the fine-tuning examples, then runs pretraining, supervised fine-tuning and reinforcement learning. It evaluates the model before and after packaging. We verified the packaging and evaluation steps on the cluster. We have not repeated the full training run with this combined script.

## Rebuild the paper

From the repository root with `uv` and Tectonic installed, run `uv run report/reproduce.py`. This regenerates the analysis, figures and [paper](main.pdf) on CPU using the saved validation results. The paper uses the [CS-433 LaTeX template](https://github.com/epfml/ML_course/tree/main/projects/project1/latex-example-paper).

| Script | What it measures |
|---|---|
| [build_figures.py](build_figures.py) | Compares answers by problem ID, generates the figures and exports [paired statistics](analysis.json) and the [experiment inventory](experiment_inventory.csv). |
| [code_errors.py](code_errors.py) | Checks whether failed programs parse and define the requested function. It never executes generated code. |
| [account_compute.py](account_compute.py) | Estimates [training costs](compute.json) by counting shared checkpoints once. Unlogged restarts are excluded. |

We resampled paired answers within each subset 10,000 times with seed 433. The intervals measure variation across validation questions. Training seeds and repeated model selection add uncertainty that these intervals do not capture.

## FLOP check

```bash
python -m scripts.check_flops --depth 12 --head-dim 128
python -m scripts.check_flops --depth 12 --head-dim 128 --max-seq-len 1024
```

Both commands reported 0.00% relative error for training, prefill and decoding on CPU. We updated the prefill estimate in [gpt.py](../nanochat/gpt.py) to count both dense attention products, consistent with the training estimate. Counting only causal pairs had underestimated prefill by 7.31% at 1,024 tokens.

Checkpoint 1012 retains its original compute ledger. Only RL prompt prefills change the training total under the revised estimate. Each of the 1,012 updates used 16 prompts with one shared prefill per prompt. For a 1,024-token window, the difference is at most 4 × 12 × 768 × 1024 × 1023 / 2 FLOPs per prompt. Across all 16,192 prompts this adds at most 312,642,883,289,088 FLOPs, keeping the total below 36.65% of the budget. This is an upper bound because the ledger does not store individual prompt lengths.
