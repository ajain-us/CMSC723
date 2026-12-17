# Changes made while running on the Windows RTX 5080 PC (2026-12-17)

No experimental settings (models, epochs, batch sizes, prompts, metrics) were changed from
`configs/rtx5080.yaml` unless listed under "Settings" below.

## Environment
- Python 3.13.3, torch 2.11.0+cu128, transformers 5.27.1, peft 0.22.0, accelerate 1.16.0
  (latest versions pip resolved from `requirements-gpu.txt`; the code was written against transformers 4.x).
- transformers 5 loads "hub kernels" (Liger) by default, which need Triton and fail on Windows.
  `langwm/__init__.py` and `run_all.ps1` set `USE_HUB_KERNELS=0` -> standard PyTorch layers.
  Numerics are the standard implementation; no effect on the science.
- `run_all.ps1` sets `PYTHONUTF8=1` so `open()` reads/writes UTF-8 on Windows.
- Checked before the run: Describer's KV-cached greedy decoding gives the same text as uncached
  decoding under transformers 5 (Qwen2.5-0.5B); Reasoner (Qwen2.5-3B-Instruct, HF backend) delta F1
  0.81 on a 32-transition sanity batch with the unchanged prompt.

## Images
- Instead of downloading the whole 116 GB `full_2.1.0.7z`, `scripts/fetch_alfred_frames.py` downloads
  only the 19 of 124 solid 7z blocks that contain our frames (~38 GB) into a sparse local copy of the
  archive and extracts the 25,322 frames listed by `scripts/make_frame_list.py` with 7-Zip. Same files,
  same paths (`data/alfred/full_2.1.0/<split>/<task>/<trial>/raw_images/<frame>.jpg`).
  All 25,322 needed frames were present in the archive index.

## Settings
- **Describer batch size 32 -> 16** (`configs/rtx5080.yaml`). At 32 the run used 15.3 GB of dedicated
  GPU memory plus 14 GB of Windows "shared" (system RAM) GPU memory, i.e. it overflowed the 16 GB card
  and ran at ~3 s/step. The first attempt was stopped at step ~500 and discarded; the Describer was
  retrained from scratch at batch 16. Epochs (2), LR (2e-4, OneCycle) and everything else unchanged,
  so the model sees the same number of frames but takes twice as many (smaller) optimizer steps.
  Side effect: the in-training `val_fact_f1` uses `eval_gen_batches=2` batches, now 32 frames instead
  of 64 (it is only used for checkpoint selection). For the report, Describer F1 is recomputed over
  every frame of valid_seen / valid_unseen from `runs/describer/descriptions_<split>.jsonl`
  (`07_collect_results.py` now does this). Note the checkpoint was selected on a 32-frame valid_seen
  subset (both epochs were kept/compared; epoch 2 won), so valid_seen is very slightly optimistic;
  valid_unseen is clean.
- **Description dump limited to the validation splits.** Generating descriptions for all 23.5k train
  frames ran at ~7 frames/s (~55 min) and nothing in the pipeline reads them (the `hf_describer`
  Reasoner run uses valid_seen/valid_unseen only). The dump was stopped (partial file kept as
  `descriptions_train.partial.jsonl`) and the validation splits were written from the same
  `describer.pt` with `03_train_describer.py --dump_only valid_seen valid_unseen --gen_batch_size 64`
  (greedy decoding, so batch size does not change the text beyond float rounding).
- **Reasoner few-shot examples: 4 "first" -> 7 "rich"** (`reasoner.n_shots=7 reasoner.shots=rich`;
  system prompt unchanged, `reasoner.prompt=v1`). With the original 4 shots (the first example of each
  of the first 4 action types in train, all from one trajectory; the GotoLocation shot is
  "You move to the desk 1." without "from"), Qwen2.5-3B answered "Nothing changes." on 315/758
  valid_seen transitions although that is the gold answer for <1% of transitions (84/20,114 in train).
  Not a batching bug: batch size 1 gives the same outputs. Selection was done on **train only**:
  480 transitions from 300 random train trajectories that contain no shot (log:
  `runs/logs/reasoner_prompt_dev2.log`). Delta F1 on that slice (gold scene text):
  v1/first/4 (original) 0.546, **v1/rich/7 0.690 (chosen)**, v2/rich/7 0.655 (v2 = a more explicit
  system prompt, kept in `reasoner.py` but not used). An earlier comparison on the *last* 300 train
  trajectories (`reasoner_prompt_dev.log`) was discarded because train is sorted by task name, so it
  only contained Goto/Pickup/Put. Note the chosen setting is worse for HeatObject on the dev slice
  (0.95 -> 0.23) while better on Goto/Put/Cool/Clean.
  The original-setting runs are kept as `runs/reasoner/hf_{gold,describer,global}_shots-first4`
  and should be reported too. **The shot choice does not transfer across input sources:** with the
  full-state (`global`) input the original 4 shots are better (delta F1 0.775 / 0.797 on
  valid_seen / valid_unseen) than the chosen 7 rich shots (0.673 / 0.675), while with gold local
  text and Describer text the rich shots are better (0.714 vs 0.539; 0.465 vs 0.362 on valid_seen).
  The shots were selected on gold-local-text input only; we did not re-select per source.
- **Reasoner batch size 32 -> 16.** The `global` run OOMed at 32 while a prompt-selection job shared the
  GPU; 16 is used for all final runs. Greedy decoding, so outputs are unaffected (up to float rounding).
- **Pipeline order.** Predictors were trained while the final Reasoner runs were in progress (they only
  use gold / empty deltas), via `run_all.ps1 -From predictors -To predictors` (new `-To` option).
- **Extra: second seed** (`train.seed=1`) for `action_gold` and `action-delta_gold`, as suggested in the handoff; eval in `runs/eval_seed1/` without the Describer probe.
- **Extra: bag-of-words delta encoder ablation** (`delta_encoder.backend=bow`), run
  `action-delta_gold_bow`; eval in `runs/eval_bow/` (with the Describer probe).

## Exact commands for runs not in `run_all.ps1` (inside `.venv`, from the repo root)

```
set PYTHONUTF8=1
python scripts/03_train_describer.py --config configs/rtx5080.yaml --dump_only valid_seen valid_unseen --gen_batch_size 64
python scripts/04_run_reasoner.py --config configs/rtx5080.yaml reasoner.state_source=global reasoner.n_shots=4 reasoner.shots=first reasoner.run_suffix=_shots-first4 "data.splits=[valid_seen,valid_unseen]"
  (the hf_gold_shots-first4 / hf_describer_shots-first4 runs are the original run_all.ps1 runs with
   n_shots=4 shots=first, renamed)
python scripts/05_train_predictor.py --config configs/rtx5080.yaml predictor.cond_mode=action train.seed=1 predictor.run_name=action_gold_seed1
python scripts/05_train_predictor.py --config configs/rtx5080.yaml predictor.cond_mode=action+delta train.seed=1 predictor.run_name=action-delta_gold_seed1
python scripts/06_evaluate.py --config configs/rtx5080.yaml --runs runs/predictor/action_gold_seed1 runs/predictor/action-delta_gold_seed1 runs/predictor/action-delta_gold_seed1::runs/reasoner/hf_gold runs/predictor/action-delta_gold_seed1::runs/reasoner/hf_describer --set paths.eval_out=runs/eval_seed1
python scripts/05_train_predictor.py --config configs/rtx5080.yaml predictor.cond_mode=action+delta delta_encoder.backend=bow predictor.run_name=action-delta_gold_bow
python scripts/06_evaluate.py --config configs/rtx5080.yaml --describer_probe --runs runs/predictor/action-delta_gold_bow runs/predictor/action-delta_gold_bow::runs/reasoner/hf_gold runs/predictor/action-delta_gold_bow::runs/reasoner/hf_describer --set paths.eval_out=runs/eval_bow
python scripts/07_collect_results.py --config configs/rtx5080.yaml
```
