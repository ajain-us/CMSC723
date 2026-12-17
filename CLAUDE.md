# Handoff: CMSC 723 project "Language as Conditioning for World Models"

You are picking up this repo to **run the experiments on this Windows PC and produce the numbers for
the final report**. The report deadline is close, so prioritize getting clean, honest results over
adding features. Team: Aditya Jain, Jinson Jimmy, Lohit Madem, Shankar Soma (UMD, CMSC 723).
README.md explains the science and every component; this file is the operational handoff.

## The job, in order

1. **Get the ALFRED images** (only the frames we use):
   `powershell -ExecutionPolicy Bypass -File scripts\get_alfred_images.ps1 -DeleteArchive`
   - Needs 7-Zip (`winget install 7zip.7zip`). Downloads `full_2.1.0.7z` (~109 GB, resumable with
     `curl -C -`; just rerun if it stops), then extracts only ~25k frames (~1 GB) listed by
     `scripts/make_frame_list.py`. Extraction reads the whole archive once (30+ min).
2. **Run everything else**: `powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1`
   - Stages: `setup, latents, describer, reasoner, predictors, eval`. Logs: `runs\logs\<step>.log`.
   - After fixing a failure, resume with `-From <stage>` (don't redo finished stages).
3. **Summarize** `runs\REPORT_NUMBERS.md` for the user (written by `scripts/07_collect_results.py`).

Expected time on the RTX 5080: latents ~10 min, Describer ~40-60 min, Reasoner ~30 min,
4 predictors ~15-20 min each, eval ~15 min. Keep the user informed at each stage boundary.

## Machine facts

- Windows, PowerShell 5.1, NVIDIA **RTX 5080 (16 GB, Blackwell)** -> PyTorch must be a **CUDA 12.8**
  build (`--index-url https://download.pytorch.org/whl/cu128`). `run_all.ps1` does this in `.venv`.
- Repo lives in `C:\Users\adity\Downloads\CMSCNLP\langwm`. C: had ~220 GB free on 2026-12-17.
- Ryzen 5 9600X (6 cores). Plenty of RAM is not guaranteed; latents load lazily per trajectory.
- `C:\Users\adity\Downloads\CMSCNLP\langwm.zip` is a leftover copy of this repo; safe to delete.

## Current state (verified vs not)

Verified:
- **Data alignment is done** and shipped in `data/transitions/` (`train.jsonl.gz` is gunzipped by
  `run_all.ps1`). train 3449/3553 trajectories aligned (97.1%, 20,114 transitions), valid_seen
  134/140 (758), valid_unseen 131/134 (736). Every scene/delta text parses back to its facts exactly.
- 12 unit tests pass; `scripts/smoke_test.sh` runs the whole pipeline offline with tiny random
  models (Linux). LoRA Describer and the HF Reasoner code paths were tested with tiny Qwen2 models.

**Not yet verified:** anything with the real pretrained weights (DINOv2-small, Qwen2.5-0.5B,
Qwen2.5-3B-Instruct, all-MiniLM-L6-v2) or the real ALFRED images, and nothing has run on Windows.
Expect a few first-run fixes.

## Do NOT

- **Don't rerun step 1 (`01_build_transitions.py`).** It needs `alfworld` + `textworld[pddl]`, which
  don't install on Windows, takes ~1 h, and the TextWorld PDDL backend leaks several GB of temp disk.
  Its output is already in `data/transitions/`.
- Don't edit `data/transitions/*` or change metric definitions in `langwm/models/validator.py` or
  `langwm/data/verbalize.py` (the templates are what make text scorable).
- **Never invent or estimate numbers for the report.** If a stage didn't run, say so.
- Don't change the science silently. If you must change a setting (batch size, model, epochs), note
  it in `runs\CHANGES.md` with the reason, because the report has to describe what actually ran.

## Likely failures and fixes

| Symptom | Fix |
|---|---|
| `get_alfred_images.ps1` extracts ~0 frames | Inspect archive paths: `7z l data\alfred\full_2.1.0.7z \| Select-Object -First 40`. If the root folder or separator differs from `full_2.1.0\<split>\<task>\<trial>\raw_images\<frame>.*`, edit the prefix/separator in `scripts/make_frame_list.py` and rerun only the extract step. Fallback: full extract (~110 GB more disk). |
| `02_latents` reports many trajectories "skipped (images not found)" | `find_image` in `langwm/data/datasets.py` looks under `images_root/<split>/<task>/<trial>/raw_images/<frame>.jpg/.png` and also other splits. Check one real path and adjust. |
| `torch.cuda.is_available()` is False | Wrong wheel (CPU) or old driver. Reinstall torch from the cu128 index; update the NVIDIA driver. |
| CUDA out of memory | Describer: `describer.batch_size=16`. Reasoner: `reasoner.batch_size=8` (the `global` state prompts are longest). Predictor: `predictor.batch_size=32`. Pass as `key=value` overrides or edit `configs/rtx5080.yaml`. |
| DataLoader hangs or pickling errors on Windows | `train.num_workers=0`. |
| Reasoner delta F1 near 0 | Look at `runs\reasoner\hf_gold\valid_seen.jsonl`. If the model writes the right content in the wrong form, tighten `SYSTEM_PROMPT` / `clean_output` in `langwm/models/reasoner.py` (the parser in `verbalize.parse_delta_text` only accepts the template sentences). Record the prompt change in `runs\CHANGES.md`. |
| transformers API errors (cache / generation kwargs) | `Describer.generate` already handles `past_key_values` vs `cache`. `torch_dtype` deprecation warnings are harmless. If something else broke, prefer a small compatibility fix over pinning. |
| `torch.load` "weights_only" errors | Checkpoint loads in scripts pass `weights_only=False`; add it where missing. |
| Eval too slow | Drop `--describer_probe` from the `06_eval` step in `run_all.ps1`. |

To rerun one step by hand (inside `.venv`):
`.venv\Scripts\python.exe scripts\05_train_predictor.py --config configs/rtx5080.yaml predictor.cond_mode=action`
(scripts 02-05 take `key=value` overrides as positional args; 06/07 take them after `--set`).

## Output layout

```
runs/describer/      describer.pt, log.jsonl, descriptions_<split>.jsonl
runs/reasoner/<backend>_<state_source>/   <split>.jsonl, metrics.json  (none_gold, oracle_gold,
                     hf_gold, hf_describer, hf_global)
runs/predictor/<cond_mode>_<delta_source>/  predictor.pt, log.jsonl  (action_gold,
                     action-delta_gold, delta_gold, action-delta_empty)
runs/eval/           results.json, results.md
runs/REPORT_NUMBERS.md   everything the report needs, one file
```

## What the report needs (and how to read the numbers)

1. Data table (alignment rates) - already known, above.
2. Describer: fact F1 of generated scene text vs ALFWorld text.
3. Reasoner: delta fact P/R/F1 per input source (gold scene text, Describer text, full-state
   "text-only world model") and per ALFRED action.
4. World model table: MSE, **gain vs copy baseline** (1 - MSE/MSE of predicting z_t unchanged),
   cosine, retrieval R@1; split by **nav** (GotoLocation) vs **interact** actions.
   - The key comparison is `action-delta_gold` vs `action_gold` (the DINO-WM-style baseline).
   - `action-delta_empty` is the control: same architecture, no information in the text. If it
     matches `action-delta_gold`, the text isn't helping.
   - `...@hf_gold` / `...@hf_describer` = model trained on gold deltas, tested on LLM deltas: how
     much is lost when the language comes from the real pipeline.
   - Expect language to matter mostly for **interact** actions. A GotoLocation changes the whole
     view but its delta text is one sentence, so gains there say little about language.
5. Describer probe: F1 of text decoded from predicted vs true next latents ("readable predictions").

All results are **one seed**; say so in the report. If time remains after the main run, the most
useful extras are (in order): a second seed for `action_gold` and `action-delta_gold`
(`train.seed=1 predictor.run_name=...`), then the bag-of-words delta ablation
(`delta_encoder.backend=bow`), then the ThinkJEPA-style baseline (needs
`reasoner.save_hidden=true` on all splits incl. train, then `predictor.cond_mode=action+hidden`).
