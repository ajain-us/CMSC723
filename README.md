# Language as Conditioning for World Models

CMSC 723 course project · Aditya Jain, Jinson Jimmy, Lohit Madem, Shankar Soma · University of Maryland

A latent world model predicts the next frame's DINOv2 patch latents. Ours gets help from a language model that writes, in plain text, **only what an action changes** ("You pick up the mug 1 from the countertop 1."). That text is encoded and used to condition the latent predictor. The intermediate step is readable, so we can inspect the model's reasoning and test whether the language is doing any work.

```
 a_t ─────────────────────────────────────────────┬──────────────────────────────┐
                                                  ▼                              │
 o_t ─► Encoder ─► z_t ─► Describer ─► s_t ─► Reasoner ─► δ_t ─► Delta encoder ─► c_t
       (frozen)    │      (trained)          (frozen LLM)          (trained)      │
                   └─────────────────────────────────────────────► Predictor ◄────┘
                                                                   (trained)
                                                                       │ ẑ_{t+1}
 o_{t+1} ─► Encoder ─► z_{t+1} ───────────────────────────────────► Validator (no training)
```

Working on this repo with Claude Code? Read `CLAUDE.md` first (operational handoff).

This repo has all six components, the baselines, the data pipeline that aligns ALFRED frames with ALFWorld text, training and evaluation scripts, and an offline smoke test that runs everything end to end on CPU.

---

## Status

| Schedule step (proposal §3.1) | Status |
|---|---|
| 1. Environment running; ALFRED frames line up with ALFWorld text; cache encoder latents | **Alignment done.** Alignment has been run on the real data (numbers below, output in `data/transitions/`). Latent caching script is ready and needs the ALFRED images. |
| 2. Train Describer; Reasoner prompts; Validator; baselines | Code written and smoke tested. Describer training on real latents not started yet. |
| 3. Train Delta encoder + Predictor with ground-truth deltas, then Reasoner deltas | Code written and smoke tested (`delta_source=gold`, then `delta_source=reasoner`). |
| 4. Full pipeline on the benchmark | `06_evaluate.py` compares any set of runs. |
| 5. Ablations | Already config switches (see [Experiments](#experiments)). |
| 6. Report | Not started. |

### Alignment results on the real data

| ALFWorld split | trajectories | aligned | rate | transitions |
|---|---|---|---|---|
| valid_seen | 140 | 134 | 95.7% | 758 |
| valid_unseen | 134 | 131 | 97.8% | 736 |
| train | 3553 | 3449 | 97.1% | 20,114 |

Every failure so far is an object that ALFWorld's game file does not place in any receptacle, so "take X from Y" is not a legal command. Those trajectories are skipped and listed in `<split>_report.json`.

**The aligned files are already in `data/transitions/`** (`train.jsonl` is gzipped: run `gunzip data/transitions/train.jsonl.gz`), so you can skip step 1 unless you change the alignment code. Every delta and scene description parses back exactly to its facts (checked on all 21,608 aligned transitions, and as a unit test on a sample).

### Sanity check on synthetic data

`scripts/smoke_test.sh` trains tiny models (CPU, 8 epochs) on a synthetic household. The numbers mean nothing for the real hypothesis, but the pattern is what it should be. Gold text helps, empty text gives no help, and dropping the action hurts:

| run (valid_seen, synthetic) | latent MSE ↓ | retrieval R@1 ↑ |
|---|---|---|
| action only (DINO-WM-style) | 0.1006 | 0.440 |
| action + gold delta (ours) | **0.0862** | **0.537** |
| delta only | 0.1136 | 0.380 |
| action + empty text | 0.1006 | 0.435 |

---

## Fastest path: Windows + one NVIDIA GPU (what we use for the report)

Two commands in PowerShell, from this folder:

```powershell
# 1. ALFRED images: downloads the 109 GB archive (resumable) and extracts only the ~25k frames we use (~1 GB).
#    Needs 7-Zip (winget install 7zip.7zip) and ~112 GB free while it runs.
powershell -ExecutionPolicy Bypass -File scripts\get_alfred_images.ps1 -DeleteArchive

# 2. Everything else: venv + CUDA PyTorch, latents, Describer, Reasoner, all predictors, evaluation.
#    About 2-3 GPU hours on an RTX 5080 with configs/rtx5080.yaml.
powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
```

If a stage fails, fix it and resume with `-From <stage>` (`setup, latents, describer, reasoner, predictors, eval`). Logs go to `runs\logs\`, and every number the report needs ends up in **`runs\REPORT_NUMBERS.md`**.

What `run_all.ps1` runs, with `configs/rtx5080.yaml`:

| Stage | What | Notes |
|---|---|---|
| latents | DINOv2-small over every needed frame | ~10 min |
| describer | Qwen2.5-0.5B + LoRA, 2 epochs | ~40-60 min |
| reasoner | Qwen2.5-3B-Instruct (HF) on the validation splits, from gold scene text, from Describer text, and from the full-state text | 7B does not leave room on 16 GB; vLLM does not run on Windows |
| predictors | action only (DINO-WM-style), action + gold delta (ours), delta only, action + empty text | ~15-20 min each |
| eval | all of the above, plus "ours" tested with the LLM's deltas instead of gold ones | trained on gold deltas, tested on predicted ones |

Not in the default run, to keep it short: the ThinkJEPA-style baseline (needs Reasoner hidden states for the whole train split) and the bag-of-words ablation. Commands for both are in [Experiments](#experiments).

## Setup

```bash
conda create -n langwm python=3.11 -y && conda activate langwm
pip install -e ".[data,dev]"          # or: pip install -r requirements.txt
pip install vllm                      # optional, for fast Reasoner inference on Linux + CUDA
```

Check that everything is wired up (offline, CPU, ~10 minutes):

```bash
pytest -q                 # unit tests: templates (incl. real ALFWorld samples), alignment ids, model shapes
bash scripts/smoke_test.sh  # whole pipeline on a synthetic household with tiny random models
```

### Data

1. **ALFWorld text and game files** (~110 MB):
   ```bash
   alfworld-download        # -> ~/.cache/alfworld/json_2.1.1/{train,valid_seen,valid_unseen,valid_train}
   ```
2. **ALFRED images.** We need `raw_images/` for the ≈3.8k trajectories that have an ALFWorld game. Two ways to get them:
   - Download the full ALFRED dataset (`full_2.1.0`, ~109 GB, needs double that while unzipping) from the [ALFRED repo](https://github.com/askforalfred/alfred/tree/master/data). Then delete the trajectories without an ALFWorld game if disk is tight. Point `paths.images_root` at the folder containing `train/`, `valid_seen/` and `valid_unseen/`.
   - Re-render only the frames we need with AI2-THOR using ALFRED's `gen/scripts/augment_trajectories.py`. This needs a display or xvfb.

   Notes: `traj_data.json` lists `.png` names but the full dataset ships `.jpg` files. ALFWorld's `valid_train` split lives under ALFRED's `train/`. `02_cache_latents.py` handles both.

---

## Running the pipeline

All scripts take `--config configs/default.yaml` plus `key.sub=value` overrides.

```bash
# 1. Align ALFRED frames with ALFWorld text  ->  data/transitions/<split>.jsonl
python scripts/01_build_transitions.py --alfworld_root ~/.cache/alfworld/json_2.1.1 --out data/transitions
# (~1 h on 2 cores for train; the TextWorld PDDL backend leaks temp disk, so keep ~15 GB free)

# 1b. Run the frozen DINOv2 encoder once and cache z for every frame we use
python scripts/02_cache_latents.py

# 2a. Train the Describer (z_t -> scene text). Also writes descriptions for every frame.
python scripts/03_train_describer.py

# 2b. Run the Reasoner once and cache its deltas
python scripts/04_run_reasoner.py reasoner.backend=oracle                       # ground truth (upper bound)
python scripts/04_run_reasoner.py reasoner.backend=vllm reasoner.state_source=describer   # the real thing

# 3. Train predictors (see Experiments for the full list)
python scripts/05_train_predictor.py predictor.cond_mode=action                 # DINO-WM-style baseline
python scripts/05_train_predictor.py predictor.cond_mode=action+delta           # ours, gold deltas

# 4. Compare
python scripts/06_evaluate.py --describer_probe --runs runs/predictor/action_gold runs/predictor/action-delta_gold \
    runs/predictor/action-delta_gold::runs/reasoner/vllm_describer   # same model, tested with LLM deltas

# 5. Every number for the report in one file
python scripts/07_collect_results.py
```

### What one transition looks like

`01_build_transitions.py` writes one JSON line per ALFRED high-level action:

```json
{"id": ".../trial_T20190907_154618_526741#1", "action": "PickupObject", "action_args": ["cd"],
 "action_type": "interact", "command": "take cd 1 from shelf 3",
 "instruction": "Grab the disc from the shelf above the table",
 "frame_t": "000000076.png", "frame_tp1": "000000091.png",
 "state_text_t":  "You are at shelf 3. On the shelf 3, you see a cd 1. You are holding nothing.",
 "delta_text":    "You pick up the cd 1 from the shelf 3.",
 "state_text_tp1":"You are at shelf 3. On the shelf 3, you see nothing. You are holding cd 1.",
 "facts_t": [...], "facts_tp1": [...], "delta_added": [...], "delta_removed": [...],
 "global_text_t": "...every dynamic fact in the room...", "global_text_tp1": "..."}
```

---

## Components

| Component | File | Trained? | Default |
|---|---|---|---|
| Encoder | `langwm/models/encoder.py` | frozen | `facebook/dinov2-small`, 224 px → 256 patches × 384 |
| Describer | `langwm/models/describer.py` | yes | 32-query resampler → soft prefix → `Qwen2.5-0.5B` + LoRA |
| Reasoner | `langwm/models/reasoner.py` | frozen | `Qwen2.5-7B-Instruct`, few-shot, backends `oracle / none / hf / vllm` |
| Delta encoder | `langwm/models/delta_encoder.py` | yes | frozen `all-MiniLM-L6-v2` + trainable MLP → `c_t` (256-d) |
| Predictor | `langwm/models/predictor.py` | yes | 6-layer ViT over patches, conditioning tokens + adaLN-zero, residual output |
| Validator | `langwm/models/validator.py` | no | latent MSE, cosine, gain over copy baseline, retrieval R@1 |

Design notes:

- **The Predictor starts as the copy baseline.** Its output head is zero-initialised, so ẑ_{t+1} = z_t at step 0. Training can only add to that.
- **`c_t` is not projected into the latent space** (as in the proposal). It is a conditioning vector the Predictor reads through an extra token and adaLN modulation.
- **Text has a fixed template**, so Describer and Reasoner outputs can be parsed back into facts and scored with precision/recall/F1 (`langwm/data/verbalize.py`). That gives a direct measure of "is the Reasoner right?" separate from "does it help the Predictor?".
- **Local vs global text.** ALFRED frames are egocentric, so the Describer is trained on what the agent can see: the current receptacle, what is in or on it, what is held, and object states. `global_text_*` (every dynamic fact) is also saved for the text-only world model baseline.

---

## Experiments

Every model and baseline from the proposal is a config switch:

| Run | Command overrides | Question it answers |
|---|---|---|
| Copy baseline | (reported automatically as `copy_mse`) | Does anything beat "nothing changes"? |
| **DINO-WM-style** (latent only) | `predictor.cond_mode=action` | Main baseline. If it beats ours, the idea fails. |
| **Ours, gold deltas** | `predictor.cond_mode=action+delta` | Upper bound: perfect language. |
| **Ours, full pipeline** | `predictor.cond_mode=action+delta predictor.delta_source=reasoner predictor.reasoner_run=runs/reasoner/vllm_describer` | The real system. |
| **ThinkJEPA-style** | run Reasoner with `reasoner.backend=hf reasoner.save_hidden=true`, then `predictor.cond_mode=action+hidden predictor.reasoner_run=runs/reasoner/hf_describer` | Does *readable* text matter, or only the LLM's hidden state? |
| Text-only world model | `04_run_reasoner.py reasoner.backend=vllm reasoner.state_source=global` (delta F1 in `metrics.json`) | Can an LLM alone track the whole state? |
| Language only | `predictor.cond_mode=delta` | Is the action token redundant with the text? |
| Empty text | `predictor.delta_source=reasoner predictor.reasoner_run=runs/reasoner/none_gold` | Same architecture with no information in the text. |
| Bag-of-words delta | `delta_encoder.backend=bow` | Does the sentence encoder matter? |
| Gold vs Describer input to Reasoner | `reasoner.state_source=gold` vs `describer` | How much do Describer errors cost? |

`06_evaluate.py` reports every metric **overall, for navigation vs interaction actions, and per ALFRED action**. Keep them separate in the report. A `GotoLocation` changes the whole view, but its text delta is one sentence ("You move from A to B"), so language can't say much there. Interaction actions (pick up, put, heat, cool, clean, toggle) are where the hypothesis should show up.

---

## Compute notes

- **Encoder caching** is a one-time pass, about 30k frames with DINOv2-S. Minutes on a 5070. At fp16 the cache is about 6 GB (256 × 384 per frame).
- **Describer**: Qwen2.5-0.5B with LoRA fits easily in 12 GB. Use `describer.lm_train=full` if there is headroom.
- **Reasoner**: 7B in bf16 is about 15 GB, which is tight on a 16 GB 5080. It runs only once per split and is cached, so run it with vLLM on the Colab A100, or locally with `Qwen/Qwen2.5-3B-Instruct`.
- **Predictor**: about 11M parameters at the defaults. Each run is a short job on one GPU.
- Set `wandb.enabled=true` to log to Weights & Biases. Every run also writes `log.jsonl` locally.

## Suggested split of work

| Track | Owns |
|---|---|
| Data | get the ALFRED images, cache latents, look at aligned examples by eye (`scripts/inspect_transitions.py --images_root ... --save_dir ...`) |
| Describer | step 2a; try `n_queries`, LoRA rank, full fine-tuning; report fact F1 |
| Reasoner | prompts, model choice, `state_source=describer`; report delta F1 per action |
| Predictor + eval | DINO-WM baseline first, then gold deltas, then Reasoner deltas; ablations table |

## Repo layout

```
configs/            default.yaml (real data), rtx5080.yaml (time-boxed, one 16 GB GPU), smoke.yaml (offline test)
langwm/data/        alfred_alfworld.py (alignment), verbalize.py (facts <-> text), datasets.py, synthetic.py
langwm/models/      encoder, describer, reasoner, delta_encoder, predictor, validator, actions
langwm/engine.py    shared train/eval loop pieces
scripts/            01..07 pipeline steps, run_all.ps1 + get_alfred_images.ps1 (Windows),
                    inspect_transitions.py (eyeball data), smoke_test.sh
data/transitions/   aligned ALFRED <-> ALFWorld transitions (output of step 1)
tests/              unit tests
```

## Known issues and next steps

- About 3% of trajectories fail to align (see above). They could be recovered by adding a fallback "take X" that skips the receptacle check.
- ALFWorld's `use desklamp` only sets `istoggled`, never `ison`. We map `istoggled` to "on".
- `GotoLocation` that targets the receptacle the agent is already at is a no-op in text space ("Nothing changes."), even though the camera may still move.
- Joint training of the Reasoner with the Predictor (schedule step 3, "potentially") is not implemented yet. A natural next step is LoRA on the Reasoner with the Predictor's loss, or rejection sampling of Reasoner outputs by Validator score.
- The ALFWorld planner often solves a task with a different plan than the ALFRED video (e.g. picks a different mug). That is why we replay ALFRED's own plan in TextWorld instead of using ALFWorld's expert. See the docstring in `langwm/data/alfred_alfworld.py`.

## References

Proposal references: ReAct (Yao et al. 2023), RAP (Hao et al. 2023), Wang et al. 2024 (LLMs as text world simulators), DINO-WM (Zhou et al. 2025), DINOv2 (Oquab et al. 2024), VLWM (Chen et al. 2025), Dynalang (Lin et al. 2024), Semantic World Models (Berg et al. 2025). Data: [ALFRED](https://github.com/askforalfred/alfred), [ALFWorld](https://github.com/alfworld/alfworld).
