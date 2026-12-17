# Numbers for the report

## Data (ALFRED frames aligned with ALFWorld text)

| split | trajectories | aligned | rate | transitions |
|---|---|---|---|---|
| train | 3553 | 3449 | 97.1% | 20114 |
| valid_seen | 140 | 134 | 95.7% | 758 |
| valid_unseen | 134 | 131 | 97.8% | 736 |

## Describer (latent -> scene text)

Best validation fact F1 (valid_seen subset): **0.611** (val loss 0.236, epoch 1)
 (subset used for checkpoint selection only).

Fact P/R/F1 of generated scene text vs ALFWorld text, every frame of the split:

| split | frames | P | R | F1 |
|---|---|---|---|---|
| valid_seen | 892 | 0.515 | 0.513 | 0.483 |
| valid_unseen | 867 | 0.365 | 0.380 | 0.353 |

## Reasoner (scene text + action -> change text), fact-level F1

| reasoner run | split | P | R | F1 | n |
|---|---|---|---|---|---|
| hf_describer | valid_seen | 0.458 | 0.476 | 0.465 | 758 |
| hf_describer | valid_unseen | 0.382 | 0.408 | 0.391 | 736 |
| hf_describer_shots-first4 | valid_seen | 0.375 | 0.356 | 0.362 | 758 |
| hf_describer_shots-first4 | valid_unseen | 0.408 | 0.369 | 0.382 | 736 |
| hf_global | valid_seen | 0.660 | 0.699 | 0.673 | 758 |
| hf_global | valid_unseen | 0.663 | 0.704 | 0.675 | 736 |
| hf_global_shots-first4 | valid_seen | 0.873 | 0.725 | 0.775 | 758 |
| hf_global_shots-first4 | valid_unseen | 0.894 | 0.747 | 0.797 | 736 |
| hf_gold | valid_seen | 0.702 | 0.735 | 0.714 | 758 |
| hf_gold | valid_unseen | 0.689 | 0.728 | 0.704 | 736 |
| hf_gold_shots-first4 | valid_seen | 0.550 | 0.533 | 0.539 | 758 |
| hf_gold_shots-first4 | valid_unseen | 0.548 | 0.523 | 0.531 | 736 |
| none_gold | train | 0.004 | 0.004 | 0.004 | 20114 |
| none_gold | valid_seen | 0.005 | 0.005 | 0.005 | 758 |
| none_gold | valid_unseen | 0.004 | 0.004 | 0.004 | 736 |
| oracle_gold | valid_seen | 1.000 | 1.000 | 1.000 | 758 |
| oracle_gold | valid_unseen | 1.000 | 1.000 | 1.000 | 736 |

Per-action F1, hf_describer on valid_seen: CleanObject 0.23, CoolObject 0.17, GotoLocation 0.54, HeatObject 0.00, PickupObject 0.37, PutObject 0.48, ToggleObject 0.69

Per-action F1, hf_describer_shots-first4 on valid_seen: CleanObject 0.23, CoolObject 0.21, GotoLocation 0.38, HeatObject 0.00, PickupObject 0.37, PutObject 0.35, ToggleObject 0.85

Per-action F1, hf_global on valid_seen: CleanObject 0.88, CoolObject 0.67, GotoLocation 0.55, HeatObject 0.80, PickupObject 0.71, PutObject 0.89, ToggleObject 1.00

Per-action F1, hf_global_shots-first4 on valid_seen: CleanObject 1.00, CoolObject 0.96, GotoLocation 0.68, HeatObject 0.93, PickupObject 0.78, PutObject 0.91, ToggleObject 1.00

Per-action F1, hf_gold on valid_seen: CleanObject 0.65, CoolObject 0.75, GotoLocation 0.60, HeatObject 0.38, PickupObject 0.98, PutObject 0.73, ToggleObject 1.00

Per-action F1, hf_gold_shots-first4 on valid_seen: CleanObject 0.50, CoolObject 0.17, GotoLocation 0.39, HeatObject 0.93, PickupObject 0.96, PutObject 0.47, ToggleObject 1.00

## World model (Validator, latent space)

| run | split | MSE | copy MSE | gain vs copy | cos | R@1 | gain (nav) | gain (interact) | probe F1 (pred / true z) |
|---|---|---|---|---|---|---|---|---|---|
| action_gold | valid_seen | 2.0269 | 4.6151 | +0.561 | 0.7883 | 0.602 | +0.568 | +0.527 | 0.380 / 0.400 |
| action_gold | valid_unseen | 2.6219 | 4.5834 | +0.428 | 0.7181 | 0.270 | +0.433 | +0.397 | 0.256 / 0.226 |
| action-delta_gold | valid_seen | 1.9943 | 4.6151 | +0.568 | 0.7921 | 0.617 | +0.576 | +0.530 | 0.381 / 0.400 |
| action-delta_gold | valid_unseen | 2.6303 | 4.5834 | +0.426 | 0.7177 | 0.287 | +0.431 | +0.396 | 0.271 / 0.226 |
| delta_gold | valid_seen | 2.0512 | 4.6151 | +0.556 | 0.7856 | 0.578 | +0.564 | +0.515 | 0.378 / 0.400 |
| delta_gold | valid_unseen | 2.6168 | 4.5834 | +0.429 | 0.7179 | 0.272 | +0.435 | +0.392 | 0.263 / 0.226 |
| action-delta_empty | valid_seen | 2.0278 | 4.6151 | +0.561 | 0.7882 | 0.606 | +0.568 | +0.527 | 0.377 / 0.400 |
| action-delta_empty | valid_unseen | 2.6187 | 4.5834 | +0.429 | 0.7182 | 0.262 | +0.433 | +0.399 | 0.253 / 0.226 |
| action-delta_gold@hf_gold | valid_seen | 2.0054 | 4.6151 | +0.565 | 0.7906 | 0.617 | +0.574 | +0.522 | 0.378 / 0.400 |
| action-delta_gold@hf_gold | valid_unseen | 2.6358 | 4.5834 | +0.425 | 0.7168 | 0.284 | +0.432 | +0.384 | 0.268 / 0.226 |
| action-delta_gold@hf_describer | valid_seen | 2.0440 | 4.6151 | +0.557 | 0.7868 | 0.578 | +0.573 | +0.479 | 0.377 / 0.400 |
| action-delta_gold@hf_describer | valid_unseen | 2.6671 | 4.5834 | +0.418 | 0.7136 | 0.243 | +0.430 | +0.342 | 0.262 / 0.226 |
| action-delta_gold@hf_global | valid_seen | 2.0137 | 4.6151 | +0.564 | 0.7895 | 0.619 | +0.571 | +0.528 | 0.376 / 0.400 |
| action-delta_gold@hf_global | valid_unseen | 2.6265 | 4.5834 | +0.427 | 0.7176 | 0.277 | +0.432 | +0.394 | 0.273 / 0.226 |
| action-delta_gold@hf_gold_shots-first4 | valid_seen | 2.1223 | 4.6151 | +0.540 | 0.7773 | 0.588 | +0.546 | +0.513 | 0.376 / 0.400 |
| action-delta_gold@hf_gold_shots-first4 | valid_unseen | 2.6628 | 4.5834 | +0.419 | 0.7128 | 0.261 | +0.427 | +0.373 | 0.266 / 0.226 |
| action-delta_gold@hf_describer_shots-first4 | valid_seen | 2.1510 | 4.6151 | +0.534 | 0.7746 | 0.546 | +0.545 | +0.478 | 0.378 / 0.400 |
| action-delta_gold@hf_describer_shots-first4 | valid_unseen | 2.6881 | 4.5834 | +0.414 | 0.7104 | 0.226 | +0.426 | +0.338 | 0.261 / 0.226 |


### Gain over copy baseline by ALFRED action (valid_unseen)

| run | CleanObject | CoolObject | GotoLocation | HeatObject | PickupObject | PutObject | ToggleObject |
|---|---|---|---|---|---|---|---|
| action_gold | +0.283 | +0.213 | +0.433 | +0.310 | +0.430 | +0.409 | +0.085 |
| action-delta_gold | +0.275 | +0.187 | +0.431 | +0.278 | +0.436 | +0.406 | +0.070 |
| delta_gold | +0.298 | +0.210 | +0.435 | +0.257 | +0.422 | +0.409 | +0.068 |
| action-delta_empty | +0.284 | +0.215 | +0.433 | +0.308 | +0.432 | +0.414 | +0.062 |
| action-delta_gold@hf_gold | +0.233 | +0.152 | +0.432 | +0.168 | +0.436 | +0.389 | +0.070 |
| action-delta_gold@hf_describer | +0.197 | -0.031 | +0.430 | +0.135 | +0.361 | +0.388 | +0.050 |
| action-delta_gold@hf_global | +0.270 | +0.178 | +0.432 | +0.275 | +0.436 | +0.404 | +0.070 |
| action-delta_gold@hf_gold_shots-first4 | +0.212 | -0.062 | +0.427 | +0.278 | +0.432 | +0.376 | +0.070 |
| action-delta_gold@hf_describer_shots-first4 | +0.203 | +0.015 | +0.426 | +0.135 | +0.361 | +0.377 | +0.050 |

## Ablation: bag-of-words delta encoder (delta_encoder.backend=bow)

From `runs/eval_bow/`. One seed unless the run name says otherwise.

| run | split | MSE | copy MSE | gain vs copy | cos | R@1 | gain (nav) | gain (interact) | probe F1 (pred / true z) |
|---|---|---|---|---|---|---|---|---|---|
| action-delta_gold_bow | valid_seen | 1.9971 | 4.6151 | +0.567 | 0.7916 | 0.603 | +0.576 | +0.526 | 0.376 / 0.400 |
| action-delta_gold_bow | valid_unseen | 2.6206 | 4.5834 | +0.428 | 0.7188 | 0.272 | +0.433 | +0.396 | 0.269 / 0.226 |
| action-delta_gold_bow@hf_gold | valid_seen | 2.0674 | 4.6151 | +0.552 | 0.7840 | 0.580 | +0.560 | +0.512 | 0.376 / 0.400 |
| action-delta_gold_bow@hf_gold | valid_unseen | 2.6680 | 4.5834 | +0.418 | 0.7141 | 0.255 | +0.425 | +0.376 | 0.267 / 0.226 |
| action-delta_gold_bow@hf_describer | valid_seen | 2.1094 | 4.6151 | +0.543 | 0.7799 | 0.557 | +0.559 | +0.463 | 0.375 / 0.400 |
| action-delta_gold_bow@hf_describer | valid_unseen | 2.7122 | 4.5834 | +0.408 | 0.7095 | 0.226 | +0.423 | +0.319 | 0.265 / 0.226 |


## Second seed (train.seed=1) for the key comparison

From `runs/eval_seed1/`. One seed unless the run name says otherwise.

| run | split | MSE | copy MSE | gain vs copy | cos | R@1 | gain (nav) | gain (interact) |
|---|---|---|---|---|---|---|---|---|
| action_gold_seed1 | valid_seen | 2.0340 | 4.6151 | +0.559 | 0.7872 | 0.577 | +0.566 | +0.524 |
| action_gold_seed1 | valid_unseen | 2.6234 | 4.5834 | +0.428 | 0.7181 | 0.262 | +0.432 | +0.400 |
| action-delta_gold_seed1 | valid_seen | 2.0015 | 4.6151 | +0.566 | 0.7910 | 0.603 | +0.574 | +0.527 |
| action-delta_gold_seed1 | valid_unseen | 2.6160 | 4.5834 | +0.429 | 0.7191 | 0.296 | +0.434 | +0.402 |
| action-delta_gold_seed1@hf_gold | valid_seen | 2.0123 | 4.6151 | +0.564 | 0.7895 | 0.604 | +0.573 | +0.521 |
| action-delta_gold_seed1@hf_gold | valid_unseen | 2.6142 | 4.5834 | +0.430 | 0.7189 | 0.289 | +0.435 | +0.395 |
| action-delta_gold_seed1@hf_describer | valid_seen | 2.0371 | 4.6151 | +0.559 | 0.7869 | 0.590 | +0.572 | +0.493 |
| action-delta_gold_seed1@hf_describer | valid_unseen | 2.6365 | 4.5834 | +0.425 | 0.7164 | 0.280 | +0.434 | +0.365 |

Side by side (gain vs copy; interact / nav gain):

| run | split | seed 0 | seed 1 | mean | interact s0 / s1 | nav s0 / s1 |
|---|---|---|---|---|---|---|
| action_gold | valid_seen | +0.561 | +0.559 | +0.560 | +0.527 / +0.524 | +0.568 / +0.566 |
| action_gold | valid_unseen | +0.428 | +0.428 | +0.428 | +0.397 / +0.400 | +0.433 / +0.432 |
| action-delta_gold | valid_seen | +0.568 | +0.566 | +0.567 | +0.530 / +0.527 | +0.576 / +0.574 |
| action-delta_gold | valid_unseen | +0.426 | +0.429 | +0.428 | +0.396 / +0.402 | +0.431 / +0.434 |
| action-delta_gold@hf_gold | valid_seen | +0.565 | +0.564 | +0.565 | +0.522 / +0.521 | +0.574 / +0.573 |
| action-delta_gold@hf_gold | valid_unseen | +0.425 | +0.430 | +0.427 | +0.384 / +0.395 | +0.432 / +0.435 |
| action-delta_gold@hf_describer | valid_seen | +0.557 | +0.559 | +0.558 | +0.479 / +0.493 | +0.573 / +0.572 |
| action-delta_gold@hf_describer | valid_unseen | +0.418 | +0.425 | +0.421 | +0.342 / +0.365 | +0.430 / +0.434 |
