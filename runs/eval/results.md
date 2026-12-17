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
