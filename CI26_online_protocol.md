# CI26: joint acquisition before primary convergence

This is a new entry point on `research/vetra-conditional-innovation26`. The
reference branch at `b603b32c062df1ced347601f34d2784094f9bf98` is not the
training target. No reference checkpoint, feature cache or distillation is used.

## Change in the experiment

The old `--joint-evidence` built an observation student without route, approval
or shadow. A sampled first read supplied context but did not change initial
scores. The 20 initial evaluations were not full-policy results. The strongest
single initial epoch by mean macro F1 was 7 (0.725791 / 0.402342); epoch 20
was 0.705149 / 0.378799. Patience 5 would have stopped after epoch 12.

A separate frozen-primary pilot on 4,572 development test images gave:

| Arm | Act_mF1 | Exp_mF1 | 0 / 1 / 2 reads |
|---|---:|---:|---:|
| Initial, averaged epochs 4-8 | .727238 | .406664 | 4572 / 0 / 0 |
| Prior approach repeated | .726880 | .407558 | 2975 / 1597 / 0 |
| Reachable crossing regret | .728403 | .410381 | 3217 / 1265 / 90 |
| Plus aligned training prefixes | .728403 | .410121 | 3210 / 1268 / 94 |
| Plus unconditional terminal regression | .728228 | .410247 | 2119 / 2203 / 250 |

The paired source-cluster intervals for regret vs repeat included zero on
both macro scores. More second reads did not imply better scores. These are
pilot results, not results for the new trainer. The new trainer uses reachable
regret and retains the conditional event model rather than terminal regression.

## Training contract

- Single frame, full 16,082 RGB examples in each training epoch, seed 20260806.
  Test only (4,572), including model selection: internal development, not a blind test.
  The 1,625-row train-side calibration subset is part of the full training pass.
- Frozen public DINO; task model and both acquisition steps initialized from scratch.
  BF16, SDPA, AdamW, 15 images x 2 microbatches = 30, 537 updates including the last 2 images.
  LR peaks: primary 0.00020, evidence/contribution/reason 0.00015, policy 0.00040.
  Joint policy clip 0.5, independent of Replay primary cap 0.25 and global cap 1.0.
- Warm up for 537 updates. Cosine LR horizon and hard cap 12 epochs, floor ratio .15.
  Replay counterfactual supervision ramps from half an epoch to the start of epoch 3.
  At the start of epoch 2 both action/reason residual scales reach 1.0/0.6.
- Epoch 1 trains the base, predicate-conditioned sites, writer and conditional
  prediction with the guided observation loss at weight .05. There is no policy
  selection in this epoch. Do not read its untrained policy score as evidence of gain.
- At epoch 2, enable the entire policy. If `u` is the zero-based optimizer update,
  `r=clamp((u/537-1)/2,0,1)`. Joint weight = `.05+.15*r`, navigation multiplier
  = `.1+.9*r`, exploratory first-prefix probability = `.5-.4*r`. Steady at epoch 4.
  Each epoch's end-of-epoch train-side decoder is used for evaluation and the next
  epoch's loss. Flip and train forwards must use separate autocast weight caches.
- Both steps retain four operators for each of 25 questions. Only the training
  losses score the full legal menu. The hard policy compares one- and two-step
  net value, including expected fee (`.0025` per read). An exploratory prefix
  changes the sampled question, not the right to edit a label. Non-exploratory
  STOP and one-read commitments exclude the second loss. Deployment never explores.
- Each step trains the factual writer and a state-only control with equal mass on
  reachable correct and incorrect labels. The margin buffer is capped by available
  headroom. Add .2 times matched displacement ranking, .1 conditional prediction,
  .25 independent approval and .25 immediate route loss. The first step also learns
  .25 times the navigation multiplier times three counterfactual rollouts (two
  leading candidates plus one random alternative). Compensate for computing this
  term on the first microbatch only. Average the step losses before the joint weight.
- Decisions use no labels. Historical content and trainable visual support stay
  differentiable; the baseline logits, approval targets and counterfactual targets
  do not. Hard selection is trained by outcome supervision, not by claiming a
  gradient through argmax. Updating the shared representation can affect both tasks.

## How to run and verify

From the deployed source directory on the Windows training host, with the project
root in PYTHONPATH and `E:/Anaconda/envs/sbw39/python.exe` as Python:

```powershell
python -B -u -m fate_oia.engine.train_ci26_online --root ../online_smoke3 --gate ../online_gate3.json --batch 15 --commit <revision> --smoke
python -B -u -m fate_oia.engine.train_ci26_online --root ../online_full16082_v1 --gate ../online_gate3.json --batch 15 --commit <revision>
```

Use distinct names for a fresh experiment. Only append `--resume` to the second
command when resuming its own checkpoint. The gate verifies source, batch and
smoke evidence hashes. The smoke uses 600 train images on an accelerated clock,
including an independent next-update reload, an unforced test subset and explicit
budget/authorization controls. Its scores do not enter selection.

Each epoch stores test names, labels, initial and final probabilities, calibrated
thresholds, spent reads and predictions. `epoch_comparison` reports no-read vs
actual policy, corrected/harmed counts and both deltas. Starting at epoch 2,
maximize `(Act_mF1+Exp_mF1)/2` on the same complete endpoint. Ties do not reset
patience. Stop at five consecutive non-improvements or the hard cap. Persist
optimizer, RNG, support, decoder, policy, Replay memory, CF slots and selection
state together. Reload and replay best before exporting. The scientific target
is simultaneous `Act_mF1 >= .750` and `Exp_mF1 >= .420`, not the sum of two peaks.
Positive full-vs-initial deltas measure the inference policy contribution, not a
matched-training causal ablation or proof of faithful explanations.
