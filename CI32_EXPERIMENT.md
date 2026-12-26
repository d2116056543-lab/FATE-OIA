# CI32: paired predicate screens on single-frame BDD-OIA

These are research screens, not a replacement for the CI30 deployed endpoint. The pilot is the four-epoch head `89daeb82...`, 11,646 fit / 1,312 calibration / 3,124 held-out training images grouped by source prefix. Never compare its absolute metrics to the 12-epoch full-training head. No image feature cache or second voting model. Do not pass the held-out labels to the predictor. The four metrics are action macro/micro and reason macro/micro F1. The 25 training-side cutoffs, 75:25 mirror handling and CI30 signed messages are locked.

## Reproduction

Use the CI29/30 audited remote environment, the original `online_src_e69274c54239` as cwd and on `PYTHONPATH`. It needs the CI27 scan, CI28 frozen source modules, checkpoints, DINO and CI29 replay files in its parent directory. `ci29_parent.prepare` verifies those dependencies and fails closed. Snapshot files are imported from a separate immutable directory `S` above the online source. For each step stage only required scripts; every `.py` in that snapshot contributes to its identity. Run attached with the existing PyTorch environment, one BLAS thread, and a new output directory per run. Never reuse an output directory for training.

```powershell
# S is the chosen immutable snapshot. Use a new run suffix, not an existing artifact.
python -B -u $S/ci32_ground.py --mode pilot --root ../ci29_ground_new
python -B -u $S/ci32_read.py --mode pilot --source ../ci29_ground_new --root ../ci29_read_new
python -B -u $S/ci32_rank.py --root ../ci29_read_new
python -B -u $S/ci32_transfer.py --root ../ci29_read_new
python -B -u $S/ci32_trial.py --mode pilot --source ../ci29_ground_new --root ../ci29_route_new
python -B -u $S/ci32_trial.py --mode pilot --interface --source ../ci29_ground_new --root ../ci29_interface_new
python -B -u $S/ci32_trial.py --mode pilot --roles --root ../ci29_roles_new
python -B -u $S/ci32_challenge.py --root ../ci29_roles_new
```

The `--roles` screen does not consume a spatial checkpoint or any BDD100K reference-frame annotation. The two geometry readers do: `ci32_ground` trains on 4,446 auxiliary BDD100K images with their own spatial annotations, with 487 different references for auxiliary validation. Never transfer the reference boxes to a different OIA frame. Only the true arm is the candidate; all other weights and interventions are independent controls. In all three screens the RGB parent and backbone are frozen. Each two-epoch reader uses seed 282113, batch 30, AdamW, peak LR .00065, WD .03, 30-step warmup and cosine decay. First-step parameter changes, gradient paths, full epoch orders and parent replay are checked. No hyperparameter selection using the official test.

`ci32_trial` saves `reader.pth`, `gradients.json`, `manifest.json`, `events.jsonl`, `pred.npz`, `edits.npz` and `COMPLETE.json`. After a lost terminal first confirm the original process is gone, both coverage events exist and there is no finished prediction archive. Only then use `ci32_recover.py --root RUN --snapshot S --source GROUND` from a separate directory; omit source for roles. Recovery checks the complete original source and checkpoint and performs **evaluation only**. Use the specific original snapshot for that run, not a later entry point. The first route snapshot corresponds to `d4ed816`.

## Verification

On the local research machine set `D` to the directory containing the source-checked `ci29_single_pilot01` and `ci29_single_pilot02` exports. Copy the manifest, completion, events, gradients and packed decisions from the finished run with digest checks. On the remote, `ci32_challenge.py` checks all scores and packed decisions against full predictions. Locally:

```powershell
python -B scripts/ci32_modes.py --root $D
python -B scripts/ci32_verify.py --root $D/ci29_roles_new --ref $D/ci29_single_pilot01
python -B -m unittest discover -s scripts -p 'test_ci32*.py'
python -B -m unittest discover -s scripts -p 'test_ci30*.py'
```

Verify the two spatial readers the same way. `ci32_verify` recomputes per-label confusion counts and checks off, action-only and reason-only paths. `ci32_modes` and `strata.json` use true labels solely to characterize errors after prediction, not to route. The set of near pairs can reuse images; it is not an independent sample of that size. `oracle_only` restricts a truth-aware selector to accepting a subset of the candidate's changed decisions. It is not an attainable score. Report source-paired 4,000-resample intervals as descriptive because the same holdout has already informed design. Reason classification F1 is not an intervention-based faithfulness metric.

## Locked transfer and role diagnostics

Use the roles snapshot containing only `ci29_parent`, `ci30_audit`, `ci30_predicate`, `ci32_ground`, `ci32_roles`, `ci32_route` and `ci32_trial` Python sources. Keep the diagnostic `ci32_role_audit.py` and challenge scripts outside that directory. `Q` holds the standalone role audit. `C` holds `ci32_challenge`, `ci32_rank`, `ci30_audit` and `ci30_predicate` and their dependencies. The same immutable reader source is used for both sizes. This tests transfer to a frozen epoch-12 parent, not end-to-end training from scratch. Both views share a single set of weights. No auxiliary branch votes in the main prediction.

```powershell
python -B -u $S/ci32_trial.py --mode full --roles --root ../ci29_roles_full_new
python -B -u $C/ci32_challenge.py --root ../ci29_roles_full_new
python -B -u $Q/ci32_role_audit.py --root ../ci29_roles_new --snapshot $S
python -B -u $Q/ci32_role_audit.py --root ../ci29_roles_full_new --snapshot $S
# Local, after copying and verifying the ledgers:
python -B scripts/ci32_verify.py --root $D/ci29_roles_full_new --ref $D/ci29_single_full01
```

The full run uses 16,082 training images twice (1,074 updates), then evaluates the 4,572 development-test images. This test has already influenced model selection in the parent project. Primary arm: `real`. Predefined narrower intervention: `front_only`. Never search thresholds, scales or a mixture of these arms on the development scores. Acceptance requires action macro F1 >= .760000 and reason macro F1 >= .4849884497108696 on the same arm. Keep the parent otherwise.

The role audit reloads the exact reader, verifies its source identity, parent and backbone hashes and replays RGB. Conditional AUC uses the unmirrored view on action positives. For forward/stop it excludes overlapping or unspecified causes, and for turns it separates observed explicit support from all other positive examples. It is not action AUC. For the diagnostic action bound, the two experts' logit changes bracket every convex mixture in survival space. Each view and action may independently take its lower or upper endpoint. An oracle that knows the labels can repair a decision only when the threshold lies between endpoint scores or the entire interval is correct. A second oracle also has the option to skip. These upper bounds apply to the frozen experts and fixed thresholds only, not to new evidence, retrained experts, or jointly attainable deployment metrics.

## Further training-side screens

`ci32_replace.py` is a pilot-only zero-training diagnostic. Subtract the old image-only reason message and add the new image-only message, canceling the reverse action update before transmission. It cannot fit on the development test. The `--snapshot` for this diagnostic is the roles snapshot above.

`ci32_adapt.py` uses the four-epoch pilot and its existing SplitRead head, not the epoch-12 parent, not the new roles reader. `A` is a dedicated snapshot with `ci29_parent`, `ci30_predicate`, `ci30_audit`, `ci32_ground`, `ci32_rank`, `ci32_challenge`, `ci32_adapt`. `V` is a separate verifier snapshot with `ci30_predicate`, `ci30_audit`, `ci32_verify`, `ci32_rank`, `ci32_challenge` and `ci32_adapt_verify`. The auxiliary membership hash is pinned to the original ground pilot. Use a new output name for each run. An evaluation-only restart requires the original manifest and complete adapter checkpoint, and no live writer.

```powershell
python -B -u $Q/ci32_replace.py --root ../ci29_roles_new --snapshot $S
python -B -u $A/ci32_adapt.py --root ../ci29_adapt_new --source ../ci29_ground_new
python -B -u $V/ci32_adapt_verify.py --root ../ci29_adapt_new --ref ../ci29_single_pilot01 --scores-only
# Local: collect manifest.json, COMPLETE.json, events.jsonl, projection.json,
# score_audit.json and edits.npz. The raw logits and checkpoint stay remote.
python -B scripts/ci32_adapt_verify.py --root $D/ci29_adapt_new --ref $D/ci29_single_pilot01
```

One epoch, 389 paired steps, rank 8 on Q/K/V/O in the last three blocks, scale 16/8, 73,728 adapter parameters. The frozen original head stays identical. Global and local task values receive a gradient path to the adapted last layer while the original query conditioning remains detached. The auxiliary loss uses the five reference-image channels 0/1/2/3/7. It projects away the component opposing the current joint task gradient and caps the auxiliary norm at 25% before AdamW. This does not guarantee a non-conflicting optimizer step or improvement on either task. Measure each arm with a correct-label linear probe (no auxiliary gradient into the OIA-only or displaced control from that probe). An additional displaced-label probe supplies the displaced arm's auxiliary gradients. Reference IoU is diagnostic, not spatial ground truth on OIA. No auxiliary probe or routing head survives in the merged action/reason forward. `ci32_adapt_verify.gates` encodes the exploratory advancement rule, not a test-set model selection rule.
