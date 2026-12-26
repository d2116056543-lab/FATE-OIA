# CI33 single-frame predicate witness experiment

All results use **one** frozen public `dinov2_vits14_reg4_pretrain.pth` encoder and one independently trained task head per method. A prediction combines the native and left/right-remapped views of that image (75:25). Separate comparison heads never vote together. RGB images are loaded at runtime. The backbone SHA-256 is `f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb`. The active CI33 experiment is not the legacy 32-slot mask head.

## Training contract

`scripts/ci33_full.py` uses all 16,082 training images in a fixed, checked order per epoch. The 4,572-image test split is for **development selection**, not independent testing. The task weights are initialized from scratch, not copied from the prior trained head. The encoder remains frozen. The stored thresholds come from the historical training-side cutoffs. The loader reads each original and obtains its reflected view in memory. Batch size is 30 originals; two images remain in the last batch. AdamW uses weight decay 0.03, a 0.32-epoch ramp to 0.00075 and cosine decay through epoch 4 to 0.000075, held thereafter. Gradients are clipped at norm 1 per block. Seed 282113. The global task starts at step 1; local evidence and conditional training start at step 538. From epoch 2 onward the evaluation head averages parameters over the same training trajectory. Selection requires Exp_mF1 >= 0.4849884497108696 before preferring higher Act_mF1, with Exp_mF1 as the tie breaker. Before feasibility, use the smaller of the two signed goal margins first and the sum of the macro F1 scores second. Ignore epoch 1, stop after five non-improvements or 12 epochs.

The 3,600 keys are dense. The retrieved positions vary per image; counts are fixed at 48 for each of 21 reasons and 96 for each action. This is not adaptive compute or evidence of spatial correctness. The visual side and the reason-conditioned side interact in the 16-state update. The training objective includes the global and local objectives, 0.5 times the two-task fused readout loss, and coefficients 0.25, 0.15, 0.20 and 0.05 for fused-action ordering, local ordering, reason ordering and separation. Training the fused path uses action-to-reason messages. At inference the reverse action correction is enabled and nine longitudinal reason outputs are replaced by a per-image KL projection against the 16,082-label prior. These two readout changes are not jointly optimized by backpropagation.

## Reproduction

For the original training workspace use the checked `online_src_e69274c54239` data/code snapshot as the working directory, its root and `tests` on `PYTHONPATH`, and a separate immutable script folder. Use the exact files in the run manifest's `scripts` mapping. The parent scripts are selected by `ci29_parent.modules` from the hashed CI28 archive; the historical scan, threshold and backbone digests are checked before training. Running directly from an unrestricted scripts folder changes the manifest. These commands describe that prepared experiment environment; the repository alone does not contain the BDD-OIA data or the historical archives.

```powershell
python -B -u ../ci29_fulltrain_bf3124d43f637933/ci33_full.py --root ../ci29_ci33full01
```

Do not run this command against a completed or running job. Use `--resume` only after confirming a stopped process and a matching, incomplete journal. `scripts/ci33_witness_trial.py` and `scripts/ci33_binding_trial.py` are separate 11,646-image training experiments with 1,312 calibration images excluded and 3,124 held-out images, all internal to the training set. They do not report the 4,572-image score. The fifth proposal changes the ranking normalization and compares individual conditional votes with additive, wrong-owner, no-cost and no-prototype controls. No aggregate of these heads is deployed.

## Inference and verification

Use the selected `epoch_XX.pth` from the CI33 full run, not a SplitRead head. The checkpoint contains the signed edges, fixed thresholds and training-only projection prior. No labels, training data, sibling head, experiment history or feature cache are needed for image inference. Exact saved-logit replay is checked on the original evaluation hardware and batch protocol; CPU and GPU arithmetic need not be bitwise identical.

```powershell
python -B scripts/ci33_image.py --head $head --encoder $encoder --device cpu data/1.jpg
python -B scripts/ci33_witness_check.py
python -B scripts/ci33_binding_check.py
python -B scripts/ci33_integrity_check.py --data ../neon27 --epoch 4
python -B scripts/ci33_full_verify.py --data ../neon27
python -B scripts/ci33_query_verify.py --data ../neon27
python -B scripts/ci33_binding_verify.py --data ../neon27
```

The last four commands require local experiment archives. The full verifier is pinned to the specific original CI33 run identity. It checks ordered membership, training-only priors, shuffled order, checkpoint and raw predictions, active paths and count-based scores. `ci33_room.py` reports non-deployable limits using labels for diagnosis only. `ci33_query_probe.py` intervenes exclusively on the address condition or the multiplicative term while preserving the original scorer input and reason features. `ci33_pair_audit.py` counts all same-action positive/negative pairs across filename prefixes without selecting on either model. File prefixes are a proxy, not known independent driving scenes. Paired intervals are conditional on the selected weights; they do not correct test reuse or account for optimization randomness.
