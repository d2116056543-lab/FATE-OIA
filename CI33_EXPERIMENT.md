# CI33 single-frame predicate witness experiment

The original full run uses **one** frozen public `dinov2_vits14_reg4_pretrain.pth` encoder and one independently trained task head per method. A prediction combines the native and left/right-remapped views of that image (75:25). Separate comparison heads never vote together. RGB images are loaded at runtime. The backbone SHA-256 is `f433177089a681826f849f194ece3bb48f4d63fb38d32fc837e3dc7a4e5641fb`. The active CI33 experiment is not the legacy 32-slot mask head. Subsequent visual-weight interventions are separate adaptation studies, not repeats of the original run.

## Single-checkpoint adaptation and readout controls

The archived epoch-12 endpoint is 0.7581523268 / 0.4984495910 (action/reason macro F1). Compare against a replay on the same device as well as against this archive. Never use a second checkpoint, newly fitted cutoffs or test labels to construct an update. The objective is action macro F1 >= 0.760000 and reason macro F1 >= 0.4849884497, preferably also exceeding 0.4984495910. Repeated development-set evaluation does not constitute a blind test.

From the directory containing `neon27` and `vetra_ci26`, on Windows with the historical archives and CUDA runtime available:

```powershell
python -B vetra_ci26/scripts/test_ci33_predicate_bridge.py
python -B vetra_ci26/scripts/ci33_local_rgb.py --data neon27 --images <RGB_ROOT>
python -B vetra_ci26/scripts/ci33_tail_trial.py --data neon27 --root neon27/ci33_tail01 --micro 5 --smoke
python -B vetra_ci26/scripts/ci33_tail_trial.py --data neon27 --root neon27/ci33_tail01 --micro 5
python -B vetra_ci26/scripts/ci33_tail_stability.py --root neon27/ci33_tail01
python -B vetra_ci26/scripts/ci33_tail_risk.py --data neon27 --root neon27/ci33_tail01
python -B vetra_ci26/scripts/ci33_tail_verify.py --data neon27 --root neon27/ci33_tail01
python -B vetra_ci26/scripts/ci33_tail_attribution.py --data neon27 --root neon27/ci33_tail01
python -B vetra_ci26/scripts/ci33_tail_export.py --data neon27 --root neon27/ci33_tail01
python -B vetra_ci26/scripts/ci33_mid_probe.py --data neon27 --root neon27/ci33_mid01 --micro 10 --smoke
python -B vetra_ci26/scripts/ci33_mid_probe.py --data neon27 --root neon27/ci33_mid01 --micro 10
python -B vetra_ci26/scripts/ci33_mid_gate.py --data neon27 --root neon27/ci33_mid01
python -B vetra_ci26/scripts/ci33_mid_verify.py --data neon27 --root neon27/ci33_mid01
python -B vetra_ci26/scripts/ci33_mid_signal.py --data neon27 --root neon27/ci33_mid01
```

Use new output folders for a fresh run and update dependent paths as a unit. Do not run a new job on an existing directory. A stopped trial can resume at its last complete journal under the identical manifest with `--resume`. The tail experiment averages gradients over 1,920 images, preserving each full 30-pair objective across microbatches. Calibration uses 1,312 training images with different prefixes, already seen by the original full model. If no nonzero step improves mean normalized calibration BCE, the minimum nonzero result is a stress test only. The independent verifier recounts 4,572 paired predictions, the per-label equal-volume TP contrasts and prefix-paired uncertainty, with no development-label fitting. `train_risk_checked.json` supersedes the earlier diagnostic with inconsistent units; both logit and probability decompositions must reproduce the same measured macro change.

The separate block-7 probe uses only the public encoder and 11,646 images. Train five readouts plus two disjoint prefix halves in one image pass. Actual activation moments and channel admission use the 1,312 calibration images. No held-out data update occurs in the visual encoder. The 3,124-image validation analysis cross-fits an incremental diagnostic using the earlier four-epoch pilot scores. It is not an inference checkpoint. The label-shuffle control preserves all four action bits and joint reason counts, while the spatial negative control preserves all channel histograms. Grouped AP and mirror overlap cannot prove ground-truth localization.

If `gate.json` admits spatial channels, `ci33_bridge_trial.py --data neon27 --mid neon27/ci33_mid01 --root neon27/ci33_bridge01 --micro 3` checks directional derivatives on 1,920 fitting images (use `--smoke` first). No test images enter that computation. At zero injection, the shared derivative at the seventh-block input to the remaining layers serves all four map interventions exactly. Check the direct VJP, the sign of cross-prefix transfer and the same-strength alternatives before any finite training claim. Only the spatial write path is considered here: there is no evidence that a last-block basis transfers to earlier blocks.

## Finite perturbation results

The six-arm RGB replay matched all parent decisions (4,572 images). All three nonzero relative norms lost against zero on training-side BCE. The 0.005 step below is a stress test only, not a candidate selected by the best development label score. Actions and reasons are macro F1. Correction/harm counts are changed bits relative to the replayed parent.

| Arm | Action | Reason | Action fixes / harms | Reason fixes / harms | Equal-count TP (A/R) |
|---|---:|---:|---:|---:|---:|
| Parent | .758152 | .498450 | 0/0 | 0/0 | 0/0 |
| Shared alone | .739779 | .493420 | 611/653 | 745/901 | -21/-33 |
| Generic | .738703 | .492536 | 619/679 | 765/990 | -23/-47 |
| Random | .739763 | .493231 | 610/652 | 745/910 | -21/-32 |
| Sham | .739799 | .493018 | 619/662 | 764/958 | -24/-49 |
| Role | .739479 | .492809 | 604/654 | 739/925 | -20/-41 |

Of 1,258 action changes by the role update, 1,240 also changed under the shared update alone, including 642 of 654 harms. Across images the per-class mean shift explains 74.10% of the squared action-logit change. The action macro difference decomposes into -0.014858 from predicted volumes and -0.003815 from order. The paired 95% prefix interval for the total is [-.024185, -.013090]. These are conditional, descriptive contrasts rather than separate causal contributions. Stop this update family. Do not reuse the common component just because its half-split cosine is higher.

## Predicate-conditioned modulation

The first-stage weak-label check tests image-level AP against preserved-action and full-label permutations, top-48 against global pooling, and reflection overlap against a matched negative control. Half-split probes use disjoint source prefixes (5,757 / 5,889 images). The first stage can close every extra spatial channel. This never removes any of the original 21 explanation outputs. At least five channels must satisfy the preregistered local screen for a spatial modulation. The all-25-score residual check in `ci33_mid_signal.py` reports a second, stricter diagnostic. It cross-fits on the 3,124 pilot images by source prefix. It does not fit a deployed score mixer.

When at least one channel is admitted, run the following on the same CUDA device. `ci33_mod_trial.py` also collects the original spatial-bridge derivatives, if present, in that same pass. Do not repeat the standalone bridge job then. A smaller-than-five set can be characterized in the derivative report but does not enter the multiplicative spatial path.

```powershell
python -B vetra_ci26/scripts/ci33_mod_trial.py --data neon27 --mid neon27/ci33_mid01 --root neon27/ci33_mod01 --micro 3 --smoke
python -B vetra_ci26/scripts/ci33_mod_trial.py --data neon27 --mid neon27/ci33_mid01 --root neon27/ci33_mod01 --micro 3
python -B vetra_ci26/scripts/ci33_mod_finite.py --data neon27 --mid neon27/ci33_mid01 --source neon27/ci33_mod01 --root neon27/ci33_modfinite01 --smoke
python -B vetra_ci26/scripts/ci33_mod_finite.py --data neon27 --mid neon27/ci33_mid01 --source neon27/ci33_mod01 --root neon27/ci33_modfinite01
```

For each source half use 960 original images with their reflected views, never treating the views as independent observations. Let H denote the residual stream actually passed to block 8, X its normalized patch features, and E the admitted probe maps. Form a 16-dimensional orthonormal basis U of the second moment of the spatially averaged derivatives with respect to H. Every derivative is taken from the complete paired loss on 30 originals; it is not a single-image loss. Instead of keeping features, accumulate per-channel sums of X-transpose times the evidence-weighted, spatially centered derivative. Contracting each matrix on both sides with U recovers the exact zero-step modulation gradient. Check both independently estimated bases on opposite halves and compare directions in **the same coordinates**. No correspondence between independently signed eigenvectors is assumed.

The primary finite diagnostic writes `0.15 * center((X U) * tanh(E W)) U^T` to patch tokens only, with a per-view norm cap of 5%. W has 16K parameters for K admitted channels, excluding previously fitted probe weights and the frozen parent. Spatial centering is after multiplication. Neither that nor freezing the parent guarantees zero logit drift. Match the true write norm on each view for random basis, same-action sham supervision, additive and (if applicable) position-permuted arms. The sham projection was trained by top pooling; using its map mean is not a separate globally pooled sham training run. Do not attribute differences solely to semantics. This tests one normalized update, not iterative multi-objective training. The 1,312-row finite score is on training data and must not be reported as deployment performance.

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

## Evidence ledger

The selected 12th epoch scored .7581523267660536 / .7766138536074375 / .4984495909995304 / .634639207184887 (action macro/micro, reason macro/micro). Relative to SplitRead, action and reason true positives increased by 24 and 49 at the original per-class positive counts. Same-weight static queries scored .757810 / .497042, but conditioning lost one action TP at matched counts. Do not attribute the entire gain to conditional address selection. The checkpoint SHA-256 is `debe2317c4f9a485942aae0396e075e1969986f27e59ddc1d5547450a209d5ed`.

All subsequent four-epoch screens compare against .754111 / .505474 on 3,124 training-side examples. Per-predicate binding (.744522, -51 action TP), query centering (.752962, -10), frozen conditional complements (.755123, -6) and spatial context (.754697, +1) failed promotion. `ci33_align_trial.py` tests the bidirectional training readout separately (.756088 / .504045, +7/-2) from the four disentangled variants. The shared donor variant (.753126 / .504690) gained 132 matched-count TPs relative to a product swap but lost 11 relative to a query swap. `ci33_square_trial.py` uses original minibatches in both passes to preserve exact replay. Within each action, four different prefixes form a unit. The 1,003 units cover 2,370 distinct images; a positive stop contrast was not stronger than sham training.

`ci33_coalitions.py` enumerates 8 + 64 + 64 + 64 terminal message subsets. Since action macro F1 is separable here, the label-assisted ceiling over all static subsets is .7591924254 on the development split (.7588205543 with reflection symmetry). This is not a deployable score. It rules out static terminal deletion at fixed scores and cutoffs, not predicate redesign. No label-selected mask is exported. The training-side pruning rule yielded only +1 matched-count TP and was rejected.

`ci33_acr_trial.py` compares seven independent heads from equal initialization, activating asymmetric condition remixing at step 390. The original run stopped at its second gradient probe: adding zero to a Boolean mask caused integer indexing. `ci33_acr_check.py --data ../neon27` tests all 1,167 active batches on CPU. The GPU smoke uses the actual step-584 batch, which had 222 eligible paired slots and no invalid sources; the old guard reported 18 hits. A new run starts from fresh weights, and `ci33_acr_verify.py` checks the original trained head hash, raw predictions, paired donors, counts, gradient isolation and same-weight interventions.

`ci33_boundary_trial.py` performs frozen RGB interventions on the original four-epoch pilot only. Compare the unmodified 96 reads to full and tail reads, a spatial cap against a matched replacement, 72+24 predicate-conditioned reads against a sham owner and next-nearest addresses, and reciprocal 384-total budget allocations. Simultaneous edits require exact 16-state recomputation. Control heads are never averaged into one prediction. `ci33_boundary_check.py` verifies support, mass and geometry; `ci33_boundary_verify.py` checks archive identity, RGB output reproduction, per-label ledgers and prefix bootstrap. Neither method implies a speedup of the frozen encoder.

## Follow-up evidence screens

These are **not** scores of the selected 12-epoch model. The 4-epoch reference is .754111 / .505474 on 3,124 training-side images, disjoint by filename prefix from 11,646 fitting and 1,312 calibration images. The screening split has been reused; report matched positive-count TP changes as diagnostics, never as a deployed cutoff rule. All scores below are action / reason macro F1, one head at a time.

| Screen | Observed scores | Decision |
| --- | --- | --- |
| MJS | independent .752154/.500128; unlinked .752829/.478850; joint .750221/.490372; leave-one-out .749471/.491552 | Joint gained 17 reason TP at matched counts but lost 9 action TP. |
| DPR | remove damping .751352/.503370; protected .750687/.504064; shuffled .750452/.507836; coupled .754569/.502418 | Coupled gained 1/4 matched TP, not dual macro improvement. |
| ZERO | latent .745776/.506487; ordinary .748133/.504559 | Latent support AP .061644 vs .217536 original; at matched counts still -25 action TP. |
| COMOMENT | correct-side .753597/.494118; wrong-side .753985/.505517 | Fixed-address interaction lost 2/1 matched TP. One-step fit on calibration images only. |
| VSPACE | outside value span .754121/.499104; value span .755357/.500851 | Calibration BCE chose .15. Outside-span residual gained 0/-6 matched TP, left +3 and right -3. |

The original local term increased support AP from .168013 to .217536. Restricting the comparison to positive owner actions, support AP rose from .409591 to .433173. Reverting only lateral inputs of the final reason-to-action message to global scores gave .754168 (+1 matched action TP). This is not ablation of the earlier conditional read. Do not attribute a global score gain to the terminal message or to dynamic address selection alone.

Run from the checkout with the original experiment tree at `$data`, `scripts` on `PYTHONPATH`, and the corresponding RGB, parent and metadata inputs. Trial roots are fresh directories on the training host, separate from any archived verifier inputs. Use `--smoke` first on the trial commands. The verification commands below require complete, named archives including the original prediction arrays, not just the compact JSON reports.

```powershell
python -B scripts/ci33_mjs_trial.py --root $mjsRoot
python -B scripts/ci33_dpr_trial.py --root $dprRoot
python -B scripts/ci33_zero_trial.py --root $zeroRoot
python -B scripts/ci33_vspace_trial.py --root $vspaceRoot
python -B scripts/ci33_comoment.py --data $data --root $comomentRoot
python -B -c "import sys; from pathlib import Path; from ci33_mjs_verify import verify; d=Path(sys.argv[1]); print(verify(d,d/'ci29_ci33mjs01')['admit'])" $data
python -B scripts/ci33_dpr_verify.py --data $data
python -B scripts/ci33_zero_verify.py --data $data
python -B scripts/ci33_zero_rank_verify.py --data $data
python -B scripts/ci33_comoment_verify.py --data $data --root $comomentRoot
python -B scripts/ci33_vspace_verify.py --data $data
python -B scripts/ci33_readout_audit.py --data $data
python -B scripts/ci33_readout_path.py --data $data
```
