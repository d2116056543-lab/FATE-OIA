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

## Which predicate pathway can change a decision?

The fixed epoch-12 witness was replayed from all 4,572 RGB images on a second GPU. The maximum view logit difference was .0430384 and 0 of 114,300 decoded bits differed. The same-action support AP rose from .410881 to .434693 and restriction AP from .684511 to .697422 after the local term. Turning on just the lateral local part of the terminal message corrected 9 and hurt 11 action bits. On matched, opposite-label, different-prefix boundary pairs the local increment ranked the allowed frame higher .3740/.6480 of the time for left (unreported/reported), .3767/.5490 for right. Predicted instead of annotated groups gave .4810/.5056 and .4702/.4308. No group labels enter deployment.

| Query input / terminal lateral message | Act macro | Exp macro | Action corrections / harms vs live |
| --- | ---: | ---: | ---: |
| live / complete | .758152 | .498450 | 0 / 0 |
| live / global only | .758381 | .498450 | 11 / 9 |
| fixed / complete | .757810 | .497042 | 201 / 254 |
| fixed / global only | .758666 | .497042 | 209 / 254 |

At the same cutoffs, even a label-assisted, bitwise switch of just the lateral terminal component reaches at most .759182. The analogous query switch has an oracle ceiling of .773247, or .767469 at the original class volumes; 3,211 of 3,412 action errors remain wrong under both queries. These are diagnostic upper bounds, **not reported model scores**. The fixed query still sees image-dependent keys and the scorer still sees real predicates. The development split was used to select epoch 12.

The JEC screen retrains eight independent four-epoch heads, with 389 global warm-up steps followed by 1,167 joint steps. No predictions are pooled. The six pair terms add 512 zero-initialized parameters over the original head; the coarse field already models 16 states. `joint` is compared with wrong-pair `sham`; the annotation-selective training variant `select` is compared with an equal-coverage shifted mask `permuted`. The gradient projection protects only shared key/value, position and reason-query gradients, not AdamW's complete update. `ci33_jec_verify.py` defines the screening gates and checks the replay against independent marginalization. This is not evidence that changing the calibration thresholds helps.

The frozen lift probe instead subtracts a zero-condition query score from the live score, aligns the **difference** between the two existing views, and adds the symmetric part to the native zero-condition score before top-96. Controls align the whole score, displace the differential by eight cells, or replace the aligned action identity. A separate diagnostic learns on 1,312 calibration images only and assesses if address features can recognize useful switches on the 3,124 prefix-disjoint images. An action-wise switch of previously marginalized scores is a diagnostic, not a coherent 16-state prediction.

```powershell
python -B scripts/ci33_boundary_pairs.py --data $data
python -B scripts/ci33_jec_reference.py --data $data --root $referenceRoot
python -B scripts/ci33_switchroom.py --data $data --full
python -B scripts/ci33_jec_trial.py --root $jecRoot --smoke
python -B scripts/ci33_jec_trial.py --root $jecRoot
python -B scripts/ci33_jec_verify.py --data $data --name ci29_ci33jec01
python -B scripts/ci33_lift_rgb.py --data $data --root $liftRoot --smoke
python -B scripts/ci33_lift_rgb.py --data $data --root $liftRoot
python -B scripts/ci33_lift_verify.py --data $data --root $liftRoot
```

Use `$referenceRoot` = `$data/ci33_jec_reference01` for the full switch audit. The training host expects its staged scripts in a subdirectory of its data tree. Local pilot diagnostics require the verified local RGB mirror, `ci33_ground01`, `ci33_mid01/pilot_head.pth` and the original manifests. The lift verifier pins the archived run identity; a distinct independent run needs a separately reviewed identity.

### Results on the 3,124-image screening set

All eight heads completed 1,556 updates, the source-checked verifier replayed all views and none passed. The original and intervention weights are independent, with shared frozen image extraction. Two primary comparisons were registered before evaluation. The last column is the change at the original per-class predicted volume, not a deployed threshold.

| Variant | Action macro | Reason macro | Matched TP action / reason |
| --- | ---: | ---: | ---: |
| Original | .754111 | .505474 | 0 / 0 |
| Pair energy only | .756506 | .500432 | +5 / -7 |
| Pair + aligned | .752973 | .504545 | -7 / -14 |
| Sham pairs | .753209 | .499342 | -3 / -3 |
| Projection only | .755734 | .496617 | +1 / -10 |
| Joint | .751984 | .500320 | -5 / -18 |
| Select | .755221 | .499961 | +1 / -18 |
| Permuted selection | .757567 | .500566 | +17 / -12 |
| Aligned query lift, frozen | .752255 | .506009 | -13 / -1 |
| Aligned whole score, frozen | .752210 | .507410 | -13 / +4 |

Compared to their respective shams, `joint` and `select` had -2 and -16 action TP (one-sided prefix swap p=.5983 and .9352). Against the same weights with mean pair energy, both had zero extra matched action TP. Across active epochs the joint shared-gradient conflict rates were .5733/.5758/.6221, but relative correction norms averaged .0257/.0371/.0377. The 21-positive raw reason index 12 accounted for -.003401 of the pair-only reason macro difference of -.005042. This is not a claim that the remaining effects vanish.

`ci33_common_errors.py` retains the exact live terminal message while replacing the pre-message actions. Of 3,211 development errors shared by both queries, the coarse action was right in 273 and also wrong in 2,938. Both queries were right on 428 coarse errors. Corresponding pilot numbers are 270/1,957/349. The direction of a query switch is not portable: 14 FN and 84 FP can be corrected by a fixed query in the pilot, vs 126 FN and 75 FP in development. The populations and weights differ, so this is not an isolated epoch effect.

### Does a signed spatial field provide new information?

Use `ci33_sbef_rgb.py` on the four-epoch parent, not a new trained network. The field multiplies each of the 21 query affinities after sigmoid by the per-patch reason projection. For each action compute two role envelopes, two within-cell contrasts and a product, then extract the action-weighted and mean cell-maximum summaries. Compare to unsigned, within-cell correspondence shuffling, response location shuffling, product removal, centered envelopes and within-score-bin permutation. Constants differ across group sizes, so nonzero product alone is not evidence of a semantic collision. The two separate query tests use the training label prior or the original query bias. The streamed spatial-mean probes are fit only on 1,312 calibration images and cannot bound encoder information. Ground-truth strata and matched volumes are evaluation aids only.

```powershell
python -B scripts/ci33_common_errors.py --data $data
python -B scripts/ci33_sbef_rgb.py --data $data --root $fieldRoot --smoke
python -B scripts/ci33_sbef_rgb.py --data $data --root $fieldRoot
python -B scripts/ci33_sbef_verify.py --data $data --root $fieldRoot
python -B -m unittest discover -s scripts -p 'test_ci33*.py'
```

Run with `scripts` and the checkout on `PYTHONPATH`. The archived calibration and pilot lifts must be under `ci33_lift01`. Do not infer natural-language label order from `configs/bdd_oia_reason_names_external.yaml`: it is an older display-only file. In the actual training labels 114 of the 115 positives at zero-based reason index 12 co-occur with the **right** action. `ci33_witness.OWNER` assigns it to the right action. The verifier publishes the training co-occurrence matrix without inferring exact names.

The signed-field pilot (`d288a2f8`) completed 1,312 calibration and 3,124 evaluation images. Both view outputs matched exactly before the intervention. The original scored .754111/.505474, score-only .755001/.505605 and signed .754492/.505662. At original per-class volumes their TP changes were 0/0, -3/-3 and -3/-2. Signed vs unsigned, within-cell mismatch and matched-bin permutation gave -9, -1 and +8 action TP (one-sided prefix p=.899, .669 and .217). Signed corrected 150 and harmed 189 on positions where both queries had agreed. Prior-only queries dropped to .750628/.490744 and bias-only to .744226/.446807. No arm qualified. Preserve image-conditioned predicate queries, not the proposed pooled field. The unsigned comparator changes both grouping and reduction, not only sign.

### Same checkpoint, additional visual depths

`ci33_depth_rgb.py` hooks blocks 5 and 10 without extra backbone passes. At original predicate addresses, read `(X5+X10)/2 - (.25 X3 + .45 X7 + .30 X12)` for actions. At action addresses read the same residual for each associated reason. This is an interpolation contrast, not an orthogonal decomposition. Compare wrong ownership, an eight-cell horizontal shift, own addresses, original interpolants, direct mid-depth values, CLS and scene means. Center each 384-D ridge probe over the 1,312-image calibration partition only. Save logits and predictions, not backbone embeddings. The frozen pilot is not a new deployment checkpoint.

```powershell
python -B scripts/ci33_depth_rgb.py --data $data --root $depthRoot --smoke
python -B scripts/ci33_depth_rgb.py --data $data --root $depthRoot
python -B scripts/ci33_depth_verify.py --data $data --root $depthRoot
```

## Reference checkpoint and signed role conservation

The full RGB run (`ci33_full.py`) trained fresh task weights on all 16,082 images, batch 30, 537 updates per epoch. The public encoder was frozen, not randomly initialized. The schedule follows the four-epoch cosine run and then uses 0.000075. Task weight averaging starts at epoch two; inference evaluates one state, not a prediction ensemble. Maximum 12 epochs, patience five. The development test (4,572 images) was evaluated each epoch. Among checkpoints clearing the reason floor, rank action macro first and reason macro second. Epoch 12 won after 6,444 updates. **This procedure cannot estimate blind-test generalization.**

Use the 21 supervised reason identities, 15 supportive and six restrictive. The action queries use image-conditioned predicate evidence to select 96 visual positions; each reason reads 48. Addresses vary, not the budget. The first nine reasons retain longitudinal projection. The remaining twelve form four triplets: left and right, each with separate support and restriction. For every triplet, rescale proposed evidence `softplus(t)` by `sum(abs(w)*softplus(r))/sum(abs(w)*softplus(t))` before the inverse softplus. Original and proposed logits are `r` and `t`. The rescaling preserves each role's total action message, so it **cannot** improve action on its own. It does not assert spatial localization from image-level labels.

| Development test, same archived epoch 12 | Act macro | Exp macro | Action fixes / harms | Reason fixes / harms |
| --- | ---: | ---: | ---: | ---: |
| Original signed head | .758152 | .498450 | 0 / 0 | 0 / 0 |
| Direct lateral change | .757974 | .499636 | 1 / 5 | 169 / 99 |
| Within-role conservation | .758152 | .500419 | 0 / 0 | 84 / 78 |

The last row is a post-training readout using fixed coefficients estimated on the training side. It was designed after the direct intervention, not jointly trained from scratch. Single-file checkpoint SHA-256 `6db412e565ef5e71a05e72f29041ae7eadae61c84f544e74b380b2b817444e15`. Its saved fresh RGB replay matched the algebraic replay at all 114,300 decisions across 3,914 filename prefixes. At unchanged per-label positive volumes the gain was 0 action and 3 reason TP. The paired prefix interval for the reason macro change includes zero; reason mAP fell from .500206 to .497787. A single rare class accounted for much of the change. **Neither a .76 action result nor a broad significant explanation gain.**

Run from the repository with the package root and `scripts` on `PYTHONPATH`. The examples use Windows PowerShell. Set `$data` to the verified archive root and `$stage` to a directory containing only the pinned scripts for that run. Historical manifests hash every `.py` in a training stage; running a trial directly from a different checkout or changing line endings changes its identity. Use fresh outputs for training and replay, or skip generation for existing archives. The proof scripts require the original labels, public weights and historical comparisons; no example downloads restricted data or writes to the baseline.

```powershell
python -B $stage/ci33_full.py --root $data/ci29_ci33full01
python -B scripts/ci33_full_verify.py --data $data
python -B scripts/ci33_bpe_transfer.py --data $data --root $data/ci33_bpe_transfer01
python -B scripts/ci33_bpe_transfer_verify.py --data $data --root $data/ci33_bpe_transfer01
python -B scripts/ci33_mass.py --data $data --output $data/ci33_mass01.json
python -B scripts/ci33_mass_replay.py --data $data --root $data/ci33_mass_replay01
python -B scripts/ci33_mass_verify.py --data $data --root $data/ci33_mass_replay01
```

`ci33_mass_image.py` performs the one-checkpoint forward pass. Verify the `ci29_ci33bpe01` calibration receipt, `ci29_ci33steer01` control, `ci33_local_rgb.json` image mapping, scan hashes and pilot records first. The release contains source and aggregate results, not images, keys, run archives or checkpoints.

## Frozen native-pixel controls

Matched training-side partitions only: 11,646 fit, 3,124 held out, 1,312 calibration. These partitions are reused and are not the formal test. The mass parent scores .754111/.508493 and .737526/.482197. Small local crops (`ci33_fovea_trial.py`) obtained .754206/.507788 and .734005/.482276. The larger contiguous window (`ci33_ndr_trial.py`) obtained .752764/.500212 and .736602/.478086. Adding predicates changed the large crop on 2,469 and 1,066 images compared with action-only selection, yet fixed-volume TP shifts were -7/-10 and 0/+4 vs the parent. On action positions where the original field, static and dynamic predictions agreed, the large crop fixed 22/9 and harmed 29/15. The no-K/V diagnostic lost 114 and 39 action TP. Do not interpret changing addresses as improved evidence value.

```powershell
python -B $foveaStage/ci33_fovea_trial.py --root $data/ci29_ci33fovea01
python -B scripts/ci33_fovea_verify.py --data $data --root $data/ci29_ci33fovea01
python -B scripts/ci33_fidelity_common.py --data $data --root $data/ci29_ci33fovea01
python -B $ndrStage/ci33_ndr_trial.py --root $data/ci29_ci33ndr01
python -B scripts/ci33_ndr_verify.py --data $data --root $data/ci29_ci33ndr01
python -B scripts/ci33_fidelity_common.py --data $data --root $data/ci29_ci33ndr01 --ndr
```

## Signed conditional direction screen

`ci33_role_pressure.py` measures a terminal derivative, not a parameter gradient. On reported lateral negatives, adding the reason messages retained .896 and .899 of the absolute BCE logit derivative mass. This contradicts an order-of-magnitude starvation assumption at that endpoint. On unreported lateral positives the messages fixed 0/0 and harmed 44/13 decisions. An absent report is not a verified absent object.

The risk trial compares seven independent 1,108,777-parameter heads in a shared frozen RGB forward pass. No backbone features are saved. Four epochs of 389 updates each, AdamW peak .00075, weight decay .03, batch 30, 8% warm-up and cosine decay. Epoch one is identical for all heads. Stage two starts at update 390. `original` is the historical training loss. `write` uses the deployed decision with the final reason-to-action gradient stopped. `net` and `role` test worst BCE over net and separate support/restriction endpoints. `direction` adds a 128-D cosine BCE with scale 6 and weight .25, conditioned on reporting and role priors from the fit set only. Extra role loss has weight .5 and requires at least 20 examples of each sign. The auxiliary condition is detached, but K/V remains shared. Controls use marginal priors (`unstrat`) or labels permuted within action/target buckets with paired mirrors (`permuted`). No report labels enter deployed inference.

The fixed primary is `direction`, not the best of seven. `ci33_risk.PLAN` defines the promotion rule. Outputs are scored separately, with unmodified historical cutoffs. `ci33_risk_verify.py` checks training coverage, weight identities, source, gradient probes, mirrored readout, fixed-volume TP, prefix sign swaps, common-error correction and control comparisons. The additional quota ledger is an analysis of each head's own output and own terminal messages; accounting by annotation must never be used at inference.

```powershell
python -B scripts/ci33_role_pressure.py --data $data
python -B $riskStage/ci33_risk_trial.py --root $data/ci29_ci33risk01 --smoke
python -B $riskStage/ci33_risk_trial.py --root $data/ci29_ci33risk01
python -B scripts/ci33_risk_verify.py --data $data --root $data/ci29_ci33risk01
python -B -m unittest discover -s scripts -p 'test_ci33*.py'
```

### Outcomes and failure controls

The signed direction primary reached .755463/.500528 and .735894/.477011 (action/reason macro F1). Equal-volume action/reason TP shifts were +13/-5 and -6/-10. Neither this nor a refit in the tangent of the conservation constraint qualified. Tangent refitting of the direction head gave .505621/.476707 reason macro F1. Removing only the dynamic query from the original lost 11/5 lateral TP at matched volume, versus 1/1 for the direction head. Incorrect predicate ownership also changes non-query paths and is not an address ablation.

The 50,368-parameter geometry auxiliary branch in `ci33_geo_trial.py` reached .753130/.508493 and .736727/.482197. All 8,872 lateral corrections were positive; 97.65%/97.60% of their mean square was a common offset. Centering the changes left only 4/4 and 3/2 corrections/harms. Shuffling coordinates did not flip a bit. The remote terminal disconnected, but the on-disk step 1556, weights, logs and predictions were verified independently. The original process exit status was not recovered.

```powershell
python -B scripts/ci33_geo_preflight.py --data $data
python -B $tangentStage/ci33_tangent_trial.py --root $data/ci29_ci33tangent01
python -B scripts/ci33_tangent_verify.py --data $data --root $data/ci29_ci33tangent01
python -B $geoStage/ci33_geo_trial.py --root $data/ci29_ci33geo01
python -B scripts/ci33_geo_verify.py --data $data --root $data/ci29_ci33geo01
python -B scripts/ci33_geo_bias.py --data $data
```

## Single-file late mean and independent replay

`ci33_phase_rgb.py` reconstructs epochs 5-12 from one run's stored cumulative means using `(11*avg12.double()-3*avg04.double())/8`, then casts back to the stored dtype. This is parameter averaging, not a prediction ensemble or a new from-scratch run. Stored means have finite-precision rounding. All variants use the same frozen backbone, mirror weight .25 and historical thresholds. Individual scores on the repeatedly used 4,572-image development set:

|Parameters using late mean|Action macro F1|Reason macro F1|Matched TP difference A/R|
|---|---:|---:|---:|
|None (mass)|.758152|.500419|0/0|
|Query only (primary)|.758226|.500329|-1/0|
|Scorer only|.757943|.499783|+3/-2|
|Query and scorer|.757566|.499642|+4/-6|
|Whole task head (exploratory)|.758727|.499857|+6/+3|

The last arm corrected/harmed 206/186 action and 325/462 reason decisions. Its action fixed-volume TP one-sided prefix sign-swap p was .34037. The single checkpoint (SHA-256 `c31afd345c01824abcf056d75002d1b975615be6ad9a34dddaa72ec1c1a007e1`) reproduced all 114,300 prediction bits across 3,914 prefixes. Maximum absolute logit error was 1.022e-14. The .76 target was not met. Do not describe this as an independent test or a joint improvement.

```powershell
python -B scripts/ci33_phase_rgb.py --data $data --root $data/ci33_phase01
python -B scripts/ci33_phase_verify.py --data $data --root $data/ci33_phase01
python -B scripts/ci33_phase_image.py --data $data --root $data/ci33_phase_replay01
python -B scripts/ci33_phase_replay_verify.py --data $data --root $data/ci33_phase_replay01
python -B scripts/ci33_phase_image.py --checkpoint $data/ci33_phase_replay01/ci33_late.pth $image
```

The first four commands use the named archive layout and exact recorded checkpoint bytes. Export uses a fresh output directory. Only the last command is needed for inference from a single packed checkpoint. The package is external to Git, and the historical signed-mass checkpoint is preserved separately.

## Frozen action-isolated query diagnostic

`ci33_cfs_trial.py` reads 3,124 and 1,312 training-side RGB images with the frozen original head. It checks the original outputs and the previous static route exactly, then measures each action by changing only its energy coordinate while preserving predicate messages. The maximum discrepancy between explicit enumeration and the binary log-odds shift identity was 9.54e-7. The live-minus-static TP differences at fixed per-class positive volume were [-3,+1,+6,+1] and [-2,+1,-1,+3]. All-column replacement gave [-1,+2,+7,+4] and [0,+1,0,+5]. Reusing the same image in multiple near-boundary pairs does not create independent observations.

```powershell
python -B $cfsStage/ci33_cfs_trial.py --root $data/ci29_ci33cfs01
python -B scripts/ci33_cfs_verify.py --data $data
```

## CF-DAW, projection attribution and action count

The DAW trial is six separate training controls, not a deployment ensemble. It reuses the four-epoch pilot order, initialization, 11,646 RGB fit images and holdouts (3,124 and 1,312). The original head hash is checked exactly. Starting at update 390, the static anchor (weight .15) only updates the base action queries. The signed single-coordinate term (weight .25, temperature 2) updates role and conditioning maps only, with class-balanced centering. It is not present at inference. The per-action interventions hold the other three unary coordinates fixed. Signed messages, historical thresholds, and the .75/.25 reflected views stay fixed. Results are action/reason macro F1 and TP changes at the reference per-class positive counts.

|Arm|3,124|TP|1,312|TP|
|---|---|---|---|---|
|Original|.754111/.508493|0/0|.737526/.482197|0/0|
|Static anchor only|.756921/.505025|+14/-9|.737647/.476615|+1/0|
|Wrong owner|.752408/.503770|-6/-6|.735383/.479829|-5/0|
|Without centering|.750873/.497567|-13/-15|.737803/.480615|-1/+1|
|Lateral auxiliary only|.751205/.500763|-14/-10|.736654/.476564|-4/-3|
|DAW (primary)|.751317/.503892|-6/0|.738471/.482985|+1/-4|

The primary failed. The remote foreground transport was lost; original exit status is unknown. The finished journal, weights, prediction SHA-256 `1a1e1a8e24c12223327b7f9cd06a29b37da5db37c1c0f2ddf96816b036f955cb` and endpoint computations were checked separately. Never score a `.part` file.

`ci33_reversal.py` uses crossed inputs for diagnosis only. Restoring the original forward/stop inputs in the anchor head changed the post-projection reason score by +.000296/-.000241. Restoring only the old lateral proposals changed final reason scores by -.001010/+.002838. Neither explains both splits. Average over the two orders of changing class-specific rankings and predicted counts: ranking explains -.003327/-.003495 of the -.003468/-.005582 total reason gap. The anchor nevertheless reduced the number of wrong reason bits by 26/1. A change in within-image ordering is not a reliable proxy for same-class ordering across images. Zero-sum partial derivatives in message coordinates also do not guarantee that an update to logits or shared parameters preserves the total message.

Separate no-fit control: replace longitudinal count probabilities conditional on lateral assignments but retain the dynamic choice between states 10 and 01. There were 155/66 rows with forward and stop both true or both false. Do not impose mutual exclusion. The primary scored .754092/.508663 and .737878/.482234; matched TP 0/+1 and -1/-1. The batch-5 calibration replay is diagnostic only. Use batch 30 and same-device energies, shifts, moments and view outputs together for scoring.

```powershell
python -B $dawStage/ci33_daw_trial.py --root $data/ci29_ci33daw01 --smoke
python -B $dawStage/ci33_daw_trial.py --root $data/ci29_ci33daw01
python -B scripts/ci33_daw_verify.py --data $data --root $data/ci29_ci33daw01
python -B scripts/ci33_reversal.py --data $data
python -B scripts/ci33_count_native.py --data $data --root $data/ci33_count02
python -B scripts/ci33_count_verify.py --data $data --root $data/ci33_count02
```

## Lateral pivot and protected adaptation

`ci33_pivot_rgb.py` re-reads all 4,436 holdout images using the frozen pilot. For each of four possible longitudinal assignments, renormalize the lateral states after a change to the two lateral unary energies, preserving the original probability of each longitudinal assignment. This is not independent threshold gating. Changing only the query and removing the radial component (primary) changed 1.59/1.55 of 96 cells on average, scoring .753828/.507538 and .737326/.482698, with -1/-1 action TP. The alternative with a bias-free normalized origin scored .754198/.507514 and .736099/.482698 (0/-1). The static query lost 10/2 action TP and the wrong-side query lost 1/5. No radial flip occurred. These are inference interventions; they do not answer whether training can learn a better conditional direction.

The Orbit pilot freezes the original head and learns 512 query and 1,536 allocation parameters in one pass over 11,646 images (389 steps, batch 30, seed 334121, AdamW decay .03, peak .01/.00025, 20-step warm-up, cosine to 10%). Each action update is a tangential shift with a predicate-conditioned gain. The reason read compares the current reason with the same-side action read. The forward allocator normalizes four signed message masses. Allocation loss does not update the action adapter. Only two lateral actions and 12 lateral reasons can change. Comparing same-reason pairs across prefixes within the same action stratum uses labels in fitting only; unreported is not treated as physical absence. Controls share the frozen pass, never combine predictions. One still needs the reference query read to preserve the front joint, so this is not a zero-cost change. Neither this pilot nor the earlier development results constitute independent blind evaluation.

```powershell
python -B scripts/ci33_pivot_rgb.py --data $data --root $data/ci33_pivot01
python -B scripts/ci33_pivot_verify.py --data $data --root $data/ci33_pivot01
python -B scripts/ci33_orbit_trial.py --data $data --root $data/ci33_orbit01 --smoke
python -B scripts/ci33_orbit_trial.py --data $data --root $data/ci33_orbit01
python -B scripts/ci33_orbit_verify.py --data $data --root $data/ci33_orbit01
python -B scripts/ci33_target_gap.py --data $data
```

All audit commands expect their named external archives, source snapshots, and training bookkeeping. A new run uses a fresh directory. The `--resume` path is for a matching incomplete checkpoint only. `ci33_target_gap.py` gives arithmetic lower bounds, not achievable improvements: for the late mean at fixed per-class positive counts, at least seven beneficial TP-for-FP swaps without collateral errors would be needed to reach .76. In isolation the four actions would require 14, 12, 7 and 8 swaps respectively.

### Orbit v1 rejection and anchored replay

The v1 command above is preserved for reproducibility and **fails the independent reason check by design on this archive**. The journal finished (389 steps and 3,124/1,312 holdouts), but `mix(r+dx)` used two different corrections inside the probability mixture. Deployment instead computes one adjustment per anchor and applies it to both aligned logits. This matters because a 75:25 mix is not reflection equivariant. Do not change the tolerance or pass v1 off as verified. The archived reason logits scored .504026/.478143, versus .503813/.478627 when applying the same learned updates to the canonical pre-allocation logits. The latter is post-hoc inference, not a corrected fit. The action read was reproducible to < 8e-7 and scored .753992/.735719 versus .754111/.737526, -1/-1 matched action TP and 24/45, 7/21 corrected/harmed. Average replacements were 17.28/17.50 out of 96. At fixed class counts, the reported lateral stratum gained 4/1 TP; the unreported stratum lost 5/2. Reporting status is for audit only, not inference.

Use `ci33_orbit_mirror.py` for the discrepancy report, `ci33_orbit_anchor_trial.py` for the corrected fit and `ci33_orbit_anchor_verify.py` for paired acceptance. The original scripts are not edited to change past results. The repeat requires identical action parameters, a real change in the four reason adapters, independently reproduced old AND new logits, and the original gates. This is a correction audit; action gradients are isolated, so it cannot by itself qualify a new action model. During the same RGB pass, separately accumulate fold-specific prototype sufficient statistics. They do not participate in Orbit training or inference.

```powershell
python -B scripts/ci33_orbit_mirror.py --data $data --root $data/ci33_orbit01
python -B scripts/ci33_orbit_anchor_trial.py --data $data --root $data/ci33_orbit02 --smoke
python -B scripts/ci33_orbit_anchor_trial.py --data $data --root $data/ci33_orbit02
python -B scripts/ci33_orbit_anchor_verify.py --data $data --root $data/ci33_orbit02
```

### Competing claims on fixed addresses

`ci33_claim_rgb.py` reads original RGB and retains scalar statistics only. The action read compares the relative local densities of supporting and contrasting queries at each of 96 addresses. The reason read measures its own, sibling and action shares at 48 addresses. Compute weighted masses and covariances with the patch scores. The position sham alters only the covariance assignment, not the weighted mass. A second control deranges semantic membership with identical family sizes. Do not confuse this with the earlier continuous key-value covariance. Prefix folds hold out only the additional probes, not the parent.

On 11,646 fitting images (6,987 prefixes), median overlap was .07015/.10970/.00904/.02715. Median covariance variance remaining after regressing on parent score and four moments: .82316/.89842 for action/reason. Real role AP was .846629/.551344 versus .846548/.551936 for scrambled patches, .846650/.551605 for wrong roles and .846609/.552520 for the original. The reason AP and pair concordance failed the position control, so do not transfer to the development split. The real input mirror check on both anchors reproduced canonical pre-allocation scores to 3.56e-15 after the correction.

```powershell
python -B scripts/ci33_claim_rgb.py --data $data --root $data/ci33_claim01
python -B scripts/ci33_claim_screen.py --data $data --root $data/ci33_claim01
python -B scripts/ci33_mirror_check.py --data $data --root $data/ci33_claim01
python -B scripts/ci33_gate_audit.py --data $data --output $data/ci33_gate_audit01.json
```

### Spatially separate prototype test

Reuse the same 21 supervised predicates, not the redundant 32-slot design. Fit fold-excluded streaming spherical centers using reported positives, owner-action-conditioned references, all unreported references, and prefix-shuffled labels. An action-conditioned reference is NOT a verified physical negative. Per class use at most four centers with at least 25 positive images per nominal center, sharing lateral mirror pairs. Four unsupervised action modes condition the scalar read of 21 separate predicate supports. This is not the earlier learned prototype gate. A per-patch log-sum-exp difference (inverse temperature 8) is averaged with the old reason attention, not a probability of physical presence. The four scene memberships sum to one, so a fifth unconditional coefficient per reason would be redundant. Fit 252 action and 60 reason coefficients with a fixed scalar diagnostic step, not a full joint training run. Lateral supervision cannot overwrite the longitudinal projection. Compare random labels, ordinary negatives, 48 outside cells, pooled means, swapped regimes and no regime. The same parent saw the fitting set. The pilot is a rejection screen, not paper accuracy.

Separate intervention: raise only low total lateral support mass from `m` to `sqrt(m)` below one, with fixed within-triplet ratios. Replay address-only, score-only, norm-matched opposite-side and removal controls. The thresholds and final reciprocal evidence are not altered by hand. Compare each model to its own unmodified predictions, never an ensemble.

```powershell
python -B scripts/ci33_proto_rgb.py --data $data --root $data/ci33_proto01 --smoke
python -B scripts/ci33_proto_rgb.py --data $data --root $data/ci33_proto01
python -B scripts/ci33_proto_screen.py --data $data --root $data/ci33_proto01
```
