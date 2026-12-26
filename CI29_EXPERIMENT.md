# CI29: frozen two-model inference and transfer tests

This is **not** a newly trained single model. The two checkpoints are the frozen
SplitRead epoch-12 average and the earlier VETRA Replay V2. Both take one RGB
scene. No backbone features, text or video are provided. The 4,572-image test
split has been used for development and model selection. Do not describe this
as a blind benchmark or interpret reason F1 as attribution faithfulness.

## Locked results

| 4,572 development images | Act macro | Act micro | Exp macro | Exp micro |
|---|---:|---:|---:|---:|
| SplitRead only | .750410 | .768789 | .482384 | .622393 |
| Full pair, rerun from images | .754831 | .773592 | .490999 | .637167 |
| Full pair without legacy predicate cross-attention | .754506 | .773250 | .481855 | .625611 |
| Cross-attention difference only | .749155 | .767467 | .485987 | .632701 |
| Cross-attention difference only on legacy flips | .749557 | .768019 | .479194 | .625312 |

The RGB replay reproduced all four archived streams and all 114,300 decisions.
Maximum fused logit difference was 4.44e-16. The accepted prediction file has
SHA-256 `2ca9c47cf772079148856eb049590a12570acedbd039976c5db9e5d7ed38bd51`.
Macro F1 source-group bootstrap intervals for the full pair minus SplitRead were
[.000599,.008083] for actions and [-.001282,.017551] for explanations. The
increment in explanation macro F1 is not yet statistically separated from zero.
The action improvement largely remains when the legacy predicates are disabled.
Do not attribute the ensemble increment to the predicate mechanism alone.

## Prediction contract

`scripts/ci29_margin.py:combine` is the label-free decoder. It takes original
logits `[N,25]` and mirror action logits `[N,4]` from each model, the 25 original
SplitRead cutoffs and the frozen VETRA deployment dictionary. Mirror columns must
be in native order: the decoder undoes left/right once. Per model, actions mix
original/mirror logits 75:25; reasons use the original image only. The old actions
pass through their original combination classifier before marginalization.

For each class compute `m = logit(p) - logit(tau)` relative to that model's own
training-side cutoff. The final logit is `logit(tau_new) + .75*m_new + .25*m_old`.
Use `>= tau_new` after sigmoid. The two 75:25 ratios are different operations.
Do not confuse the comparison with an uncalibrated logit average or tune either
ratio from test labels. The two models require four model-view passes per image.

## Replaying the locked experiment

Use the existing CI26 runtime source snapshot `online_src_e69274c54239` as the
working directory and put it and its tests directory on `PYTHONPATH`. Store the
reviewed CI29 scripts together outside the snapshot. The runner checks the exact
parent source, fold plan and weights. It needs the sibling CI28 versioned source
files and their manifests, the original BDD-OIA image tree, `ci27_scan01/data.json`,
`ci28_bass01/manifest.json`, `ci28_demand02/cal.npz`,
`ci28_splitread01/{manifest.json,reg_12.pth,reg_12.npz}` and the DINOv2 reg4 file.
Provide the old checkpoint, resolved configuration, original weights and
deployment decoder under the directories supplied with `--legacy` and `--repo`.
For verification, `ci28_replay_predicate_paths01.npz` and
`ci29_margin01/paired.npz` must also be available. These are prediction archives,
not visual feature inputs. The verifier uses labels for scoring, not prediction.
Private weights, datasets and archived predictions are not part of the Git tree.

```powershell
# From the locked source directory; use fresh output directories only.
python -B -u ../ci29_pack_b88ce9786db3ffbd/ci29_dual.py --root ../ci29_dual02 --mode full
python -B -u ../ci29_effect_3a6cc275ddbb61a9/ci29_effect.py .. ../ci29_effect01
```

The first run `ci29_dual01` failed the state check and is not an accepted output.
Legacy DINO `Attention.save_proj(self.proj)` registers another name, `vproj`, on
the first forward. The verifier requires the exact 24 alias keys, verifies shared
storage and equality, then hashes the canonical state against its start value.
It also compares the entire state including aliases after batch one and at the
end. A change to any real parameter must fail. Use `ci29_state_audit.py` for
a short diagnostic, not an accepted endpoint. A successful replay requires
`COMPLETE.json`, exact four-stream logits, no bit changes, a maximum fused error
below `1e-10`, stable model hashes and a complete 4,572-row log.

Local checks from the workspace containing `vetra_ci26`, `neon27` and the raw
label dictionary follow. `ci29_rgb_audit` also requires the historical margin
and transfer reports, the effect report, and the complete `ci29_dual02` download.

```powershell
python -B vetra_ci26/scripts/ci29_rgb_audit.py neon27 grammar_columns22.csv
python -B vetra_ci26/scripts/ci29_signal.py neon27/ci29_probe01
python -B vetra_ci26/scripts/ci29_residual.py neon27/ci29_probe01
python -B vetra_ci26/scripts/ci29_boundary.py neon27
python -B -m unittest discover -s vetra_ci26/scripts -p 'test_ci29_*.py' -v
```

## What to compare

- `ci29_effect.py` transfers only the difference between two old-model path
  interventions **after** original calibration. It compares full, disabled,
  donor and flip-only updates. A flip-only update still needs both predictions;
  it is not a pre-compute retrieval or speedup.
- `ci29_relation.py` and `ci29_train.py` test nine weak relationship slots.
  `ci29_fold.py`, `ci29_scope.py`, `ci29_cross.py` test source-held direction
  effects. `ci29_parity.py`, `ci29_prototype.py`, `ci29_joint.py` test reflected
  prototypes. The invalid first joint run did not step the optimizer. Use the
  version with update assertions and the `ci29_joint02` record only.
- `ci29_probe.py` and `ci29_transport.py` use two streaming RGB passes and five
  source-held ridge solutions. `ci29_signal.py` tests the score-only alternative
  and within-bin discrimination. `ci29_residual.py` uses SciPy isotonic regression,
  source-excluded detrending and a 1,000-draw group bootstrap. `ci29_boundary.py`
  measures the teacher's actual within-bin discrimination on both populations.
  These 2,632 training rows participated in old
  calibration. They cannot be used as independent results or compared directly
  with the full development test.
