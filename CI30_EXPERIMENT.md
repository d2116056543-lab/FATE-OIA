# CI30: signed correction in one SplitRead model

This is a change to inference, not a new training run or a CI29 ensemble.
Use **one** frozen DINOv2-S/14 reg4 encoder and the matching **one** SplitRead
task head (epoch 12, parameter averaging over epochs 2 through 12). The two
files form a single network. Both forwards use this same network. Neither a
Replay V2 checkpoint nor a second classifier is loaded. No visual features
are cached. No new fitted parameters, label-dependent decisions or threshold
search at inference. The original run used all 16,082 training images, seed
282113, batch 30 and 6,444 updates. Test-set checkpoint selection makes this
a development result, not a blind benchmark or a replication across seeds.

## Predict a new image

Run from the repository root in the SplitRead Python environment (PyTorch,
NumPy, Pillow and the original project dependencies). Set `$data` to the
directory with the two private experiment inputs, and `$image` to an RGB file.
The command needs no audit outputs or ground truth.

```powershell
python -B scripts/ci30_predict.py --head "$data/ci28_splitread01/reg_12.pth" --encoder "$data/dinov2_vits14_reg4_pretrain.pth" --mode signed "$image"
```

`base` reproduces the previous default. `mirror_only` enables the reason
probability mixture. Relative to that mixture `no_a` suppresses the message
to actions and `no_r` suppresses the message to reasons. `native_reason`
uses native-only reason evidence for both messages. Output order is forward,
stop, left, right, then 21 reasons in the dataset's raw order, indexed from 0.
The CLI emits the two sets of probabilities, action decisions and reason indices.

## Decision rule and evidence

`scripts/ci30_predicate.py:signed_readout` aligns the mirrored labels by
swapping left/right actions and six pairs of reasons. Use the original 75:25
logit mixture for actions `a` and a 75:25 probability mixture `r` for reasons.
Let `W = signs * softplus(factor)` and `pi` be the original training action
priors. `W+` and `W-` denote nonnegative positive and negative parts of W.
With `p = sigmoid(a)`, compute the following simultaneously, then use the
unmodified checkpoint probability cutoffs:

```text
action logit = a + (-log(1-r)) @ W.T
reason logit = logit(r) + log(p/pi) @ W+ + log((1-p)/(1-pi)) @ W-
```

No recursive reuse of the corrected scores. The 15 supporting and 6 limiting
edges are part of the trained head. These are not 32 supervised spatial
predicate maps. This endpoint neither adds an adaptive read budget nor
establishes causal faithfulness.

| 4,572 images | Act macro | Act micro | Exp macro | Exp micro |
|---|---:|---:|---:|---:|
| Original | .750410 | .768789 | .482384 | .622393 |
| Reason mirror only | .750410 | .768789 | .484778 | .627113 |
| Signed, native reasons | .752116 | .771507 | .481134 | .623217 |
| Signed, mirrored reasons | .752482 | .771888 | .484988 | .626813 |

The extra reverse message raises reason macro F1 by .000211 but reduces
reason micro F1 by .000300 relative to mirror only. Both macro differences
vs. the original include zero in 4,000 paired prefix-bootstrap draws. No
claim of significance, independent generalization or an improved training loss.

## Recheck the archived result

```powershell
python -B -m unittest discover -s scripts -p 'test_ci30*.py' -v
python -B scripts/ci30_verify.py "$data"
```

The NumPy check uses the backbone file and the following private archives in
`$data` (not committed to Git). It checks SHA-256 identity, sequence and
all 114,300 decisions using independent probability/odds arithmetic, and
recomputes class metrics. `by_class.csv`, `verified.json` and
`pairing_control.json` are written in the replay directory. Existing outputs
must match. Only the diagnostic control uses displaced updates or a full-set
mean; these are not allowed in prediction.

* `ci27_scan01/data.json`
* `ci28_splitread01/{manifest.json,COMPLETE.json,reg_12.pth,reg_12.npz}`
* `ci29_single_full01/{manifest.json,COMPLETE.json,ref_v2.json,scores_v2.json}`
* `ci29_single_replay01/{events.jsonl,COMPLETE.json,proof.npz}`

The `ci29_single_*` folder names reflect the transfer convention only. The
full experiment was `ci30_views.py --mode full`, `ci30_audit.py --version v2`,
then `ci30_deploy.py` using the prediction function on fresh RGB. The first
two use `--root` for the observation directory. The last takes a new `--root`
for the replay, requires the exact archived `../ci29_single_full01` including
`development.npz`, and checks the reference score file hash before inference.
Audit runs use the locked CI28 source as the working directory, its root and
tests on PYTHONPATH, the original image tree, versioned CI28 sibling scripts,
`ci28_bass01/{manifest.json,cal.npz}` and `ci28_demand02/cal.npz` as well as
the above parent data. Keep the replay script pack limited to the modules in
the archived `COMPLETE.json:source` (the replay hashes all Python siblings).
Do not overwrite the recorded experiment. Use the standalone predictor for
fresh inputs; the historical checker intentionally rejects other archives.
