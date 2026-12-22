"""Replay training primitives, original images only. No reader is constructed here."""
from __future__ import annotations

import contextlib
import errno
import hashlib
import io
import json
import math
import os
import random
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Subset

from fate_oia.engine import train_aie_oia as replay
from fate_oia.models.vetra_tta_combo_calibrator import remap_horizontal_flip_actions
from fate_oia.utils.aie_cf_pairs import TrainingSlots
from fate_oia.utils.aie_artifacts import capture_rng_state, restore_rng_state, json_safe
from fate_oia.utils.aie_hashes import file_sha256, object_sha256
from fate_oia.utils.vetra_from_scratch import _fit_combo, _combo_membership


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def atomic(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.part')
    if path.suffix == '.json':
        tmp.write_text(json.dumps(json_safe(value), allow_nan=False, indent=2), encoding='utf8')
    else:
        torch.save(value, tmp)
    os.replace(tmp, path)


def console(*args):
    try:
        print(*args, flush=True)
    except OSError as exc:
        if exc.errno not in (errno.EPIPE, errno.EINVAL, errno.EBADF):
            raise
        return exc.errno


def log(root, event, **values):
    row = dict(time=time.time(), event=event, **values)
    text = json.dumps(json_safe(row), allow_nan=False, separators=(',', ':'))
    with (root / 'events.jsonl').open('a', encoding='utf8') as fp:
        fp.write(text+'\n')
    if event != 'cf':
        lost = console(text)
        if lost is not None:
            with (root / 'events.jsonl').open('a', encoding='utf8') as fp:
                fp.write(json.dumps(dict(time=time.time(),event='stdout_lost',errno=lost))+'\n')


def load(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def prefix(name):
    return Path(name).stem.split('_')[0]


def digest_state(state):
    h = hashlib.sha256()
    def visit(x):
        if isinstance(x, dict):
            for k in sorted(x, key=str):
                h.update(str(k).encode())
                visit(x[k])
        elif isinstance(x, (list, tuple)):
            for v in x:
                visit(v)
        elif isinstance(x, torch.Tensor):
            x = x.detach().cpu().contiguous()
            h.update(str((x.shape, x.dtype)).encode())
            h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
        elif isinstance(x, np.ndarray):
            h.update(x.tobytes())
        else:
            h.update(str(x).encode())
    visit(state)
    return h.hexdigest()


def split_data(ds, test, options):
    grouped = {}
    for i, row in enumerate(ds.samples):
        grouped.setdefault(prefix(row.file_name), []).append(i)
    keys = sorted(grouped, key=lambda x: object_sha256([options['split_salt'], x]))
    if abs(sum(options['fractions'].values())-1) > 1e-7:
        raise ValueError('Invalid fractions')
    splits, pos, ratio = {}, 0, 0.
    for name, part in options['fractions'].items():
        ratio += part
        end = round(ratio*len(keys))
        splits[name] = [i for k in keys[pos:end] for i in grouped[k]]
        pos = end
    train_names = [s.file_name for s in ds.samples]
    test_names = [s.file_name for s in test.samples]
    if sorted(sum(splits.values(), [])) != list(range(len(ds))) or set(train_names) & set(test_names):
        raise ValueError('Duplicate or missing rows')
    if len(set(train_names)) != len(train_names) or len(set(test_names)) != len(test_names):
        raise ValueError('Duplicate sample names')
    # Auxiliary roles remain disjoint from each other, not from Replay's full train pass.
    splits['base_only'] = splits.pop('B')
    splits['B'] = list(range(len(ds)))
    rows = {}
    for key, ix in splits.items():
        positives = np.array([ds.samples[i].action+ds.samples[i].reason for i in ix]).sum(0).astype(int)
        rows[key] = dict(names=[train_names[i] for i in ix], count=len(ix), positives=positives.tolist(),
                         missing_sides=np.where((positives==0)|(positives==len(ix)))[0].tolist())
    return splits, dict(train=rows, base_scope='official_train_all', auxiliary_roles_overlap_base=True,
                        test_count=len(test), test_names_hash=object_sha256(test_names),
                        official_prefix_overlap=len(set(grouped) & set(map(prefix, test_names))),
                        selection='test', independent_test=False)


def loader(ds, indices, cfg, batch, workers, order_seed, persistent=False):
    # Dedicated generators keep worker spawning and iteration out of model RNG.
    ld = replay.make_loader(Subset(ds, indices), batch, False, workers, cfg, persistent_workers=persistent)
    ld.generator = torch.Generator().manual_seed(order_seed)
    return ld


class OrderedImages:
    """Only indices change between passes. Workers retain dataset handles, never image features."""
    def __init__(self,ds,cfg,batch,workers,seed):
        self.ids = []
        self.ld = torch.utils.data.DataLoader(ds,batch_size=batch,sampler=self.ids,num_workers=workers,
            collate_fn=replay.collate,worker_init_fn=replay.aie_worker_init_fn,pin_memory=True,
            persistent_workers=workers>0,prefetch_factor=cfg['data']['prefetch_factor'] if workers else None,
            generator=torch.Generator().manual_seed(seed))

    def order(self,ids):
        self.ids[:] = ids
        return self.ld


def window_weights(sizes,reference_batch):
    # The CF term occurs once per window. Match its original 1/5 coefficient after averaging.
    n = sum(sizes)
    original = math.ceil(n/reference_batch)
    return [len(sizes)*size/n for size in sizes], n/(sizes[-1]*original)


def make_base(cfg, opt):
    # A loader inside the original backbone prints directly to a possibly lost SSH
    # console. Catch only stdout delivery errors, never exceptions from the loader.
    with contextlib.redirect_stdout(io.StringIO()) as stream:
        model = replay.build_model(cfg, torch.device('cuda'))
    if stream.tell():
        console(stream.getvalue().rstrip())
    if any(p.requires_grad for p in model.foundation.dino.parameters()):
        raise AssertionError('Backbone must be frozen')
    if opt.get('implicit_spatial', False):
        from fate_oia.models.ci26_sparse import bind_spatial
        bind_spatial(model)
    if opt.get('joint_evidence'):
        from fate_oia.engine.ci26_joint import attach
        attach(model,cfg,opt)
    if opt['sdpa']:
        for block in model.foundation.dino.backbone.blocks:
            block.attn.ci26_fast = True
    return model


def task_state(model):
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            if not k.startswith('foundation.dino.')}


def restore_task(model, state):
    bad = model.load_state_dict(state, strict=False)
    if bad.unexpected_keys or any(not k.startswith('foundation.dino.') for k in bad.missing_keys):
        raise ValueError(bad)


def update_average(avg, model, n):
    trainable = {k for k, v in model.named_parameters() if v.requires_grad}
    for key, val in task_state(model).items():
        if n == 1:
            avg[key] = val
        elif key in trainable:
            avg[key].lerp_(val, 1/n)
        elif not torch.equal(avg[key], val):
            raise ValueError('Non-trainable buffer changed: '+key)


def move(batch):
    return {k: v.cuda(non_blocking=True) if torch.is_tensor(v) else v for k, v in batch.items()}


def truth(batch):
    return torch.cat((batch['action'], batch['reason']), 1).float()


class BaseStep:
    def __init__(self, cfg, opt, model, seed, builder, online=None):
        self.model, self.cfg, self.builder = model, cfg, builder
        self.joint = opt.get('joint_evidence',0.)
        self.grammar = replay.ACPRReasonGrammar(cfg['primary']['reason_grammar'])
        params = cfg['counterfactual']
        cf = replay.AIECounterfactualConfig(**{k:params[k] for k in replay.AIECounterfactualConfig.__dataclass_fields__})
        self.cf = replay.AIECounterfactualEngine(cf)
        self.slots = TrainingSlots(dict(params, action_sampling=opt['action_sampling']), seed)
        self.memory = {}
        self.optimizer = replay.build_optimizer(model, cfg)
        self.owners = replay.exact_owner_parameter_groups(model)
        self.online = online
        if online is not None:
            if self.joint:
                raise ValueError('Duplicate acquisition path')
            online.register(self.optimizer, self.owners)

    def snapshot(self):
        state = dict(task=task_state(self.model), slots=self.slots.state_dict(), memory=self.memory,
                     optimizer=self.optimizer.state_dict(), rng=capture_rng_state())
        if self.online is not None:
            state['online'] = self.online.snapshot()
        return state

    def restore(self, ck):
        restore_task(self.model, ck['task'])
        if self.online is not None:
            self.online.restore(ck['online'])
        self.optimizer.load_state_dict(ck['optimizer'])
        self.slots.restore(ck['slots'])
        self.memory = {k:v.cuda() for k,v in ck['memory'].items()}
        restore_rng_state(ck['rng'])

    def update(self, batches, step, total, force_cf=False):
        model, cfg, optim = self.model, self.cfg, self.optimizer
        model.train()
        model.foundation.dino.eval()
        optim.zero_grad(set_to_none=True)
        sched = replay.schedule_values(step, total, cfg)
        for group in optim.param_groups:
            group['lr'] = group['base_lr'] * sched['lr']
        if self.online is not None:
            self.online.begin(step, optim, sched)
        losses, cases, coverage = [], [], []
        joint_log = {}
        scales,cf_factor = window_weights([len(x['file_name']) for x in batches],cfg['training']['batch_size'])
        attempts = []
        for ix, cpu in enumerate(batches):
            batch = move(cpu)
            structured = self.builder.build(batch['file_name'], device=torch.device('cuda'))
            use_cf = ix+1 == len(batches) and (force_cf or (sched['cf'] > 0 and
                     (step+1) % cfg['counterfactual']['interval_optimizer_updates'] == 0))
            # A no-grad flip must not seed the training autocast weight cache.
            flip = None
            if self.online is not None and self.online.plan['active']:
                with torch.autocast('cuda', dtype=torch.bfloat16, cache_enabled=False):
                    flip = self.online.flipped(model, batch, sched)
            with torch.autocast('cuda', dtype=torch.bfloat16):
                model.action_evidence.ci26_trace = bool(self.joint) or self.online is not None
                try:
                    out = model(batch['image'], action_scale=sched['action'], reason_scale=sched['reason'])
                finally:
                    model.action_evidence.ci26_trace = False
                replay.attach_grammar_masks(out, model)
                event = None
                if use_cf:
                    count = min(len(cpu['file_name']), 6)
                    plan = self.slots.take(count, self.cf.config, 4)
                    # Rotate the six-image CF window for larger microbatches, keeping the six-atom budget.
                    ids = (torch.arange(count, device='cuda') + step//4) % len(cpu['file_name'])
                    fields = {k:(v[ids] if torch.is_tensor(v) and v.ndim and v.size(0)==len(cpu['file_name']) else v)
                              for k,v in out.items()}
                    event = self.cf.run(model, fields, batch['action'][ids], [batch['file_name'][i] for i in ids.tolist()],
                                        global_update=step, action_scale=sched['action'], action_plan=plan,
                                        log_action_contrasts=True)
                    cases = event['cases']
                    attempts = event['attempts']
                loss, rows, _, confidence = replay.compute_losses(out, batch, structured, cfg, self.grammar,
                                         event, sched['grounding'], sched['cf']*cf_factor, self.memory)
                if self.joint:
                    from fate_oia.engine.ci26_joint import train_observation,probe_gradients
                    with torch.autocast('cuda',enabled=False):
                        extra,diag = train_observation(model,out,truth(batch),cfg,step+ix)
                        factor = self.joint*sched['grounding']
                        loss = loss+extra*factor
                        if ix==0 and step==0:
                            joint_log['paths'] = probe_gradients(model,extra)
                        for key,value in dict(diag,loss=extra.detach()).items():
                            joint_log[key] = joint_log.get(key,0.)+value.float()*scales[ix]/len(batches)
                        joint_log['weight'] = factor
                        del extra,diag
                if self.online is not None:
                    with torch.autocast('cuda',enabled=False):
                        extra, diag = self.online.loss(model, out, flip, truth(batch), step, ix,
                                                       len(batches)/scales[0])
                        loss = loss + extra
                        for key, value in diag.items():
                            if key.startswith('grad_') or key in ('nav','nav_paid','feedback_changes'):
                                joint_log[key] = value
                            elif key in ('would_buy','explored','on_policy_second','first_approved'):
                                joint_log[key] = joint_log.get(key,0.) + value
                            else:
                                joint_log[key] = joint_log.get(key, 0.) + value * scales[ix]/len(batches)
                        del extra, diag
                loss = loss*scales[ix]
            replay.enqueue_reason_rank_memory(self.memory, out['reason_logits_final_train'], batch['reason'],
                replay.reason_negative_weight(batch['reason'], confidence, cfg['counter_evidence']['zero_negative_floor']),
                cfg['training']['reason_rank_memory_size'])
            loss.backward()
            losses.append(loss.detach().float())
            coverage.append((out['name_id'] >= 0).float().mean().detach())
            del out, loss, event
            if use_cf:
                del fields
        replay.normalize_accumulated_gradients(model.parameters(), len(batches))
        if self.online is not None:
            self.online.finish(len(batches), joint_log)
        norms = {k:replay.gradient_norm(params) for k,params in self.owners.items()}
        if any(p.grad is not None for p in model.foundation.dino.parameters()):
            raise AssertionError('DINO gradient leak')
        torch.nn.utils.clip_grad_norm_(self.owners['primary'], cfg['training']['primary_grad_cap'], error_if_nonfinite=True)
        norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['training']['global_grad_clip'], error_if_nonfinite=True)
        optim.step()
        optim.zero_grad(set_to_none=True)
        return dict(loss=torch.stack(losses).mean().item(), components=rows, gradients=norms, total_grad=norm.item(),
                    joint=joint_log,
                    schedule=sched, named_coverage=torch.stack(coverage).mean().item(), cf_cases=cases,
                    cf_normalization=cf_factor,cf_attempts=attempts)
