"""Foreground, direct-image VETRA CI26 experiment. Run from the repository root."""
from __future__ import annotations

import argparse
import gc
import itertools
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path

import torch
import numpy as np
from fate_oia.engine.ci26_base import (BaseStep, OrderedImages, seed_all, loader, make_base, replay, move, truth, task_state, console,
    restore_task, update_average, load, atomic, log, prefix, digest_state, capture_rng_state, restore_rng_state,
    file_sha256, object_sha256)
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import collect_calibration, device_copy, views
from fate_oia.engine.ci26_eval import evaluate, save_table, NAMES
from fate_oia.engine.ci26_losses import ORDER, activate, stage_loss
from fate_oia.engine.ci26_replay import bind_source, verify_replay
from fate_oia.engine.ci26_schedule import training_plan
from fate_oia.models.ci26_repair import build_policy
from fate_oia.engine import ci26_learn as repair_learn

TESTS = ['tests/test_'+name+'.py' for name in ('ci26','ci26_schedule','ci26_sparse','ci26_joint','ci26_repair','ci26_ceiling','ci26_gate_flow',
         'ci26_anchor','ci26_increment','ci26_residual','ci26_reuse','ci26_opportunity','ci26_console',
         'ci26_conditional','ci26_semantics','ci26_reserve','aie_cf_fixture','aie_cf_pairs',
         'aie_numeric_gate','aie_joint_source','vetra_tta_combo_calibrator','aie_action_to_reason_firewall',
         'aie_test_forward_rgb_only','aie_dino_frozen','aie_counterfactual_no_dino_rerun',
         'aie_deformable_reread','aie_foundation_equivalence','aie_accumulation_tail_flush',
         'aie_control_mass_match','aie_contribution_reconstruction','aie_test_not_used_for_calibration')]


def verify_tests(root):
    args = [sys.executable,'-B','-m','pytest','-q','--tb=short','-p','no:cacheprovider',*TESTS]
    proc = subprocess.run(args,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
    console(proc.stdout)
    proc.check_returncode()
    atomic(root/'tests.json',dict(command=args,result=proc.stdout,exit_code=proc.returncode))


def verify_preflight(root):
    events = [json.loads(s) for s in (root/'events.jsonl').read_text(encoding='utf8').splitlines()]
    observed = {x['event'] for x in events}
    required = {'zero_verified','forced_controls','complete','replayed_deployment'}
    manifest = json.loads((root/'manifest.json').read_bytes())
    if manifest['config'].get('joint_evidence'):
        required.add('joint_transferred')
        probe = next(e['joint']['paths'] for e in events if e['event']=='base_update' and e['update']==1)
        if len(probe)!=11 or any(not math.isfinite(v) or v<=0 for v in probe.values()):
            raise AssertionError(('Missing conditional observation gradient',probe))
    if manifest.get('reader_reference'):
        required.add('exact_reference_replay')
    else:
        required.update(('resume_verified','resume_next_step','coverage_verified'))
    if not required.issubset(observed):
        raise AssertionError(required-observed)
    base = json.loads((root/'split_manifest.json').read_bytes())['train']['B']
    if len(set(base['names']))!=16082 or base['count']!=16082:
        raise AssertionError('Preflight did not verify the full 16082-image base split')
    stages = repair_learn.order(manifest['config']) if 'repair' in manifest['config'] else ORDER
    for t,name in stages:
        tag = 'read%d_%s'%(t+1,name)
        grad = json.loads((root/'gradients'/(tag+'_01.json')).read_bytes())
        if not (root/(tag+'_COMPLETE.json')).exists() or not any(v and v>0 for v in grad.values()):
            raise AssertionError('Missing stage: '+tag)
        if name in ('route','warm'):
            totals = [e for e in events if e['event']=='stage_summary' and e['stage']==tag]
            if not totals or not totals[-1]['counters'].get('changed'):
                raise AssertionError('No observed policy changes: '+tag)
    endpoints = [x for x in events if x['event']=='test' and x['endpoint']=='complete']
    if not endpoints or sum(endpoints[-1]['read_hist'][1:])==0:
        raise AssertionError('Free policy did not buy a real observation')
    return {k:file_sha256(root/k) for k in ('tests.json','COMPLETE.json','events.jsonl','deployment.pth','split_manifest.json')}


def source_id():
    files = [p for folder in ('fate_oia','configs','tests') for p in Path(folder).rglob('*')
             if p.suffix in ('.py','.yaml','.json')]+[Path('vision_transformer.py'),Path('utils.py')]
    return object_sha256({p.as_posix():file_sha256(p) for p in files})


def verify_space(path,opt):
    free = shutil.disk_usage(path).free//2**20
    if free<opt['reserve_mib']:
        raise OSError('Not enough space for atomic checkpoint: %d MiB'%free)
    return free


def shuffled(ids,seed):
    ordered = list(ids)
    random.Random(seed).shuffle(ordered)
    return ordered


def check_batch_names(batches, expected, offset):
    actual = [name for batch in batches for name in batch['file_name']]
    if not actual or actual != expected[offset:offset+len(actual)]:
        raise RuntimeError('Training image order or membership mismatch at offset %d'%offset)
    return len(actual)


def frozen_fingerprint(model):
    return digest_state(dict(weights=model.state_dict(),buffers=dict(model.named_buffers())))


def get_best(folder,path,signature):
    ck = load(folder/path)
    if ck['identity']!=signature:
        raise ValueError('Wrong run ID: '+str(path))
    return ck


class Experiment:
    def __init__(self,args):
        self.smoke = args.smoke
        self.root = args.root.resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.opt = opt = replay.load_config('configs/vetra_ci26.yaml')
        self.plan = training_plan(opt, args.base_epochs)
        self.plan['implicit_spatial'] = opt['implicit_spatial'] = args.implicit_spatial
        if args.joint_evidence:
            self.plan['joint_evidence'] = opt['joint_evidence'] = .2
        if args.repair:
            opt['repair'] = replay.load_config('configs/ci26_repair.yaml')
            if args.joint_evidence:
                opt['repair']['aligned'] = True
            if args.residual:
                opt['repair'].update(replay.load_config('configs/ci26_residual.yaml'))
            if args.reserve:
                opt['repair']['reserve'] = True
            opt['head_epochs'] = opt['repair']['epochs']
            opt['cost_per_read'] = opt['repair']['read_fee']
            if not math.isfinite(opt['cost_per_read']) or opt['cost_per_read']<=0:
                raise ValueError('Reader cost must be finite and positive')
        self.base_dir = args.reader_base.resolve() if args.reader_base else self.root
        self.reference = None
        speed = json.loads(args.speed.read_bytes())
        if speed['signature']!=file_sha256('configs/vetra_ci26.yaml') or speed['device']!=torch.cuda.get_device_name():
            raise RuntimeError('Benchmark is not applicable')
        self.batch = speed['best']['batch']
        self.accum = speed['best']['accumulation']
        if self.batch*self.accum!=30 or speed['best']['peak_mib']>=speed['memory_limit_mib']:
            raise ValueError('Invalid batch configuration')
        self.seed = opt['seeds'][args.seed_index]
        self.workers = 0 if self.smoke else opt['workers']
        self.source = source_id()
        if not self.smoke:
            gate = json.loads(args.gate.read_bytes())
            if (not gate['passed'] or gate['source']!=self.source or gate['speed']!=file_sha256(args.speed)
                    or gate.get('base_plan')!=self.plan
                    or gate['evidence']!=verify_preflight(Path(gate['root'])) or args.commit!=gate['commit']):
                raise RuntimeError('Run preflight again on this exact source before full training')
        self.cfg,self.ds,self.test,self.splits,manifest = setup(opt)
        if args.reader_base:
            self.reference = bind_source(self.base_dir,object_sha256(manifest),self.seed,opt)
        if not self.smoke and (gate.get('reader_reference') != self.reference or gate.get('repair',False) != args.repair
                               or gate.get('residual',False) != args.residual
                               or gate.get('reserve',False) != args.reserve):
            raise RuntimeError('Reference/repair mode differs from preflight')
        self.identity = object_sha256([self.source,manifest,self.seed,self.smoke,self.batch,self.accum,self.plan,
                                      file_sha256(args.speed),args.comparator,self.reference,args.repair,args.residual,args.reserve])
        self.comparator = args.comparator
        self.latest = self.root/'checkpoint_latest.pth'
        prior = self.root/'manifest.json'
        if prior.exists():
            if not args.resume or json.loads(prior.read_bytes())['identity']!=self.identity:
                raise RuntimeError('Run already exists or identity changed')
        elif args.resume:
            raise RuntimeError('No run to resume')
        if (self.root/'COMPLETE.json').exists():
            raise RuntimeError('Completed run is immutable')
        self.train_ids = self.splits['B'][:]
        if self.train_ids != list(range(16082)) or len(self.train_ids)!=len(self.ds):
            raise RuntimeError('Base training must cover the full official train split exactly once')
        if args.repair:
            self.splits = repair_learn.reader_splits(self.ds,self.splits,opt['repair'])
        if self.smoke:
            if not self.reference:
                self.train_ids = shuffled(self.splits['base_only'],self.seed)[:600]
            for name,n in (('proposal',450),('approval',450),('route',600),('C',450)):
                self.splits[name] = shuffled(self.splits[name],self.seed)[:n]
            opt['bootstrap_reps']=32
        test_ids = list(range(4*self.batch if self.smoke else len(self.test)))
        self.test_ld = loader(self.test,test_ids,self.cfg,self.batch,self.workers,self.seed,persistent=True)
        self.train_ld = OrderedImages(self.ds,self.cfg,self.batch,opt['workers'],self.seed)
        self.end_epoch = 1 if self.smoke else self.plan['epochs']
        self.steps_per_epoch = math.ceil(len(self.train_ids)/(self.batch*self.accum))
        self.total = self.steps_per_epoch*opt['horizon']
        self.speedsig = file_sha256(args.speed)
        self.sources = {k:i for i,k in enumerate(sorted(set(prefix(r.file_name) for r in self.ds.samples)))}
        atomic(prior,dict(identity=self.identity,source=self.source,config=opt,split_sha=object_sha256(manifest),
               seed=self.seed,smoke=self.smoke,task_init='frozen_reference' if self.reference else 'random',
               feature_cache=False,comparator=args.comparator,reader_reference=self.reference,
               base_scope='smoke_subset' if self.smoke and not self.reference else 'official_train_all',
               calibration_excluded_from_training=self.smoke and not self.reference,base_names_hash=object_sha256(
                   [self.ds.samples[i].file_name for i in self.train_ids]),
               public_backbone=opt['public_sha256'],training_count=len(self.train_ids),test_count=len(test_ids),
               device=torch.cuda.get_device_name(),torch=str(torch.__version__),pid=os.getpid(),workers=self.workers,
               batch=self.batch,accum=self.accum,epochs=0 if self.reference else self.end_epoch,
               scheduled_updates=0 if self.reference else self.total,base_plan=self.plan,
               actual_planned_updates=0 if self.reference else self.steps_per_epoch*self.end_epoch,
               updates_per_epoch=0 if self.reference else self.steps_per_epoch,internal_test_selected=True,publication_blind_test=False,
               reference_config=file_sha256(opt['base']),command=sys.argv,commit=args.commit))
        atomic(self.root/'split_manifest.json',manifest)
        if args.repair:
            readers = {k:[self.ds.samples[i].file_name for i in self.splits[k]] for k in ('C','proposal','approval','route')}
            atomic(self.root/'reader_split.json',dict(names=readers,sha256=object_sha256(readers),
                    counts={k:len(v) for k,v in readers.items()},base_seen_all=bool(self.reference or not self.smoke)))
        log(self.root,'init',identity=self.identity,batch=self.batch,accum=self.accum,model_rng=self.seed,
            test=len(test_ids),train=len(self.train_ids),steps=self.steps_per_epoch,space=verify_space(self.root,opt),
            pid=os.getpid(),resume=args.resume,source=self.source)

    def save(self,**data):
        verify_space(self.root,self.opt)
        atomic(self.latest,dict(identity=self.identity,**data))

    def test_base(self,model,tag,best):
        dep = collect_calibration(model,self.train_ld.order(self.splits['C']),self.cfg,self.opt)
        row = evaluate(model,None,dep,self.test_ld,self.root,tag)
        if row['joint']>best:
            best = row['joint']
            atomic(self.root/'best_base.pth',dict(identity=self.identity,model=task_state(model),dep=dep,score=row))
            log(self.root,'base_best',tag=tag,joint=best)
        return best

    def base(self,model,ck):
        cfg,opt = self.cfg,self.opt
        builder = replay.AIEStructuredEvidenceBuilder(cfg['primary']['scene_predicates'],cfg['data']['bdd100k_root'])
        if not builder.index.label_map or not builder.index.drivable_map:
            raise RuntimeError('Missing original BDD100K predicate supervision')
        step = BaseStep(cfg,opt,model,self.seed,builder)
        best,avg,epoch,offset,update = -1.,{},1,0,0
        if ck:
            step.restore(ck['training'])
            best,avg,epoch,offset,update = (ck[k] for k in ('best','avg','epoch','offset','update'))
        else:
            log(self.root,'random_start',full_state=frozen_fingerprint(model),rng=digest_state(capture_rng_state()))
        while epoch<=self.end_epoch:
            indices = shuffled(self.train_ids,self.seed+epoch)
            expected = [self.ds.samples[i].file_name for i in indices]
            if len(set(expected))!=len(self.train_ids) or not 0<=offset<=len(indices):
                raise RuntimeError('Repeated image or invalid checkpoint position')
            order_hash = object_sha256(indices)
            stream = iter(self.train_ld.order(indices[offset:]))
            log(self.root,'base_epoch',epoch=epoch,order=order_hash,offset=offset,planned=len(expected),
                names_hash=object_sha256(expected))
            last = time.perf_counter()
            while offset<len(indices):
                batches = list(itertools.islice(stream,self.accum))
                if not batches:
                    raise RuntimeError('Truncated loader')
                batch_count = check_batch_names(batches,expected,offset)
                horizon = self.steps_per_epoch if self.smoke else self.total
                # In preflight, visit an active CF point at the restart check, even on a longer smoke run.
                schedule_step = max(update,math.ceil(horizon*cfg['counterfactual']['full_ratio'])) if self.smoke and update else update
                if self.smoke and update==1:
                    replica = make_base(cfg,opt)
                    independent = BaseStep(cfg,opt,replica,self.seed,builder)
                    restored = get_best(self.root,self.latest,self.identity)
                    independent.restore(restored['training'])
                    compare = independent.update(batches,schedule_step,horizon,force_cf=True)
                    replay_weights = task_state(replica)
                    expected_rng = digest_state(capture_rng_state())
                    restore_rng_state(restored['training']['rng'])
                    del replica,independent,restored
                info = step.update(batches,schedule_step,horizon,force_cf=self.smoke)
                if self.smoke and update==1:
                    actual = task_state(model)
                    max_error = max(float((actual[k].float()-v.float()).abs().max()) for k,v in replay_weights.items() if v.numel())
                    if (max_error>1.e-4 or abs(info['loss']-compare['loss'])>1.e-5 or not info['cf_cases']
                            or info['schedule']['cf']<=0 or expected_rng!=digest_state(capture_rng_state())):
                        raise AssertionError(('Next update replay or active CF failed',max_error,info['schedule'],
                                              len(info['cf_cases']),info['loss']-compare['loss']))
                    log(self.root,'resume_next_step',max_error=max_error,cf=info['schedule']['cf'],loss=info['loss'])
                    del replay_weights,actual
                if not math.isfinite(info['loss']):
                    raise FloatingPointError('Nonfinite loss')
                update += 1
                offset += batch_count
                end = time.perf_counter()
                cases = info.pop('cf_cases')
                attempts = info.pop('cf_attempts')
                if attempts:
                    log(self.root,'cf',update=update,cases=cases,attempts=attempts)
                if update<=2 or update%10==0 or offset==len(indices):
                    rows = info.pop('components')
                    replay.append_jsonl(self.root/'loss_components.jsonl',dict(epoch=epoch,update=update,components=rows,**info))
                    log(self.root,'base_update',epoch=epoch,update=update,seen=offset,seconds=round(end-last,3),
                        cf=len(cases),memory_mib=torch.cuda.memory_reserved()//2**20,**info)
                if update==1 or update%opt['checkpoint_interval']==0 or offset==len(indices):
                    saved = step.snapshot()
                    self.save(stage='base',training=saved,avg=avg,best=best,epoch=epoch,offset=offset,update=update)
                    if self.smoke and update==1:
                        replica = make_base(cfg,opt)
                        independent = BaseStep(cfg,opt,replica,self.seed,builder)
                        restored = get_best(self.root,self.latest,self.identity)
                        independent.restore(restored['training'])
                        if digest_state(independent.snapshot())!=digest_state(saved) or frozen_fingerprint(replica)!=frozen_fingerprint(model):
                            raise AssertionError('Base restore mismatch')
                        log(self.root,'resume_verified',update=update)
                        del replica,independent,restored
                    del saved
                last = end
            if offset!=len(expected) or update!=epoch*self.steps_per_epoch or next(stream,None) is not None:
                raise RuntimeError('Incomplete or duplicated base training pass')
            log(self.root,'coverage_verified',epoch=epoch,images=offset,unique=len(set(expected)),
                updates=self.steps_per_epoch,names_hash=object_sha256(expected))
            if self.smoke or epoch in opt['average_epochs']:
                update_average(avg,model,1 if self.smoke else opt['average_epochs'].index(epoch)+1)
            state = step.snapshot()
            log(self.root,'epoch_seal',epoch=epoch,state=frozen_fingerprint(model),optimizer=digest_state(state['optimizer']),
                rng=digest_state(state['rng']),rank_memory=digest_state(state['memory']),slots=state['slots'])
            best = self.test_base(model,'base_%02d'%epoch,best)
            if epoch==self.plan['window'][-1] and not self.smoke:
                restore_task(model,avg)
                best = self.test_base(model,self.plan['tag'],best)
                restore_task(model,state['task'])
            restore_rng_state(state['rng'])
            epoch,offset = epoch+1,0
            self.save(stage='base',training=state,avg=avg,best=best,epoch=epoch,offset=0,update=update)
            del state
        atomic(self.root/'BASE_COMPLETE.json',dict(identity=self.identity,best=best,updates=update))

    def run(self):
        seed_all(self.seed)
        model = make_base(self.cfg,self.opt)
        latest = get_best(self.root,self.latest,self.identity) if self.latest.exists() else None
        if not self.reference and not (self.root/'BASE_COMPLETE.json').exists():
            self.base(model,latest)
            latest = None
        base = get_best(self.base_dir,'best_base.pth',self.reference['identity'] if self.reference else self.identity)
        if self.reference and base['dep']['hash']!=self.reference['decoder']:
            raise ValueError('Calibration differs from the paired source')
        restore_task(model,base['model'])
        model.requires_grad_(False).eval().zero_grad(set_to_none=True)
        before = frozen_fingerprint(model)
        if self.comparator:
            atomic(self.root/'COMPLETE.json',dict(identity=self.identity,score=base['score'],comparator=True))
            return
        log(self.root,'base_locked',selected=base['score']['tag'],model=before,decoder=base['dep']['hash'])
        seed_all(self.seed+2600)
        policy = build_policy(model.foundation.predicate_head.names,self.cfg,self.opt).cuda()
        if self.opt.get('joint_evidence'):
            from fate_oia.engine.ci26_joint import transfer
            n = transfer(model.foundation.trunk.acquisition,policy)
            log(self.root,'joint_transferred',tensors=n,base=before,selected=base['score']['tag'])
        dep = device_copy(base['dep'])
        self.verify_zero(model,policy,dep)
        self.heads(model,policy,dep,latest if latest and latest['stage']=='head' else None)
        if frozen_fingerprint(model)!=before:
            raise AssertionError('Frozen base drift')
        best = get_best(self.root,'best_complete.pth',self.identity)
        if best['base_sha']!=file_sha256(self.base_dir/'best_base.pth') or best['decoder']!=base['dep']['hash']:
            raise RuntimeError('Selected policy belongs to another base or calibration')
        policy.load_state_dict(best['policy'],strict=True)
        policy.eval().requires_grad_(False)
        audit = evaluate(model,policy,dep,self.test_ld,self.root,'audit_best',audit=True)
        if any(audit[k]!=best['score'][k] for k in ('TP','FP','FN','order_hash','read_hist')):
            raise AssertionError('Selected model not reproducible')
        with np.load(self.root/'test'/(best['score']['tag']+'.npz')) as a, np.load(self.root/'test/audit_best.npz') as b:
            if not all(np.array_equal(a[k],b[k]) for k in ('p','orig','y','b','spent','tau','names')):
                raise AssertionError('Best replay changed an individual row')
        package = self.root/'deployment.pth'
        atomic(package,dict(model=base['model'],policy=best['policy'],dep=base['dep'],opt=self.opt,
                            cfg=self.cfg,identity=self.identity,source=self.source,tag=best['score']['tag']))
        from fate_oia.engine.ci26_infer import restore, infer
        deployed = restore(package)
        images = next(iter(self.test_ld))['image'].cuda()
        pred = infer(deployed,images)
        with np.load(self.root/'test/audit_best.npz') as table:
            if not np.array_equal(pred['p'].cpu().numpy(),table['p'][:len(images)]):
                raise AssertionError('Label-free exported model drift')
        log(self.root,'replayed_deployment',rows=len(images),sha256=file_sha256(package))
        purchased = sum(audit['read_hist'][1:])
        changes = sum(audit['corrected'])+sum(audit['harmed'])
        active = purchased>0 and changes>0
        status = 'preflight' if self.smoke else ('active' if active else 'reader_inactive')
        report = dict(identity=self.identity,selected=best['score']['tag'],score=audit,baseline=base['score'],reader_reference=self.reference,
                      base_digest=before,policy_digest=digest_state(best['policy']),reader_status=status,
                      purchased=purchased,changed=changes,targets_met=active and audit['controls']['target'])
        atomic(self.root/'FINISHED.json',report)
        if self.smoke or active:
            atomic(self.root/'COMPLETE.json',report)
        log(self.root,'complete' if self.smoke or active else 'reader_inactive',reader_status=status,
            purchased=purchased,changed=changes,selected=best['score']['tag'],metrics={k:audit[k] for k in NAMES})

    @torch.no_grad()
    def verify_zero(self,model,policy,dep):
        batch = move(next(iter(loader(self.ds,self.splits['proposal'][:self.batch],self.cfg,self.batch,0,self.seed))))
        rng = digest_state(capture_rng_state())
        p,z,flip = views(model,batch,dep,False)
        s = views(model,batch,dep,True)
        st,_ = policy(s,dep['ref'],budget=0)
        if not (torch.equal(p,st['p']) and torch.equal(z,s['original']) and torch.equal(flip,s['flip'])):
            raise AssertionError('Off-path differs from independent Replay computation')
        if digest_state(capture_rng_state())!=rng:
            raise AssertionError('Trace altered RNG')
        if self.smoke:
            from fate_oia.engine.ci26_audit import replay_arms
            from fate_oia.engine.ci26_eval import trace_table
            forced = torch.arange(len(p),device=p.device)%3
            last,path = policy(s,dep['ref'],counts=forced)
            if not torch.equal(last['spent'],forced):
                raise AssertionError('Budget accounting mismatch')
            trace_table(s,path,truth(batch),dep['ref'])
            arms,costs,_ = replay_arms(model,policy,s,dep,last,path)
            if not all(torch.isfinite(x).all() for x in arms.values()):
                raise AssertionError('Non-finite intervention')
            log(self.root,'forced_controls',arms=sorted(arms),counts=forced)
        log(self.root,'zero_verified',rows=len(p),views=digest_state((z,flip)),outputs=digest_state(p))

    def heads(self,model,policy,dep,ck):
        best = -1.
        schedule,enable,compute = (repair_learn.order(self.opt),repair_learn.activate,repair_learn.stage_loss) if 'repair' in self.opt else (ORDER,activate,stage_loss)
        if ck:
            policy.load_state_dict(ck['policy'])
            best = ck['best']
        for stage_id,(t,stage) in enumerate(schedule):
            if ck and stage_id<ck['stage_id']:
                continue
            params = enable(policy,t,stage)
            optim = torch.optim.AdamW(params,lr=self.opt['head_lr'],weight_decay=.01)
            epochs = (2 if stage in ('proposal','approval') else 1) if self.smoke else self.opt['head_epochs'][stage]
            epoch,offset = 1,0
            support,counters = {},{}
            if ck and stage_id==ck['stage_id']:
                optim.load_state_dict(ck['optim'])
                restore_rng_state(ck['rng'])
                epoch,offset,support = ck['epoch'],ck['offset'],ck['support']
                counters = ck['counters']
            role = {'predict':'proposal','realign':'proposal','write':'proposal','warm':'route'}.get(stage,stage)
            tag = 'read%d_%s'%(t+1,stage)
            anchor = None
            fixed_address = None
            if self.opt.get('repair',{}).get('residual') and stage in ('proposal','write'):
                from fate_oia.engine.ci26_residual import FoldReference
                anchor = FoldReference(self.root,t)
                atomic(self.root/(tag+'_reference.json'),anchor.stats)
            if stage in ('realign','write'):
                fixed_address = digest_state(policy.steps[t].proposal.nominate.state_dict())
                log(self.root,'address_frozen',stage=tag,sha=fixed_address)
            base_hash = frozen_fingerprint(model)
            log(self.root,'stage_begin',stage=tag,subset=role,trainable=sum(p.numel() for p in params),
                epochs=epochs,offset=offset,epoch=epoch)
            def checkpoint():
                self.save(stage='head',stage_id=stage_id,epoch=epoch,offset=offset,policy=policy.state_dict(),
                    best=best,support=support,counters=counters,optim=optim.state_dict(),rng=capture_rng_state(),decoder=dep['hash'])
            while epoch<=epochs:
                seed = self.seed+100*stage_id+epoch
                order = shuffled(self.splits[role],seed)
                ld = self.train_ld.order(order[offset:])
                for cpu in ld:
                    batch = move(cpu)
                    s = views(model,batch,dep,True)
                    y = truth(batch)
                    src = [self.sources[prefix(n)] for n in cpu['file_name']]
                    optim.zero_grad(set_to_none=True)
                    if cpu['file_name']!=[self.ds.samples[i].file_name for i in order[offset:offset+len(src)]]:
                        raise RuntimeError('Reader input order drift')
                    extra = {} if anchor is None else {'offsets':anchor.batch(cpu['file_name'],y.device)}
                    loss,info,events = compute(policy,s,dep['ref'],t,stage,y,torch.tensor(src,device='cuda'),epoch,**extra)
                    if not torch.isfinite(loss):
                        raise FloatingPointError(tag)
                    loss.backward()
                    norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
                    if any(p.grad is not None for p in policy.parameters() if not p.requires_grad):
                        raise AssertionError('Frozen stage received gradients')
                    if any(p.grad is not None for p in model.parameters()):
                        raise AssertionError('Gradient reached original base')
                    if norm>0 and not counters.get('updates'):
                        norms = {k:float(p.grad.norm()) if p.grad is not None else None for k,p in policy.named_parameters() if p.requires_grad}
                        if not any(v for v in norms.values()):
                            raise RuntimeError('No gradients in '+tag)
                        atomic(self.root/'gradients'/('%s_%02d.json'%(tag,epoch)),norms)
                    if norm>0:
                        optim.step()
                        counters['updates'] = counters.get('updates',0)+1
                    else:
                        counters['skipped_empty'] = counters.get('skipped_empty',0)+1
                    for key in ('pairs','wins','sign_wins','reused','possible','changed','reachable','paid','exposed',
                                'address_pairs','address_wins','action_pairs','action_wins','act_changed','exp_changed','feedback_changes'):
                        if key in info:
                            counters[key] = counters.get(key,0)+int(info[key])
                    for key in ('crossing','approved','undo','unsupported','rejected_risk','extra_cross'):
                        if key in events:
                            counters[key] = counters.get(key,0)+int(events[key].sum())
                    for key in ('first_held','used_credit'):
                        if key in events:
                            counters[key] = counters.get(key,0)+int((events[key]!=0).sum())
                    if 'extra_cross' in events and 'approved' in events:
                        extra = events['extra_cross'] & events['approved']
                        counters['extra_approved'] = counters.get('extra_approved',0)+int(extra.sum())
                    if stage=='approval':
                        side = events['direction'].long().cpu()
                        gold = y.long().cpu()
                        for j,k in enumerate(src):
                            counts = support.setdefault(k,torch.zeros(25,2,2,dtype=torch.long))
                            counts[torch.arange(25),side[j],gold[j]] = 1
                    save_table(self.root/'exposure'/tag/('%02d_%05d.npz'%(epoch,offset)),
                               dict(names=cpu['file_name'],truth=y,**events))
                    if offset%(self.batch*20)==0:
                        log(self.root,'head_update',stage=tag,epoch=epoch,seen=offset+len(src),
                            loss=loss.detach(),grad=norm.detach(),info=info)
                    offset += len(src)
                    del s,events,loss,info,batch
                    if offset%(self.batch*self.opt['checkpoint_interval'])==0 or offset==len(order):
                        checkpoint()
                if offset!=len(order) or len(set(order))!=len(order):
                    raise RuntimeError('Incomplete or duplicated reader training at '+tag)
                if not counters.get('updates'):
                    raise RuntimeError('No effective supervision for whole epoch: '+tag)
                if stage=='approval':
                    counts = torch.stack(list(support.values())).sum(0)
                    risk = policy.steps[t].approval
                    risk.support.copy_(counts)
                    risk.shadow.support.copy_(counts)
                    log(self.root,'direction_support',step=t,eligible=(counts.amin(-1)>=self.opt['min_support']).sum(),counts=counts)
                complete = stage_id==len(schedule)-1
                log(self.root,'stage_summary',stage=tag,epoch=epoch,counters=counters,images=offset,order=object_sha256(order))
                score = evaluate(model,policy,dep,self.test_ld,self.root,tag+'_%02d'%epoch,
                                 probe=None if complete else (t,stage))
                if self.reference:
                    src = self.base_dir/'test'/(self.reference['table_tag']+'.npz')
                    if file_sha256(src)!=self.reference['table_sha']:
                        raise ValueError('Reference table changed')
                    n = verify_replay(src,self.root/'test'/(score['tag']+'.npz'),len(self.test_ld.dataset))
                    log(self.root,'exact_reference_replay',rows=n,tag=score['tag'])
                if complete and score['joint']>best:
                    best = score['joint']
                    atomic(self.root/'best_complete.pth',dict(identity=self.identity,policy=policy.state_dict(),
                        score=score,base_sha=file_sha256(self.base_dir/'best_base.pth'),decoder=dep['hash']))
                    log(self.root,'complete_best',tag=score['tag'],joint=best)
                epoch,offset,counters = epoch+1,0,{}
                checkpoint()
            if frozen_fingerprint(model)!=base_hash:
                raise AssertionError('Base changed during '+tag)
            if fixed_address and fixed_address!=digest_state(policy.steps[t].proposal.nominate.state_dict()):
                raise AssertionError('Address generator changed after nomination: '+tag)
            atomic(self.root/(tag+'_COMPLETE.json'),dict(identity=self.identity,stage_id=stage_id,
                head=digest_state(getattr(policy.steps[t],repair_learn.module_name(stage)).state_dict()),base=base_hash))
            ck = None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--speed',type=Path,required=True)
    parser.add_argument('--gate',type=Path,required=True)
    parser.add_argument('--seed-index',type=int,default=0,choices=(0,1,2))
    parser.add_argument('--commit',default='preflight')
    parser.add_argument('--comparator',action='store_true')
    parser.add_argument('--base-epochs',type=int,help='Explicit full-data primary epochs, independent of averaging')
    parser.add_argument('--implicit-spatial',action='store_true',help='Use the entmax support Jacobian in primary training')
    parser.add_argument('--joint-evidence',action='store_true',help='Train both observation steps jointly with primary maps and nodes')
    parser.add_argument('--repair',action='store_true')
    parser.add_argument('--residual',action='store_true',help='Train source-held-out residual writer on frozen addresses')
    parser.add_argument('--reserve',action='store_true',help='Corroborate first-read subthreshold evidence on disjoint supports')
    parser.add_argument('--reader-base',type=Path,help='Paired read-head retraining only; not a fresh base run')
    parser.add_argument('--smoke',action='store_true')
    parser.add_argument('--resume',action='store_true')
    args = parser.parse_args()
    if args.joint_evidence and (not args.repair or not args.implicit_spatial or args.reader_base or args.residual
                                or args.reserve or args.comparator or args.base_epochs!=20):
        parser.error('Joint read training requires --repair --implicit-spatial --base-epochs 20 and a fresh primary')
    if args.reader_base and (args.base_epochs is not None or args.implicit_spatial):
        parser.error('A frozen reader reference is not a new primary training run')
    if args.residual and not args.repair:
        parser.error('--residual requires --repair')
    if args.reserve and not args.residual:
        parser.error('--reserve requires --repair --residual')
    if args.reader_base and (not args.repair or args.comparator or args.root.resolve()==args.reader_base.resolve()
                             or args.reader_base.resolve() in args.root.resolve().parents):
        parser.error('Use --repair with a distinct output tree and no --comparator')
    args.root.mkdir(parents=True,exist_ok=True)
    if args.smoke and args.comparator:
        raise ValueError('The smoke gate requires all stages')
    import msvcrt
    with (args.root/'foreground.lock').open('a+b') as handle:
        handle.seek(0)
        msvcrt.locking(handle.fileno(),msvcrt.LK_NBLCK,1)
        try:
            if args.smoke:
                verify_tests(args.root)
            run = Experiment(args)
            run.run()
            if args.smoke:
                evidence = verify_preflight(args.root)
                atomic(args.gate,dict(source=run.source,speed=run.speedsig,passed=True,identity=run.identity,base_plan=run.plan,
                                      reader_reference=run.reference,repair=args.repair,residual=args.residual,reserve=args.reserve,
                                      root=str(args.root.resolve()),evidence=evidence,commit=args.commit))
                console('CI26_PREFLIGHT_PASS',args.commit,run.source)
        except BaseException:
            if not (args.root/'COMPLETE.json').exists():
                atomic(args.root/('failure_%d.json'%time.time_ns()),dict(time=time.time(),trace=traceback.format_exc()))
            raise
        finally:
            handle.seek(0)
            msvcrt.locking(handle.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()
