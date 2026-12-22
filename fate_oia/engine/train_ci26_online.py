"""Foreground direct-RGB joint experiment with complete-policy epoch selection."""
import argparse
import itertools
import json
import math
from pathlib import Path
import sys
import time
import traceback

import numpy as np
import torch

from fate_oia.engine.ci26_base import (BaseStep, OrderedImages, atomic, capture_rng_state, digest_state,
    file_sha256, load, loader, log, make_base, move, object_sha256, replay, restore_rng_state,
    restore_task, seed_all, task_state)
from fate_oia.engine.ci26_bench import setup
from fate_oia.engine.ci26_deploy import device_copy, metrics, views
from fate_oia.engine.ci26_eval import evaluate
from fate_oia.engine.ci26_online import JointAcquisition, configure
from fate_oia.engine.ci26_online_plan import HORIZON, empty_selection, select_epoch
from fate_oia.engine.train_ci26 import check_batch_names, shuffled, source_id, verify_space


class OnlineExperiment:
    def __init__(self,args):
        self.args, self.root = args,args.root.resolve()
        self.root.mkdir(parents=True,exist_ok=True)
        self.smoke = args.smoke
        self.opt = replay.load_config('configs/vetra_ci26.yaml')
        self.opt['repair'] = replay.load_config('configs/ci26_repair.yaml')
        self.cfg,self.ds,self.test,self.splits,self.split_manifest = setup(self.opt)
        configure(self.cfg,self.opt)
        self.opt['workers'] = 6
        self.batch,self.accum = args.batch,30//args.batch
        if args.batch not in (6,10,15,30):
            raise ValueError('Effective batch must be 30')
        self.steps = math.ceil(16082/30)
        self.source = source_id()
        self.seed = self.opt['seeds'][0]
        self.identity = object_sha256([self.source,self.cfg,self.opt,self.smoke,self.batch,self.accum,self.seed])
        if self.smoke:
            self.opt['bootstrap_reps'] = 32
        prior = self.root/'manifest.json'
        if prior.exists():
            if not args.resume or json.loads(prior.read_bytes())['identity'] != self.identity:
                raise RuntimeError('Run exists or source/config changed')
        elif args.resume:
            raise RuntimeError('No matching run')
        if (self.root/'COMPLETE.json').exists():
            raise RuntimeError('Completed run')
        if not self.smoke:
            gate = json.loads(args.gate.read_bytes())
            files = {k:file_sha256(Path(gate['root'])/k) for k in ('SMOKE_PASS.json','manifest.json','events.jsonl')}
            if (not gate['passed'] or gate['source']!=self.source or gate['batch']!=self.batch
                    or gate['evidence']!=files):
                raise RuntimeError('Full run requires completed RGB smoke from this source')
        test_ids = list(range(60 if self.smoke else 4572))
        self.test_ld = loader(self.test,test_ids,self.cfg,self.batch,0 if self.smoke else 2,self.seed,persistent=True)
        self.train_ld = OrderedImages(self.ds,self.cfg,self.batch,self.opt['workers'],self.seed)
        atomic(prior,dict(identity=self.identity,source=self.source,config=self.opt,training_config=self.cfg,
                         seed=self.seed,smoke=self.smoke,batch=self.batch,accum=self.accum,train=16082,test=len(test_ids),
                         training_count=16082,test_count=len(test_ids),feature_cache=False,task_init='random',
                         independent_test=False,selection='test',early_stop_patience=5,lr_horizon=HORIZON,
                         warmup_epochs=1,full_policy_epoch=2,full_strength_epoch=4,
                         initialization='public frozen DINO; random task model and full acquisition policy',
                         device=torch.cuda.get_device_name(),command=sys.argv,commit=args.commit))
        atomic(self.root/'split_manifest.json',self.split_manifest)
        verify_space(self.root,self.opt)

    def save(self,step,epoch,offset,update,selection,status='train'):
        verify_space(self.root,self.opt)
        atomic(self.root/'checkpoint_latest.pth',dict(identity=self.identity,epoch=epoch,offset=offset,update=update,
                                                     selection=selection,status=status,training=step.snapshot()))

    def calibration(self,model,online,epoch):
        ids = self.splits['C']
        names = [self.ds.samples[i].file_name for i in ids]
        log(self.root,'calibration_start',epoch=epoch,n=len(ids),split='train_C')
        dep,counts = online.calibrate_train(model,self.train_ld.order(ids),names)
        log(self.root,'training_calibration',epoch=epoch,hash=dep['hash'],support=counts,
            counts=len(names),support_scope='distinct train source groups; current no-read direction',
            independent_holdout=False)
        return dep

    def smoke_run(self,model,step,online):
        # Real images from the full official loader, forced clock points only in this throwaway run.
        ids = shuffled(self.splits['B'],self.seed+1)[:600]
        stream = iter(self.train_ld.order(ids))
        for i in range(12):
            info = step.update(list(itertools.islice(stream,self.accum)),i*self.steps//12,self.steps*HORIZON)
            log(self.root,'smoke_warmup',i=i,loss=info['loss'],schedule=info['schedule'])
        self.calibration(model,online,1)
        stream = iter(self.train_ld.order(ids[360:]))
        window = list(itertools.islice(stream,self.accum))
        saved = step.snapshot()
        atomic(self.root/'smoke_resume.pth',saved)
        original = step.update(window,self.steps,self.steps*HORIZON,force_cf=True)
        trained = step.snapshot()
        trained_hash = digest_state(trained)
        rng = capture_rng_state()
        before_reload = load(self.root/'smoke_resume.pth')
        step.restore(before_reload)
        repeat = step.update(window,self.steps,self.steps*HORIZON,force_cf=True)
        replayed = step.snapshot()
        tensor_error = max(float((v.float()-replayed['task'][k].float()).abs().max())
                           for k,v in trained['task'].items() if v.numel())
        policy_error = max(float((v.float()-replayed['online']['policy'][k].float()).abs().max())
                           for k,v in trained['online']['policy'].items() if v.numel())
        if (max(tensor_error,policy_error)>1.e-4 or abs(original['loss']-repeat['loss'])>1.e-5
                or digest_state(rng)!=digest_state(replayed['rng'])):
            raise AssertionError(('Joint resume diverged',tensor_error,policy_error,original['loss'],repeat['loss']))
        log(self.root,'online_resume_verified',task_error=tensor_error,policy_error=policy_error,
            loss_error=abs(original['loss']-repeat['loss']),exact=trained_hash==digest_state(replayed))
        gradients = original['joint']
        missing = {k:v for k,v in gradients.items() if k.startswith('grad_') and (not torch.isfinite(v) or v<=0)}
        if len([k for k in gradients if k.startswith('grad_')])!=16 or missing:
            raise AssertionError(('Missing actual RGB joint gradient',gradients))
        if not original['cf_cases']:
            raise AssertionError('Smoke has no real counterfactual events')
        log(self.root,'online_gradient_verified',**gradients)
        for i in range(1,8):
            more = step.update(list(itertools.islice(stream,self.accum)),self.steps+i,self.steps*HORIZON)
            log(self.root,'smoke_active',i=i,loss=more['loss'],joint=more['joint'],
                peak_mib=torch.cuda.max_memory_reserved()//2**20)
        self.calibration(model,online,2)
        online.policy.navigation_ready.fill_(True)
        row = evaluate(model,online.policy,online.dep,self.test_ld,self.root,'smoke_complete')
        if not sum(row['read_hist'][1:]):
            raise RuntimeError('Free policy selected no observations in the RGB preflight')
        batch = move(next(iter(self.test_ld)))
        with torch.no_grad():
            s = views(model,batch,online.dep,True)
            zero,_ = online.policy(s,online.dep['ref'],budget=0)
            if not torch.equal(zero['p'],s['p0']):
                raise AssertionError('Zero-read drift')
            forced,trace = online.policy(s,online.dep['ref'],counts=torch.arange(len(s['p0']),device='cuda')%3)
            if not torch.equal(forced['spent'],torch.arange(len(s['p0']),device='cuda')%3):
                raise AssertionError('Forced coverage failed')
            for rec in trace:
                unapproved = ~(rec['decision']['approved'][:,0]|rec['decision']['undo'][:,0,None])
                if not torch.equal(rec['before']['p'][unapproved],rec['after']['p'][unapproved]):
                    raise AssertionError('Unauthorized prediction drift')
        passed = dict(identity=self.identity,source=self.source,batch=self.batch,passed=True,
                      gradient_count=16,resume=True,zero_read=True,forced_budget=True,score=row)
        atomic(self.root/'SMOKE_PASS.json',passed)
        files = {k:file_sha256(self.root/k) for k in ('SMOKE_PASS.json','manifest.json','events.jsonl')}
        atomic(self.args.gate,dict(**passed,root=str(self.root),evidence=files))

    def run(self):
        seed_all(self.seed)
        model = make_base(self.cfg,self.opt)
        online = JointAcquisition(model,self.cfg,self.opt,self.steps,check=self.smoke)
        builder = replay.AIEStructuredEvidenceBuilder(self.cfg['primary']['scene_predicates'],self.cfg['data']['bdd100k_root'])
        if not builder.index.label_map or not builder.index.drivable_map:
            raise RuntimeError('Missing real traffic predicate supervision')
        step = BaseStep(self.cfg,self.opt,model,self.seed,builder,online)
        if self.smoke:
            self.smoke_run(model,step,online)
            return
        epoch,offset,update,selection,status = 1,0,0,empty_selection(),'train'
        latest = self.root/'checkpoint_latest.pth'
        if self.args.resume:
            ck = load(latest)
            if ck['identity']!=self.identity:
                raise RuntimeError('Wrong resume checkpoint')
            step.restore(ck['training'])
            epoch,offset,update,selection,status = (ck[k] for k in ('epoch','offset','update','selection','status'))
            log(self.root,'resumed',epoch=epoch,offset=offset,update=update,selection=selection)
        else:
            log(self.root,'random_start',task=digest_state(task_state(model)),policy=digest_state(online.snapshot()),
                steps_per_epoch=self.steps)
        while epoch<=HORIZON and not selection['stop']:
            ids = shuffled(self.splits['B'],self.seed+epoch)
            expected = [self.ds.samples[i].file_name for i in ids]
            if len(set(expected))!=16082 or not 0<=offset<=16082:
                raise RuntimeError('Incomplete training order')
            if status=='train':
                log(self.root,'epoch_start',epoch=epoch,offset=offset,update=update,planned=16082,
                    order=object_sha256(expected))
                stream = iter(self.train_ld.order(ids[offset:]))
                while offset<len(ids):
                    batches = list(itertools.islice(stream,self.accum))
                    n = check_batch_names(batches,expected,offset)
                    info = step.update(batches,update,self.steps*HORIZON)
                    if not math.isfinite(info['loss']):
                        raise FloatingPointError('Nonfinite joint loss')
                    update,offset = update+1,offset+n
                    cases,attempts = info.pop('cf_cases'),info.pop('cf_attempts')
                    if attempts:
                        log(self.root,'cf',update=update,cases=cases,attempts=attempts)
                    if update<=2 or update%10==0 or offset==len(ids) or (update-1)%self.steps==0:
                        log(self.root,'online_update',epoch=epoch,update=update,seen=offset,
                            memory_mib=torch.cuda.max_memory_reserved()//2**20,cf=len(cases),**info)
                    if update==1 or update%30==0 or offset==len(ids):
                        self.save(step,epoch,offset,update,selection)
                if offset!=16082 or update!=epoch*self.steps or next(stream,None) is not None:
                    raise AssertionError('Missing/duplicate training image')
                log(self.root,'coverage_verified',epoch=epoch,images=16082,unique=16082,updates=self.steps)
                status='evaluate'
                self.save(step,epoch,offset,update,selection,status)
            rng = capture_rng_state()
            self.calibration(model,online,epoch)
            online.policy.navigation_ready.fill_(epoch>=2)
            row = evaluate(model,online.policy,online.dep,self.test_ld,self.root,'epoch_%02d'%epoch)
            row['epoch']=epoch
            with np.load(self.root/'test'/('epoch_%02d.npz'%epoch)) as data:
                baseline = metrics(data['y'],data['orig']>=data['tau'])
            log(self.root,'epoch_comparison',epoch=epoch,initial=baseline,complete=row,
                delta={k:row[k]-baseline[k] for k in ('Act_mF1','Exp_mF1')})
            if epoch>=2:
                selection,better = select_epoch(selection,row)
                if better:
                    atomic(self.root/'best_complete.pth',dict(identity=self.identity,model=task_state(model),
                           **online.snapshot(),score=row,cfg=self.cfg,opt=self.opt,source=self.source))
                log(self.root,'selection',**selection)
            restore_rng_state(rng)
            epoch,offset,status = epoch+1,0,'train'
            self.save(step,epoch,offset,update,selection,status)
        best = load(self.root/'best_complete.pth')
        restore_task(model,best['model'])
        online.restore(best)
        online.policy.navigation_ready.fill_(True)
        row = evaluate(model,online.policy,online.dep,self.test_ld,self.root,'best_replay')
        for key in ('TP','FP','FN','order_hash','read_hist'):
            if row[key]!=best['score'][key]:
                raise AssertionError(('Selected complete model failed replay',key))
        atomic(self.root/'deployment.pth',best)
        atomic(self.root/'COMPLETE.json',dict(identity=self.identity,score=best['score'],selection=selection,
               final_epoch=epoch-1,reason='five_no_improvement' if selection['stop'] else 'horizon',
               target=best['score']['Act_mF1']>=.75 and best['score']['Exp_mF1']>=.42))
        log(self.root,'complete',best=best['score'],stop=selection)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--gate',type=Path,required=True)
    p.add_argument('--batch',type=int,default=15)
    p.add_argument('--commit',required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    args.root.mkdir(parents=True,exist_ok=True)
    import msvcrt
    with (args.root/'foreground.lock').open('a+b') as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(),msvcrt.LK_NBLCK,1)
        try:
            OnlineExperiment(args).run()
        except BaseException:
            atomic(args.root/('failure_%d.json'%time.time_ns()),dict(trace=traceback.format_exc(),time=time.time()))
            raise
        finally:
            lock.seek(0)
            msvcrt.locking(lock.fileno(),msvcrt.LK_UNLCK,1)


if __name__=='__main__':
    main()
