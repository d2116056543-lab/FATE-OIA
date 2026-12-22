"""Joint optimizer adapter. Acquisition and Replay share compute, not clipping budgets."""
import torch

from fate_oia.engine.ci26_base import move, prefix, replay, truth, remap_horizontal_flip_actions
from fate_oia.engine.ci26_deploy import calibrate, deploy, device_copy, views
from fate_oia.engine.ci26_joint import coupled_loss, primary_scene
from fate_oia.engine.ci26_online_loss import online_loss
from fate_oia.engine.ci26_online_plan import phase, HORIZON
from fate_oia.models.ci26_repair import build_policy


def configure(cfg, opt):
    cfg['training'].update(epochs=HORIZON, no_metric_early_stop=False, warmup_ratio=1/HORIZON,
                           min_lr_ratio=.15, lr_primary=.0002, lr_action_evidence=.00015,
                           lr_action_contribution=.00015, lr_reason_private=.00015)
    cfg['stage_a']['epochs'] = HORIZON
    cfg['evidence']['action_scale_ramp_ratio'] = 1/HORIZON
    cfg['reason_private']['reason_scale_ramp_ratio'] = 1/HORIZON
    cfg['counterfactual'].update(start_ratio=.5/HORIZON, full_ratio=2/HORIZON)
    opt.update(implicit_spatial=True, horizon=HORIZON, average_epochs=[], head_lr=.0004,
               online=True, cost_per_read=opt['repair']['read_fee'], head_epochs={})
    opt['repair'].update(aligned=True, net_cost=True, rollouts=3, epochs={})


def support_counts(names, pred, labels):
    # Distinct training sources, not the number of repeated images or epochs.
    groups = {name:i for i,name in enumerate(sorted(set(map(prefix,names))))}
    index = torch.tensor([groups[prefix(n)] for n in names])
    hits = torch.zeros(len(groups),25,2,2,dtype=torch.bool)
    hits[index[:,None],torch.arange(25),pred.long(),labels.long()] = True
    return hits.sum(0)


class JointAcquisition:
    def __init__(self, model, cfg, opt, steps, check=False):
        self.cfg, self.opt, self.steps, self.check = cfg, opt, steps, check
        self.dep = None
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(262712)
            self.policy = build_policy(model.foundation.predicate_head.names,cfg,opt).cuda()

    def register(self, optimizer, owners):
        ps = list(self.policy.parameters())
        if set(map(id,ps)) & {id(p) for group in owners.values() for p in group}:
            raise ValueError('Policy parameter owned twice')
        optimizer.add_param_group(dict(params=ps, name='policy', base_lr=self.opt['head_lr'],
                                       lr=self.opt['head_lr'], weight_decay=.01))

    def snapshot(self):
        return dict(policy={k:v.detach().cpu().clone() for k,v in self.policy.state_dict().items()},
                    dep=device_copy(self.dep,'cpu'))

    def restore(self, ck):
        self.policy.load_state_dict(ck['policy'], strict=True)
        self.dep = device_copy(ck['dep'])

    @torch.no_grad()
    def calibrate_train(self, model, ld, expected):
        rows, names = [], []
        for cpu in ld:
            z, flip = views(model,move(cpu))
            rows.append((z.cpu(),flip.cpu(),truth(cpu)))
            names.extend(cpu['file_name'])
        if names != expected or len(names) != len(set(names)):
            raise RuntimeError('Calibration must be ordered training images only')
        z, flip, y = (torch.cat(parts) for parts in zip(*rows))
        dep = calibrate(z,flip,y,names,self.cfg,self.opt)
        counts = support_counts(names,deploy(z,flip,dep)>=dep['tau'],y)
        for step in self.policy.steps:
            step.approval.support.copy_(counts)
            step.approval.shadow.support.copy_(counts)
        self.dep = device_copy(dep)
        return dep,counts

    def begin(self, step, optimizer, sched):
        self.plan = phase(step,self.steps)
        if self.plan['active'] and self.dep is None:
            raise RuntimeError('No training-side calibration from preceding epoch')
        self.policy.train()
        self.policy.navigation_ready.fill_(self.plan['active'])
        sched.update(self.plan, lr_policy=optimizer.param_groups[-1]['lr'],
                     lr_primary=optimizer.param_groups[0]['lr'])

    @torch.no_grad()
    def flipped(self, model, batch, sched):
        if not self.plan['active']:
            return None
        model.eval()
        try:
            out = model(batch['image'].flip(-1),action_scale=sched['action'],reason_scale=sched['reason'])
            return remap_horizontal_flip_actions(out['action_logits_final']).float()
        finally:
            model.train()
            model.foundation.dino.eval()

    def loss(self, model, out, flip, y, step, ix, nav_factor):
        plan = self.plan
        if not all(out[k].requires_grad for k in ('label_nodes','label_attention','predicate_attention','ci_content')):
            raise RuntimeError('Training forward lost a shared feature graph')
        if not plan['active']:
            tau = y.new_tensor([.5]*4+self.cfg['stage_c']['reason_threshold_prior'])
            loss, stats = coupled_loss(self.policy,primary_scene(out,tau),y,step+ix)
        else:
            s = primary_scene(out,self.dep['tau'])
            s.update(p0=deploy(s['original'],flip,self.dep),flip=flip)
            loss, stats = online_loss(self.policy,s,y,self.dep['ref'],plan,rollout=(ix==0),nav_factor=nav_factor)
        if ix==0 and plan['active'] and (self.check or step % self.steps == 0):
            trunk = model.foundation.trunk
            paths = dict(label=trunk.key_proj.weight, predicate=model.foundation.predicate_head.key_proj.weight,
                         semantic=trunk.value_proj.weight, visual=model.action_evidence.layer_projections[0].weight,
                         history=self.policy.steps[1].proposal.nominate.history.weight,
                         navigation=self.policy.steps[0].route.navigation[-1].weight)
            for t,block in enumerate(self.policy.steps):
                for k,p in dict(address=block.proposal.nominate.poles.weight,writer=block.proposal.content.weight,
                                predictor=block.predict.mean[-1].weight,approval=block.approval.offset,
                                route=block.route.events[-1].weight).items():
                    paths[f'{k}{t+1}'] = p
            grads = torch.autograd.grad(loss,list(paths.values()),retain_graph=True,allow_unused=True)
            for key, g in zip(paths,grads):
                if g is None and key in ('label','predicate','semantic','visual'):
                    raise RuntimeError('Acquisition path disconnected from '+key)
                stats['grad_'+key] = g.detach().float().norm() if g is not None else y.new_zeros(())
        stats['unweighted'] = loss.detach()
        return loss*plan['weight'], stats

    def finish(self, batches, stats):
        replay.normalize_accumulated_gradients(self.policy.parameters(),batches)
        stats['policy_norm'] = torch.nn.utils.clip_grad_norm_(self.policy.parameters(),.5,error_if_nonfinite=True)
