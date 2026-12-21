"""Hold the purchased first view fixed and intervene on stopping and pre-authorization."""
import json

import torch

from fate_oia.engine.ci26_base import digest_state, file_sha256
from fate_oia.engine.train_ci26 import build_policy, get_best
from fate_oia.models.ci26_policy import start


def predicate_contrast(s,reader):
    from fate_oia.models.ci26_semantics import RAW_TO_GRAMMAR
    # A predicate that is uniform over the image cannot certify a region. A missing
    # negative pole is neutral; an absent positive predicate is not negative evidence.
    table = reader.priors[[0,1,2,3]+[4+i for i in RAW_TO_GRAMMAR]]
    poles = torch.einsum('jsp,bpk->bjsk',table,s['prior'])/table.sum(-1).clamp_min(1)[None,:,:,None]
    support = s['label_map'].clamp_min(0.)
    support = support/support.sum(-1,keepdim=True).clamp_min(1.e-8)
    centered = poles.log1p()-poles.log1p().mean(-1,keepdim=True)
    vote = (centered*support[:,:,None]).sum(-1)
    return (vote[:,:,0]-vote[:,:,1]).tanh()


def load_policy(root, meta, net, cfg, sha, dep):
    rec = json.loads((root/'RESULT.json').read_bytes())
    head = get_best(root,'best_complete.pth',rec['identity'])
    if (rec['base']!=sha or head['base_sha']!=sha or dep['hash']!=head['decoder'] or
            rec['score']['endpoint']!='complete' or rec['score']['n']!=4572):
        raise ValueError('Incompatible diagnostic policy')
    reader = build_policy(net.foundation.predicate_head.names,cfg,meta['config']).cuda()
    reader.load_state_dict(head['policy'],strict=True)
    if digest_state(reader.state_dict())!=rec['policy'] or reader.reserve:
        raise ValueError('Unverified policy or deferred credit')
    return reader.eval().requires_grad_(False),dict(policy=rec['policy'],id=rec['identity'],
        paired=file_sha256(root/'test/paired_all.npz'))


@torch.no_grad()
def replay(reader,s,ref):
    # Preserve the exact original prefix, including rows that elected not to buy.
    end,trace = reader(s,ref)
    first,second = trace
    state = first['after']
    active = state['spent']==1
    old = s['p0']>=s['tau']
    records = {}

    def record(name,st):
        if not torch.equal(st['p'][~active],s['p0'][~active]) or (st['spent']>2).any():
            raise ValueError('Unpaid read or output drift')
        records['edit_'+name] = (st['p']>=s['tau']) ^ old
        records['cost_'+name] = st['spent']

    record('policy',end)
    record('prefix',state)
    ins,go,_ = reader.select(s,state,1,ref)
    if not torch.equal(ins['index'],second['ins']['index']):
        raise ValueError('Reopening changed the selected instruction')
    if not torch.equal(go & ~first['price']['commit_one'],end['spent']==2):
        raise ValueError('Wrong stop decomposition')
    records.update(first_active=active,commit=first['price']['commit_one'],second_ok=go)
    def extend(name,inst,use,st=state):
        if (use & ~inst['legal'][:,0]).any():
            raise ValueError('Invalid forced address')
        nxt,_ = reader.perform(s,st,1,inst,use,ref)
        record(name,nxt)
        return nxt
    extend('open',ins,go)
    forced,paid,prices = reader.select(s,state,1,ref,force=active)
    if not torch.equal(paid,active):
        raise ValueError('No legal continuation')
    extend('force',forced,paid)
    # Remove the history for selection only. Rebind to the same factual state for the write.
    silent = dict(state,h=torch.zeros_like(state['h']))
    alt,paid2,_ = reader.select(s,silent,1,ref,force=active)
    if not torch.equal(paid,paid2):
        raise ValueError('Changed acquisition budget')
    neutral = reader.rebind(s,state,1,alt)
    extend('force_no_history',neutral,paid)
    records['reroute'] = paid & (forced['index'][:,0]!=alt['index'][:,0])
    # Separate effects of content/history at fixed address vs. choice of next address.
    locked = reader.rebind(s,silent,1,forced)
    extend('force_silent_locked',locked,paid,silent)
    extend('force_silent',alt,paid,silent)
    def no_veto(rec):
        planned = rec['price']['planned_permission'][:,None]
        if (rec['ins']['permission'] & ~planned).any():
            raise ValueError('Invalid original grant')
        return dict(rec['ins'],permission=planned)
    free,_ = reader.perform(s,start(s),0,no_veto(first),active,ref,values=first['obs']['values'])
    record('late_only',free)
    late = dict(forced,permission=prices['planned_permission'][:,None])
    extend('force_late_second',late,paid)
    return records
