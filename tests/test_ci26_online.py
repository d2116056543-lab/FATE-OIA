from copy import deepcopy
from pathlib import Path

import torch
import yaml

from fate_oia.engine.ci26_online import configure, support_counts
from fate_oia.engine.ci26_online_plan import HORIZON
from fate_oia.engine import train_aie_oia as replay


def test_clocks_match_early_joint_policy():
    opt = yaml.safe_load(Path('configs/vetra_ci26.yaml').read_text(encoding='utf8'))
    opt['repair'] = yaml.safe_load(Path('configs/ci26_repair.yaml').read_text(encoding='utf8'))
    cfg = replay.load_config(opt['base'])
    old = deepcopy(cfg)
    configure(cfg,opt)
    steps = 537
    at = lambda epoch: replay.schedule_values(int(epoch*steps),steps*HORIZON,cfg)
    assert at(.49)['cf']==0 and at(1)['cf']>0 and at(2)['cf']==1
    assert at(1)['lr']==1. and at(6)['lr']>at(10)['lr']
    assert at(1)['action']==1. and at(1)['reason']==.6
    assert old['training']['epochs']==20 and cfg['training']['epochs']==12
    assert opt['online'] and not opt.get('joint_evidence')
    assert opt['repair']['net_cost'] and opt['repair']['aligned']


def test_support_is_unique_source_not_images_or_epochs():
    names = ['aa_0.jpg','aa_1.jpg','bb_0.jpg']
    pred = torch.zeros(3,25,dtype=torch.bool)
    y = pred.clone()
    y[1,2] = True
    count = support_counts(names,pred,y)
    assert count[0,0,0]==2 and count[2,0,1]==1
    assert torch.equal(count,support_counts(names*2,pred.repeat(2,1),y.repeat(2,1)))
