"""Exercise the stopping interventions on the real network using CPU synthetic scenes."""
import sys
from pathlib import Path
import torch

from ci26_reopen import replay,predicate_contrast
sys.path.insert(0,str(Path('tests').resolve()))
from test_ci26_joint import aligned


def run():
    reader,s,y,ref = aligned()
    reader.eval().requires_grad_(False)
    reader.navigation_ready.fill_(True)
    hint = predicate_contrast(s,reader.reader)
    assert hint.shape==y.shape and hint.isfinite().all()
    flat = predicate_contrast(dict(s,prior=torch.zeros_like(s['prior'])),reader.reader)
    assert not flat.count_nonzero()
    reader.opt['cost_per_read'] = 0.
    result = replay(reader,s,ref)
    assert result['first_active'].any()
    for key in ('force','force_no_history','force_silent_locked','force_silent','force_late_second'):
        assert torch.equal(result['cost_'+key],2*result['first_active'].long())
    original,_ = reader(s,ref)
    assert torch.equal(result['edit_policy'],(original['p']>=s['tau'])^(s['p0']>=s['tau']))
    reader.opt['cost_per_read'] = 1.e5
    stopped = replay(reader,s,ref)
    assert not any(t.any() for t in stopped.values())
    print('PASS fixed prefix, zero-read identity, equal second-read costs and missing prior')


if __name__=='__main__':
    run()
