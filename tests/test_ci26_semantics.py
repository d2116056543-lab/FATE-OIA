import torch
import pytest

from fate_oia.models.ci26_semantics import bind_reader, orient, RAW_TO_GRAMMAR
from fate_oia.models.ci26_policy import start
from test_ci26_repair import repair_fixture


def test_repair_scope_is_confined_to_reader_and_separates_prior_from_links():
    p,s,y,ref = repair_fixture()
    reader = p.reader
    links,prior = reader.links.clone(),reader.priors.clone()
    inputs = s['original'].clone()
    assert sorted(RAW_TO_GRAMMAR)==list(range(21))
    bind_reader(reader,'prior')
    assert torch.equal(reader.links,links)
    assert torch.equal(reader.priors[4:],prior[torch.tensor(RAW_TO_GRAMMAR)+4])
    with pytest.raises(ValueError):
        bind_reader(reader,'both')
    p,s,y,ref = repair_fixture()
    bind_reader(p.reader,'links')
    assert torch.equal(p.reader.priors,prior)
    assert torch.equal(s['original'],inputs)
    assert torch.equal(p.reader.links,p.reader.links.T)
    assert (p.reader.links[13:,:4].sum(1)==1).all()
    assert p.reader.links[13:,:4].long().argmax(1).tolist()==[2]*3+[3]*3+[2]*3+[3]*3
    p,s,y,ref = repair_fixture()
    bind_reader(p.reader,'both')
    geom = torch.rand(len(y),25,2,144)
    fixed = orient(p.reader,geom)
    assert torch.equal(fixed[:,:19],geom[:,:19])
    assert torch.equal(fixed[:,19:],geom[:,19:].flip(2))
    ins = p.menu(s,start(s),0)
    assert torch.equal(ins['partner'][:,13*4::4],p.reader.links[13:,:4].long().argmax(1).expand(len(y),-1))
    assert torch.equal(p(s,ref,budget=0)[0]['p'],s['p0'])


def test_wrong_side_is_a_size_matched_control():
    a,s,y,ref = repair_fixture()
    b,_,_,_ = repair_fixture()
    bind_reader(a.reader,'both')
    bind_reader(b.reader,'wrong_side')
    assert a.reader.links.sum()==b.reader.links.sum()
    assert torch.equal(a.reader.links[:,:13][:13],b.reader.links[:,:13][:13])
    assert not (a.reader.links[13:]&b.reader.links[13:]).any()
    assert torch.equal(a.reader.priors[13:].sum(0),b.reader.priors[13:].sum(0))
