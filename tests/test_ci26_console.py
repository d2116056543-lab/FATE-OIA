import contextlib
import errno
import json
from types import SimpleNamespace

import pytest

from fate_oia.engine import ci26_base


class Disconnected:
    def write(self,text):
        raise OSError(errno.EINVAL,'Invalid argument')


def test_model_replay_does_not_require_a_live_stdout(monkeypatch,tmp_path):
    model = SimpleNamespace(foundation=SimpleNamespace(dino=SimpleNamespace(parameters=lambda: [])))
    def load(*args):
        print('Pretrained weights found')
        return model
    monkeypatch.setattr(ci26_base.replay,'build_model',load)
    with contextlib.redirect_stdout(Disconnected()):
        assert ci26_base.make_base({},dict(sdpa=False)) is model
        ci26_base.log(tmp_path,'replay')
    rows = [json.loads(x) for x in (tmp_path/'events.jsonl').read_bytes().splitlines()]
    assert [x['event'] for x in rows]==['replay','stdout_lost']


def test_model_io_failure_is_never_treated_as_console_loss(monkeypatch):
    def broken(*args):
        raise OSError(errno.EINVAL,'real weight error')
    monkeypatch.setattr(ci26_base.replay,'build_model',broken)
    with contextlib.redirect_stdout(Disconnected()), pytest.raises(OSError,match='real weight error'):
        ci26_base.make_base({},dict(sdpa=False))
