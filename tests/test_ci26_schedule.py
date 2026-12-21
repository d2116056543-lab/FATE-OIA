import pytest

from fate_oia.engine.ci26_schedule import training_plan


def test_replay_legacy_and_full_are_separate_protocols():
    opt = dict(average_epochs=list(range(4, 9)), horizon=20)
    original, full = training_plan(opt), training_plan(opt, 20)
    assert original['tag'] == full['tag'] == 'base_avg04_08'
    assert original['epochs']*537 == 4296 and full['epochs']*537 == 10740
    assert original['horizon'] == full['horizon'] == 20
    assert training_plan(dict(average_epochs=[9,10], horizon=20), 16)['tag'] == 'base_avg09_10'


@pytest.mark.parametrize('window,end', [([],20),([0],1),([5,4],10),([2,4],6),([1,1],3),([8],7),([8],21)])
def test_plan_rejects_invalid_training_contract(window,end):
    with pytest.raises(ValueError):
        training_plan(dict(average_epochs=window,horizon=20),end)
