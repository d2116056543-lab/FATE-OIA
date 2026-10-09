from pathlib import Path

from fate_oia.engine.supervise_vetra_low_lr_extension import (
    deploy_command, extension_config, train_command,
)


def test_epoch_boundaries_keep_five_epoch_horizon_and_resume_state():
    root = Path("run")
    first = train_command("python", "config", root, "best.pth", 0, 5, 6, 5, 4)
    second = train_command("python", "config", root, "best.pth", 1, 5, 6, 5, 4)
    assert first[first.index("--epochs") + 1] == second[second.index("--epochs") + 1] == "5"
    assert first[first.index("--stop-after-epoch") + 1] == "0"
    assert second[second.index("--stop-after-epoch") + 1] == "1"
    assert "--init-model-checkpoint" in first and "--resume" not in first
    assert "--resume" in second and "--init-model-checkpoint" not in second


def test_extension_preserves_model_losses_learning_rates_and_parent_config():
    base = {"experiment": {"name": "old"}, "training": {"epochs": 1, "lr_primary": 2e-5},
            "runtime": {}, "model": {"frozen": True}, "loss_weights": {"reason": 1.0}}
    cfg = extension_config(base, 5)
    assert base["training"]["epochs"] == 1
    assert cfg["training"]["lr_primary"] == base["training"]["lr_primary"]
    assert cfg["model"] == base["model"] and cfg["loss_weights"] == base["loss_weights"]


def test_deployment_selection_and_thresholds_are_train_only():
    command = deploy_command("python", "out.pt", "epoch.pth", "deploy", [0.5] * 21)
    assert "test" not in command and "--select-hyperparameters" in command
    assert command[command.index("--candidate-original-weights") + 1] == "0.75"
    assert "prior_anchored_train_oof" in command
