from types import SimpleNamespace

from wall_x.trainer.fsdp_trainer.fsdp_trainer import FSDPTrainer


class _Loader:
    def __init__(self):
        self.shutdown_calls = 0

    def shutdown(self):
        self.shutdown_calls += 1


def test_shutdown_data_prefers_component_bundle_loader():
    loader = _Loader()
    trainer = SimpleNamespace(
        training_components=SimpleNamespace(
            data=SimpleNamespace(bundle=SimpleNamespace(train_loader=loader))))
    FSDPTrainer.shutdown_data(trainer)
    assert loader.shutdown_calls == 1


def test_shutdown_data_falls_back_to_train_dataloader():
    loader = _Loader()
    trainer = SimpleNamespace(training_components=None, train_dataloader=loader)
    FSDPTrainer.shutdown_data(trainer)
    assert loader.shutdown_calls == 1


def test_shutdown_data_is_noop_without_loader_shutdown():
    trainer = SimpleNamespace(training_components=None, train_dataloader=object())
    FSDPTrainer.shutdown_data(trainer)
