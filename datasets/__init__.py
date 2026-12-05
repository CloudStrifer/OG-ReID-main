"""Dataset APIs; manifest preparation does not require the training runtime."""


def make_dataloader(*args, **kwargs):
    from .make_dataloader import make_dataloader as legacy_factory
    return legacy_factory(*args, **kwargs)


def make_unified_dataloaders(*args, **kwargs):
    from .unified.torch_data import make_unified_dataloaders as factory
    return factory(*args, **kwargs)
