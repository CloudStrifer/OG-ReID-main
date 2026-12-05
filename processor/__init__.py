"""Lazy legacy entry points, separate from the unified baseline trainer."""


def do_inference(*args, **kwargs):
    from .processor import do_inference as implementation
    return implementation(*args, **kwargs)


def do_train_meta(*args, **kwargs):
    from .processor_meta import do_train_meta as implementation
    return implementation(*args, **kwargs)
