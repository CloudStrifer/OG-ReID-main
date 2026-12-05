"""Model entry points; the CLIP baseline does not import the legacy runtime."""


def make_model(*args, **kwargs):
    from .make_model_species_meta import make_model as factory
    return factory(*args, **kwargs)
