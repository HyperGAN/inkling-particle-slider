"""Exact, independently routed unions on Inkling's two native inference backends."""
from functools import partial
from pathlib import Path


def _provider(name):
    from particle_slider_merging.projections import routed_raw_provider
    return routed_raw_provider(name, (name,), initialization_keys=("fresh_initialization",))


def attention(request):
    return _provider("inkling2_mini")(request)


def paired(request):
    return _provider("inkling2_mini_v2")(request)


def bullet(request):
    return _provider("inkling2_mini_bullet")(request)


def _open_union(name, path, **kwargs):
    kwargs.setdefault("operation", "render")
    return _provider(name).open_inference(path, **kwargs)

attention.open_inference = partial(_open_union, "inkling2_mini")
paired.open_inference = partial(_open_union, "inkling2_mini_v2")
bullet.open_inference = partial(_open_union, "inkling2_mini_bullet")


def open_inference(path, *, backend, **kwargs):
    """Use the installed legacy factory for ordinary RAW and for each union leaf."""
    if Path(path).suffix == ".safetensors":
        return _open_union(backend.name, path, backend=backend, **kwargs)
    from particle_sliders.inference import open_inference as open_raw
    return open_raw(path, backend=backend, **kwargs)
