from types import SimpleNamespace

import pytest

from inkling2_sliders import merge


@pytest.mark.parametrize(
    "backend_name, provider",
    [("inkling2_mini", merge.attention), ("inkling2_mini_bullet", merge.bullet)],
)
def test_merged_slider_keeps_the_native_render_operation(monkeypatch, backend_name, provider):
    def fake_provider(name):
        assert name == backend_name
        return SimpleNamespace(open_inference=lambda path, **kwargs: (path, kwargs))

    monkeypatch.setattr(merge, "_provider", fake_provider)
    backend = SimpleNamespace(name=backend_name)
    path = "weighted.safetensors"
    assert merge.open_inference(path, backend=backend) == (
        path, {"operation": "render", "backend": backend}
    )
    assert provider.open_inference(path, operation="response") == (
        path, {"operation": "response"}
    )
