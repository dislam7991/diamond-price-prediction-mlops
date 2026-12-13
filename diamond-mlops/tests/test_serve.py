"""An unavailable API must not replace the runner's original exit reason."""

import sys

import pytest

from flows import serve


@pytest.mark.parametrize("original", [RuntimeError("original runner failure"), SystemExit(0)])
def test_shutdown_preserves_original_error_when_api_is_down(monkeypatch, capsys, original):
    def failed_serve(**kwargs):
        raise original

    def unavailable_client(**kwargs):
        raise OSError("API connection failed")

    monkeypatch.setattr(sys, "argv", ["serve.py"])
    monkeypatch.setattr(serve.training_flow, "serve", failed_serve)
    monkeypatch.setattr(serve, "get_client", unavailable_client)
    with pytest.raises(type(original)) as result:
        serve.main()
    assert result.value is original
    assert "pause could not be confirmed" in capsys.readouterr().err


def test_failed_pause_is_an_error_after_normal_return(monkeypatch):
    def unavailable_client(**kwargs):
        raise OSError("API connection failed")

    monkeypatch.setattr(sys, "argv", ["serve.py"])
    monkeypatch.setattr(serve.training_flow, "serve", lambda **kwargs: None)
    monkeypatch.setattr(serve, "get_client", unavailable_client)
    with pytest.raises(OSError, match="API connection failed"):
        serve.main()
