from __future__ import annotations

import logging

import numpy as np
import pytest

from clockd.config import ServerConfig, load_server_config
from clockd.services.detector import (
    CoralAPIDetector,
    Detector,
    DetectorUnavailableError,
    FallbackDetector,
    create_detector,
)

FRAME = np.zeros((480, 640, 3), dtype=np.uint8)


class _StubDetector(Detector):
    """Scripted detector: each call pops the next behavior.

    "ok" returns a sentinel detections object; "fail" raises
    DetectorUnavailableError. The last behavior repeats when exhausted.
    """

    def __init__(self, *script: str, sentinel=None):
        import supervision as sv

        self._script = list(script)
        self.calls = 0
        self.sentinel = sentinel if sentinel is not None else sv.Detections.empty()

    def detect(self, frame):
        self.calls += 1
        behavior = self._script.pop(0) if len(self._script) > 1 else self._script[0]
        if behavior == "fail":
            raise DetectorUnavailableError("stub backend down")
        return self.sentinel


def test_immediate_fallback_when_remote_never_succeeded():
    primary = _StubDetector("fail")
    local = _StubDetector("ok")
    det = FallbackDetector(primary, fallbacks=[("local", lambda: local)])

    det.detect(FRAME)

    assert det.using_fallback
    assert primary.calls == 1  # single failure, no retry storm
    assert local.calls == 1


def test_fallback_sticky_for_rest_of_job():
    primary = _StubDetector("fail")
    local = _StubDetector("ok")
    det = FallbackDetector(primary, fallbacks=[("local", lambda: local)])

    for _ in range(5):
        det.detect(FRAME)

    assert primary.calls == 1  # never consulted again after the switch
    assert local.calls == 5


def test_consecutive_failure_threshold_after_success():
    # ok, then permanent failure: 2 failures return empty, 3rd switches
    primary = _StubDetector("ok", "fail")
    local = _StubDetector("ok")
    det = FallbackDetector(primary, fallbacks=[("local", lambda: local)])

    det.detect(FRAME)  # ok
    det.detect(FRAME)  # fail 1 -> empty
    det.detect(FRAME)  # fail 2 -> empty
    assert not det.using_fallback
    assert local.calls == 0

    det.detect(FRAME)  # fail 3 -> switch
    assert det.using_fallback
    assert local.calls == 1
    assert "stub backend down" in (det.fallback_reason or "")


def test_transient_blip_does_not_switch():
    # a single failure between successes resets the counter
    primary = _StubDetector("ok", "fail", "ok", "fail", "ok")
    local = _StubDetector("ok")
    det = FallbackDetector(primary, fallbacks=[("local", lambda: local)])

    for _ in range(5):
        det.detect(FRAME)

    assert not det.using_fallback
    assert local.calls == 0


def test_no_fallback_configured_returns_empty():
    primary = _StubDetector("fail")
    det = FallbackDetector(primary)

    detections = det.detect(FRAME)

    assert len(detections) == 0
    assert not det.using_fallback


def test_fallback_factory_called_lazily():
    calls = []

    def factory():
        calls.append(1)
        return _StubDetector("ok")

    primary = _StubDetector("ok")
    det = FallbackDetector(primary, fallbacks=[("local", factory)])
    det.detect(FRAME)

    assert calls == []  # healthy remote never constructs the local detector


def _chain(primary, coral, local):
    """FallbackDetector over stubs, plus a record of which fallbacks were built."""
    built = []

    def factory(name, stub):
        def build():
            built.append(name)
            return stub

        return build

    det = FallbackDetector(
        primary,
        fallbacks=[("coralapi", factory("coralapi", coral)), ("local", factory("local", local))],
        primary_name="roboflow",
    )
    return det, built


def test_chain_primary_down_uses_coralapi_without_building_local(caplog):
    primary, coral, local = _StubDetector("fail"), _StubDetector("ok"), _StubDetector("ok")
    det, built = _chain(primary, coral, local)

    with caplog.at_level(logging.WARNING):
        assert det.detect(FRAME) is coral.sentinel
    det.detect(FRAME)

    assert built == ["coralapi"]
    assert (primary.calls, coral.calls, local.calls) == (1, 2, 0)
    assert det.using_fallback
    assert det.active_backend == "coralapi"
    assert "roboflow unavailable" in caplog.text
    assert "falling back to coralapi" in caplog.text


def test_chain_coralapi_down_moves_to_local_on_the_same_frame():
    primary, coral, local = _StubDetector("fail"), _StubDetector("fail"), _StubDetector("ok")
    det, built = _chain(primary, coral, local)

    assert det.detect(FRAME) is local.sentinel
    det.detect(FRAME)

    assert built == ["coralapi", "local"]
    assert (primary.calls, coral.calls, local.calls) == (1, 1, 2)
    assert det.active_backend == "local"


def test_chain_healthy_primary_builds_nothing():
    det, built = _chain(_StubDetector("ok"), _StubDetector("ok"), _StubDetector("ok"))

    for _ in range(5):
        det.detect(FRAME)

    assert built == []
    assert not det.using_fallback
    assert det.active_backend == "roboflow"


def test_chain_fallback_gets_three_failures_after_it_has_succeeded():
    # The primary's failure must not count against coralapi
    primary, local = _StubDetector("fail"), _StubDetector("ok")
    coral = _StubDetector("ok", "fail")
    det, built = _chain(primary, coral, local)

    det.detect(FRAME)  # primary fails, coralapi ok
    det.detect(FRAME)  # coralapi fail 1 -> empty
    det.detect(FRAME)  # coralapi fail 2 -> empty
    assert det.active_backend == "coralapi"
    assert built == ["coralapi"]

    det.detect(FRAME)  # coralapi fail 3 -> switch
    assert det.active_backend == "local"
    assert local.calls == 1


def test_chain_exhausted_returns_empty():
    coral = _StubDetector("fail")
    det = FallbackDetector(_StubDetector("fail"), fallbacks=[("coralapi", lambda: coral)])

    for _ in range(4):
        assert len(det.detect(FRAME)) == 0

    assert coral.calls == 4  # nowhere to go, so it keeps being tried
    assert det.active_backend == "coralapi"


def test_create_detector_coralapi_fallback_uses_coralapi_settings():
    det = create_detector(
        backend="roboflow",
        model_name="yolo26n.pt",
        confidence=0.4,
        roboflow_url="http://127.0.0.1:1",
        roboflow_timeout=1,
        coralapi_url="http://127.0.0.1:1/",
        coralapi_model="custom_edgetpu",
        coralapi_timeout=2,
        coralapi_resize_max_px=640,
        fallbacks=["coralapi"],
    )
    assert det.active_backend == "roboflow"

    assert len(det.detect(FRAME)) == 0  # both unreachable

    coral = det._active
    assert isinstance(coral, CoralAPIDetector)
    assert (coral._url, coral._model, coral._confidence, coral._timeout, coral._resize_max_px) == (
        "http://127.0.0.1:1",
        "custom_edgetpu",
        0.4,
        2,
        640,
    )


@pytest.mark.parametrize(
    "value, chain",
    [
        ("none", []),
        ("local", ["local"]),
        ("coralapi", ["coralapi"]),
        ([], []),
        (["local"], ["local"]),
        (["coralapi", "local"], ["coralapi", "local"]),
    ],
)
def test_fallback_chain_parsing(value, chain):
    cfg = ServerConfig(detection_backend="roboflow", detection_fallback=value)
    assert cfg.fallback_chain == chain


def test_fallback_defaults_to_disabled():
    assert ServerConfig().fallback_chain == []


@pytest.mark.parametrize(
    "backend, value, match",
    [
        ("roboflow", ["gpu"], "built from"),
        ("roboflow", ["coralapi", "none"], "built from"),
        ("roboflow", ["roboflow", "local"], "built from"),
        ("roboflow", ["local", "local"], "duplicate"),
        ("coralapi", ["coralapi", "local"], "primary"),
        ("coralapi", "coralapi", "primary"),
        ("local", ["local"], "primary"),
    ],
)
def test_invalid_fallback_chain_rejected(backend, value, match):
    with pytest.raises(ValueError, match=match):
        ServerConfig(detection_backend=backend, detection_fallback=value)


def test_local_string_with_local_primary_still_accepted():
    # Loaded (and did nothing) before the list form existed
    cfg = ServerConfig(detection_backend="local", detection_fallback="local")
    assert cfg.detection_fallback == "local"


@pytest.mark.parametrize(
    "env, chain",
    [
        ("none", []),
        ("local", ["local"]),
        ('["coralapi", "local"]', ["coralapi", "local"]),
    ],
)
def test_fallback_from_env_overrides_yaml(tmp_path, monkeypatch, env, chain):
    path = tmp_path / "server.yaml"
    path.write_text('detection_backend: "roboflow"\ndetection_fallback: "coralapi"\n')
    monkeypatch.setenv("CLOCKD_DETECTION_FALLBACK", env)
    assert load_server_config(str(path)).fallback_chain == chain


def test_fallback_list_from_yaml(tmp_path):
    path = tmp_path / "server.yaml"
    path.write_text('detection_backend: "roboflow"\ndetection_fallback: ["coralapi", "local"]\n')
    assert load_server_config(str(path)).fallback_chain == ["coralapi", "local"]


def test_detection_fallback_config_validation():
    assert ServerConfig(detection_fallback="local").detection_fallback == "local"
    with pytest.raises(ValueError):
        ServerConfig(detection_fallback="gpu")
