"""100% offline unit tests for scripts/download_models.py."""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import httpx
import pytest

SCRIPTS_DIR = Path(__file__).resolve().parents[2] / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import download_models as dm  # noqa: E402


def _make_artifact(
    payload: bytes,
    *,
    artifact_id: str = "test_model",
    group: str = "yamnet",
    relpath: str = "yamnet/yamnet_class_map.csv",
    license_id: str = "Apache-2.0",
    onnx_contract: str | None = None,
) -> dm.ModelArtifact:
    return dm.ModelArtifact(
        id=artifact_id,
        group=group,
        url=f"https://models.example.test/{relpath}",
        relpath=relpath,
        size_bytes=len(payload),
        sha256=hashlib.sha256(payload).hexdigest(),
        license=license_id,
        onnx_contract=onnx_contract,
    )


def _mock_client(
    responses: dict[str, tuple[int, bytes]],
    call_log: list[str] | None = None,
) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        if call_log is not None:
            call_log.append(url)
        status, body = responses.get(url, (404, b"not found"))
        return httpx.Response(status_code=status, content=body, request=request)

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_catalog_hygiene_licenses_ids_and_moonshine_ort_only() -> None:
    dm.validate_catalog(dm.MODEL_CATALOG)
    assert len(dm.MODEL_CATALOG) == 23

    ids = [a.id for a in dm.MODEL_CATALOG]
    relpaths = [a.relpath for a in dm.MODEL_CATALOG]
    assert len(ids) == len(set(ids))
    assert len(relpaths) == len(set(relpaths))

    for entry in dm.MODEL_CATALOG:
        assert entry.license in dm.ALLOWED_LICENSES
        assert entry.size_bytes > 0
        assert len(entry.sha256) == 64

    moonshine_entries = [a for a in dm.MODEL_CATALOG if a.group.startswith("moonshine")]
    assert len(moonshine_entries) == 16
    assert all(not a.relpath.endswith(".onnx") and not a.url.endswith(".onnx") for a in moonshine_entries)
    assert any(a.relpath.endswith(".ort") for a in moonshine_entries)


@pytest.mark.parametrize("bad_license", ["GPL-3.0", "AGPL-3.0", "CPML", "CC-BY-NC-4.0"])
def test_validate_catalog_rejects_disallowed_licenses(bad_license: str) -> None:
    bad = _make_artifact(b"weights", license_id=bad_license)
    with pytest.raises(dm.CatalogError, match="disallowed license"):
        dm.validate_catalog((bad,))


def test_validate_catalog_rejects_duplicates_and_moonshine_onnx() -> None:
    art = _make_artifact(b"abc", artifact_id="dup_id")
    with pytest.raises(dm.CatalogError, match="Duplicate artifact id"):
        dm.validate_catalog((art, art))

    bad_moonshine = _make_artifact(
        b"onnx-bytes",
        artifact_id="moonshine_bad",
        group="moonshine_small",
        relpath="moonshine/small-streaming-en/encoder.onnx",
        license_id="MIT",
    )
    with pytest.raises(dm.CatalogError, match=r"never \.onnx"):
        dm.validate_catalog((bad_moonshine,))


def test_ensure_no_moonshine_onnx_catches_stray_file(tmp_path: Path) -> None:
    stray = tmp_path / "moonshine" / "small-streaming-en" / "encoder.onnx"
    stray.parent.mkdir(parents=True)
    stray.write_bytes(b"bad")
    with pytest.raises(dm.ContractError, match=r"Forbidden \.onnx"):
        dm.ensure_no_moonshine_onnx(tmp_path)


def test_resolve_cache_dir_env_override_and_default(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    monkeypatch.delenv("OPENDIVE_CACHE_DIR", raising=False)
    assert dm.resolve_cache_dir() == fake_home / ".cache" / "opendive" / "models"

    env_cache = tmp_path / "env_cache"
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(env_cache))
    assert dm.resolve_cache_dir() == env_cache / "models"

    explicit = tmp_path / "explicit_models"
    assert dm.resolve_cache_dir(explicit) == explicit


def test_atomic_download_sha256_match_and_skip_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))
    cache_dir = dm.resolve_cache_dir()
    payload = b"opendive-pinned-weights-v1" * 128
    artifact = _make_artifact(payload)
    calls: list[str] = []

    with _mock_client({artifact.url: (200, payload)}, calls) as client:
        dry = dm.download_artifact(artifact, cache_dir, client=client, dry_run=True)
        assert dry.status == "dry_run"
        assert not dry.path.exists()
        assert calls == []

        first = dm.download_artifact(artifact, cache_dir, client=client)
        assert first.status == "downloaded"
        assert first.path.read_bytes() == payload
        assert len(calls) == 1
        assert list(first.path.parent.glob("*.part")) == []

        second = dm.download_artifact(artifact, cache_dir, client=client)
        assert second.status == "cached"
        assert len(calls) == 1


def test_download_rejects_corrupted_sha256_and_cleans_temp(tmp_path: Path) -> None:
    expected = b"A" * 64
    corrupted = b"A" * 63 + b"B"
    artifact = _make_artifact(expected)

    with _mock_client({artifact.url: (200, corrupted)}) as client, pytest.raises(
        dm.IntegrityError, match="SHA-256 mismatch"
    ):
        dm.download_artifact(artifact, tmp_path, client=client)

    target = tmp_path / artifact.relpath
    assert not target.exists()
    assert list(target.parent.glob("*.part")) == []


def test_download_rejects_wrong_byte_size_and_cleans_temp(tmp_path: Path) -> None:
    expected = b"X" * 100
    truncated = b"X" * 90
    artifact = _make_artifact(expected)

    with _mock_client({artifact.url: (200, truncated)}) as client, pytest.raises(
        dm.IntegrityError, match="Size mismatch"
    ):
        dm.download_artifact(artifact, tmp_path, client=client)

    target = tmp_path / artifact.relpath
    assert not target.exists()
    assert list(target.parent.glob("*.part")) == []


def test_download_cleans_temp_on_http_error_or_contract_error(tmp_path: Path) -> None:
    payload = b"fake-onnx-bytes"
    artifact = _make_artifact(
        payload,
        artifact_id="yamnet_wave15600",
        relpath="yamnet/yamnet_wave15600.onnx",
        onnx_contract="yamnet_wave15600",
    )

    with _mock_client({artifact.url: (503, b"unavailable")}) as client, pytest.raises(
        httpx.HTTPStatusError
    ):
        dm.download_artifact(artifact, tmp_path, client=client)
    assert not (tmp_path / artifact.relpath).exists()
    assert list((tmp_path / "yamnet").glob("*.part")) == []

    bad_mel_spec = dm.OnnxModelSpec(
        inputs=(dm.OnnxTensorSpec("mel", (None, 96, 64)),),
        outputs=(dm.OnnxTensorSpec("scores", (None, 521)),),
    )
    with _mock_client({artifact.url: (200, payload)}) as client, pytest.raises(
        dm.ContractError, match=r"\[15600\]"
    ):
        dm.download_artifact(
            artifact,
            tmp_path,
            client=client,
            verify_onnx=True,
            inspector=lambda _p: bad_mel_spec,
        )
    assert not (tmp_path / artifact.relpath).exists()
    assert list((tmp_path / "yamnet").glob("*.part")) == []


def test_verify_onnx_contract_yamnet_smart_turn_and_kokoro(tmp_path: Path) -> None:
    by_id = {a.id: a for a in dm.MODEL_CATALOG}
    dummy_path = tmp_path / "model.onnx"
    dummy_path.write_bytes(b"placeholder")

    # YAMNet 1D waveform [15600] + 'scores' passes
    valid_yamnet = dm.OnnxModelSpec(
        inputs=(dm.OnnxTensorSpec("waveform", (15600,)),),
        outputs=(
            dm.OnnxTensorSpec("embeddings", (1, 1024)),
            dm.OnnxTensorSpec("log_mel_spectrogram", (96, 64)),
            dm.OnnxTensorSpec("scores", (1, 521)),
        ),
    )
    dm.verify_onnx_contract(by_id["yamnet_wave15600"], dummy_path, inspector=lambda _p: valid_yamnet)

    # YAMNet precomputed-mel [None, 96, 64] & [1, 1, 96, 64] rejected
    for bad_shape in ((None, 96, 64), (1, 1, 96, 64)):
        bad_spec = dm.OnnxModelSpec(
            inputs=(dm.OnnxTensorSpec("input", bad_shape),),
            outputs=(dm.OnnxTensorSpec("scores", (1, 521)),),
        )
        with pytest.raises(dm.ContractError, match="YAMNet contract failed"):
            dm.verify_onnx_contract(by_id["yamnet_wave15600"], dummy_path, inspector=lambda _p, s=bad_spec: s)

    # YAMNet missing 'scores' output rejected
    no_scores = dm.OnnxModelSpec(
        inputs=(dm.OnnxTensorSpec("waveform", (15600,)),),
        outputs=(dm.OnnxTensorSpec("logits", (1, 521)),),
    )
    with pytest.raises(dm.ContractError, match="'scores' missing"):
        dm.verify_onnx_contract(by_id["yamnet_wave15600"], dummy_path, inspector=lambda _p: no_scores)

    # Smart Turn v3.2 [batch, 80, 800] passes; wrong rank/dims rejected
    for ok_shape in ((1, 80, 800), ("batch", 80, 800)):
        ok_st = dm.OnnxModelSpec(
            inputs=(dm.OnnxTensorSpec("input_features", ok_shape),),
            outputs=(dm.OnnxTensorSpec("logits", (1, 1)),),
        )
        dm.verify_onnx_contract(by_id["smart_turn_v3_2_cpu"], dummy_path, inspector=lambda _p, s=ok_st: s)

    for bad_st_shape in ((80, 800), (1, 64, 800)):
        bad_st = dm.OnnxModelSpec(
            inputs=(dm.OnnxTensorSpec("input_features", bad_st_shape),),
            outputs=(dm.OnnxTensorSpec("logits", (1, 1)),),
        )
        with pytest.raises(dm.ContractError, match="Smart Turn contract failed"):
            dm.verify_onnx_contract(by_id["smart_turn_v3_2_cpu"], dummy_path, inspector=lambda _p, s=bad_st: s)

    # Kokoro ('tokens', 'style', 'speed') passes; missing input rejected
    valid_kokoro = dm.OnnxModelSpec(
        inputs=(
            dm.OnnxTensorSpec("tokens", (1, "seq")),
            dm.OnnxTensorSpec("style", (1, 256)),
            dm.OnnxTensorSpec("speed", (1,)),
        ),
        outputs=(dm.OnnxTensorSpec("audio", ("samples",)),),
    )
    dm.verify_onnx_contract(by_id["kokoro_v1_0_int8"], dummy_path, inspector=lambda _p: valid_kokoro)

    missing_speed = dm.OnnxModelSpec(
        inputs=(dm.OnnxTensorSpec("tokens", (1, "seq")), dm.OnnxTensorSpec("style", (1, 256))),
        outputs=(dm.OnnxTensorSpec("audio", ("samples",)),),
    )
    with pytest.raises(dm.ContractError, match="speed"):
        dm.verify_onnx_contract(by_id["kokoro_v1_0_int8"], dummy_path, inspector=lambda _p: missing_speed)

    # Non-contract artifact never invokes inspector
    def _fail_if_called(_p: Path) -> dm.OnnxModelSpec:
        raise AssertionError("inspector should not be called for non-contract artifact")

    dm.verify_onnx_contract(by_id["yamnet_class_map"], dummy_path, inspector=_fail_if_called)


def test_profile_and_moonshine_selection() -> None:
    free = dm.select_artifacts(profile="free_hybrid", moonshine="small")
    free_ids = {a.id for a in free}
    assert len(free) == 14
    assert "kev_4b_q4_k_m" not in free_ids
    assert any(a.group == "moonshine_small" for a in free)
    assert not any(a.group == "moonshine_tiny" for a in free)

    paid = dm.select_artifacts(profile="paid_hybrid", moonshine="small")
    assert "kev_4b_q4_k_m" not in {a.id for a in paid}

    local_8gb = dm.select_artifacts(profile="local_8gb", moonshine="tiny")
    local_ids = {a.id for a in local_8gb}
    assert len(local_8gb) == 15
    assert "kev_4b_q4_k_m" in local_ids
    assert sum(1 for a in local_8gb if a.group == "moonshine_tiny") == 8
    assert not any(a.group == "moonshine_small" for a in local_8gb)

    local_16gb = dm.select_artifacts(profile="local_16gb", moonshine="small")
    assert "kev_4b_q4_k_m" in {a.id for a in local_16gb}


def test_cli_list_dry_run_and_verify_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENDIVE_CACHE_DIR", str(tmp_path / "cache"))

    rc = dm.main(["--list", "--profile", "free_hybrid", "--moonshine", "tiny"])
    assert rc == 0
    out = capsys.readouterr().out
    assert "profile=free_hybrid, moonshine=tiny, count=14" in out
    assert "tiny-streaming-en/encoder.ort" in out
    assert "Kev-4B-Q4_K_M.gguf" not in out

    rc_dry = dm.main(["--dry-run", "--profile", "local_8gb"])
    assert rc_dry == 0
    dry_out = capsys.readouterr().out
    assert "DRY_RUN" in dry_out
    assert "systemone/Kev-4B-Q4_K_M.gguf" in dry_out

    # --verify fails cleanly on empty cache without touching network
    rc_verify = dm.main(["--verify", "--profile", "free_hybrid"])
    assert rc_verify == 1
    err = capsys.readouterr().err
    assert "Missing model artifact" in err

    # End-to-end verify_cache passes when files match and catches corruption
    payload = b"verified-local-model-bytes"
    art = _make_artifact(payload, artifact_id="mini_csv", relpath="yamnet/yamnet_class_map.csv")
    cache_dir = dm.resolve_cache_dir()
    with _mock_client({art.url: (200, payload)}) as client:
        dm.download_artifact(art, cache_dir, client=client)
    assert dm.verify_cache((art,), cache_dir) == []

    (cache_dir / art.relpath).write_bytes(b"corrupted!")
    errors = dm.verify_cache((art,), cache_dir)
    assert len(errors) == 1
    assert "Size mismatch" in errors[0]
