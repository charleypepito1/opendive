"""CLI wrapper re-exporting OpenDive's SHA256-pinned model catalog and verifier."""

from __future__ import annotations

import sys

from opendive_daemon.model_catalog import (
    ALLOWED_LICENSES,
    BLOCKED_MODEL_FAMILIES,
    LOCAL_ROUTER_PROFILES,
    MODEL_CATALOG,
    MOONSHINE_VARIANTS,
    PROFILES,
    CatalogError,
    ContractError,
    DownloadResult,
    IntegrityError,
    ModelArtifact,
    ModelDownloadError,
    OnnxInspector,
    OnnxModelSpec,
    OnnxTensorSpec,
    ProgressCallback,
    download_artifact,
    ensure_no_moonshine_onnx,
    format_size,
    main,
    register_model_artifact,
    resolve_cache_dir,
    select_artifacts,
    sha256_file,
    validate_catalog,
    validate_model_license_and_checksum,
    verify_cache,
    verify_file_integrity,
    verify_onnx_contract,
)

__all__ = [
    "ALLOWED_LICENSES",
    "BLOCKED_MODEL_FAMILIES",
    "LOCAL_ROUTER_PROFILES",
    "MODEL_CATALOG",
    "MOONSHINE_VARIANTS",
    "PROFILES",
    "CatalogError",
    "ContractError",
    "DownloadResult",
    "IntegrityError",
    "ModelArtifact",
    "ModelDownloadError",
    "OnnxInspector",
    "OnnxModelSpec",
    "OnnxTensorSpec",
    "ProgressCallback",
    "download_artifact",
    "ensure_no_moonshine_onnx",
    "format_size",
    "main",
    "register_model_artifact",
    "resolve_cache_dir",
    "select_artifacts",
    "sha256_file",
    "validate_catalog",
    "validate_model_license_and_checksum",
    "verify_cache",
    "verify_file_integrity",
    "verify_onnx_contract",
]

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
