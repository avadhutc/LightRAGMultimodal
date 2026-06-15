"""Docling engine adapter (implements ExternalParserBase hooks)."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from lightrag.constants import DOCLING_RAW_DIR_SUFFIX, PARSER_ENGINE_DOCLING
from lightrag.parser.external._base import ExternalParserBase

if TYPE_CHECKING:
    from lightrag.sidecar.ir import IRDoc

# Image formats Docling accepts but produces no body content for when the
# entire file IS the image (no embedded text/structure to extract).
_STANDALONE_IMAGE_SUFFIXES = frozenset(
    {"jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "gif", "jp2"}
)


class DoclingParser(ExternalParserBase):
    engine_name = PARSER_ENGINE_DOCLING
    raw_dir_suffix = DOCLING_RAW_DIR_SUFFIX
    force_reparse_env = "LIGHTRAG_FORCE_REPARSE_DOCLING"

    def is_bundle_valid(self, raw_dir: Path, source_path: Path) -> bool:
        from lightrag.parser.external.docling import is_bundle_valid

        return is_bundle_valid(raw_dir, source_path)

    async def download_into(
        self, raw_dir: Path, source_path: Path, *, upload_name: str
    ) -> None:
        from lightrag.parser.external.docling import DoclingRawClient

        # Map the canonical ``upload_name`` onto docling-serve's multipart
        # filename so the bundle's main JSON is named ``<canonical_stem>.json``
        # (the IR builder locates it via that canonical stem).
        await DoclingRawClient().download_into(
            raw_dir, source_path, upload_filename=upload_name
        )

    def build_ir(self, raw_dir: Path, document_name: str) -> "IRDoc":
        from lightrag.parser.external.docling import DoclingIRBuilder

        return DoclingIRBuilder().normalize_from_workdir(
            raw_dir, document_name=document_name
        )

    def validate_ir(self, ir: "IRDoc", *, file_path: str, raw_dir: Path) -> None:
        if not ir.blocks:
            suffix = Path(file_path).suffix.lower().lstrip(".")
            if suffix in _STANDALONE_IMAGE_SUFFIXES:
                _inject_standalone_image_block(ir, raw_dir)
        if not ir.blocks:
            raise ValueError(
                f"Docling IR builder produced zero blocks for {file_path} "
                f"(raw_dir={raw_dir})"
            )


def _inject_standalone_image_block(ir: "IRDoc", raw_dir: Path) -> None:
    """Inject a synthetic picture block for a bare image file.

    Docling processes a standalone JPEG/PNG/etc. as a document page and
    returns empty body content when no text structure is present. This
    creates a single IRDrawing block so the VLM stage can describe the image.
    """
    from lightrag.sidecar.ir import AssetSpec, IRBlock, IRDrawing

    # raw_dir = "<inputs_dir>/__parsed__/<stem>.docling_raw"
    # source  = "<inputs_dir>/<stem>"
    source_filename = raw_dir.name.removesuffix(DOCLING_RAW_DIR_SUFFIX)
    source_path = raw_dir.parent.parent / source_filename

    if not source_path.is_file():
        return

    fmt = source_path.suffix.lower().lstrip(".")
    asset_ref = source_filename
    placeholder_key = "im1"

    ir.assets.append(
        AssetSpec(
            ref=asset_ref,
            suggested_name=source_filename,
            source=source_path,
        )
    )
    ir.blocks.append(
        IRBlock(
            content_template=f"{{{{IMG:{placeholder_key}}}}}",
            drawings=[
                IRDrawing(
                    placeholder_key=placeholder_key,
                    asset_ref=asset_ref,
                    fmt=fmt,
                )
            ],
        )
    )
