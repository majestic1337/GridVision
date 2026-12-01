import json
from pathlib import Path

from PIL import Image

from index.assets_indexer import AssetIndexerConfig, index_assets


class FakeEmbedder:
    model_name = "fake-clip"

    def __init__(self):
        self.paths = []

    def encode(self, path: Path):
        self.paths.append(path)
        return [0.1, 0.2, 0.3]


class FakeQdrant:
    def __init__(self):
        self.created = []
        self.upserts = []

    def collection_exists(self, _collection):
        return False

    def create_collection(self, **kwargs):
        self.created.append(kwargs)

    def upsert(self, **kwargs):
        self.upserts.extend(kwargs["points"])


def _write_manifest(tmp_path: Path) -> tuple[Path, Path]:
    image_path = tmp_path / "asset.png"
    Image.new("RGB", (4, 4), color="white").save(image_path)
    manifest_path = tmp_path / "assets_manifest.json"
    manifest_path.write_text(
        json.dumps(
            [
                {
                    "asset_id": "legacy",
                    "element_id": "el-legacy",
                    "doc_id": "doc-1",
                    "type": "image_asset",
                    "file_path": "asset.png",
                    "page_label": "1",
                    "embedding": [1.0, 0.0, 0.0],
                    "embedding_model": "old-clip",
                },
                {
                    "asset_id": "new",
                    "element_id": "el-new",
                    "doc_id": "doc-1",
                    "type": "image_asset",
                    "file_path": "asset.png",
                    "page_label": "1",
                },
            ]
        ),
        encoding="utf-8",
    )
    return manifest_path, image_path


def test_asset_indexer_reuses_legacy_vectors_and_embeds_missing_files(tmp_path):
    manifest, image_path = _write_manifest(tmp_path)
    client = FakeQdrant()
    embedder = FakeEmbedder()
    cfg = AssetIndexerConfig(
        collection="assets",
        qdrant_url="unused",
        qdrant_api_key=None,
        batch_size=10,
        assets_manifest=manifest,
        chunks_file=tmp_path / "chunks.jsonl",
        docs_file=tmp_path / "documents.jsonl",
        root_dir=tmp_path,
    )

    index_assets(cfg, client=client, embedder=embedder)

    assert len(client.created) == 1
    assert client.created[0]["vectors_config"].size == 3
    assert len(client.upserts) == 2
    assert embedder.paths == [image_path]
    vectors = {point.payload["asset_id"]: point.vector for point in client.upserts}
    assert vectors["legacy"] == [1.0, 0.0, 0.0]
    assert vectors["new"] == [0.1, 0.2, 0.3]


def test_ingestion_embedding_dependencies_are_not_loaded():
    from ingest import enrichment
    from ingest.processor import IngestionProcessor

    assert not hasattr(enrichment, "ImageEmbedder")
    assert not hasattr(IngestionProcessor, "embed_existing_assets")
