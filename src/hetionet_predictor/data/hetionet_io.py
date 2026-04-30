from __future__ import annotations

import bz2
import json
import pickle
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

from hetionet_predictor.data.schemas import EdgeRecord, GraphBundle, NodeRecord

GITHUB_JSON_BZ2_URL = "https://github.com/hetio/hetionet/raw/main/hetnet/json/hetionet-v1.0.json.bz2"
ZENODO_ZIP_URL = "https://zenodo.org/records/268568/files/dhimmel%2Fhetionet-v1.0.0.zip?download=1"


def download_hetionet_json_bz2(destination: Path, url: str = GITHUB_JSON_BZ2_URL) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        return destination
    urlretrieve(url, destination)
    return destination


def decompress_bz2_json(source_path: Path, destination_path: Path) -> Path:
    if not source_path.exists():
        raise FileNotFoundError(f"Hetionet JSON bzip2 file not found: {source_path}")
    destination_path.parent.mkdir(parents=True, exist_ok=True)
    with bz2.open(source_path, "rb") as source, destination_path.open("wb") as destination:
        destination.write(source.read())
    return destination_path


def extract_first_json_from_zenodo_zip(zip_path: Path, destination_dir: Path) -> Path:
    if not zip_path.exists():
        raise FileNotFoundError(f"Hetionet zip not found: {zip_path}")
    destination_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as archive:
        json_members = [name for name in archive.namelist() if name.endswith(".json")]
        if not json_members:
            raise ValueError(f"No JSON files found in Hetionet archive: {zip_path}")
        member = sorted(json_members)[0]
        archive.extract(member, destination_dir)
    return destination_dir / member


def load_hetionet_json(path: Path) -> GraphBundle:
    if not path.exists():
        raise FileNotFoundError(f"Hetionet JSON not found: {path}")
    with path.open("r", encoding="utf-8") as handle:
        raw = json.load(handle)

    nodes = tuple(_parse_node(index, item) for index, item in enumerate(raw.get("nodes", [])))
    node_ids = {node.id for node in nodes}
    edges = tuple(_parse_edge(index, item, node_ids) for index, item in enumerate(raw.get("edges", [])))
    metadata = dict(raw.get("metadata", {}))
    metadata.setdefault("source_path", str(path))
    return GraphBundle(nodes=nodes, edges=edges, metadata=metadata)


def save_processed_bundle(bundle: GraphBundle, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as handle:
        pickle.dump(bundle, handle)
    return path


def load_processed_bundle(path: Path) -> GraphBundle:
    if not path.exists():
        raise FileNotFoundError(f"Processed graph bundle not found: {path}")
    with path.open("rb") as handle:
        loaded = pickle.load(handle)
    if not isinstance(loaded, GraphBundle):
        raise TypeError(f"Processed artifact is not a GraphBundle: {path}")
    return loaded


def _parse_node(index: int, item: dict) -> NodeRecord:
    kind = str(item.get("kind") or item.get("label") or item.get("type") or "Unknown")
    identifier = _normalize_node_id(
        kind,
        item.get("identifier") or item.get("id") or item.get("identifier_id") or index,
    )
    name = str(item.get("name") or identifier)
    properties = dict(item.get("data") or item.get("properties") or {})
    return NodeRecord(id=identifier, name=name, kind=kind, properties=properties)


def _parse_edge(index: int, item: dict, node_ids: set[str]) -> EdgeRecord:
    source = _normalize_endpoint_id(
        item.get("source_id") or item.get("source") or item.get("source_identifier")
    )
    target = _normalize_endpoint_id(
        item.get("target_id") or item.get("target") or item.get("target_identifier")
    )
    if source not in node_ids:
        raise ValueError(f"Edge {index} has unknown source node: {source}")
    if target not in node_ids:
        raise ValueError(f"Edge {index} has unknown target node: {target}")
    kind = str(item.get("kind") or item.get("type") or item.get("metaedge") or "Unknown")
    direction = str(item.get("direction") or "forward")
    properties = dict(item.get("data") or item.get("properties") or {})
    return EdgeRecord(
        edge_id=index,
        source=source,
        target=target,
        kind=kind,
        direction=direction,
        properties=properties,
    )


def _normalize_node_id(kind: str, identifier: object) -> str:
    identifier_text = str(identifier)
    if "::" in identifier_text:
        return identifier_text
    return f"{kind}::{identifier_text}"


def _normalize_endpoint_id(value: object) -> str:
    if isinstance(value, (list, tuple)) and len(value) == 2:
        return _normalize_node_id(str(value[0]), value[1])
    return str(value)
