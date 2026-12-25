"""Export OpenPAL packages as MLCommons Croissant 1.0 JSON-LD metadata."""

from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

from .package import TABLES, VERSION, Package, inside

CROISSANT_CONFORMS_TO = "http://mlcommons.org/croissant/1.0"

CROISSANT_CONTEXT = {
    "@language": "en",
    "@vocab": "https://schema.org/",
    "citeAs": "cr:citeAs",
    "column": "cr:column",
    "conformsTo": "dct:conformsTo",
    "cr": "http://mlcommons.org/croissant/",
    "rai": "http://mlcommons.org/croissant/RAI/",
    "data": {"@id": "cr:data", "@type": "@json"},
    "dataType": {"@id": "cr:dataType", "@type": "@vocab"},
    "dct": "http://purl.org/dc/terms/",
    "examples": {"@id": "cr:examples", "@type": "@json"},
    "extract": "cr:extract",
    "field": "cr:field",
    "fileObject": "cr:fileObject",
    "fileProperty": "cr:fileProperty",
    "fileSet": "cr:fileSet",
    "format": "cr:format",
    "includes": "cr:includes",
    "isLiveDataset": "cr:isLiveDataset",
    "jsonPath": "cr:jsonPath",
    "key": "cr:key",
    "md5": "cr:md5",
    "parentField": "cr:parentField",
    "path": "cr:path",
    "recordSet": "cr:recordSet",
    "references": "cr:references",
    "regex": "cr:regex",
    "repeated": "cr:repeated",
    "replace": "cr:replace",
    "sc": "https://schema.org/",
    "separator": "cr:separator",
    "source": "cr:source",
    "subField": "cr:subField",
    "transform": "cr:transform",
    "wd": "https://wikidata.org/wiki/",
}

SPDX_LICENSES = frozenset(
    {
        "Apache-2.0",
        "BSD-2-Clause",
        "BSD-3-Clause",
        "BSD-3-Clause-Clear",
        "CC-BY-3.0",
        "CC-BY-4.0",
        "CC-BY-NC-3.0",
        "CC-BY-NC-4.0",
        "CC-BY-NC-ND-4.0",
        "CC-BY-NC-SA-3.0",
        "CC-BY-NC-SA-4.0",
        "CC-BY-ND-4.0",
        "CC-BY-SA-3.0",
        "CC-BY-SA-4.0",
        "CC0-1.0",
        "GPL-2.0-only",
        "GPL-3.0-only",
        "ISC",
        "LGPL-2.1-only",
        "LGPL-3.0-only",
        "MIT",
        "MPL-2.0",
        "ODbL-1.0",
        "OGL-UK-3.0",
        "PDDL-1.0",
        "Unlicense",
    }
)

_ENCODING_FORMATS = {
    ".parquet": "application/vnd.apache.parquet",
    ".json": "application/json",
    ".wav": "audio/wav",
    ".csv": "text/csv",
}


def _license_value(terms_ref: str | None) -> str:
    if not isinstance(terms_ref, str) or not terms_ref.strip():
        return "unknown"
    token = terms_ref.strip()
    if token in SPDX_LICENSES:
        return f"https://spdx.org/licenses/{token}.html"
    return token


def _encoding_format(rel_path: str) -> str:
    return _ENCODING_FORMATS.get(Path(rel_path).suffix.lower(), "application/octet-stream")


def _arrow_to_croissant_type(arrow_type: pa.DataType) -> tuple[str, bool]:
    if (
        pa.types.is_list(arrow_type)
        or pa.types.is_large_list(arrow_type)
        or pa.types.is_fixed_size_list(arrow_type)
    ):
        inner_type, _ = _arrow_to_croissant_type(arrow_type.value_type)
        return inner_type, True
    if pa.types.is_boolean(arrow_type):
        return "sc:Boolean", False
    if pa.types.is_integer(arrow_type):
        return "sc:Integer", False
    if pa.types.is_floating(arrow_type) or pa.types.is_decimal(arrow_type):
        return "sc:Float", False
    return "sc:Text", False


def export_croissant(package_dir: Path | str, out_path: Path | str | None = None) -> dict:
    """Export an OpenPAL package manifest and table schemas as MLCommons Croissant 1.0 JSON-LD."""
    pkg = package_dir if isinstance(package_dir, Package) else Package(package_dir)
    manifest = pkg.manifest

    namespace = manifest["source_namespace"]
    protocol_version = manifest.get("protocol_version", VERSION)
    species_scope = manifest.get("species_scope") or []
    species_text = (
        ", ".join(str(s) for s in species_scope)
        if isinstance(species_scope, list)
        else str(species_scope)
    )
    source_ref = manifest["source_ref"]
    description = (
        f"OpenPAL v{protocol_version} package for {namespace} "
        f"(species: {species_text}; provenance: {source_ref})."
    )

    distribution = []
    for rel_path in sorted(manifest["files"]):
        file_path = inside(pkg.root, rel_path)
        size_bytes = file_path.stat().st_size
        distribution.append(
            {
                "@type": "cr:FileObject",
                "@id": rel_path,
                "name": rel_path,
                "contentUrl": rel_path,
                "encodingFormat": _encoding_format(rel_path),
                "sha256": manifest["files"][rel_path],
                "contentSize": f"{size_bytes} B",
            }
        )

    record_sets = []
    for table_name in sorted(manifest["tables"]):
        if table_name not in TABLES:
            continue
        rel_table_path = TABLES[table_name]
        if rel_table_path not in manifest["files"]:
            continue
        pq_file = pq.ParquetFile(inside(pkg.root, rel_table_path))
        if pq_file.metadata.num_rows == 0:
            continue
        schema = pq_file.schema_arrow
        fields = []
        for arrow_field in schema:
            data_type, repeated = _arrow_to_croissant_type(arrow_field.type)
            field_entry = {
                "@type": "cr:Field",
                "@id": f"{table_name}/{arrow_field.name}",
                "name": arrow_field.name,
                "dataType": data_type,
                "source": {
                    "fileObject": {"@id": rel_table_path},
                    "extract": {"column": arrow_field.name},
                },
            }
            if repeated:
                field_entry["repeated"] = True
            fields.append(field_entry)

        spec = manifest["tables"][table_name]
        record_set = {
            "@type": "cr:RecordSet",
            "@id": table_name,
            "name": table_name,
            "field": fields,
        }
        if spec.get("grain"):
            record_set["description"] = spec["grain"]
        if "record_id" in schema.names:
            record_set["key"] = {"@id": f"{table_name}/record_id"}
        record_sets.append(record_set)

    doc = {
        "@context": dict(CROISSANT_CONTEXT),
        "@type": "sc:Dataset",
        "dct:conformsTo": CROISSANT_CONFORMS_TO,
        "name": namespace,
        "description": description,
        "url": source_ref,
        "version": manifest["release_id"],
        "license": _license_value(manifest.get("terms_ref")),
        "distribution": distribution,
        "recordSet": record_sets,
    }

    if out_path is not None:
        dest = Path(out_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(
            json.dumps(doc, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    return doc
