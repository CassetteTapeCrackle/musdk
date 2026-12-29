"""Pack a model artifact directory into <name>.tar.gz and add or update its manifest entry.

Release step for maintainers: the archive goes to your hosting location, the manifest entry ships
inside the musdk wheel. The directory name is the model name. Nothing is uploaded.

    python -m musdk.tools.stage_model --artifact staging/laya-v2-pruned2-onnx-int8 --out staging/archives \
        --family laya --backend laya-onnx --license Apache-2.0 --calibration laya-v2.json \
        --description "Laya, pruned, weight-only int8 ONNX"
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from musdk.models.artifacts import artifact_checksums, missing_files
from musdk.models.manifest import MANIFEST_PATH, pack


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--artifact", required=True, type=Path, help="artifact directory; its name is the model name")
    parser.add_argument("--out", required=True, type=Path, help="directory that receives the archive")
    parser.add_argument("--family", required=True)
    parser.add_argument("--backend", required=True, help="artifact layout the directory must satisfy")
    parser.add_argument("--description", required=True)
    parser.add_argument("--license", required=True)
    parser.add_argument("--license-note", default="")
    parser.add_argument("--calibration", help="file name of the calibration config under musdk/configs")
    parser.add_argument("--status", default="staged", help="staged (not published) or published")
    parser.add_argument("--url", help="download URL of the archive, once it is hosted")
    parser.add_argument("--manifest", type=Path, default=MANIFEST_PATH)
    args = parser.parse_args(argv)

    missing = missing_files(args.artifact, args.backend)
    if missing:
        parser.error(f"{args.artifact} is missing {', '.join(missing)}")
    archive, sha256, size = pack(args.artifact, args.out)
    entry = {
        "name": args.artifact.name, "family": args.family, "backend": args.backend,
        "description": args.description, "license": args.license, "license_note": args.license_note,
        "calibration": args.calibration, "status": args.status,
        "archive": {"name": archive.name, "size": size, "sha256": sha256, "url": args.url},
        "files": artifact_checksums(args.artifact),
    }
    manifest = (json.loads(args.manifest.read_text(encoding="utf-8")) if args.manifest.is_file()
                else {"version": 1, "models": []})
    manifest["models"] = [item for item in manifest["models"] if item["name"] != entry["name"]] + [entry]
    manifest["models"].sort(key=lambda item: item["name"])
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"wrote {archive} ({size} bytes, sha256 {sha256}) and updated {args.manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
