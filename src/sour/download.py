"""Download SOUR checkpoints and synthetic datasets from Zenodo."""

from __future__ import annotations

import argparse
import json
from importlib.resources import files
from pathlib import Path

from mist.download import download_artifact


def artifact_catalog() -> dict:
    return json.loads(files("sour").joinpath("artifacts.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("artifact", nargs="?")
    parser.add_argument("--list", action="store_true")
    parser.add_argument("--output-dir", type=Path, default=Path("downloads"))
    args = parser.parse_args()
    catalog = artifact_catalog()
    if args.list:
        for name, record in catalog["artifacts"].items():
            print(f"{name}: {record['description']}")
        return
    if args.artifact not in catalog["artifacts"]:
        parser.error("choose an artifact shown by --list")
    try:
        paths = download_artifact(args.artifact, args.output_dir, catalog)
    except (ValueError, FileExistsError) as error:
        parser.exit(2, f"{error}\n")
    for path in paths if isinstance(paths, list) else [paths]:
        print(path)


if __name__ == "__main__":
    main()
