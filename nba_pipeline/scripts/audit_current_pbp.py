"""Pack or verify one immutable 2026-27 regular-season snapshot offline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from pbp_audit.build import build, verify
from pbp_audit.snapshot import file_hash, pack


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    capture = modes.add_parser(
        "pack", help="Lock the official files and the matching analytics snapshot."
    )
    for name in ("manifest", "league", "official", "cloud", "destination"):
        capture.add_argument("--" + name, type=Path, required=True)
    capture.add_argument("--through", required=True)
    audit = modes.add_parser(
        "build", help="Reconcile every game in a fresh private folder."
    )
    audit.add_argument("snapshot", type=Path)
    audit.add_argument("--sha256", required=True)
    audit.add_argument("--destination", required=True, type=Path)
    audit.add_argument(
        "--compare-fit",
        action="store_true",
        help="Also compare the one-year Parent fit with event-level credit.",
    )
    verify_mode = modes.add_parser(
        "verify", help="Recheck code and output hashes without running the model."
    )
    verify_mode.add_argument("directory", type=Path)
    verify_mode.add_argument(
        "--snapshot", type=Path, help="Also check every pinned source object."
    )
    verify_mode.add_argument(
        "--receipt-sha256",
        help="Optionally require an independently saved receipt hash.",
    )
    args = parser.parse_args()
    if args.mode == "pack":
        print(
            pack(
                manifest=args.manifest,
                league=args.league,
                official=args.official,
                cloud=args.cloud,
                through=args.through,
                destination=args.destination,
            )
        )
        return
    if args.mode == "build":
        record = build(args.snapshot, args.sha256, args.destination, args.compare_fit)
    else:
        record = verify(args.directory, args.receipt_sha256, args.snapshot)
    directory = args.destination if args.mode == "build" else args.directory
    record["receipt_sha256"] = file_hash(directory / "receipt.json")
    print(
        json.dumps(
            {
                k: record[k]
                for k in (
                    "scope",
                    "through",
                    "games",
                    "events",
                    "possessions",
                    "assignment",
                    "receipt_sha256",
                )
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
