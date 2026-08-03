"""Delete enrolled face data (biometric templates + retained source images).

Biometric data must be erasable on request, so this tool is the one supported
way to remove it outside the API. It goes through `TemplateStore.delete`, which
drops the template row, cascades to its face_samples, and unlinks the retained
crop/aligned images on disk — so no orphan biometric files are left behind.

Deletion is permanent: an erased template can only come back by re-enrolling the
person. Every destructive call therefore requires an explicit confirmation
(`--yes`), and `--dry-run` shows the plan without touching anything.

Usage:

    python tools/delete_faces.py --list
    python tools/delete_faces.py --subject psg_an --dry-run
    python tools/delete_faces.py --subject psg_an --subject psg_binh --yes
    python tools/delete_faces.py --all --yes

The store location comes from `config/default.yaml` (`store.path`); pass
`--db` to target a different database file.
"""

from __future__ import annotations

import argparse
import sys

from face_validation.config import load_config
from face_validation.store import SqliteTemplateStore, open_store


def _open(args) -> object:
    """Open the configured store, or an explicit database file."""

    if args.db:
        return SqliteTemplateStore(args.db)
    return open_store(load_config())


def _rows(store) -> list[dict]:
    """Registry metadata for every template — no embeddings, no file paths."""

    lister = getattr(store, "list_template_metadata", None)
    if lister is not None:
        return lister()
    # Any store without the registry helper still exposes the templates.
    return [
        {
            "subjectId": template.subject_id,
            "vectorCount": len(template.vectors),
            "sampleCount": 0,
            "updatedAt": "",
        }
        for template in store.all()
    ]


def _print_rows(rows: list[dict]) -> None:
    if not rows:
        print("Store is empty - no face templates.")
        return
    print(f"{'SUBJECT ID':<28}{'VECTORS':>8}{'IMAGES':>8}  UPDATED")
    for row in rows:
        print(
            f"{row['subjectId']:<28}{row['vectorCount']:>8}"
            f"{row.get('sampleCount', 0):>8}  {row.get('updatedAt', '')}"
        )
    print(f"\n{len(rows)} template(s).")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Delete enrolled face templates and their retained images."
    )
    parser.add_argument(
        "--subject",
        action="append",
        default=[],
        metavar="ID",
        help="Subject id to delete (repeat for several). Usually the passenger id.",
    )
    parser.add_argument(
        "--all", action="store_true", help="Delete every template in the store."
    )
    parser.add_argument(
        "--list", action="store_true", help="List templates and exit, deleting nothing."
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Report what would be deleted without changing anything.",
    )
    parser.add_argument(
        "--yes",
        action="store_true",
        help="Confirm the deletion. Required for any real delete.",
    )
    parser.add_argument(
        "--db", metavar="PATH", help="Database file to use instead of the configured one."
    )
    args = parser.parse_args(argv)

    if not (args.list or args.all or args.subject):
        parser.error("nothing to do: pass --list, --subject ID, or --all")
    if args.all and args.subject:
        parser.error("--all deletes everything; do not combine it with --subject")

    store = _open(args)
    try:
        rows = _rows(store)
        known = {row["subjectId"] for row in rows}

        if args.list:
            _print_rows(rows)
            return 0

        if args.all:
            targets = sorted(known)
            if not targets:
                print("Store is empty - nothing to delete.")
                return 0
        else:
            targets = list(dict.fromkeys(args.subject))
            missing = [subject for subject in targets if subject not in known]
            for subject in missing:
                print(f"not found: {subject}", file=sys.stderr)
            targets = [subject for subject in targets if subject in known]
            if not targets:
                print("No matching template - nothing to delete.", file=sys.stderr)
                return 1

        by_id = {row["subjectId"]: row for row in rows}
        print("About to permanently delete:")
        for subject in targets:
            row = by_id[subject]
            print(
                f"  {subject} - {row['vectorCount']} vector, "
                f"{row.get('sampleCount', 0)} image(s)"
            )

        if args.dry_run:
            print(f"\nDry run - nothing was deleted ({len(targets)} would be).")
            return 0
        if not args.yes:
            print(
                "\nRefusing to delete without --yes. This erases biometric data "
                "permanently; re-run with --yes once you are sure.",
                file=sys.stderr,
            )
            return 1

        deleted = 0
        for subject in targets:
            if store.delete(subject):
                deleted += 1
                print(f"deleted: {subject}")
            else:
                print(f"already gone: {subject}", file=sys.stderr)
        print(f"\nDeleted {deleted} template(s). Remaining: {len(_rows(store))}.")
        return 0
    finally:
        store.close()


if __name__ == "__main__":
    raise SystemExit(main())
