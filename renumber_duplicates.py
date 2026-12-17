#!/usr/bin/env python3
"""
Safely renumber duplicate subject IDs (S02-S06 -> S16-S20) for the 5 merged
subjects without touching the original S01-S15 recordings.

Runs in DRY-RUN mode by default. Pass --apply to perform the renames.

Usage:
  python3 renumber_duplicates.py              # preview changes (safe dry-run)
  python3 renumber_duplicates.py --apply      # execute renames + update subjects.csv
"""
import argparse
import csv
import os
import re
import shutil
from datetime import datetime

RENAME_MAP = {
    "rupa":     "S16",
    "subham":   "S17",
    "abishek":  "S18",
    "samridhi": "S19",
    "ashim":    "S20",
}

FILE_PAT = re.compile(r"^(S\d+)(_.*\.csv)$")


def find_existing_ids(dataset_dir, subjects_csv):
    """Collect all subject IDs currently used by non-target people."""
    used = {}
    for sign in sorted(os.listdir(dataset_dir)):
        sign_dir = os.path.join(dataset_dir, sign)
        if not os.path.isdir(sign_dir):
            continue
        for person in sorted(os.listdir(sign_dir)):
            person_dir = os.path.join(sign_dir, person)
            if not os.path.isdir(person_dir) or person in RENAME_MAP:
                continue
            for fname in os.listdir(person_dir):
                m = FILE_PAT.match(fname)
                if m:
                    used.setdefault(m.group(1), set()).add(person)

    if os.path.exists(subjects_csv):
        with open(subjects_csv, newline="") as f:
            for row in csv.DictReader(f):
                sid = row.get("subject_id", "").strip()
                name = row.get("name", "").strip()
                if sid and name not in RENAME_MAP:
                    used.setdefault(sid, set()).add(f"subjects.csv:{name}")
    return used


def check_metadata_refs(dataset_dir, names):
    """Warn if any target person already has rows in sessions.csv or recordings.csv."""
    hits = []
    for meta_name in ("sessions.csv", "recordings.csv"):
        path = os.path.join(dataset_dir, meta_name)
        if not os.path.exists(path):
            continue
        with open(path, newline="") as f:
            for i, row in enumerate(csv.DictReader(f), start=2):
                if row.get("name", "").strip() in names:
                    hits.append((meta_name, i, row.get("name"), row.get("subject_id")))
    return hits


def plan_renames(dataset_dir):
    """Build a verified list of (src_path, dst_path) renames."""
    plan = []
    counts = {p: 0 for p in RENAME_MAP}
    skipped = 0

    for sign in sorted(os.listdir(dataset_dir)):
        sign_dir = os.path.join(dataset_dir, sign)
        if not os.path.isdir(sign_dir):
            continue
        for person, new_sid in RENAME_MAP.items():
            person_dir = os.path.join(sign_dir, person)
            if not os.path.isdir(person_dir):
                continue
            for fname in sorted(os.listdir(person_dir)):
                if not fname.endswith(".csv"):
                    continue
                m = FILE_PAT.match(fname)
                if not m:
                    skipped += 1
                    continue
                old_sid, suffix = m.group(1), m.group(2)
                if old_sid == new_sid:
                    continue
                src = os.path.join(person_dir, fname)
                dst = os.path.join(person_dir, f"{new_sid}{suffix}")
                if os.path.exists(dst):
                    raise RuntimeError(f"Collision detected: destination already exists: {dst}")
                plan.append((src, dst))
                counts[person] += 1

    dsts = [d for _, d in plan]
    if len(dsts) != len(set(dsts)):
        raise RuntimeError("Internal collision: duplicate destination paths in rename plan.")
    return plan, counts, skipped


def update_subjects_csv(subjects_csv, apply):
    existing_names = set()
    existing_ids = set()
    fieldnames = ["subject_id", "name", "created_at"]

    if os.path.exists(subjects_csv):
        with open(subjects_csv, newline="") as f:
            reader = csv.DictReader(f)
            if reader.fieldnames:
                fieldnames = list(reader.fieldnames)
            for row in reader:
                existing_names.add(row.get("name", "").strip())
                existing_ids.add(row.get("subject_id", "").strip())

    now = datetime.now().isoformat(timespec="seconds")
    to_add = []
    for person, new_sid in sorted(RENAME_MAP.items(), key=lambda kv: kv[1]):
        if person in existing_names:
            continue
        if new_sid in existing_ids:
            raise RuntimeError(f"subjects.csv already contains {new_sid} for another person.")
        row = {k: "" for k in fieldnames}
        row["subject_id"] = new_sid
        row["name"] = person
        if "created_at" in row:
            row["created_at"] = now
        to_add.append(row)

    if not to_add:
        print("subjects.csv: all target people already registered.")
        return

    print(f"subjects.csv: will append {len(to_add)} rows:")
    for r in to_add:
        print(f"  + {r['subject_id']}, {r['name']}")

    if apply:
        if os.path.exists(subjects_csv):
            bak = f"{subjects_csv}.bak_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
            shutil.copy2(subjects_csv, bak)
            print(f"  Backup created: {bak}")
            mode = "a"
            write_header = False
        else:
            mode = "w"
            write_header = True
        with open(subjects_csv, mode, newline="") as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                w.writeheader()
            w.writerows(to_add)
        print(f"  Updated {subjects_csv}.")


def main():
    ap = argparse.ArgumentParser(description="Safely renumber duplicate subject IDs.")
    ap.add_argument("--dataset", default="dataset", help="Path to dataset directory")
    ap.add_argument("--apply", action="store_true", help="Actually rename files (default is dry-run)")
    ap.add_argument("--skip-subjects", action="store_true", help="Do not append S16-S20 to subjects.csv")
    args = ap.parse_args()

    if not os.path.isdir(args.dataset):
        raise SystemExit(f"Dataset directory not found: {args.dataset}")

    subjects_csv = os.path.join(args.dataset, "subjects.csv")

    used = find_existing_ids(args.dataset, subjects_csv)
    conflicts = {sid: owners for sid, owners in used.items() if sid in RENAME_MAP.values()}
    if conflicts:
        raise SystemExit(f"ABORT: Target IDs already in use by other people: {conflicts}")

    meta_hits = check_metadata_refs(args.dataset, set(RENAME_MAP))
    if meta_hits:
        print(f"[WARN] Found {len(meta_hits)} rows in sessions.csv/recordings.csv for target people.")
        print("       Example:", meta_hits[0])
        raise SystemExit("ABORT: Update sessions.csv & recordings.csv together with these renames.")

    plan, counts, skipped = plan_renames(args.dataset)
    print(f"Mode: {'APPLY' if args.apply else 'DRY-RUN (no files changed)'}")
    print("Planned renames per person:")
    for person, new_sid in RENAME_MAP.items():
        print(f"  {person:<10s} -> {new_sid} : {counts[person]:4d} files")
    print(f"Total files to rename: {len(plan)} (non-matching CSVs skipped: {skipped})")

    if plan:
        print("\nSample renames:")
        for src, dst in plan[:5]:
            print(f"  {src}  ->  {dst}")
        if len(plan) > 5:
            print(f"  ... ({len(plan) - 5} more)")

    if args.apply:
        for src, dst in plan:
            os.rename(src, dst)
        print(f"\nRenamed {len(plan)} files successfully.")

    if not args.skip_subjects:
        print()
        update_subjects_csv(subjects_csv, apply=args.apply)

    if not args.apply:
        print("\nDry-run complete. Re-run with `--apply` to execute these changes.")


if __name__ == "__main__":
    main()