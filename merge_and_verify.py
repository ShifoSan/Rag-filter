import argparse
from collections import Counter, defaultdict
from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import shutil
import sys

RAW_PATH = Path("rag_chunks (3) (1).json")
WORK_DIR = Path("work")
STAGE1_PATH = WORK_DIR / "stage1_cleaned.json"
AUDIT_PATH = WORK_DIR / "audit_flags.json"
OUTPUT_PATH = Path("rag_dataset_clean.json")
OUTPUT_KEYS = ("id", "category", "subgroup", "title", "url", "rag_text")

NUM_TOKEN_RE = re.compile(r"\d+(?:\.\d+)?%?")
SCAR_PATTERNS = (
    ("zwj_zwnj", re.compile(r"\u200c")),
    ("nbsp", re.compile(r"\u00a0")),
    ("unresolved_marker", re.compile(r"\[unresolved:", re.IGNORECASE)),
    ("trello_url", re.compile(r"trello\.com/c/", re.IGNORECASE)),
    ("image_gif", re.compile(r"\.gif\)", re.IGNORECASE)),
    ("image_png", re.compile(r"\.png\)", re.IGNORECASE)),
    ("image_jpg", re.compile(r"\.jpe?g\)", re.IGNORECASE)),
    ("image_webp", re.compile(r"\.webp\)", re.IGNORECASE)),
    ("needs_revising", re.compile(r"\[needs revising\]", re.IGNORECASE)),
    ("emoji_shortcode", re.compile(r"(?<![\w/]):[a-z][a-z0-9_+-]{1,30}:(?![\w/])")),
    ("markdown_image", re.compile(r"!\[[^\]]*\]\(")),
    ("heading_hashes", re.compile(r"^#{1,6}\s", re.MULTILINE)),
)
META_LEAKAGE_PATTERNS = (
    ("source_prep", re.compile(r"\b(?:per|in|from)\s+(?:the\s+)?source\b", re.IGNORECASE)),
    ("source_verb", re.compile(r"\bsource\s+(?:also\s+)?(?:lists|reads|text|note|states|says|omits|discrepancy)\b", re.IGNORECASE)),
    ("copy_paste", re.compile(r"\bcopy-paste\b", re.IGNORECASE)),
    ("missing_meta", re.compile(r"\b(?:names?\s+missing|listed\s+as\s+unknown\s+\"\?\")", re.IGNORECASE)),
)

TINY_BODY_THRESHOLD = 40
NEAR_DUP_THRESHOLD = 0.85


def load_json(path: Path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise SystemExit(f"ERROR: failed to read valid JSON from {path}: {exc}") from exc


def extract_headers(text: str) -> list[str]:
    lines = text.splitlines()
    headers = []
    if lines and lines[0].startswith("Category: "):
        headers.append(lines[0])
    if len(lines) > 1 and lines[1].startswith("Topic: "):
        headers.append(lines[1])
    if len(lines) > 2 and lines[2].startswith("Group: "):
        headers.append(lines[2])
    return headers


def strip_headers(text: str, headers: list[str]) -> str:
    lines = text.splitlines()
    return "\n".join(lines[len(headers):]).strip()


def normalize_body(body: str) -> str:
    return re.sub(r"\s+", " ", body.lower()).strip()


def load_distilled_items(work_dir: Path) -> tuple[list[Path], dict[str, tuple[dict, str]], list[str]]:
    files = sorted(work_dir.glob("distilled_*.json"))
    errors = []
    if not files:
        return [], {}, [f"No distilled_*.json files found in {work_dir}"]

    by_id: dict[str, tuple[dict, str]] = {}
    for path in files:
        data = load_json(path)
        if not isinstance(data, list):
            errors.append(f"{path.name}: expected JSON array")
            continue
        for idx, item in enumerate(data):
            if not isinstance(item, dict):
                errors.append(f"{path.name}[{idx}]: expected object")
                continue
            cid = item.get("id")
            if not isinstance(cid, str) or not cid.strip():
                errors.append(f"{path.name}[{idx}]: missing or invalid id")
                continue
            if cid in by_id:
                prev_file = by_id[cid][1]
                errors.append(f"Duplicate id {cid!r} in {path.name} (already seen in {prev_file})")
                continue
            by_id[cid] = (item, path.name)
    return files, by_id, errors


def validate_coverage_and_schema(
    stage1_chunks: list[dict],
    distilled_by_id: dict[str, tuple[dict, str]],
) -> tuple[list[str], list[dict], list[dict], list[dict]]:
    errors = []
    stage1_ids = [chunk["id"] for chunk in stage1_chunks]
    stage1_id_set = set(stage1_ids)
    distilled_id_set = set(distilled_by_id.keys())

    missing_ids = [cid for cid in stage1_ids if cid not in distilled_id_set]
    unexpected_ids = sorted(distilled_id_set - stage1_id_set)
    if missing_ids:
        errors.append(f"Missing {len(missing_ids)} Stage 1 IDs: {missing_ids}")
    if unexpected_ids:
        errors.append(f"Unexpected {len(unexpected_ids)} distilled IDs: {unexpected_ids}")

    kept = []
    dropped = []
    dropped_with_notes = []

    for chunk in stage1_chunks:
        cid = chunk["id"]
        if cid not in distilled_by_id:
            continue
        item, src = distilled_by_id[cid]
        drop = item.get("drop")
        if not isinstance(drop, bool):
            errors.append(f"{cid} ({src}): 'drop' must be a boolean")
            continue

        notes = item.get("numeric_notes")
        if notes is not None:
            if not isinstance(notes, list) or not all(isinstance(n, str) and n.strip() for n in notes):
                errors.append(f"{cid} ({src}): 'numeric_notes' must be a list of non-empty strings")
                notes = []
        else:
            notes = []

        if drop:
            reason = item.get("drop_reason")
            if not isinstance(reason, str) or not reason.strip():
                errors.append(f"{cid} ({src}): dropped chunk missing non-empty 'drop_reason'")
                continue
            entry = {
                "id": cid,
                "category": chunk["category"],
                "subgroup": chunk["subgroup"],
                "title": chunk["title"],
                "source_file": src,
                "drop_reason": reason.strip(),
            }
            if notes:
                entry["numeric_notes"] = notes
                dropped_with_notes.append(entry)
            dropped.append(entry)
            continue

        rag_text = item.get("rag_text")
        if not isinstance(rag_text, str) or not rag_text.strip():
            errors.append(f"{cid} ({src}): kept chunk missing non-empty 'rag_text'")
            continue

        expected_headers = extract_headers(chunk["text"])
        actual_lines = rag_text.splitlines()
        if actual_lines[: len(expected_headers)] != expected_headers:
            errors.append(
                f"{cid} ({src}): header mismatch; expected {expected_headers!r}, "
                f"got {actual_lines[:len(expected_headers)]!r}"
            )
            continue

        if not strip_headers(rag_text, expected_headers):
            errors.append(f"{cid} ({src}): 'rag_text' body is empty after headers")
            continue

        kept.append(
            {
                "stage1": chunk,
                "source_file": src,
                "headers": expected_headers,
                "rag_text": rag_text,
                "numeric_notes": notes,
            }
        )

    return errors, kept, dropped, dropped_with_notes


def audit_numbers(kept: list[dict], dropped_with_notes: list[dict]) -> list[dict]:
    flags = []
    for entry in kept:
        chunk = entry["stage1"]
        s1_counts = Counter(NUM_TOKEN_RE.findall(chunk["text"]))
        s2_counts = Counter(NUM_TOKEN_RE.findall(entry["rag_text"]))

        missing_multi = dict(sorted((s1_counts - s2_counts).items()))
        extra_multi = dict(sorted((s2_counts - s1_counts).items()))
        missing_set = sorted(set(s1_counts) - set(s2_counts))
        extra_set = sorted(set(s2_counts) - set(s1_counts))
        notes = entry["numeric_notes"]

        if missing_multi or extra_multi or notes:
            flags.append(
                {
                    "id": chunk["id"],
                    "category": chunk["category"],
                    "subgroup": chunk["subgroup"],
                    "title": chunk["title"],
                    "source_file": entry["source_file"],
                    "drop": False,
                    "missing_multiset": missing_multi,
                    "extra_multiset": extra_multi,
                    "missing_set": missing_set,
                    "extra_set": extra_set,
                    "numeric_notes": notes,
                    "documented": bool(notes),
                }
            )

    for entry in dropped_with_notes:
        flags.append(
            {
                "id": entry["id"],
                "category": entry["category"],
                "subgroup": entry["subgroup"],
                "title": entry["title"],
                "source_file": entry["source_file"],
                "drop": True,
                "missing_multiset": {},
                "extra_multiset": {},
                "missing_set": [],
                "extra_set": [],
                "numeric_notes": entry["numeric_notes"],
                "documented": True,
            }
        )
    return flags


def run_quality_checks(kept: list[dict]) -> dict:
    scars = []
    meta_leakage = []
    tiny_bodies = []
    norm_groups: dict[str, list[dict]] = defaultdict(list)
    normalized_items = []

    for entry in kept:
        chunk = entry["stage1"]
        rag_text = entry["rag_text"]
        body = strip_headers(rag_text, entry["headers"])
        norm = normalize_body(body)

        for label, pattern in SCAR_PATTERNS:
            matches = pattern.findall(rag_text)
            if matches:
                scars.append(
                    {
                        "id": chunk["id"],
                        "title": chunk["title"],
                        "source_file": entry["source_file"],
                        "pattern": label,
                        "matches": matches[:10],
                        "count": len(matches),
                    }
                )

        for label, pattern in META_LEAKAGE_PATTERNS:
            matches = pattern.findall(rag_text)
            if matches:
                meta_leakage.append(
                    {
                        "id": chunk["id"],
                        "title": chunk["title"],
                        "source_file": entry["source_file"],
                        "pattern": label,
                        "matches": matches[:10],
                        "count": len(matches),
                    }
                )

        if len(body) < TINY_BODY_THRESHOLD:
            tiny_bodies.append(
                {
                    "id": chunk["id"],
                    "title": chunk["title"],
                    "source_file": entry["source_file"],
                    "body_length": len(body),
                    "body": body,
                }
            )

        meta = {
            "id": chunk["id"],
            "category": chunk["category"],
            "title": chunk["title"],
            "source_file": entry["source_file"],
        }
        norm_groups[norm].append(meta)
        normalized_items.append((meta, norm))

    exact_dups = [
        {"body_length": len(norm), "chunks": members, "body_preview": norm[:160]}
        for norm, members in norm_groups.items()
        if len(members) > 1
    ]

    near_dups = []
    n = len(normalized_items)
    for i in range(n):
        meta_a, norm_a = normalized_items[i]
        if len(norm_a) < 40:
            continue
        len_a = len(norm_a)
        for j in range(i + 1, n):
            meta_b, norm_b = normalized_items[j]
            if norm_a == norm_b or len(norm_b) < 40:
                continue
            len_b = len(norm_b)
            if min(len_a, len_b) / max(len_a, len_b) < NEAR_DUP_THRESHOLD:
                continue
            ratio = SequenceMatcher(None, norm_a, norm_b).ratio()
            if ratio >= NEAR_DUP_THRESHOLD:
                near_dups.append(
                    {
                        "similarity": round(ratio, 4),
                        "a": meta_a,
                        "b": meta_b,
                    }
                )
    near_dups.sort(key=lambda item: (-item["similarity"], item["a"]["id"], item["b"]["id"]))

    return {
        "scars": scars,
        "meta_leakage": meta_leakage,
        "tiny_bodies": tiny_bodies,
        "exact_duplicate_bodies": exact_dups,
        "near_duplicate_bodies": near_dups,
    }


def build_summary(
    raw_count: int,
    stage1_count: int,
    distilled_count: int,
    kept_count: int,
    dropped: list[dict],
    numeric_flags: list[dict],
    quality: dict,
) -> dict:
    return {
        "raw_cards": raw_count,
        "stage1_chunks": stage1_count,
        "distilled_items": distilled_count,
        "kept_chunks": kept_count,
        "dropped_chunks": len(dropped),
        "numeric_flag_entries": len(numeric_flags),
        "chunks_missing_set": sum(1 for f in numeric_flags if f["missing_set"]),
        "chunks_missing_multiset": sum(1 for f in numeric_flags if f["missing_multiset"]),
        "chunks_missing_set_undocumented": sum(
            1 for f in numeric_flags if f["missing_set"] and not f["documented"]
        ),
        "chunks_missing_multiset_undocumented": sum(
            1 for f in numeric_flags if f["missing_multiset"] and not f["documented"]
        ),
        "chunks_extra_set": sum(1 for f in numeric_flags if f["extra_set"]),
        "chunks_extra_multiset": sum(1 for f in numeric_flags if f["extra_multiset"]),
        "chunks_with_numeric_notes": sum(1 for f in numeric_flags if f["numeric_notes"]),
        "scar_hits": len(quality["scars"]),
        "meta_leakage_hits": len(quality["meta_leakage"]),
        "tiny_body_hits": len(quality["tiny_bodies"]),
        "exact_duplicate_groups": len(quality["exact_duplicate_bodies"]),
        "near_duplicate_pairs": len(quality["near_duplicate_bodies"]),
    }


def write_outputs(kept: list[dict], summary: dict, dropped: list[dict], numeric_flags: list[dict], quality: dict) -> None:
    dataset = []
    for entry in kept:
        chunk = entry["stage1"]
        record = {
            "id": chunk["id"],
            "category": chunk["category"],
            "subgroup": chunk["subgroup"],
            "title": chunk["title"],
            "url": chunk["url"],
            "rag_text": entry["rag_text"],
        }
        assert tuple(record.keys()) == OUTPUT_KEYS
        dataset.append(record)

    OUTPUT_PATH.write_text(json.dumps(dataset, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    AUDIT_PATH.write_text(
        json.dumps(
            {
                "summary": summary,
                "dropped": dropped,
                "numeric_flags": numeric_flags,
                "quality_checks": quality,
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )


def print_summary(files: list[Path], summary: dict, dropped: list[dict], quality: dict) -> None:
    print(f"Distilled files loaded: {len(files)}")
    print(
        f"Raw cards: {summary['raw_cards']} | Stage 1 chunks: {summary['stage1_chunks']} | "
        f"Distilled: {summary['distilled_items']} | Kept: {summary['kept_chunks']} | "
        f"Dropped: {summary['dropped_chunks']}"
    )
    if dropped:
        print("Dropped chunks:")
        for item in dropped:
            print(f"  - {item['id']} ({item['title']}): {item['drop_reason']}")
    print(
        f"Numeric flags: {summary['numeric_flag_entries']} entries | "
        f"missing(set)={summary['chunks_missing_set']} "
        f"(undoc={summary['chunks_missing_set_undocumented']}) | "
        f"missing(multiset)={summary['chunks_missing_multiset']} "
        f"(undoc={summary['chunks_missing_multiset_undocumented']}) | "
        f"extra(set)={summary['chunks_extra_set']} | "
        f"extra(multiset)={summary['chunks_extra_multiset']} | "
        f"numeric_notes={summary['chunks_with_numeric_notes']}"
    )
    print(
        f"Quality checks: scars={summary['scar_hits']} | meta_leakage={summary['meta_leakage_hits']} | "
        f"tiny_bodies={summary['tiny_body_hits']} | "
        f"exact_dup_groups={summary['exact_duplicate_groups']} | "
        f"near_dup_pairs={summary['near_duplicate_pairs']}"
    )
    for hit in quality["scars"]:
        print(f"  SCAR {hit['id']} [{hit['pattern']}]: {hit['matches']}")
    for hit in quality["meta_leakage"]:
        print(f"  META {hit['id']} [{hit['pattern']}]: {hit['matches']}")
    for group in quality["exact_duplicate_bodies"]:
        ids = [m["id"] for m in group["chunks"]]
        print(f"  EXACT_DUP {ids}")
    for item in quality["tiny_bodies"]:
        print(f"  TINY {item['id']} ({item['body_length']} chars): {item['body']!r}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Merge and verify Stage 2 distilled RAG chunks.")
    parser.add_argument(
        "--cleanup",
        action="store_true",
        help="Delete work/ only when validation and unexplained missing-number checks are clean.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    raw_cards = load_json(RAW_PATH)
    if not isinstance(raw_cards, list):
        print(f"ERROR: {RAW_PATH} is not a JSON array", file=sys.stderr)
        return 1

    stage1_chunks = load_json(STAGE1_PATH)
    if not isinstance(stage1_chunks, list):
        print(f"ERROR: {STAGE1_PATH} is not a JSON array", file=sys.stderr)
        return 1

    files, distilled_by_id, load_errors = load_distilled_items(WORK_DIR)
    schema_errors, kept, dropped, dropped_with_notes = validate_coverage_and_schema(
        stage1_chunks, distilled_by_id
    )
    errors = load_errors + schema_errors
    if errors:
        print("VALIDATION FAILED:", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    numeric_flags = audit_numbers(kept, dropped_with_notes)
    quality = run_quality_checks(kept)
    summary = build_summary(
        len(raw_cards),
        len(stage1_chunks),
        len(distilled_by_id),
        len(kept),
        dropped,
        numeric_flags,
        quality,
    )
    write_outputs(kept, summary, dropped, numeric_flags, quality)
    print_summary(files, summary, dropped, quality)

    if args.cleanup:
        if summary["chunks_missing_multiset_undocumented"] > 0:
            print(
                "CLEANUP BLOCKED: "
                f"{summary['chunks_missing_multiset_undocumented']} chunk(s) have "
                "unexplained missing numeric tokens.",
                file=sys.stderr,
            )
            return 1
        shutil.rmtree(WORK_DIR)
        print(f"Cleanup complete: deleted {WORK_DIR}/")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
