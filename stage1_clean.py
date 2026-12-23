#!/usr/bin/env python3
"""Stage 1 deterministic cleaner and chunker for AoT:R Trello RAG data."""

from __future__ import annotations

import json
import re
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
INPUT_PATH = BASE_DIR / "rag_chunks (3) (1).json"
WORK_DIR = BASE_DIR / "work"
OUTPUT_PATH = WORK_DIR / "stage1_cleaned.json"
BATCH_SIZE = 25
SLUG_MISMATCH_THRESHOLD = 0.70

DROP_CATEGORIES = {
    "Introduction",
    "to be announced",
    "AoT:R Staff Team",
    "Trello Staff",
}

ARTIFACT_RARITIES = {"Rare", "Epic", "Legendary", "Mythical"}
PERK_SPLIT_TITLES = {"Body Perks", "Offense Perks", "Defense Perks", "Support Perks"}
HR_SPLIT_TITLES = {"Mission Info", "Achievements", "Match Modifiers", "Family Skill Tree"}

LINK_OVERRIDES = {
    ("iXxlma3B", "Iz1LdfDB"): "Mission Info",
    ("xJSDXrMi", "Iz1LdfDB"): "Mission Info",
    ("V8tdIBi7", "Iz1LdfDB"): "Mission Info",
    ("rvFZGtdv", "Iz1LdfDB"): "Mission Info",
    ("cdXjnNLH", "Vkbg74nK"): "Deus Ex Machina Blade",
    ("RNqULr6J", "Vkbg74nK"): "Deus Ex Machina Blade",
    ("BwZnvnGg", "5tnHTeiS"): "Female Titan Skill Tree",
}

EXACT_DIVIDERS = {
    "Families": {"Secret (Badge)"},
    "Skill Trees Overview": {
        "Family Exclusive Skills",
        "Titan Skill Trees",
        "Resonance Skill Trees",
    },
    "Prestige Info": {"Memory Types"},
    "Shop Items": {"Progression", "Crates", "Crate rotations"},
    "Exclusive Cosmetics": {
        "Battlepass",
        "Achievements/Badge",
        "Demo Leaderboard",
        "Leaderboard",
        "Leaderboard Set #2",
        "Map Cosmetics",
        "Raid Cosmetics",
    },
}

STANDARD_ARTIFACT_RANGES = {
    "Rare": (
        "4%", "6.5%", "2.5%", "4%", "4.5%", "7%", "2%", "3.5%", "6.5%", "9.5%",
        "2.5%", "4%", "2.5%", "4%", "7", "10", "3%", "5%", "2.5%", "3.5%",
        "0.5", "1", "4%", "6.5%", "3%", "5%", "2.5%", "5%", "2.5%", "5%",
    ),
    "Epic": (
        "6%", "9%", "3.5%", "6%", "6.5%", "9.5%", "3%", "5%", "9%", "12.5%",
        "3.5%", "5.5%", "3.5%", "5.5%", "9.5", "14", "4.5%", "7%", "3%", "4.5%",
        "1", "2", "0.9", "1.5", "6%", "9%", "4.5%", "7%", "4.5%", "7.5%", "4.5%", "7.5%",
    ),
    "Legendary": (
        "8.5%", "12%", "5%", "8.5%", "9%", "12.5%", "4.5%", "7%", "12%", "16%",
        "5%", "7.5%", "5%", "7.5%", "13.5", "19.5", "6.5%", "9.5%", "4%", "6%",
        "1", "2", "1.4", "2.1", "8.5%", "12%", "6.5%", "9.5%", "7%", "10.5%", "7%", "10.5%",
    ),
    "Mythical": (
        "11.5%", "15.5%", "7.5%", "10.5%", "12%", "16%", "6.5%", "9.5%", "15.5%", "20%",
        "7.5%", "10.5%", "7.5%", "10.5%", "19", "26.5", "9%", "12.5%", "5.5%", "8%",
        "1", "2", "2", "3", "11.5%", "15.5%", "9%", "12.5%", "10%", "14%", "10%", "14%",
    ),
}

TRELLO_URL_ID_RE = re.compile(r"https?://trello\.com/c/([A-Za-z0-9]+)(?:/([A-Za-z0-9_-]+))?")
TRELLO_MD_LINK_RE = re.compile(
    r"\[([^\]]*)\]\((https?://trello\.com/c/([A-Za-z0-9]+)(?:/([A-Za-z0-9_-]+))?[^)]*)\)"
)
GENERIC_MD_LINK_RE = re.compile(r"\[([^\]]+)\]\((https?://[^)\s]+)(?:\s+\"[^\"]*\")?\)")
RAW_PREFIX_RE = re.compile(r"^Category: .*\nTopic/Item: .*\nInformation:\n?")
IMAGE_LINE_RE = re.compile(r"^\s*(?:https?://\S+)?\.(?:gif|png|jpg|jpeg|webp)\)?\s*$", re.I)
PLACEHOLDER_LINE_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?\*{0,2}(?:"
    r"image|"
    r"shifting animation|"
    r"end cutscene(?:\s*\([^)]*\))?|"
    r"second phase cutscene|"
    r"tier\s+\d+(?:\s*\([^)]*\))?\s+reward"
    r"):\*{0,2}\s*$",
    re.I,
)
FLAVOR_QUOTE_RE = re.compile(r"^#{1,6}\s*[“\"][^”\"]+[”\"]\s*$")
EMOJI_CODE_RE = re.compile(r"(?<!\w):[a-z][a-z0-9_+-]{1,29}:(?!\w)")
NEEDS_REVISING_RE = re.compile(r"\s*\[needs revising\]\s*", re.I)
ARTIFACT_RANGE_RE = re.compile(
    r"^(#+[^\n]*artifact\s+(?:sub-?)?stats?\s+range:?[^\n]*\n(?:(?!^#+\s|^---|\Z).*\n?)*)",
    re.I | re.M,
)
PERK_RARITY_LINE_RE = re.compile(
    r"^(?:#{1,6}\s*)?\*{0,2}(Mythical|Legendary|Epic|Rare|Common)\*{0,2}\s*$"
)
PERK_FOOTER_NOTE_RE = re.compile(r"(?im)^#{1,6}\s*Note:\s*When a number is formatted as X~Y.*$")
HR_SPLIT_RE = re.compile(r"(?m)^\s*---\s*$")
RARITY_PCT_RE = re.compile(r"\(\d+(?:\.\d+)?%\)")


def extract_card_id(url: str | None) -> str | None:
    if not url:
        return None
    m = TRELLO_URL_ID_RE.match(url.strip())
    return m.group(1) if m else None


def slug_to_title(slug: str) -> str:
    slug = re.sub(r"^\d+-", "", slug)
    return " ".join(part.capitalize() for part in slug.split("-") if part)


def build_card_id_map(cards: list[dict]) -> dict[str, str]:
    id_map: dict[str, str] = {}
    for card in cards:
        meta = card.get("metadata", {})
        cid = extract_card_id(meta.get("url"))
        title = (meta.get("title") or "").strip()
        if cid and title:
            id_map[cid] = title
    return id_map


def normalize_for_match(text: str) -> str:
    text = re.sub(r"^\d+-", "", text.lower())
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode("ascii")
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def resolve_trello_ref(
    source_card_id: str,
    cid: str,
    slug: str | None,
    raw_url: str,
    id_map: dict[str, str],
    unresolved: list[dict],
    overridden: list[dict],
    slug_mismatches: list[dict],
) -> str:
    override = LINK_OVERRIDES.get((source_card_id, cid))
    if override is not None:
        overridden.append(
            {
                "source": source_card_id,
                "target": cid,
                "slug": slug,
                "mapped_title": id_map.get(cid),
                "override_title": override,
            }
        )
        return override
    if cid in id_map:
        title = id_map[cid]
        if slug:
            norm_slug = normalize_for_match(slug)
            norm_title = normalize_for_match(title)
            ratio = SequenceMatcher(None, norm_slug, norm_title).ratio()
            if ratio < SLUG_MISMATCH_THRESHOLD:
                slug_mismatches.append(
                    {
                        "source": source_card_id,
                        "target": cid,
                        "slug": slug,
                        "title": title,
                        "ratio": round(ratio, 3),
                    }
                )
        return title
    clean_url = raw_url.split(" ", 1)[0].strip()
    unresolved.append({"id": cid, "url": clean_url, "slug": slug})
    if slug:
        return slug_to_title(slug)
    return f"[unresolved:{cid}]"


def pad_replacement(text: str, start: int, end: int, replacement: str) -> str:
    if start > 0 and (
        text[start - 1].isalnum()
        or (start >= 3 and text[start - 2 : start] == "**" and text[start - 3].isalnum())
    ):
        replacement = " " + replacement
    if end < len(text):
        nxt = text[end]
        if nxt.isalnum() or nxt in "(&":
            replacement = replacement + " "
        elif text[end : end + 2] == "**" and end + 2 < len(text) and text[end + 2].isalnum():
            replacement = replacement + " "
    return replacement


def resolve_links(
    source_card_id: str,
    text: str,
    id_map: dict[str, str],
    unresolved: list[dict],
    overridden: list[dict],
    slug_mismatches: list[dict],
) -> str:
    def _replace_md(m: re.Match[str]) -> str:
        title = resolve_trello_ref(
            source_card_id,
            m.group(3),
            m.group(4),
            m.group(2),
            id_map,
            unresolved,
            overridden,
            slug_mismatches,
        )
        return pad_replacement(m.string, m.start(), m.end(), title)

    def _replace_bare(m: re.Match[str]) -> str:
        title = resolve_trello_ref(
            source_card_id,
            m.group(1),
            m.group(2),
            m.group(0),
            id_map,
            unresolved,
            overridden,
            slug_mismatches,
        )
        return pad_replacement(m.string, m.start(), m.end(), title)

    text = TRELLO_MD_LINK_RE.sub(_replace_md, text)
    text = TRELLO_URL_ID_RE.sub(_replace_bare, text)
    text = GENERIC_MD_LINK_RE.sub(lambda m: m.group(1).strip(), text)
    return text


def is_empty_stub(body: str) -> bool:
    stripped = body.replace("\u200c", "").strip().lower()
    return stripped == "no additional details provided."


def is_common_family_body(body: str) -> bool:
    norm = re.sub(r"[^a-z0-9\s]", "", body.replace("\u200c", "").lower())
    return " ".join(norm.split()) == "has no buffs or debuffs"


def is_divider_card(category: str, title: str) -> bool:
    if title in EXACT_DIVIDERS.get(category, set()):
        return True
    if category == "Families" and RARITY_PCT_RE.search(title):
        return True
    if category == "Skills" and title.isupper():
        return True
    if category == "Exclusive Cosmetics" and title.startswith("Easter Egg ("):
        return True
    return False


def normalize_list_line(line: str) -> str:
    m = re.match(r"^(\s*)`([>☆+\-])`\s*(.*)$", line)
    if m:
        indent, marker, rest = m.groups()
        if marker in (">", "☆"):
            return f"{indent}- {rest}"
        if marker == "+":
            sep = "" if re.match(r"^\d", rest) else " "
            return f"{indent}- +{sep}{rest}"
        if re.match(r"^\d", rest):
            return f"{indent}- -{rest}"
        return f"{indent}- {rest}"

    m = re.match(r"^(\s*)\+(\d.*)$", line)
    if m:
        return f"{m.group(1)}- +{m.group(2)}"

    m = re.match(r"^(\s*)-(\d+(?:\.\d+)?%.*)$", line)
    if m:
        return f"{m.group(1)}- -{m.group(2)}"

    m = re.match(r"^(\s*)-(?!-|\s)(.*)$", line)
    if m:
        return f"{m.group(1)}- {m.group(2)}"

    m = re.match(r"^(\s*)-\s{2,}(.*)$", line)
    if m:
        return f"{m.group(1)}- {m.group(2)}"

    return line


def collapse_inline_spaces(line: str) -> str:
    m = re.match(r"^(\s*)(.*)$", line)
    indent, content = m.group(1), m.group(2)
    content = re.sub(r" {2,}", " ", content).rstrip()
    return f"{indent}{content}"


def clean_text(text: str, preserve_hr: bool = False) -> str:
    text = text.replace("\u200c", "").replace("\u00a0", " ")
    text = NEEDS_REVISING_RE.sub(" ", text)
    text = EMOJI_CODE_RE.sub("", text)

    cleaned_lines: list[str] = []
    for raw_line in text.splitlines():
        s = raw_line.strip()
        if IMAGE_LINE_RE.match(s) or s in (")", "(") or re.match(r"^#{1,6}$", s):
            continue
        if PLACEHOLDER_LINE_RE.match(s) or FLAVOR_QUOTE_RE.match(s):
            continue
        line = normalize_list_line(raw_line)
        line = collapse_inline_spaces(line)
        cleaned_lines.append(line)

    if not preserve_hr:
        cleaned_lines = trim_and_collapse_hr(cleaned_lines)

    out = "\n".join(cleaned_lines)
    out = re.sub(r"\n{3,}", "\n\n", out)
    return out.strip()


def trim_and_collapse_hr(lines: list[str]) -> list[str]:
    result: list[str] = []
    prev_hr = True
    for line in lines:
        s = line.strip()
        if not s:
            result.append("")
            continue
        if s == "---":
            if not prev_hr:
                result.append("---")
                prev_hr = True
            continue
        result.append(line)
        prev_hr = False
    while result and (not result[-1].strip() or result[-1].strip() == "---"):
        result.pop()
    return result


def dedupe_artifact_substats(
    title: str,
    rarity: str | None,
    body: str,
    warnings: list[str],
) -> tuple[str, bool]:
    if title == "Artifact Trait Possible Rolls" or title in ARTIFACT_RARITIES:
        return body, False
    match = ARTIFACT_RANGE_RE.search(body)
    if not match:
        return body, False

    expected = STANDARD_ARTIFACT_RANGES.get(rarity or "")
    actual = tuple(re.findall(r"\d+(?:\.\d+)?%?", match.group(1)))
    if expected is None or actual != expected:
        warnings.append(
            f"Artifact {title!r} (rarity={rarity!r}) stat block did not match standard range; kept intact."
        )
        return body, False

    pointer = f"Sub-stats: Uses standard {rarity} artifact trait roll ranges (see Artifact Trait Possible Rolls)."
    replaced = body[: match.start()] + pointer + "\n\n" + body[match.end() :]
    return replaced, True


def split_on_hr(title: str, body: str) -> list[tuple[str | None, str]]:
    parts = [clean_text(p) for p in HR_SPLIT_RE.split(body)]
    parts = [p for p in parts if p]
    if "faq" not in title.lower() and len(parts) > 1 and len(parts[0]) < 120:
        parts = [f"{parts[0]}\n\n{parts[1]}", *parts[2:]]
    return [(None, p) for p in parts]


def split_perks(body: str) -> list[tuple[str | None, str]]:
    footer_lines: list[str] = []
    kept_lines: list[str] = []
    for line in body.splitlines():
        if PERK_FOOTER_NOTE_RE.match(line.strip()):
            footer_lines.append(line.strip())
        else:
            kept_lines.append(line)

    sections: list[tuple[str | None, list[str]]] = []
    current_label: str | None = None
    buffer: list[str] = []
    for line in kept_lines:
        m = PERK_RARITY_LINE_RE.match(line.strip())
        if m:
            if buffer:
                sections.append((current_label, buffer))
            current_label = m.group(1)
            buffer = []
        else:
            buffer.append(line)
    if buffer:
        sections.append((current_label, buffer))

    chunks: list[tuple[str | None, str]] = []
    for label, lines in sections:
        text = clean_text("\n".join(lines))
        if label is None and footer_lines:
            note = clean_text("\n".join(footer_lines))
            text = f"{text}\n\n{note}".strip()
        if text:
            chunks.append((label, text))
    return chunks


def format_chunk_text(category: str, title: str, subgroup: str | None, body: str) -> str:
    header = [f"Category: {category}", f"Topic: {title}"]
    if subgroup:
        header.append(f"Group: {subgroup}")
    return "\n".join(header) + "\n" + body


def make_chunk(
    chunk_id: str,
    category: str,
    subgroup: str | None,
    title: str,
    url: str | None,
    body: str,
) -> dict:
    return {
        "id": chunk_id,
        "category": category,
        "subgroup": subgroup,
        "title": title,
        "url": url,
        "text": format_chunk_text(category, title, subgroup, body),
    }


def write_batches(chunks: list[dict], batch_size: int) -> list[tuple[str, int]]:
    for old in WORK_DIR.glob("batch_*.json"):
        old.unlink()
    batches: list[tuple[str, int]] = []
    for start in range(0, len(chunks), batch_size):
        idx = start // batch_size + 1
        batch = chunks[start : start + batch_size]
        name = f"batch_{idx:02d}.json"
        (WORK_DIR / name).write_text(
            json.dumps(batch, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        batches.append((name, len(batch)))
    return batches


def verify_chunks(chunks: list[dict], batches: list[tuple[str, int]]) -> None:
    seen_ids: set[str] = set()
    for c in chunks:
        assert c["id"] not in seen_ids, f"Duplicate chunk id: {c['id']}"
        seen_ids.add(c["id"])
        for field in ("text", "title", "subgroup"):
            val = c[field] or ""
            assert "\u200c" not in val, f"Leftover U+200C in {c['id']} ({field})"
        text = c["text"]
        assert not TRELLO_MD_LINK_RE.search(text), f"Leftover Trello md link in {c['id']}"
        assert "trello.com/c/" not in text, f"Leftover Trello URL in {c['id']}"
        for line in text.splitlines():
            s = line.strip()
            assert not IMAGE_LINE_RE.match(s), f"Leftover image line {s!r} in {c['id']}"
            assert s != ")", f"Leftover ')' line in {c['id']}"
        body_lines = text.splitlines()
        header_len = 3 if c["subgroup"] else 2
        assert "\n".join(body_lines[header_len:]).strip(), f"Empty chunk body in {c['id']}"

    reloaded: list[dict] = []
    for name, expected_count in batches:
        part = json.loads((WORK_DIR / name).read_text(encoding="utf-8"))
        assert len(part) == expected_count, f"Batch count mismatch for {name}"
        reloaded.extend(part)
    assert reloaded == chunks, "Batch concatenation does not match stage1_cleaned.json"


def process_cards(raw_cards: list[dict]) -> tuple[list[dict], dict]:
    id_map = build_card_id_map(raw_cards)
    unresolved: list[dict] = []
    overridden: list[dict] = []
    slug_mismatches: list[dict] = []
    warnings: list[str] = []
    current_subgroup: dict[str, str] = {}

    dropped_by_cat: Counter[str] = Counter()
    dropped_dividers = 0
    dropped_empty_stubs = 0
    artifact_deduped = 0
    split_cards = 0
    common_families: list[str] = []
    common_family_subgroup: str | None = None
    common_family_insert_at: int | None = None
    chunks: list[dict] = []

    for card in raw_cards:
        meta = card.get("metadata", {})
        category = (meta.get("category") or "").strip()
        title = (meta.get("title") or "").strip()
        url = (meta.get("url") or "").strip() or None
        card_id = extract_card_id(url) or "unknown"

        if category in DROP_CATEGORIES:
            dropped_by_cat[category] += 1
            continue

        body = RAW_PREFIX_RE.sub("", card.get("page_content") or "")

        if is_empty_stub(body):
            if is_divider_card(category, title):
                current_subgroup[category] = title
                dropped_dividers += 1
            else:
                dropped_empty_stubs += 1
            continue

        if category == "Artifacts" and title in ARTIFACT_RARITIES:
            current_subgroup[category] = title

        subgroup = current_subgroup.get(category)

        if category == "Families" and is_common_family_body(body):
            if common_family_insert_at is None:
                common_family_insert_at = len(chunks)
                common_family_subgroup = subgroup
            common_families.append(title)
            continue

        body = resolve_links(card_id, body, id_map, unresolved, overridden, slug_mismatches)

        if category == "Artifacts":
            body, did_dedupe = dedupe_artifact_substats(title, subgroup, body, warnings)
            if did_dedupe:
                artifact_deduped += 1

        if title in PERK_SPLIT_TITLES:
            parts = split_perks(body)
            split_cards += 1
        elif title in HR_SPLIT_TITLES or "faq" in title.lower():
            parts = split_on_hr(title, body)
            split_cards += 1
        else:
            parts = [(None, clean_text(body))]

        for idx, (part_subgroup, part_body) in enumerate(parts):
            if not part_body:
                continue
            final_subgroup = part_subgroup if part_subgroup is not None else subgroup
            chunks.append(
                make_chunk(f"{card_id}_{idx}", category, final_subgroup, title, url, part_body)
            )

    if common_families:
        family_body = "Common families have no buffs or debuffs:\n" + "\n".join(
            f"- {name}" for name in common_families
        )
        merged = make_chunk(
            "common_families_0",
            "Families",
            common_family_subgroup,
            "Common Families",
            None,
            family_body,
        )
        insert_at = common_family_insert_at if common_family_insert_at is not None else len(chunks)
        chunks.insert(insert_at, merged)

    stats = {
        "raw_cards": len(raw_cards),
        "dropped_by_category": dict(dropped_by_cat),
        "dropped_dividers": dropped_dividers,
        "dropped_empty_stubs": dropped_empty_stubs,
        "merged_common_families": len(common_families),
        "artifact_stat_blocks_deduped": artifact_deduped,
        "split_cards": split_cards,
        "final_chunks": len(chunks),
        "unresolved_trello_links": unresolved,
        "overridden_links": overridden,
        "slug_mismatches": slug_mismatches,
        "warnings": warnings,
    }
    return chunks, stats


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    raw_cards = json.loads(INPUT_PATH.read_text(encoding="utf-8"))
    chunks, stats = process_cards(raw_cards)
    OUTPUT_PATH.write_text(
        json.dumps(chunks, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    batches = write_batches(chunks, BATCH_SIZE)
    verify_chunks(chunks, batches)

    unique_unresolved = {}
    for entry in stats["unresolved_trello_links"]:
        unique_unresolved[entry["id"]] = entry

    unique_mismatches = {}
    for entry in stats["slug_mismatches"]:
        key = (entry["source"], entry["target"], entry["slug"])
        unique_mismatches[key] = entry

    print(f"Raw cards: {stats['raw_cards']}")
    print(f"Dropped by category ({sum(stats['dropped_by_category'].values())}): {stats['dropped_by_category']}")
    print(f"Dropped dividers: {stats['dropped_dividers']}")
    print(f"Dropped empty stubs: {stats['dropped_empty_stubs']}")
    print(f"Merged common families: {stats['merged_common_families']} -> 1 chunk (common_families_0)")
    print(f"Artifact sub-stat blocks deduped: {stats['artifact_stat_blocks_deduped']}")
    print(f"Split cards: {stats['split_cards']}")
    print(f"Final Stage 1 chunks: {stats['final_chunks']}")
    print(f"Batches ({len(batches)}): {batches}")
    print(f"Overridden Trello links ({len(stats['overridden_links'])}):")
    for entry in stats["overridden_links"]:
        print(
            f"  - {entry['source']} -> {entry['target']} ({entry['slug']}): "
            f"{entry['mapped_title']!r} -> {entry['override_title']!r}"
        )
    print(
        f"Slug/title mismatch warnings (<{SLUG_MISMATCH_THRESHOLD:.2f}, "
        f"{len(unique_mismatches)} unique, {len(stats['slug_mismatches'])} occurrences):"
    )
    for entry in unique_mismatches.values():
        print(
            f"  - WARNING {entry['source']} -> {entry['target']}: "
            f"slug={entry['slug']!r} vs title={entry['title']!r} (ratio={entry['ratio']:.3f})"
        )
    print(
        f"Unresolved Trello link IDs ({len(unique_unresolved)} unique, "
        f"{len(stats['unresolved_trello_links'])} occurrences):"
    )
    for entry in unique_unresolved.values():
        print(f"  - {entry['id']}: {entry['url']}")
    for warning in stats["warnings"]:
        print(f"WARNING: {warning}")
    print("Verification passed: 0 U+200C, 0 stray image/')' lines, 0 Trello markdown links/URLs, 0 empty/dup chunks.")


if __name__ == "__main__":
    main()
