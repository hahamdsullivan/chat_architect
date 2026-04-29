"""
Quality verification script for parsed Docling JSON batches.
Detects garbled text, validates table cells, and checks heading consistency.
"""

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Optional


GARBLED_PATTERN = re.compile(
    r"/G[0-9A-F]{2,4}|[\\][0-9]{2,6}|[\x00-\x08\x0b\x0c\x0e-\x1f]"
)
GLYPH_PATTERN = re.compile(r"G\d{2,}")
CJK_PATTERN = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


def check_garbled_text(text: str) -> tuple[bool, list[str]]:
    issues = []
    is_garbled = False

    if CJK_PATTERN.search(text):
        issues.append("cjk_or_fullwidth_chars")
        is_garbled = True

    printable_ratio = sum(1 for c in text if c.isprintable()) / max(len(text), 1)
    if printable_ratio < 0.3 and len(text.strip()) > 5:
        issues.append(f"low_printable_ratio({printable_ratio:.2f})")
        is_garbled = True

    return is_garbled, issues


def validate_table_cell(text: str) -> tuple[bool, str]:
    if not text.strip():
        return False, "empty"

    if text.strip() in ("...", "—", "++", "?", "??", "???", "-", "=", "--", "|", "||"):
        return True, "table_separator"

    greek = "\u0370-\u03ff\u1f00-\u1fff"
    technical = "\u00b0\u00bd\u00b2\u00b3\u00bc\u00be\u221a\u2191\u2193\u2248\u2260\u2264\u2265\u00f7\u00d7\u00b1\u221e\u03b1-\u03c9\u0391-\u03a9\u2150-\u218b\u2460-\u24ff\u2776-\u2793"
    superscripts = "\u00b9\u00b2\u00b3\u00b9\u2070-\u2079\u207a-\u207f"
    is_valid = bool(
        re.search(rf"[a-zA-Z0-9{greek}{technical}{superscripts}()\-+/\s]", text)
    )

    if not is_valid:
        return False, "no_alphanumeric"

    return True, "ok"


def check_heading_consistency(text: str) -> tuple[bool, str]:
    if not text.strip():
        return False, "empty_heading"

    if len(text.strip()) < 2:
        return False, "too_short"

    if check_garbled_text(text)[0]:
        return False, "garbled_text"

    return True, "ok"


def verify_v2_chunk(chunk_path: Path, verbose: bool = False) -> dict:
    """Validate a single parsed_v2 ChunkDocument JSON."""
    try:
        from scripts.pipeline.schema import ChunkDocument
    except ImportError as e:
        return {
            "file": chunk_path.name,
            "overall_quality": "FAIL",
            "quality_issues": [str(e)],
        }
    results = {
        "file": chunk_path.name,
        "pages": 0,
        "texts": 0,
        "tables": 0,
        "garbled_blocks": [],
        "garbled_count": 0,
        "empty_tables": 0,
        "invalid_table_cells": [],
        "empty_headings": [],
        "garbled_headings": [],
        "overall_quality": "PASS",
        "quality_issues": [],
    }
    try:
        c = ChunkDocument.model_validate_json(chunk_path.read_text(encoding="utf-8"))
    except Exception as e:
        results["overall_quality"] = "FAIL"
        results["quality_issues"].append(f"schema: {e}")
        return results

    results["texts"] = 1
    results["pages"] = int(c.location.page_number or 0)
    is_garbled, issues = check_garbled_text(c.text or "")
    if is_garbled:
        results["garbled_count"] = 1
        results["garbled_blocks"].append({"label": c.chunk_type.value, "text": c.text[:100], "issues": issues})
        results["overall_quality"] = "FAIL"
        results["quality_issues"].append("garbled chunk text")
    if c.table and not (c.table.markdown or "").strip():
        results["empty_tables"] = 1
        results["quality_issues"].append("empty table markdown")
    return results


def verify_batch(batch_path: Path, verbose: bool = False) -> dict:
    with open(batch_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    results = {
        "file": batch_path.name,
        "pages": len(data.get("pages", {})),
        "texts": 0,
        "tables": 0,
        "garbled_blocks": [],
        "garbled_count": 0,
        "empty_tables": 0,
        "invalid_table_cells": [],
        "empty_headings": [],
        "garbled_headings": [],
        "overall_quality": "PASS",
        "quality_issues": [],
    }

    for text_block in data.get("texts", []):
        results["texts"] += 1
        text = text_block.get("text", "")
        label = text_block.get("label", "unknown")

        is_garbled, issues = check_garbled_text(text)
        if is_garbled:
            results["garbled_count"] += 1
            results["garbled_blocks"].append(
                {
                    "label": label,
                    "text": text[:100],
                    "issues": issues,
                }
            )

        if label in ("section_header", "title", "subtitle") and text.strip():
            is_valid, status = check_heading_consistency(text)
            if not is_valid:
                if "garbled" in status:
                    results["garbled_headings"].append(text[:80])
                elif "empty" in status or "short" in status:
                    results["empty_headings"].append(
                        text[:80] if text.strip() else "(empty)"
                    )

    for table in data.get("tables", []):
        results["tables"] += 1
        grid = table.get("data", {}).get("grid", [])

        if not grid:
            results["empty_tables"] += 1
            continue

        for row_idx, row in enumerate(grid):
            for cell_idx, cell in enumerate(row):
                cell_text = cell.get("text", "")
                is_valid, status = validate_table_cell(cell_text)
                if not is_valid and cell_text.strip():
                    results["invalid_table_cells"].append(
                        {
                            "table": results["tables"],
                            "cell": f"({row_idx},{cell_idx})",
                            "text": cell_text[:50],
                            "reason": status,
                        }
                    )

    if results["garbled_count"] > 0:
        results["overall_quality"] = "FAIL"
        results["quality_issues"].append(
            f"{results['garbled_count']} garbled text blocks"
        )

    if results["empty_tables"] > 0:
        results["quality_issues"].append(f"{results['empty_tables']} empty tables")

    if len(results["invalid_table_cells"]) > 5:
        results["overall_quality"] = "FAIL"
        results["quality_issues"].append(
            f"{len(results['invalid_table_cells'])} invalid table cells"
        )

    if results["garbled_headings"]:
        results["overall_quality"] = "FAIL"
        results["quality_issues"].append(
            f"{len(results['garbled_headings'])} garbled headings"
        )

    return results


def safe_print(text: str) -> None:
    try:
        print(text)
    except UnicodeEncodeError:
        print(text.encode("ascii", errors="replace").decode("ascii"))


def print_report(results: dict, verbose: bool = False) -> None:
    print(f"\n{'=' * 60}")
    print(f"FILE: {results['file']}")
    print(f"{'=' * 60}")
    print(
        f"Pages: {results['pages']}, Texts: {results['texts']}, Tables: {results['tables']}"
    )
    print(f"QUALITY: {results['overall_quality']}")

    if results["quality_issues"]:
        print(f"Issues: {', '.join(results['quality_issues'])}")
    else:
        print("No quality issues detected.")

    if verbose:
        if results["garbled_blocks"]:
            print(f"\n--- Garbled Text Blocks ({len(results['garbled_blocks'])}) ---")
            for i, block in enumerate(results["garbled_blocks"][:5], 1):
                safe_print(f"  [{i}] [{block['label']}] {block['text']}")
                print(f"       Issues: {block['issues']}")

        if results["garbled_headings"]:
            print(f"\n--- Garbled Headings ({len(results['garbled_headings'])}) ---")
            for h in results["garbled_headings"][:5]:
                safe_print(f"  - {h}")

        if results["empty_headings"]:
            print(f"\n--- Empty/Short Headings ({len(results['empty_headings'])}) ---")
            for h in results["empty_headings"][:5]:
                safe_print(f"  - '{h}'")

        if results["invalid_table_cells"]:
            print(
                f"\n--- Invalid Table Cells ({len(results['invalid_table_cells'])}) ---"
            )
            for c in results["invalid_table_cells"][:5]:
                safe_print(
                    f"  Table {c['table']}, Cell {c['cell']}: '{c['text']}' ({c['reason']})"
                )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Verify parsing quality of Docling JSON batches."
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Batch JSON files to verify. If omitted, scans data/parsed_docs.",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show detailed issue reports.",
    )
    parser.add_argument(
        "--format",
        choices=["v1", "v2"],
        default="v1",
        help="v1: Docling batch JSON. v2: parsed_v2 chunk JSON files.",
    )
    args = parser.parse_args()

    batch_files = []
    if args.files:
        batch_files = [Path(f) for f in args.files]
    else:
        if args.format == "v2":
            parsed_dir = Path("data/parsed_v2")
            if parsed_dir.exists():
                for vol_dir in parsed_dir.iterdir():
                    cd = vol_dir / "chunks"
                    if cd.is_dir():
                        batch_files.extend(sorted(cd.glob("*.json"))[:500])
        else:
            parsed_dir = Path("data/parsed_docs")
            if parsed_dir.exists():
                for vol_dir in parsed_dir.iterdir():
                    if vol_dir.is_dir():
                        batch_files.extend(sorted(vol_dir.glob("batch_*.json")))

    if not batch_files:
        print("No batch files found.", file=sys.stderr)
        sys.exit(1)

    total_fail = 0
    total_pass = 0

    for bf in batch_files:
        try:
            if args.format == "v2":
                results = verify_v2_chunk(bf, verbose=args.verbose)
            else:
                results = verify_batch(bf, verbose=args.verbose)
            print_report(results, verbose=args.verbose)
            if results["overall_quality"] == "FAIL":
                total_fail += 1
            else:
                total_pass += 1
        except Exception as e:
            print(f"ERROR processing {bf.name}: {e}", file=sys.stderr)

    print(f"\n{'=' * 60}")
    print(
        f"SUMMARY: {total_pass} passed, {total_fail} failed out of {len(batch_files)} files"
    )

    if total_fail > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
