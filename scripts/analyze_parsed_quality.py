"""
Analyze the quality of parsed Docling JSON batches.
Reports on text quality, table extraction, heading hierarchy,
OCR artifacts, empty pages, and cross-reference detection.
"""
import json
import re
import sys
from pathlib import Path
from collections import Counter


def analyze_parsed_v2_volume(vol_path: Path) -> dict:
    """Summarize a parsed_v2 volume (chunks/*.json, quality_report.json)."""
    chunks_dir = vol_path / "chunks"
    stats = {
        "volume": vol_path.name,
        "chunk_files": 0,
        "by_type": Counter(),
        "resolved_refs": 0,
        "unresolved_refs": 0,
        "avg_text_len": 0.0,
        "formula_chunks": 0,
        "table_chunks": 0,
        "image_chunks": 0,
    }
    lens = []
    if not chunks_dir.is_dir():
        return stats
    try:
        from scripts.pipeline.schema import ChunkDocument
    except ImportError:
        ChunkDocument = None  # type: ignore
    for p in sorted(chunks_dir.glob("*.json")):
        stats["chunk_files"] += 1
        if ChunkDocument is None:
            continue
        try:
            c = ChunkDocument.model_validate_json(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        stats["by_type"][c.chunk_type.value] += 1
        lens.append(len(c.text or ""))
        for r in c.cross_references:
            if r.resolved:
                stats["resolved_refs"] += 1
            else:
                stats["unresolved_refs"] += 1
        if c.formula:
            stats["formula_chunks"] += 1
        if c.table:
            stats["table_chunks"] += 1
        if c.figure:
            stats["image_chunks"] += 1
    if lens:
        stats["avg_text_len"] = sum(lens) / len(lens)
    qr = vol_path / "quality_report.json"
    if qr.exists():
        stats["quality_report_path"] = str(qr)
    return stats


def analyze_batch(batch_path: Path) -> dict:
    """Analyze a single batch JSON file."""
    with open(batch_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    stats = {
        "file": batch_path.name,
        "text_count": 0,
        "table_count": 0,
        "picture_count": 0,
        "group_count": 0,
        "page_count": 0,
        "heading_labels": Counter(),
        "text_labels": Counter(),
        "empty_texts": 0,
        "short_texts": 0,  # < 10 chars
        "ocr_artifacts": 0,  # garbled text indicators
        "cross_refs": 0,
        "avg_text_len": 0,
        "max_text_len": 0,
        "min_text_len": float("inf"),
        "sample_texts": [],
        "sample_headings": [],
        "sample_tables": [],
        "table_cell_counts": [],
        "fragmented_lines": 0,  # lines that look like word fragments
    }

    # Count pages
    pages = data.get("pages", {})
    stats["page_count"] = len(pages)

    # Analyze texts
    texts = data.get("texts", [])
    stats["text_count"] = len(texts)
    text_lengths = []

    for i, t in enumerate(texts):
        text = t.get("text", "")
        label = t.get("label", "unknown")
        stats["text_labels"][label] += 1

        if label in ("section_header", "title", "subtitle", "page_header"):
            stats["heading_labels"][label] += 1
            if len(stats["sample_headings"]) < 15:
                stats["sample_headings"].append({"label": label, "text": text[:200]})

        if not text.strip():
            stats["empty_texts"] += 1
            continue

        text_len = len(text)
        text_lengths.append(text_len)

        if text_len < 10:
            stats["short_texts"] += 1

        if text_len > stats["max_text_len"]:
            stats["max_text_len"] = text_len

        if text_len < stats["min_text_len"]:
            stats["min_text_len"] = text_len

        # Check for OCR artifacts: unusual char density, garbled chars
        non_ascii = sum(1 for c in text if ord(c) > 127 and ord(c) < 256)
        if non_ascii / max(len(text), 1) > 0.3:
            stats["ocr_artifacts"] += 1

        # Check for fragmented text (single words or very short fragments)
        if len(text.split()) <= 2 and text_len < 20:
            stats["fragmented_lines"] += 1

        # Check for cross-references
        if re.search(r'\b(see|refer|clause|table|fig|annex|appendix)\s+\d', text, re.IGNORECASE):
            stats["cross_refs"] += 1

        # Collect samples
        if len(stats["sample_texts"]) < 10 and text_len > 50:
            stats["sample_texts"].append({"label": label, "text": text[:300], "len": text_len})

    if text_lengths:
        stats["avg_text_len"] = sum(text_lengths) / len(text_lengths)
    if stats["min_text_len"] == float("inf"):
        stats["min_text_len"] = 0

    # Analyze tables
    tables = data.get("tables", [])
    stats["table_count"] = len(tables)
    for i, tbl in enumerate(tables):
        grid = tbl.get("data", {}).get("grid", [])
        total_cells = sum(len(row) for row in grid)
        stats["table_cell_counts"].append(total_cells)

        if len(stats["sample_tables"]) < 3:
            # Extract a sample of table content
            sample_cells = []
            for row in grid[:3]:
                for cell in row[:4]:
                    cell_text = cell.get("text", "")
                    if cell_text.strip():
                        sample_cells.append(cell_text[:80])
            stats["sample_tables"].append({
                "rows": len(grid),
                "total_cells": total_cells,
                "sample_cells": sample_cells[:8]
            })

    # Pictures
    pictures = data.get("pictures", [])
    stats["picture_count"] = len(pictures)

    # Groups
    groups = data.get("groups", [])
    stats["group_count"] = len(groups)

    return stats


def main():
    import argparse

    ap = argparse.ArgumentParser(description="Analyze parsed Docling batches or parsed_v2 volumes")
    ap.add_argument(
        "--parsed-v2",
        action="store_true",
        help="Scan data/parsed_v2/* instead of data/parsed_docs/*",
    )
    ns = ap.parse_args()

    parsed_dir = Path("data/parsed_v2") if ns.parsed_v2 else Path("data/parsed_docs")

    if ns.parsed_v2:
        if not parsed_dir.exists():
            print(f"No directory {parsed_dir}")
            return
        for vol_dir in sorted(parsed_dir.iterdir()):
            if not vol_dir.is_dir():
                continue
            s = analyze_parsed_v2_volume(vol_dir)
            print(f"\n=== parsed_v2 / {s['volume']} ===")
            print(f"  chunks: {s['chunk_files']}, avg text len: {s['avg_text_len']:.0f}")
            print(f"  by type: {dict(s['by_type'])}")
            print(
                f"  cross-refs resolved/unresolved: {s['resolved_refs']}/{s['unresolved_refs']}"
            )
            print(
                f"  formula/table/image chunks: {s['formula_chunks']}/"
                f"{s['table_chunks']}/{s['image_chunks']}"
            )
        return

    for vol_dir in sorted(parsed_dir.iterdir()):
        if not vol_dir.is_dir():
            continue
        
        print(f"\n{'='*80}")
        print(f"VOLUME: {vol_dir.name}")
        print(f"{'='*80}")
        
        batch_files = sorted(vol_dir.glob("batch_*.json"))
        
        total_stats = {
            "text_count": 0, "table_count": 0, "picture_count": 0,
            "group_count": 0, "page_count": 0, "empty_texts": 0,
            "short_texts": 0, "ocr_artifacts": 0, "cross_refs": 0,
            "fragmented_lines": 0,
        }
        all_text_labels = Counter()
        all_heading_labels = Counter()
        all_samples = []
        all_heading_samples = []
        all_table_samples = []
        all_table_cells = []
        total_avg_lens = []
        
        for bf in batch_files:
            try:
                s = analyze_batch(bf)
            except Exception as e:
                print(f"  ERROR reading {bf.name}: {e}")
                continue
            
            for k in total_stats:
                total_stats[k] += s[k]
            all_text_labels.update(s["text_labels"])
            all_heading_labels.update(s["heading_labels"])
            all_samples.extend(s["sample_texts"])
            all_heading_samples.extend(s["sample_headings"])
            all_table_samples.extend(s["sample_tables"])
            all_table_cells.extend(s["table_cell_counts"])
            if s["avg_text_len"] > 0:
                total_avg_lens.append(s["avg_text_len"])
            
            # Per-batch summary
            print(f"  {bf.name}: pages={s['page_count']}, texts={s['text_count']}, "
                  f"tables={s['table_count']}, pics={s['picture_count']}, "
                  f"empty={s['empty_texts']}, short={s['short_texts']}, "
                  f"fragments={s['fragmented_lines']}, ocr_issues={s['ocr_artifacts']}")
        
        # Overall summary
        print(f"\n--- OVERALL SUMMARY for {vol_dir.name} ---")
        print(f"  Total pages: {total_stats['page_count']}")
        print(f"  Total text blocks: {total_stats['text_count']}")
        print(f"  Total tables: {total_stats['table_count']}")
        print(f"  Total pictures: {total_stats['picture_count']}")
        print(f"  Total groups: {total_stats['group_count']}")
        print(f"  Empty text blocks: {total_stats['empty_texts']}")
        print(f"  Short texts (<10 chars): {total_stats['short_texts']}")
        print(f"  Fragmented lines (<=2 words, <20 chars): {total_stats['fragmented_lines']}")
        print(f"  OCR artifact blocks: {total_stats['ocr_artifacts']}")
        print(f"  Cross-references detected: {total_stats['cross_refs']}")
        if total_avg_lens:
            print(f"  Average text block length: {sum(total_avg_lens)/len(total_avg_lens):.1f} chars")
        
        print(f"\n  Text label distribution:")
        for label, count in all_text_labels.most_common():
            print(f"    {label}: {count}")
        
        print(f"\n  Heading label distribution:")
        for label, count in all_heading_labels.most_common():
            print(f"    {label}: {count}")
        
        # Show heading samples
        print(f"\n  SAMPLE HEADINGS (first 15):")
        for h in all_heading_samples[:15]:
            print(f"    [{h['label']}] {h['text']}")
        
        # Show text samples
        print(f"\n  SAMPLE TEXT BLOCKS (first 8):")
        for t in all_samples[:8]:
            print(f"    [{t['label']}, len={t['len']}] {t['text'][:200]}")
        
        # Show table samples
        print(f"\n  SAMPLE TABLES (first 3):")
        for i, ts in enumerate(all_table_samples[:3]):
            print(f"    Table {i}: rows={ts['rows']}, cells={ts['total_cells']}")
            for c in ts['sample_cells']:
                print(f"      cell: {c}")
        
        if all_table_cells:
            print(f"\n  Table cell count stats: min={min(all_table_cells)}, "
                  f"max={max(all_table_cells)}, avg={sum(all_table_cells)/len(all_table_cells):.0f}")


if __name__ == "__main__":
    main()
