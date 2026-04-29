import os
import json
from collections import Counter

def audit_parsed_data(base_dir):
    chunks_dir = os.path.join(base_dir, "chunks")
    if not os.path.exists(chunks_dir):
        print(f"Error: {chunks_dir} does not exist.")
        return

    stats = {
        "total_chunks": 0,
        "types": Counter(),
        "failures": Counter(),
        "tables": {"total": 0, "empty": 0},
        "formulas": {"total": 0, "latex_fail": 0},
        "garbled_candidates": []
    }

    for filename in os.listdir(chunks_dir):
        if not filename.endswith(".json"):
            continue
        
        stats["total_chunks"] += 1
        filepath = os.path.join(chunks_dir, filename)
        
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                data = json.load(f)
                
            chunk_type = data.get("chunk_type", "unknown")
            stats["types"][chunk_type] += 1
            
            quality = data.get("quality", {})
            flags = quality.get("validation_flags", {})
            
            for flag, status in flags.items():
                if status is False:
                    stats["failures"][flag] += 1
            
            if chunk_type == "table":
                stats["tables"]["total"] += 1
                if flags.get("table_nonempty_ok") is False:
                    stats["tables"]["empty"] += 1
            
            if chunk_type == "formula":
                stats["formulas"]["total"] += 1
                if flags.get("formula_latex_ok") is False:
                    stats["formulas"]["latex_fail"] += 1

            if flags.get("text_printable_ok") is False or flags.get("text_entropy_ok") is False:
                stats["garbled_candidates"].append(filename)

        except Exception as e:
            print(f"Error reading {filename}: {e}")

    return stats

if __name__ == "__main__":
    path = r"C:\HAHAM\GENAI\architectchatbot\chat_architect\data\parsed_v2\nbc2016vol1"
    results = audit_parsed_data(path)
    print(json.dumps(results, indent=2))
