#!/usr/bin/env python3
"""对 extras 切出的 151 条单次喵叫提取与 v3 完全一致的 95 维特征。
产物：training/extras_v3_features.json
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import exp_v2_extract as E  # noqa: E402

SEG_DIR = ROOT.parent / "dataset" / "catmeows_extra" / "segments"
META = ROOT / "extras_segments.json"
OUT = ROOT / "extras_v3_features.json"


def main():
    meta = json.loads(META.read_text(encoding="utf-8"))
    rows = []
    for m in meta:
        vec = E.extract(SEG_DIR / m["source"])
        rows.append({
            "source": m["source"],
            "seq_file": m["seq_file"],
            "seg_index": m["seg_index"],
            "cat_id": m["cat_id"],
            "label": m["label"],
            "onset": m["onset"],
            "offset": m["offset"],
            "dur": m["dur"],
            "vector": vec,
            "ok": True,
        })
        print(f"{len(rows):3d} {m['source']} dim={len(vec)}", flush=True)
    OUT.write_text(json.dumps({"featureCount": len(rows[0]["vector"]), "rows": rows}, ensure_ascii=False), encoding="utf-8")
    print("WROTE", OUT, len(rows), "rows, dim", len(rows[0]["vector"]))


if __name__ == "__main__":
    main()
