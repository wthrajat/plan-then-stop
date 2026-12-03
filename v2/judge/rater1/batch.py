"""Print no-call gold items for rater 1, batch N of 25 (blinded: items only)."""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from show import render
ids = (HERE / "nocall_ids.txt").read_text().split()
items = {json.loads(l)["id"]: json.loads(l) for l in (HERE.parent / "gold_items.jsonl").read_text().splitlines()}
n = int(sys.argv[1])
for item_id in ids[n * 25:(n + 1) * 25]:
    print(render(items[item_id], 500))
