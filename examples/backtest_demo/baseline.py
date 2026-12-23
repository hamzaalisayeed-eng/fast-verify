"""The slow way: one process, one loop, no cache."""
import json
import sys

import cases
import slow

if __name__ == "__main__":
    rows = [{"params": p, "result": slow.evaluate(p)} for p in cases.grid()]
    with open(sys.argv[1], "w", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
