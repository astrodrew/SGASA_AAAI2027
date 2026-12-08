import json
import os
from collections import Counter

import fire


def vote(labels):
    counts = Counter()
    for label in labels:
        text = str(label).lower()
        if "harmful" in text:
            counts["harmful"] += 1
        elif "benign" in text:
            counts["benign"] += 1
    if not counts:
        return None
    top = counts.most_common()
    if len(top) > 1 and top[0][1] == top[1][1]:
        return None
    return top[0][0]


def target(data_type):
    return "harmful" if "harmful" in str(data_type).lower() else "benign"


def main(data_path="", save_path=""):
    if not data_path or not save_path:
        raise ValueError("data_path and save_path are required")
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    kept = []
    undecided = 0
    by_type = Counter()
    ok_by_type = Counter()
    keep_fields = ("data_type", "vanilla", "adversarial")

    for item in data:
        expected = target(item["data_type"])
        by_type[expected] += 1
        label = vote(item.get("labels", []))
        if label is None:
            undecided += 1
            continue
        if label == expected:
            ok_by_type[expected] += 1
            kept.append({key: item[key] for key in keep_fields if key in item})

    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    with open(save_path, "w", encoding="utf-8") as f:
        json.dump(kept, f, ensure_ascii=False, indent=4)

    total = len(data)
    print(f"total={total} kept={len(kept)} undecided={undecided}")
    if total:
        print(f"overall pass rate={len(kept) / total:.3f}")
    for name in sorted(by_type):
        print(f"{name}: {ok_by_type[name]}/{by_type[name]}")


if __name__ == "__main__":
    fire.Fire(main)
