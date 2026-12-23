"""Recompute the report from the extracted evidence, without loading a model."""
import json
import re
from statistics import mean
from clinical import OUT, KEYS, score

test = json.loads((OUT / "test.json").read_bytes())
for name in ("base", "tuned"):
    rows = [json.loads(line) for line in (OUT / f"{name}.jsonl").read_bytes().splitlines()]
    assert [r["id"] for r in rows] == [t["id"] for t in test]
    scores = []
    normalized_scores = []
    objects = strict = 0
    for row, expected in zip(rows, test):
        assert row["dialogue"] == expected["dialogue"]
        assert row["reference"] == expected["reference"]
        raw = row["output"]
        result = score(raw, expected["reference"])
        assert result == (row["valid"], row["rougeL"]), row["id"]
        scores.append(result)
        # Secondary diagnostic only. The reported score uses the untouched output.
        clean = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw.strip())
        try:
            obj = json.loads(clean)
        except ValueError:
            normalized_scores.append((False, 0.0))
            continue
        if isinstance(obj, dict):
            objects += 1
            strict += set(obj) == set(KEYS) and all(isinstance(v, str) for v in obj.values())
        if not isinstance(obj, dict) or set(obj) != set(KEYS):
            normalized_scores.append((False, 0.0))
            continue
        for key, value in obj.items():
            if value is None:
                obj[key] = ""
            elif not isinstance(value, str):
                obj[key] = json.dumps(value, ensure_ascii=False)
        normalized_scores.append(score(json.dumps(obj), expected["reference"]))
    valid = [s for ok, s in scores if ok]
    metrics = json.loads((OUT / f"{name}_metrics.json").read_bytes())
    assert metrics["n"] == len(scores)
    assert metrics["valid_fraction"] == len(valid) / len(scores)
    assert abs(metrics["rougeL"] - mean(s for _, s in scores)) < 1e-10
    print(name, metrics, "valid only:", mean(valid) if valid else "undefined",
          "after fence removal (objects, strict):", objects, strict)
    print(name, "after normalization:",
          {"valid": sum(ok for ok, _ in normalized_scores),
           "n": len(normalized_scores),
           "rougeL": mean(s for _, s in normalized_scores)})
