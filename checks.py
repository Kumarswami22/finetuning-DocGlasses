import json
from clinical import OUT, KEYS, score, target

ref, mixed = target("CHIEF COMPLAINT\nCough\nASSESSMENT AND PLAN\nPossible cold. We will monitor.")
assert mixed and ref["assessment"] == "Possible cold." and ref["plan"] == "We will monitor."
assert score(json.dumps(ref), ref) == (True, 1.0)
for invalid in ("{}", "bad", "[]", json.dumps(dict(ref, plan=None)), json.dumps(dict(ref, extra=""))):
    assert score(invalid, ref) == (False, 0.0)
rows = []
for split in ("train", "valid", "test"):
    group = json.loads((OUT / (split + ".json")).read_text())
    assert split != "test" or len(group) >= 50
    rows.extend(group)
assert all(list(r["reference"]) == KEYS and any(r["reference"].values()) for r in rows)
assert len(set(r["id"] for r in rows)) == len(rows)
print("Checks passed", len(rows))
