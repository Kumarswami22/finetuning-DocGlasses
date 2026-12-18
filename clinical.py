import csv
import hashlib
import io
import json
import re
import urllib.request
import zipfile
from pathlib import Path

OUT = Path("runs")
KEYS = "chief_complaint history medications assessment plan".split()
SYSTEM = ("Return only a JSON object with these five string fields: " +
          ", ".join(KEYS) + ". Use only facts in the dialogue. Preserve uncertainty. "
          "Use an empty string for missing information. Put proposed treatments in plan.")


def target(note):
    fields = {key: [] for key in KEYS}
    section = None
    mixed = False
    for line in note.splitlines():
        line = line.strip()
        if not line:
            continue
        if re.fullmatch(r"[A-Z][A-Z /&-]{1,50}:?", line):
            heading = line.rstrip(":")
            section = None
            if heading in ("CHIEF COMPLAINT", "CC"):
                section = "chief_complaint"
            elif "HISTORY" in heading or heading in ("HPI", "REVIEW OF SYSTEMS"):
                section = "history"
            elif "MEDICATION" in heading:
                section = "medications"
            elif heading in ("ASSESSMENT", "IMPRESSION"):
                section = "assessment"
            elif heading in ("PLAN", "INSTRUCTIONS"):
                section = "plan"
            elif heading in ("ASSESSMENT AND PLAN", "ASSESSMENT & PLAN"):
                mixed = True
                section = "combined"
            continue
        if section == "combined":
            for sentence in re.split(r"(?<=[.!?])\s+", line):
                action = re.search(r"treatment:|testing:|education|counseling|referral|\b(will|plan|start|continue|recommend\w*|advised|return|follow.up|prescribed|ordered)\b", sentence, re.I)
                fields["plan" if action else "assessment"].append(sentence)
        elif section:
            fields[section].append(line)
    return {k: " ".join(v) for k, v in fields.items()}, mixed


def score(raw, reference):
    from rouge_score.rouge_scorer import RougeScorer
    try:
        obj = json.loads(raw)
    except (ValueError, RecursionError):
        return False, 0.0
    if not isinstance(obj, dict) or set(obj) != set(KEYS) or any(type(v) != str for v in obj.values()):
        return False, 0.0
    def flatten(note):
        return " ".join(note[k] for k in KEYS)
    result = RougeScorer(["rougeL"]).score(flatten(reference), flatten(obj))
    return True, result["rougeL"].fmeasure


def prepare():
    OUT.mkdir(exist_ok=True)
    path = Path("corpus.zip")
    if not path.exists():
        urllib.request.urlretrieve("https://ndownloader.figshare.com/files/41498793", path)
    if hashlib.sha256(path.read_bytes()).hexdigest() != "ed5f7cf5542fe5bfe1e6021613d40bcd7450ffbff561b5afa9c2289049881612":
        raise ValueError("Unexpected archive checksum")
    seen, dialogues = set(), set()
    with zipfile.ZipFile(path) as archive:
        for split, files in {"train": ["train"], "valid": ["valid"],
                             "test": ["clinicalnlp_taskB_test1", "clinicalnlp_taskC_test2"]}.items():
            rows = []
            for name in files:
                with archive.open("aci-bench-corpus/challenge_data/" + name + ".csv") as f:
                    for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8-sig")):
                        uid, dialogue = r["encounter_id"], r["dialogue"].strip()
                        if uid in seen or dialogue in dialogues or not dialogue:
                            raise ValueError(uid)
                        seen.add(uid)
                        dialogues.add(dialogue)
                        ref, mixed = target(r["note"])
                        rows.append(dict(id=uid, dialogue=dialogue, reference=ref, mixed=mixed))
            if split == "test" and len(rows) < 50:
                raise ValueError("Too few test cases")
            print(split, len(rows), {k: sum(bool(r["reference"][k]) for r in rows) for k in KEYS})
            (OUT / (split + ".json")).write_text(json.dumps(rows, indent=2), encoding="utf8")


if __name__ == "__main__":
    prepare()
