import json
import urllib.request
from clinical import SYSTEM, OUT

dialogue = "Doctor: What brings you in? Patient: Headache for three days. Doctor: Rest and stay hydrated."
payload = dict(model="docglasses", stream=False, options={"temperature": 0, "num_ctx": 4096},
               messages=[dict(role="system", content=SYSTEM), dict(role="user", content=dialogue)])
req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(payload).encode(),
                             {"Content-Type": "application/json"})
with urllib.request.urlopen(req, timeout=300) as response:
    result = dict(request=payload, response=json.load(response))
OUT.mkdir(exist_ok=True)
(OUT / "demo.json").write_text(json.dumps(result, indent=2))
print(result["response"]["message"]["content"])
