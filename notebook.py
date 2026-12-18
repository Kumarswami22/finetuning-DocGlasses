import json
from pathlib import Path

cells = []
def code(source):
    cells.append(dict(cell_type="code", metadata={}, execution_count=None, outputs=[], source=source.splitlines(True)))

code("%pip install -q unsloth rouge-score==0.1.2")
for name in ("clinical.py", "run.py"):
    code("%%writefile " + name + "\n" + Path(name).read_text())
code("""import subprocess, sys
def run(*args):
    log = args[-1] + ".log"
    with open(log, "w", encoding="utf8") as out, subprocess.Popen(
        [sys.executable, "-u", *args], stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, text=True, errors="replace"
    ) as process:
        for line in process.stdout:
            print(line, end="", flush=True)
            out.write(line)
    if process.returncode:
        from pathlib import Path
        tail = Path(log).read_text(encoding="utf8")[-3000:]
        raise RuntimeError(f"See {log} for full output.\\n{tail}")
run('clinical.py')
!pip freeze > runs/environment.txt""")
for mode in ("base", "train", "tuned"):
    code(f"run('run.py', '{mode}')")
code("from google.colab import files\n!zip -qr evidence.zip runs/adapter runs/*.json runs/*.jsonl runs/environment.txt\nfiles.download('evidence.zip')")
code("run('run.py', 'export')")
code("from pathlib import Path\nfor path in Path('runs').rglob('*.gguf'):\n    if 'q4_k_m' in path.name.lower():\n        files.download(str(path))")
Path("clinical.ipynb").write_text(json.dumps(dict(nbformat=4, nbformat_minor=4,
    metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3")), cells=cells), indent=1))
