import json
import math
import sys
import time
from clinical import OUT, SYSTEM, score
from unsloth import FastLanguageModel
import torch
from transformers import Trainer, TrainingArguments, DataCollatorForSeq2Seq

BASE = "Qwen/Qwen2.5-1.5B-Instruct"
LIMIT = 4096
GEN = 768
adapter = str(OUT / "adapter")


def prompt(row):
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": row["dialogue"]}]
    return tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)


def encode(row):
    ids = tok.encode(prompt(row), add_special_tokens=False)
    # Preserve both the instructions and the end of the visit.
    cap = LIMIT - GEN
    if len(ids) > cap:
        ids = ids[:cap//2] + ids[-cap//2:]
    return ids


def train():
    samples = []
    for row in json.loads((OUT / "train.json").read_text()):
        ids = encode(row)
        answer = tok.encode(json.dumps(row["reference"], ensure_ascii=False), add_special_tokens=False)
        if len(ids) + len(answer) + 1 > LIMIT:
            print("Skipping long training target", row["id"])
            continue
        answer.append(tok.eos_token_id)
        samples.append(dict(input_ids=ids + answer, labels=[-100]*len(ids) + answer,
                            attention_mask=[1]*(len(ids)+len(answer))))
    tok.padding_side = "right"
    bf = torch.cuda.is_bf16_supported()
    epochs, accumulation = 3, 4
    updates = epochs * math.ceil(len(samples) / accumulation)
    args = TrainingArguments(output_dir="runs/checkpoints", learning_rate=2e-4,
        num_train_epochs=epochs, per_device_train_batch_size=1, gradient_accumulation_steps=accumulation,
        warmup_steps=math.ceil(0.05 * updates), optim="adamw_8bit", fp16=not bf, bf16=bf,
        logging_steps=1, save_strategy="no", report_to="none", seed=42)
    trainer = Trainer(model=model, args=args, train_dataset=samples,
                      data_collator=DataCollatorForSeq2Seq(tok, pad_to_multiple_of=8))
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    trainer.train()
    torch.cuda.synchronize()
    stats = dict(seconds=time.perf_counter()-start, gpu=torch.cuda.get_device_name(),
                 peak_allocated_GiB=torch.cuda.max_memory_allocated()/2**30, samples=len(samples))
    print(stats)
    (OUT / "training.json").write_text(json.dumps(stats))
    model.save_pretrained(adapter)
    tok.save_pretrained(adapter)


def evaluate(name):
    FastLanguageModel.for_inference(model)
    model.eval()
    rows = json.loads((OUT / "test.json").read_text())
    results = []
    with (OUT / (name + ".jsonl")).open("w", encoding="utf8") as file:
        for row in rows:
            ids = torch.tensor([encode(row)], device="cuda")
            with torch.inference_mode():
                output = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids),
                    max_new_tokens=GEN, do_sample=False, num_beams=1, use_cache=True)
            raw = tok.decode(output[0, ids.shape[1]:], skip_special_tokens=True)
            valid, rouge = score(raw, row["reference"])
            results.append((valid, rouge))
            print(json.dumps(dict(**row, output=raw, valid=valid, rougeL=rouge)), file=file, flush=True)
            print(name, len(results), valid, round(rouge, 3), flush=True)
    metrics = dict(n=len(rows), valid_fraction=sum(x for x,y in results)/len(rows),
                   rougeL=sum(y for x,y in results)/len(rows))
    (OUT / (name + "_metrics.json")).write_text(json.dumps(metrics))
    print(metrics)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode not in ("base", "train", "tuned", "export"):
        raise ValueError(mode)
    model, tok = FastLanguageModel.from_pretrained(
        model_name=adapter if mode in ("tuned", "export") else BASE,
        max_seq_length=LIMIT, load_in_4bit=mode != "export", dtype=None)
    if mode == "train":
        model = FastLanguageModel.get_peft_model(model, r=16, lora_alpha=32,
            target_modules=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"],
            lora_dropout=0, bias="none", use_gradient_checkpointing="unsloth", random_state=42)
        train()
    elif mode == "export":
        model.save_pretrained_merged("runs/merged", tok, save_method="merged_16bit")
        model.save_pretrained_gguf("runs/gguf", tok, quantization_method="q4_k_m")
    else:
        evaluate(mode)
