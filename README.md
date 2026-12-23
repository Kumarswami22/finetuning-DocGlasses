# DocGlasses clinical note experiment

Research exercise using simulated encounters only. Do not enter patient information or use outputs for care.

## Run

[Open the notebook in Colab](https://colab.research.google.com/github/Kumarswami22/finetuning-DocGlasses/blob/main/clinical.ipynb) or upload it manually. The recorded run used Unsloth 2026.12.10, Transformers 5.18.0, PyTorch 2.14.1+cu130, PEFT 0.22.0 and bitsandbytes 0.51.0.

In Colab, choose a T4 GPU and run the cells in order. The notebook embeds the source and downloads the corpus directly. After editing the scripts, regenerate it with python notebook.py. Save evidence.zip before export and download the Q4_K_M file before disconnecting. Colab storage is temporary. Dependencies are initially unpinned except rouge-score. Keep runs/environment.txt from the successful runtime.

For local CPU checks use Python 3.10 or later.

    python -m pip install rouge-score==0.1.2
    python clinical.py
    python checks.py

On a Linux CUDA machine install unsloth too and run these after preparation.

    python run.py base
    python run.py train
    python run.py tuned
    python run.py export

Each command runs separately to free GPU memory. A repeat evaluation overwrites that model's outputs.

## Data and limitations

[Yim et al., ACI-Bench](https://doi.org/10.1038/s41597-023-02487-3) provides [the corpus](https://figshare.com/articles/dataset/aci-bench-corpus_zip/22494601). The script verifies the archive SHA-256 and rejects duplicate IDs and exact dialogue matches. Official train has 67 visits, valid has 20 reserved for development, and test1 plus test2 have 80 held-out visits. Test3 is unused.

References are approximate. CC maps to chief complaint, history and review of systems to history, explicit medication sections to medications, impression to assessment, and instructions to plan. Other headings such as exam and results are omitted. Missing sections become empty strings. Only 28 test references have medication text. For 31 combined test sections, action keywords select plan sentences and the rest become assessment. This can misclassify sentences. Check claims against the dialogue itself.

## Experiment

Qwen/Qwen2.5-1.5B-Instruct, Unsloth 4-bit QLoRA, rank 16, alpha 32, dropout 0, attention and MLP projections, learning rate 0.0002, 3 epochs, batch 1 with 4 accumulation steps, seed 42. Prompt labels are masked. Both models use greedy decoding with 768 new tokens. Prompts over 3328 tokens lose middle content, which may remove evidence. Training skips examples exceeding 4096 tokens after adding the answer.

| Model | Test n | Exact five string fields | Mean ROUGE-L F1 |
|---|---:|---:|---:|
| Base | 80 | 0/80 (0%) | 0.0000 |
| Adapter | 80 | 65/80 (81.25%) | 0.2285 |

Scores use raw JSON parsing and values joined in schema order. Invalid outputs score zero. Overlap cannot establish factual accuracy. See runs/*_metrics.json and runs/training.json for measurements after execution. All 80 base responses began with Markdown fences. The zero reflects the invalid-output penalty and cannot establish zero content overlap. Both rows were rescored locally from the saved predictions. These measurements precede GGUF conversion.

Training used 67 visits on a Tesla T4 for 232.17 seconds with 7.74 GiB peak allocated GPU memory and three warmup steps. The Colab run used a fixed three steps after warmup_ratio failed. The updated script computes the same count for this dataset.

## Error review

Five examples from the tuned outputs passed schema validation. I screened the source dialogues for age, smoking and alcohol terms and compared the following claims. These examples illustrate errors and do not estimate prevalence.

| Visit | Generated excerpt | Unsupported claim |
|---|---|---|
| D2N106 | 67-year-old male | Charles gives no age or birth date in the transcript. |
| D2N115 | 56-year-old male | The neck pain discussion gives no basis for assigning Jack an age of 56. |
| D2N124 | Denies smoking cigarettes | No cigarette or tobacco history appears in the conversation. |
| D2N129 | Denies alcohol use | The model records an explicit denial without a discussion of drinking. |
| D2N156 | Denies smoking | The note turns missing smoking status into a negative finding. |

## Local serving

Install Ollama and place the exported file beside demo.py as clinical.gguf. The included Modelfile contains the following line.

    FROM ./clinical.gguf

With Ollama running, execute these commands.

    ollama create docglasses -f Modelfile
    python demo.py

The synthetic headache request and actual response are saved in runs/demo.json. Ollama reported Qwen2 1.5B Q4_K_M. The synthetic user message was "Doctor: What brings you in? Patient: Headache for three days. Doctor: Rest and stay hydrated." The local response was

```json
{"chief_complaint": "", "history": "Patient reports headache.", "medications": "", "assessment": "Headache.", "plan": "Rest and stay hydrated."}
```

The model omitted the three-day duration and left chief complaint blank. This checks local serving only. The GGUF metadata alone cannot confirm which adapter was merged.

[Download the QLoRA adapter on Hugging Face](https://huggingface.co/kumar1960/Qwen2.5-1.5B-Clinical-Notes-QLoRA).

## With another week and a larger GPU

I would manually audit section boundaries and medication omissions in the training references. I would compare longer contexts and a 3B model on validation visits. I would measure unsupported claims and omissions by field and repeat evaluation after quantization to measure the quality and latency trade-off.

## Disclosure

Used OpenAI Codex for implementation, checks and documentation, and the ACI-Bench repository and corpus for data inspection. I spent approximately **3.5 hours** on the assignment, including Colab and testing.

## Inspect the evidence

[Base scores](results/base_metrics.json), [adapter scores](results/tuned_metrics.json), [training measurements](results/training.json) and [local Ollama exchange](results/demo.json) are snapshots from the completed run. The full predictions stay in the ignored runs directory. Extract evidence.zip in the project root or finish both evaluations, then run `python audit.py` with rouge-score installed. It checks encounter IDs, dialogues and references against test.json, recomputes each score and checks the aggregates. It does not generate new predictions.

As a separate diagnostic, stripping outer Markdown fences made 73 of 80 base responses parse as objects. Only 3 satisfied the exact five-string schema after stripping, compared with 65 tuned responses. The reported table uses untouched outputs. Mean ROUGE-L among only the 65 valid tuned outputs was 0.2812. There were no valid raw base outputs for this conditional comparison.

The audit also measures how much post-processing can recover. It strips Markdown fences, requires the exact five keys, converts nulls to empty strings, and serializes other non-string values as JSON text inside their fields. This raised the base model's format pass rate to 72/80 (90%) and its mean ROUGE-L F1 to 0.1169. Mean ROUGE-L includes all 80 visits, with zero for responses that still fail validation. For comparison, the untouched adapter outputs passed on 65/80 visits (81.25%) and scored 0.2285. Format validation checks field names and types. ROUGE-L measures text overlap with the reference.
