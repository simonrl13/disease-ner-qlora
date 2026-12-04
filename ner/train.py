"""QLoRA training on the train split, per pre-registration §5. transformers Trainer + peft LoRA.

  uv run python -m ner.train smoke --batch 2      # 20 optimizer steps: speed and peak VRAM only, nothing saved
  uv run python -m ner.train run --lr 1e-4        # 2 epochs; adapter saved after epoch 1 and 2
  uv run python -m ner.train select               # §5 selection over the four Q dev runs in runs/runs.jsonl

Each `run` trains one learning rate for 2 epochs with a cosine schedule over those 2 epochs, and saves the adapter
after each epoch to adapters/lr<lr>-ep<n>. That gives the four §5 candidates (2 learning rates x epoch 1, 2), which
are scored with `python -m ner.infer run Q dev --adapter adapters/lr<lr>-ep<n>`.

Loss is on the answer tokens only: the compact JSON answer and the `<|im_end|>` token that ends the turn (what makes
the model stop). The system prompt, the sentence, the chat-template tokens before the answer and the newline after
`<|im_end|>` are masked with -100.

The 4-bit model is loaded by `ner.infer.load`, so training and scoring use the same quantisation. Adapters stay
outside git (adapters/ is gitignored); one summary per run is appended to runs/train.jsonl. torch/transformers/peft
are imported lazily so CI can test the pure functions without them.
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

from ner.data import bio_spans, gold_strings, read_conll
from ner.infer import CONLL, RUNS, SEED, SYSTEM_PROMPT, answer
from ner.score import prf

# Pre-registration §5, fixed.
LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]  # attention + MLP
EFFECTIVE_BATCH = 16
SCHEDULE = "cosine"
WARMUP_RATIO = 0.03
OPTIM = "paged_adamw_8bit"
MAX_SEQ_LEN = 512
# Pre-registration §5, searched.
LEARNING_RATES = (1e-4, 2e-4)
EPOCHS = (1, 2)

ADAPTERS = Path("adapters")
IGNORE = -100


def train_messages(tokens: list[str], tags: list[str]) -> list[dict]:
    """B0's prompt format plus the §3 training target: the distinct gold strings in order of first occurrence."""
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": " ".join(tokens)},
            {"role": "assistant", "content": answer(gold_strings(tokens, bio_spans(tags)))}]


def build_example(prompt_ids: list[int], full_ids: list[int], end_id: int) -> tuple[list[int], list[int]]:
    """(input_ids, labels). Labels keep only the answer and the first `end_id` after it; everything else is masked.

    `prompt_ids` is the chat template with the generation prompt, `full_ids` the same conversation with the answer.
    """
    n = len(prompt_ids)
    if full_ids[:n] != prompt_ids:
        raise ValueError("the prompt is not a token prefix of the full conversation")
    try:
        end = full_ids.index(end_id, n) + 1
    except ValueError:
        raise ValueError("no end-of-turn token after the answer") from None
    labels = [IGNORE] * n + full_ids[n:end] + [IGNORE] * (len(full_ids) - end)
    return list(full_ids), labels


def pad(batch: list[tuple[list[int], list[int]]], pad_id: int) -> dict[str, list[list[int]]]:
    """Right-pad to the longest example. Padding is masked in both attention and labels."""
    width = max(len(ids) for ids, _ in batch)
    out: dict[str, list[list[int]]] = {"input_ids": [], "attention_mask": [], "labels": []}
    for ids, labels in batch:
        k = width - len(ids)
        out["input_ids"].append(ids + [pad_id] * k)
        out["attention_mask"].append([1] * len(ids) + [0] * k)
        out["labels"].append(labels + [IGNORE] * k)
    return out


def adapter_name(lr: float, epoch: int) -> str:
    return f"lr{lr:.0e}-ep{epoch}"  # e.g. lr1e-04-ep1


def parse_adapter(path: str) -> tuple[float, int]:
    lr, ep = Path(path).name.split("-ep")
    return float(lr[2:]), int(ep)


def select(candidates: list[dict]) -> dict:
    """§5: highest dev micro-F1 (exact, from TP/FP/FN), then lower invalid rate, then the earlier checkpoint.

    A tie on all three has no pre-registered resolution, so it raises and the owner decides.
    """
    def key(c: dict) -> tuple[float, float, int]:
        return (-prf(c["tp"], c["fp"], c["fn"])[2], c["invalid"] / c["n"], c["epoch"])

    ranked = sorted(candidates, key=key)
    if len(ranked) > 1 and key(ranked[0]) == key(ranked[1]):
        raise ValueError(f"unresolved tie between {ranked[0]['adapter']} and {ranked[1]['adapter']}")
    return ranked[0]


def examples(tok) -> list[tuple[list[int], list[int]]]:
    end_id = tok.convert_tokens_to_ids("<|im_end|>")
    out = []
    for toks, tags in read_conll(CONLL / "train.tsv"):
        msgs = train_messages(toks, tags)
        p = tok.apply_chat_template(msgs[:-1], add_generation_prompt=True, tokenize=True, return_dict=True)
        f = tok.apply_chat_template(msgs, tokenize=True, return_dict=True)
        out.append(build_example(list(p["input_ids"]), list(f["input_ids"]), end_id))
    return out


def train(lr: float, epochs: int, batch: int, max_steps: int | None) -> None:
    smoke = max_steps is not None
    if EFFECTIVE_BATCH % batch:
        sys.exit(f"--batch must divide the effective batch {EFFECTIVE_BATCH}")
    names = [adapter_name(lr, e) for e in range(1, epochs + 1)]
    if not smoke:
        for n in names:
            if (ADAPTERS / n).exists():
                sys.exit(f"{ADAPTERS / n} exists: adapters are never overwritten (log a deviation and ask the owner)")

    from ner.infer import environment, load

    env = environment()
    if env["dirty"] and not smoke:
        sys.exit("uncommitted changes to tracked files: commit before a training run")

    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

    tok, model = load()
    data = examples(tok)
    lengths = [len(ids) for ids, _ in data]
    if max(lengths) > MAX_SEQ_LEN:
        sys.exit(f"{sum(n > MAX_SEQ_LEN for n in lengths)} examples exceed {MAX_SEQ_LEN} tokens: ask the owner")
    for ids, labels in data[:2]:  # show exactly what carries loss
        print("trained on:", repr(tok.decode([t for t, lab in zip(ids, labels) if lab != IGNORE])), flush=True)

    model.config.use_cache = False
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    set_seed(SEED)  # LoRA initialisation
    model = get_peft_model(model, LoraConfig(r=LORA_R, lora_alpha=LORA_ALPHA, lora_dropout=LORA_DROPOUT,
                                             target_modules=TARGET_MODULES, bias="none", task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()

    def collate(b):
        return {k: torch.tensor(v) for k, v in pad(b, tok.pad_token_id).items()}

    epoch_log: list[dict] = []
    t0 = time.perf_counter()

    class EpochEnd(TrainerCallback):
        def on_epoch_end(self, args, state, control, **kw):
            if smoke:
                return
            e = round(state.epoch)
            path = ADAPTERS / adapter_name(lr, e)
            kw["model"].save_pretrained(path)
            epoch_log.append({"epoch": e, "adapter": str(path).replace("\\", "/"), "step": state.global_step,
                              "seconds": round(time.perf_counter() - t0, 1)})
            print(json.dumps(epoch_log[-1]), flush=True)

    args = TrainingArguments(
        output_dir=str(ADAPTERS / "_trainer"), per_device_train_batch_size=batch,
        gradient_accumulation_steps=EFFECTIVE_BATCH // batch, learning_rate=lr, num_train_epochs=epochs,
        max_steps=max_steps or -1, lr_scheduler_type=SCHEDULE, warmup_steps=WARMUP_RATIO, optim=OPTIM, bf16=True,
        gradient_checkpointing=False,  # already enabled above, with use_reentrant=False
        seed=SEED, data_seed=SEED, logging_steps=10, save_strategy="no", report_to="none",
        remove_unused_columns=False, dataloader_num_workers=0, disable_tqdm=True)
    trainer = Trainer(model=model, args=args, train_dataset=data, data_collator=collate, callbacks=[EpochEnd()])
    torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    wall = time.perf_counter() - t0

    steps = trainer.state.global_step
    seqs = steps * EFFECTIVE_BATCH if smoke else len(data) * epochs
    tokens = round(seqs * sum(lengths) / len(lengths))  # non-pad tokens processed (mean length for smoke)
    summary = {"time": datetime.now(timezone.utc).isoformat(), "kind": "smoke" if smoke else "train", **env,
               "peft": __import__("peft").__version__, "lr": lr, "epochs": epochs, "max_steps": max_steps,
               "per_device_batch": batch, "grad_accum": EFFECTIVE_BATCH // batch, "effective_batch": EFFECTIVE_BATCH,
               "lora": {"r": LORA_R, "alpha": LORA_ALPHA, "dropout": LORA_DROPOUT, "targets": TARGET_MODULES},
               "schedule": SCHEDULE, "warmup_ratio": WARMUP_RATIO,
               "warmup_steps": args.get_warmup_steps(trainer.state.max_steps), "optim": OPTIM,
               "max_seq_len": MAX_SEQ_LEN, "seed": SEED, "n_train": len(data), "len_mean": round(sum(lengths) /
               len(lengths), 1), "len_max": max(lengths), "trainable_params": trainable, "total_params": total,
               "steps": steps, "wall_seconds": round(wall, 1), "sec_per_step": round(wall / steps, 2),
               "tokens_per_sec": round(tokens / wall), "train_loss": round(result.training_loss, 4),
               "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 3),
               "peak_reserved_gib": round(torch.cuda.max_memory_reserved() / 2**30, 3), "epochs_saved": epoch_log,
               "loss_log": [{"step": x["step"], "loss": x["loss"], "lr": x["learning_rate"]}
                            for x in trainer.state.log_history if "loss" in x]}
    RUNS.mkdir(exist_ok=True)
    with (RUNS / "train.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(summary) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "loss_log"}, indent=2))


def select_from_runs() -> None:
    runs = [json.loads(x) for x in (RUNS / "runs.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    cands = []
    for r in runs:
        if r["system"] == "Q" and r["split"] == "dev":
            lr, ep = parse_adapter(r["adapter"])
            cands.append({**r, "lr": lr, "epoch": ep})
    expected = {adapter_name(lr, e) for lr in LEARNING_RATES for e in EPOCHS}
    got = [Path(c["adapter"]).name for c in cands]
    if sorted(got) != sorted(expected):
        sys.exit(f"need exactly one dev run per candidate {sorted(expected)}, found {sorted(got)}")
    for c in sorted(cands, key=lambda c: (c["lr"], c["epoch"])):
        print(f"{Path(c['adapter']).name}: F1 {prf(c['tp'], c['fp'], c['fn'])[2]:.4f}  invalid {c['invalid']}")
    print("selected Q:", select(cands)["adapter"])


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("smoke")
    s.add_argument("--batch", type=int, default=2)
    s.add_argument("--steps", type=int, default=20)
    r = sub.add_parser("run")
    r.add_argument("--lr", type=float, required=True, choices=LEARNING_RATES)
    r.add_argument("--batch", type=int, default=2)
    sub.add_parser("select")
    a = ap.parse_args()
    if a.cmd == "smoke":
        train(max(LEARNING_RATES), max(EPOCHS), a.batch, a.steps)
    elif a.cmd == "run":
        train(a.lr, max(EPOCHS), a.batch, None)
    else:
        select_from_runs()


if __name__ == "__main__":
    main()
