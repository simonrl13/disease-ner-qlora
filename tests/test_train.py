import json
import sys

import pytest

from ner import train
from ner.infer import SYSTEM_PROMPT
from ner.train import IGNORE, adapter_name, build_example, pad, parse_adapter, select, train_messages


def test_preregistered_settings():
    # Pre-registration §5, verbatim values.
    assert (train.LORA_R, train.LORA_ALPHA, train.LORA_DROPOUT) == (16, 32, 0.05)
    assert set(train.TARGET_MODULES) == {"q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"}
    assert train.EFFECTIVE_BATCH == 16 and train.SCHEDULE == "cosine" and train.WARMUP_RATIO == 0.03
    assert train.OPTIM == "paged_adamw_8bit" and train.MAX_SEQ_LEN == 512 and train.SEED == 20261126
    assert train.LEARNING_RATES == (1e-4, 2e-4) and train.EPOCHS == (1, 2)


def test_torch_not_imported():
    # CI has no GPU packages: the pure parts must not pull them in.
    assert "torch" not in sys.modules and "transformers" not in sys.modules


def test_train_messages_b0_format_and_target():
    toks = "Breast cancer and cancer , not tumour .".split()
    tags = ["B-Disease", "I-Disease", "O", "B-Disease", "O", "O", "O", "O"]
    msgs = train_messages(toks, tags)
    assert msgs[0] == {"role": "system", "content": SYSTEM_PROMPT}
    assert msgs[1] == {"role": "user", "content": "Breast cancer and cancer , not tumour ."}
    assert msgs[2] == {"role": "assistant", "content": '["Breast cancer", "cancer"]'}  # distinct, first-occurrence
    assert train_messages(["No", "disease", "."], ["O", "O", "O"])[2]["content"] == "[]"
    assert json.loads(train_messages(["Crohn", "é"], ["B-Disease", "I-Disease"])[2]["content"]) == ["Crohn é"]
    assert "\\u" not in train_messages(["é"], ["B-Disease"])[2]["content"]  # ensure_ascii=False


END = 99


def test_build_example_masks_all_but_answer_and_end():
    prompt = [1, 2, 3, 4]
    full = prompt + [10, 11, 12, END, 7]  # answer, <|im_end|>, trailing newline
    ids, labels = build_example(prompt, full, END)
    assert ids == full
    assert labels == [IGNORE] * 4 + [10, 11, 12, END, IGNORE]


def test_build_example_uses_first_end_after_prompt():
    prompt = [END, 2]  # an end token inside the prompt (an earlier turn) is not the answer's end
    ids, labels = build_example(prompt, prompt + [5, END, 6, END], END)
    assert labels == [IGNORE, IGNORE, 5, END, IGNORE, IGNORE]


def test_build_example_rejects_bad_input():
    with pytest.raises(ValueError, match="prefix"):
        build_example([1, 2], [1, 3, 4, END], END)
    with pytest.raises(ValueError, match="end-of-turn"):
        build_example([1, 2], [1, 2, 5, 6], END)


def test_pad_right_and_masked():
    out = pad([([1, 2, 3], [IGNORE, 2, 3]), ([4], [4])], pad_id=0)
    assert out["input_ids"] == [[1, 2, 3], [4, 0, 0]]
    assert out["attention_mask"] == [[1, 1, 1], [1, 0, 0]]
    assert out["labels"] == [[IGNORE, 2, 3], [4, IGNORE, IGNORE]]


def test_adapter_names_distinct_and_round_trip():
    names = {adapter_name(lr, e) for lr in train.LEARNING_RATES for e in train.EPOCHS}
    assert len(names) == 4
    assert adapter_name(1e-4, 1) == "lr1e-04-ep1"
    for lr in train.LEARNING_RATES:
        for e in train.EPOCHS:
            assert parse_adapter(f"adapters/{adapter_name(lr, e)}") == (lr, e)


def cand(name, tp, fp, fn, invalid, epoch, n=923):
    return {"adapter": name, "tp": tp, "fp": fp, "fn": fn, "invalid": invalid, "n": n, "epoch": epoch}


def test_select_highest_f1():
    assert select([cand("a", 500, 100, 100, 0, 1), cand("b", 600, 100, 100, 5, 2)])["adapter"] == "b"


def test_select_uses_exact_f1_not_rounded():
    # F1 0.66667 vs 0.66666...: differ only past 4 decimals
    a, b = cand("a", 20000, 10000, 10000, 0, 1), cand("b", 20001, 10001, 10000, 0, 1)
    assert select([a, b])["adapter"] == "b"


def test_select_ties_lower_invalid_then_earlier():
    same_f1 = (500, 100, 100)
    assert select([cand("a", *same_f1, 3, 1), cand("b", *same_f1, 1, 2)])["adapter"] == "b"
    assert select([cand("a", *same_f1, 1, 2), cand("b", *same_f1, 1, 1)])["adapter"] == "b"


def test_select_unresolved_tie_raises():
    with pytest.raises(ValueError, match="tie"):
        select([cand("a", 500, 100, 100, 1, 1), cand("b", 500, 100, 100, 1, 1)])
