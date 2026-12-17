"""Answer-only loss: only assistant tokens carry a training label."""

from __future__ import annotations

import pytest

from train import sft_masking as m

SYSTEM = "You are mind-mem-4b, a memory-governance assistant."


class ChatTok:
    """Word-level stand-in for a chat tokenizer with a ChatML-style template."""

    def __init__(self, *, drop_history: bool = False) -> None:
        self.vocab: dict[str, int] = {}
        self.drop_history = drop_history
        self.pad_token_id = 0

    def _ids(self, text: str) -> list[int]:
        return [self.vocab.setdefault(w, len(self.vocab) + 1) for w in text.split()]

    def apply_chat_template(self, messages, *, tokenize=True, add_generation_prompt=False):
        parts = []
        for i, msg in enumerate(messages):
            content = msg["content"]
            if self.drop_history and msg["role"] == "assistant" and i < len(messages) - 1:
                content = "(earlier)"
            parts.append(f"<start> {msg['role']} {content} <end>")
        if add_generation_prompt:
            parts.append("<start> assistant")
        text = " ".join(parts)
        return self._ids(text) if tokenize else text


def chat(*turns: tuple[str, str]) -> list[dict[str, str]]:
    return [{"role": r, "content": c} for r, c in turns]


ROW = chat(("system", SYSTEM), ("user", "What does recall do ?"), ("assistant", "It searches the workspace ."))


def test_only_assistant_tokens_are_trainable() -> None:
    tok = ChatTok()
    feat = m.encode_chat(tok, ROW, max_length=512)
    full = tok.apply_chat_template(ROW)
    prefix = tok.apply_chat_template(ROW[:2], add_generation_prompt=True)
    assert feat["input_ids"] == full
    assert feat["labels"][: len(prefix)] == [m.IGNORE] * len(prefix)
    assert feat["labels"][len(prefix) :] == full[len(prefix) :]
    # "It searches the workspace . <end>" is the assistant span.
    assert feat["n_assistant"] == 6
    assert sum(lab != m.IGNORE for lab in feat["labels"]) == feat["n_assistant"]


def test_multi_turn_masks_every_user_turn() -> None:
    tok = ChatTok()
    row = chat(("system", SYSTEM), ("user", "a ?"), ("assistant", "one ."), ("user", "b ?"), ("assistant", "two ."))
    feat = m.encode_chat(tok, row, max_length=512)
    trainable = [tid for tid, lab in zip(feat["input_ids"], feat["labels"]) if lab != m.IGNORE]
    words = {v: k for k, v in tok.vocab.items()}
    assert [words[t] for t in trainable] == ["one", ".", "<end>", "two", ".", "<end>"]


def test_template_without_prefix_property_is_refused() -> None:
    tok = ChatTok(drop_history=True)
    row = chat(("system", SYSTEM), ("user", "a ?"), ("assistant", "one ."), ("user", "b ?"), ("assistant", "two ."))
    with pytest.raises(m.TemplateMaskError):
        m.encode_chat(tok, row, max_length=512)


def test_truncation_keeps_labels_aligned_and_counts_survivors() -> None:
    tok = ChatTok()
    prefix_len = len(tok.apply_chat_template(ROW[:2], add_generation_prompt=True))
    feat = m.encode_chat(tok, ROW, max_length=prefix_len + 2)
    assert len(feat["input_ids"]) == len(feat["labels"]) == prefix_len + 2
    assert feat["n_assistant"] == 2


def test_prepare_rows_reports_rows_with_no_answer_left() -> None:
    tok = ChatTok()
    prefix_len = len(tok.apply_chat_template(ROW[:2], add_generation_prompt=True))
    rows = [{"messages": ROW}, {"messages": chat(("user", "x"), ("assistant", "y"))}]
    feats, dropped = m.prepare_rows(tok, rows, max_length=prefix_len)
    assert dropped == [0]
    assert len(feats) == 1 and feats[0]["row"] == 1


def test_collate_pads_labels_with_ignore() -> None:
    tok = ChatTok()
    a = m.encode_chat(tok, ROW, max_length=512)
    b = m.encode_chat(tok, chat(("user", "x"), ("assistant", "y")), max_length=512)
    batch = m.pad_collate([a, b], pad_id=tok.pad_token_id)
    width = len(a["input_ids"])
    assert all(len(row) == width for key in ("input_ids", "labels", "attention_mask") for row in batch[key])
    pad = width - len(b["input_ids"])
    assert batch["labels"][1][-pad:] == [m.IGNORE] * pad
    assert batch["attention_mask"][1][-pad:] == [0] * pad
    assert batch["input_ids"][1][-pad:] == [tok.pad_token_id] * pad


def test_gate_passes_on_masked_batch_and_checks_system_tokens() -> None:
    tok = ChatTok()
    feats, _ = m.prepare_rows(tok, [{"messages": ROW}], max_length=512)
    report = m.check_batch(tok, [{"messages": ROW}], feats)
    assert report["trainable"] == report["assistant"] == 6
    assert report["system_tokens_checked"] == len(tok.apply_chat_template(ROW[:1]))


def test_gate_fails_on_full_sequence_labels() -> None:
    tok = ChatTok()
    feats, _ = m.prepare_rows(tok, [{"messages": ROW}], max_length=512)
    feats[0]["labels"] = list(feats[0]["input_ids"])
    with pytest.raises(m.MaskGateError):
        m.check_batch(tok, [{"messages": ROW}], feats)


def test_gate_positive_control_catches_a_trained_system_token() -> None:
    tok = ChatTok()
    feats, _ = m.prepare_rows(tok, [{"messages": ROW}], max_length=512)
    feats[0]["labels"][2] = feats[0]["input_ids"][2]
    feats[0]["n_assistant"] += 1  # the count alone would still match
    with pytest.raises(m.MaskGateError, match="system"):
        m.check_batch(tok, [{"messages": ROW}], feats)


def test_dict_returning_templates_are_accepted() -> None:
    class DictTok(ChatTok):
        def apply_chat_template(self, messages, **kw):
            out = super().apply_chat_template(messages, **kw)
            return {"input_ids": out} if kw.get("tokenize", True) else out

    feat = m.encode_chat(DictTok(), ROW, max_length=512)
    assert feat["n_assistant"] == 6
