"""Trainer glue: answer-only, per-fact-weighted causal-LM loss.

Wraps the framework ``Trainer`` so each batch's loss is
``sft_weights.weighted_batch_loss`` over shifted token losses, where labels
outside assistant spans are ``IGNORE`` (see ``sft_masking``). Framework
imports are deferred so the data path stays importable without them.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

try:
    from train import sft_masking, sft_weights
except ModuleNotFoundError as exc:  # bare script bundle without the package
    if exc.name not in {"train", "train.sft_masking", "train.sft_weights"}:
        raise
    import sft_masking  # type: ignore[no-redef]
    import sft_weights  # type: ignore[no-redef]


def answer_only_trainer(model: Any, tokenizer: Any, features: Sequence[dict[str, Any]], training_args: Any) -> Any:
    """Return a ``Trainer`` that trains only assistant tokens, each row scaled by its weight."""
    import torch
    from transformers import Trainer

    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def collate(batch: Sequence[dict[str, Any]]) -> dict[str, Any]:
        padded = sft_masking.pad_collate(batch, pad_id=pad_id)
        out = {key: torch.tensor(padded[key], dtype=torch.long) for key in ("input_ids", "attention_mask", "labels")}
        out["weight"] = torch.tensor(padded.get("weight", [1.0] * len(batch)), dtype=torch.float32)
        return out

    class AnswerOnlyTrainer(Trainer):  # type: ignore[misc]
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            # The loss below ignores the item count, so gradient accumulation
            # must divide by the step count as usual.
            self.model_accepts_loss_kwargs = False

        def compute_loss(self, model: Any, inputs: dict[str, Any], return_outputs: bool = False, **_: Any) -> Any:
            weights = inputs.pop("weight")
            labels = inputs.pop("labels")
            outputs = model(**inputs)
            logits = outputs.logits[:, :-1, :].float()
            target = labels[:, 1:]
            token_loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.size(-1)), target.reshape(-1), ignore_index=sft_masking.IGNORE, reduction="none"
            ).reshape(target.shape)
            loss = sft_weights.weighted_batch_loss(token_loss, target, weights.to(token_loss.device), xp=torch)
            return (loss, outputs) if return_outputs else loss

    training_args.remove_unused_columns = False
    return AnswerOnlyTrainer(model=model, args=training_args, train_dataset=list(features), data_collator=collate, processing_class=tokenizer)
