from __future__ import annotations

import os
from dataclasses import asdict
from typing import Any

from accelerate import PartialState
from datasets import load_from_disk
from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments

from .config import TrainConfig
from .data import build_hf_datasets, load_json_data, split_train_val, tokenize_sft_example
from .llama_loader import prepare_model_and_tokenizer
from .qwen_loader import prepare_qwen_model_and_tokenizer


class JudgeTrainer(Trainer):
    def log(self, logs: dict[str, float], start_time: float | None = None) -> None:
        cleaned_logs: dict[str, float] = {}

        for key, value in logs.items():
            if isinstance(value, (int, float)):
                cleaned_logs[key] = float(value)
            else:
                cleaned_logs[key] = value

        super().log(cleaned_logs, start_time=start_time)

    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        outputs = model(**inputs)
        loss = outputs.loss
        return (loss, outputs) if return_outputs else loss


class SFTTrainerRunner:
    def __init__(self, cfg: TrainConfig):
        self.cfg = cfg
        self.tokenizer = None
        self.model = None
        self.train_samples: list[dict[str, Any]] | None = None
        self.val_samples: list[dict[str, Any]] | None = None
        self.train_dataset = None
        self.val_dataset = None
        self.training_args: TrainingArguments | None = None
        self.data_collator = None
        self.trainer: JudgeTrainer | None = None
        self.state = PartialState()
    def setup(self) -> None:
        os.makedirs(self.cfg.output_dir, exist_ok=True)
        if self.cfg.model_name.startswith("Qwen"):
            self.model_type = "qwen"
            self.tokenizer, self.model = prepare_qwen_model_and_tokenizer(self.cfg)
        else:
            self.tokenizer, self.model = prepare_model_and_tokenizer(self.cfg)

    def build_datasets(self) -> None:
        samples = load_json_data(self.cfg.train_path)
        train_samples, val_samples = split_train_val(
            samples=samples,
            val_ratio=self.cfg.val_ratio,
            seed=self.cfg.seed,
        )

        self.train_samples = train_samples
        self.val_samples = val_samples

        cache_root = os.path.join(self.cfg.output_dir, "hf_cache")
        train_cache_dir = os.path.join(cache_root, "train_tokenized")
        val_cache_dir = os.path.join(cache_root, "val_tokenized")

        if self.state.is_main_process:
            train_ds, val_ds = build_hf_datasets(train_samples, val_samples)

            train_ds = train_ds.map(
                lambda ex: tokenize_sft_example(ex, self.tokenizer, self.cfg.max_length, self.cfg.use_cot),
                remove_columns=train_ds.column_names,
                desc="Tokenizing train dataset",
            )
            val_ds = val_ds.map(
                lambda ex: tokenize_sft_example(ex, self.tokenizer, self.cfg.max_length, self.cfg.use_cot),
                remove_columns=val_ds.column_names,
                desc="Tokenizing val dataset",
            )

            os.makedirs(cache_root, exist_ok=True)
            train_ds.save_to_disk(train_cache_dir)
            val_ds.save_to_disk(val_cache_dir)

        self.state.wait_for_everyone()

        self.train_dataset = load_from_disk(train_cache_dir)
        self.val_dataset = load_from_disk(val_cache_dir)

    def build_training_args(self) -> None:
        self.training_args = TrainingArguments(
            output_dir=self.cfg.output_dir,
            per_device_train_batch_size=self.cfg.per_device_train_batch_size,
            per_device_eval_batch_size=self.cfg.per_device_eval_batch_size,
            gradient_accumulation_steps=self.cfg.gradient_accumulation_steps,
            num_train_epochs=self.cfg.num_train_epochs,
            learning_rate=self.cfg.learning_rate,
            weight_decay=self.cfg.weight_decay,

            # use warmup_steps instead of warmup_ratio
            warmup_steps=self.cfg.warmup_steps,

            logging_steps=self.cfg.logging_steps,

            eval_strategy="steps",
            save_strategy="steps",
            eval_steps=self.cfg.eval_steps,
            save_steps=self.cfg.save_steps,
            save_total_limit=self.cfg.save_total_limit,

            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,

            bf16=self.cfg.bf16,
            fp16=self.cfg.fp16,

            gradient_checkpointing=self.cfg.gradient_checkpointing,
            gradient_checkpointing_kwargs={"use_reentrant": False} if self.cfg.gradient_checkpointing else None,
            ddp_find_unused_parameters=False,

            report_to=self.cfg.report_to,
            seed=self.cfg.seed,
            remove_unused_columns=False,
            run_name=os.path.basename(self.cfg.output_dir),
            optim=self.cfg.optim,
            lr_scheduler_type=self.cfg.lr_scheduler_type,
        )

    def build_data_collator(self) -> None:
        self.data_collator = DataCollatorForSeq2Seq(
            tokenizer=self.tokenizer,
            model=self.model,
            padding=True,
            return_tensors="pt",
        )

    def build_trainer(self) -> None:
        self.trainer = JudgeTrainer(
            model=self.model,
            args=self.training_args,
            train_dataset=self.train_dataset,
            eval_dataset=self.val_dataset,
            data_collator=self.data_collator,
            processing_class=self.tokenizer,
        )

    def train(self):
        if self.trainer is None:
            raise RuntimeError("Trainer has not been built.")
        return self.trainer.train()

    def save(self) -> None:
        if self.trainer is None:
            raise RuntimeError("Trainer has not been built.")
        self.trainer.save_model(self.cfg.output_dir)
        self.tokenizer.save_pretrained(self.cfg.output_dir)

    def get_state_summary(self) -> dict[str, Any]:
        return {
            "config": asdict(self.cfg),
            "num_train_samples": len(self.train_samples) if self.train_samples is not None else 0,
            "num_val_samples": len(self.val_samples) if self.val_samples is not None else 0,
        }

    def run(self):
        self.setup()
        self.build_datasets()
        self.build_training_args()
        self.build_data_collator()
        self.build_trainer()
        train_result = self.train()
        self.save()
        return train_result