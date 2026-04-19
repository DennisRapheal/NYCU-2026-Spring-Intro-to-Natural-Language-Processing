from __future__ import annotations

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from .config import TrainConfig
from accelerate import PartialState


def get_torch_dtype(dtype_name: str) -> torch.dtype:
    mapping = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }
    if dtype_name not in mapping:
        raise ValueError(f"Unsupported dtype: {dtype_name}")
    return mapping[dtype_name]


def get_bnb_config(cfg: TrainConfig) -> BitsAndBytesConfig:
    return BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
        bnb_4bit_compute_dtype=get_torch_dtype(cfg.bnb_4bit_compute_dtype),
    )


def load_qwen_tokenizer(model_name: str):
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        use_fast=True,
        trust_remote_code=False,
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token


    tokenizer.padding_side = "right"
    return tokenizer


def load_qwen_model_for_qlora(cfg: TrainConfig):
    quantization_config = get_bnb_config(cfg)
    device_map = {"": PartialState().process_index}

    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_name,
        quantization_config=quantization_config,
        device_map=device_map,
        trust_remote_code=False,
    )

    model.config.use_cache = False

    model = prepare_model_for_kbit_training(
        model,
        use_gradient_checkpointing=cfg.gradient_checkpointing,
    )

    lora_config = LoraConfig(
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        bias=cfg.lora_bias,
        task_type=cfg.lora_task_type,
        target_modules=cfg.target_modules,
    )

    model = get_peft_model(model, lora_config)
    return model


def prepare_qwen_model_and_tokenizer(cfg: TrainConfig):
    tokenizer = load_qwen_tokenizer(cfg.model_name)
    model = load_qwen_model_for_qlora(cfg)
    model.print_trainable_parameters()
    return tokenizer, model


def build_qwen_chat_text(
    tokenizer,
    system_prompt: str,
    user_prompt: str,
    add_generation_prompt: bool = False,
) -> str:
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]

    return tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=add_generation_prompt,
    )