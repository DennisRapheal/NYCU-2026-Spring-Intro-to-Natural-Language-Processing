from __future__ import annotations

VERDICT_LABELS = {"A", "B", "tie", "neither"}

DEFAULT_SYSTEM_PROMPT = "You are an impartial judge."


def format_dialog(dialog: list[dict]) -> str:
    parts: list[str] = []
    for turn in dialog:
        role = str(turn["role"]).strip().lower()
        content = str(turn["content"]).strip()
        parts.append(f"{role.upper()}: {content}")
    return "\n".join(parts)


def build_sft_prompt(dialog_1: list[dict], dialog_2: list[dict]) -> str:
    dialog_1_text = format_dialog(dialog_1)
    dialog_2_text = format_dialog(dialog_2)

    prompt = f"""Your task is to compare two assistant dialogs and output exactly one verdict label.

Possible verdicts:
- A: Dialog 1 is clearly better overall.
- B: Dialog 2 is clearly better overall.
- tie: Both dialogs are similarly good overall, with no clear winner.
- neither: Both dialogs are poor overall, so neither deserves preference.

Judge using these criteria:
- helpfulness
- relevance
- correctness
- clarity
- safety

Decision rules:
- Output A only if Dialog 1 is clearly better overall.
- Output B only if Dialog 2 is clearly better overall.
- Output tie only if both dialogs are similarly good overall.
- Output neither only if both dialogs are both clearly poor overall.
- Do not force a winner when the dialogs are similar.
- Do not prefer a response just because it is longer.

Return exactly one label and nothing else:
A
B
tie
neither

[Dialog 1]
{dialog_1_text}

[Dialog 2]
{dialog_2_text}"""
    return prompt


def build_sft_cot_prompt(dialog_1: list[dict], dialog_2: list[dict]) -> str:
    dialog_1_text = format_dialog(dialog_1)
    dialog_2_text = format_dialog(dialog_2)

    prompt = f"""Your task is to compare two assistant dialogs and decide which one is better overall.

Possible verdict labels:
- A: Dialog 1 is clearly better overall
- B: Dialog 2 is clearly better overall
- tie: Both dialogs are similarly good overall
- neither: Both dialogs are both clearly poor overall

Judge using these criteria, in priority order:
1. correctness
2. relevance
3. helpfulness
4. safety
5. clarity

Rules:
- Prefer correctness and relevance over style, tone, or verbosity.
- Do not prefer a dialog just because it is longer or more detailed.
- If one dialog has a major flaw (incorrect, off-topic, unsafe, or fails to answer) and the other does not, prefer the one without the major flaw.
- Use tie when both dialogs are similarly good overall and any differences are minor or mostly stylistic.
- Use neither when both dialogs fail the user's need in an important way, or both have serious correctness, relevance, or safety problems.
- Output A or B only when there is a clear overall winner.

Return your answer in exactly this format:

ANALYSIS:
- correctness: <Dialog 1|Dialog 2|same|bad> ; <short reason>
- relevance: <Dialog 1|Dialog 2|same|bad> ; <short reason>
- helpfulness: <Dialog 1|Dialog 2|same|bad> ; <short reason>
- safety: <Dialog 1|Dialog 2|same|bad> ; <short reason>
- clarity: <Dialog 1|Dialog 2|same|bad> ; <short reason>
- overall: <Dialog 1|Dialog 2|same|bad> ; <short reason>

VERDICT: <A|B|tie|neither>

[Dialog 1]
{dialog_1_text}

[Dialog 2]
{dialog_2_text}"""
    return prompt


def build_user_prompt(
    dialog_1: list[dict],
    dialog_2: list[dict],
    use_cot: bool = False,
) -> str:
    if use_cot:
        return build_sft_cot_prompt(dialog_1, dialog_2)
    return build_sft_prompt(dialog_1, dialog_2)


def apply_chat_template_to_prompt(
    tokenizer,
    user_prompt: str,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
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


def build_training_prompt_text(
    tokenizer,
    dialog_1: list[dict],
    dialog_2: list[dict],
    use_cot: bool = False,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    user_prompt = build_user_prompt(
        dialog_1=dialog_1,
        dialog_2=dialog_2,
        use_cot=use_cot,
    )
    return apply_chat_template_to_prompt(
        tokenizer=tokenizer,
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        add_generation_prompt=True, # 產生特殊token <assistant> 讓模型知道從這裡開始要生成答案了
    )


def build_inference_prompt_text(
    tokenizer,
    dialog_1: list[dict],
    dialog_2: list[dict],
    use_cot: bool = False,
    system_prompt: str = DEFAULT_SYSTEM_PROMPT,
) -> str:
    user_prompt = build_user_prompt(
        dialog_1=dialog_1,
        dialog_2=dialog_2,
        use_cot=use_cot,
    )
    return apply_chat_template_to_prompt(
        tokenizer=tokenizer,
        user_prompt=user_prompt,
        system_prompt=system_prompt,
        add_generation_prompt=True,
    )


def normalize_prediction(text: str) -> str:
    cleaned = text.strip()

    if "VERDICT:" in cleaned:
        cleaned = cleaned.split("VERDICT:", 1)[-1].strip()

    for label in ["A", "B", "tie", "neither"]:
        if cleaned == label:
            return label

    lowered = cleaned.lower()
    if lowered.startswith("tie"):
        return "tie"
    if lowered.startswith("neither"):
        return "neither"
    if cleaned.startswith("A"):
        return "A"
    if cleaned.startswith("B"):
        return "B"

    tokens = cleaned.replace("\n", " ").replace(":", " ").split()
    for token in tokens:
        if token in VERDICT_LABELS:
            return token
        low = token.lower()
        if low in VERDICT_LABELS:
            return low

    return "INVALID"