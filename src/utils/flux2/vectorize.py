from typing import Union, List
from itertools import chain, islice

from transformers import AutoTokenizer, Qwen3ForCausalLM

import torch

def load_flux2_text_processer(ckpt_path, device, weight_dtype, requires_grad: bool = False):
    text_tokenizer = AutoTokenizer.from_pretrained(
        pretrained_model_name_or_path=ckpt_path,
        subfolder="tokenizer",
    )
    text_encoder = Qwen3ForCausalLM.from_pretrained(
        pretrained_model_name_or_path=ckpt_path,
        subfolder="text_encoder",
    ).to(device, dtype=weight_dtype)

    text_encoder.requires_grad_(requires_grad)

    return text_tokenizer, text_encoder


@torch.no_grad
def encode_prompt(
    prompt: Union[str, List[str]],
    tokenizer,
    text_encoder,
    max_sequence_length: int = 512,
    hidden_states_layers: list[int] = (9, 18, 27),
):
    device = text_encoder.device
    _dtype = text_encoder.dtype

    if isinstance(prompt, str):
        prompt = [prompt]

    for i, prompt_item in enumerate(prompt):
        messages = [
            {"role": "user", "content": prompt_item},
        ]
        p = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt[i] = p
    
    text_inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
    )

    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device).bool()
    
    output = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )

    out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
    out = out.to(dtype=_dtype, device=device)
    
    batch_size, num_channels, seq_len, hidden_dim = out.shape
    prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

    return prompt_embeds


def _encode_prompt_wo_pad(
    prompt: Union[str, List[str]],
    tokenizer,
    text_encoder,
    max_sequence_length: int = 512,
    hidden_states_layers: list[int] = (9, 18, 27),
):
    device = text_encoder.device
    _dtype = text_encoder.dtype

    for i, prompt_item in enumerate(prompt):
        messages = [
            {"role": "user", "content": prompt_item},
        ]
        p = tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        prompt[i] = p
    
    text_inputs = tokenizer(
        prompt,
        return_tensors="pt",
        padding="max_length",
        truncation=True,
        max_length=max_sequence_length,
    )

    input_ids = text_inputs.input_ids.to(device)
    attention_mask = text_inputs.attention_mask.to(device).bool()
    
    output = text_encoder(
        input_ids=input_ids,
        attention_mask=attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )

    out = torch.stack([output.hidden_states[k] for k in hidden_states_layers], dim=1)
    out = out.to(dtype=_dtype, device=device)
    
    batch_size, num_channels, seq_len, hidden_dim = out.shape
    prompt_embeds = out.permute(0, 2, 1, 3).reshape(batch_size, seq_len, num_channels * hidden_dim)

    return [p[m] for p, m in zip(prompt_embeds, attention_mask)]


def process_region_text(text_encoder, tokenizer, batch_region_text, max_sequence_length: int = 16):
    text_item_lens = [len(region_text_list) for region_text_list in batch_region_text]
    batch_region_text = list(chain.from_iterable(batch_region_text))
    
    batch_region_embeddings = _encode_prompt_wo_pad(
        prompt=batch_region_text,
        tokenizer=tokenizer,
        max_sequence_length=max_sequence_length,
        text_encoder=text_encoder,
    )

    it = iter(batch_region_embeddings)

    return [list(islice(it, length)) for length in text_item_lens]