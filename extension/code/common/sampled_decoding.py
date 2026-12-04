from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SamplingConfig:
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0


def select_next_token(logits: torch.Tensor, cfg: SamplingConfig, generator: torch.Generator) -> torch.Tensor:
    if cfg.temperature <= 0:
        return logits.argmax()
    lg = logits.float() / cfg.temperature
    if cfg.top_k and cfg.top_k < lg.numel():
        kth = torch.topk(lg, cfg.top_k).values[-1]
        lg = lg.masked_fill(lg < kth, float("-inf"))
    if cfg.top_p < 1.0:
        sorted_lg, idx = torch.sort(lg, descending=True)
        probs = torch.softmax(sorted_lg, dim=-1)
        cum = torch.cumsum(probs, dim=-1)
        drop = (cum - probs) >= cfg.top_p
        sorted_lg = sorted_lg.masked_fill(drop, float("-inf"))
        lg = torch.full_like(lg, float("-inf")).scatter(0, idx, sorted_lg)
    probs = torch.softmax(lg, dim=-1)
    return torch.multinomial(probs.cpu(), 1, generator=generator).squeeze(0).to(logits.device)


def patch_pipe_sampling(pipe, cfg: SamplingConfig, seed: int = 0):
    gen = torch.Generator().manual_seed(seed)
    model, tok = pipe.model, pipe.tokenizer

    def generate_answer(question_ids, cache, context_length, max_new_tokens):
        position_ids = torch.arange(context_length, context_length + question_ids.shape[1],
                                    device=model.device).unsqueeze(0)
        outputs = model(input_ids=question_ids.to(model.device), past_key_values=cache,
                        position_ids=position_ids, num_logits_to_keep=1)
        position_ids = position_ids[:, -1:] + 1
        generated_ids = [select_next_token(outputs.logits[0, -1], cfg, gen)]
        stop = model.generation_config.eos_token_id
        stop = stop if isinstance(stop, list) else [stop]
        for i in range(max_new_tokens - 1):
            outputs = model(input_ids=generated_ids[-1].unsqueeze(0).unsqueeze(0), past_key_values=cache,
                            position_ids=position_ids + i)
            new_id = select_next_token(outputs.logits[0, -1], cfg, gen)
            generated_ids.append(new_id)
            if new_id.item() in stop:
                break
        return str(tok.decode(torch.stack(generated_ids), skip_special_tokens=True))

    pipe.generate_answer = generate_answer
    return pipe
