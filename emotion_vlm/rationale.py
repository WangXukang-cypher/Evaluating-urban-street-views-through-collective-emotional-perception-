from __future__ import annotations

from typing import Dict, List, Sequence

import torch


def reasoning_vocab_from_config(config: Dict) -> List[str]:
    explicit_cfg = (
        config.get("model", {})
        .get("reasoning", {})
        .get("explicit_tokens", {})
    )
    configured = explicit_cfg.get("vocab")
    if isinstance(configured, list) and configured:
        return [str(item) for item in configured]

    num_tokens = int(explicit_cfg.get("num_tokens", 0))
    if num_tokens <= 0:
        return []
    return [f"reason_token_{index:02d}" for index in range(num_tokens)]


def summarize_reasoning_tokens(
    outputs: Dict[str, torch.Tensor],
    emotion_names: Sequence[str],
    vocab: Sequence[str],
    top_k: int = 3,
) -> List[Dict] | None:
    token_probs = outputs.get("reasoning_token_probs")
    if token_probs is None:
        return None

    probs = token_probs.detach().cpu()
    batch_size, num_emotions, num_tokens = probs.shape
    if not vocab:
        vocab = [f"reason_token_{index:02d}" for index in range(num_tokens)]
    if len(vocab) < num_tokens:
        vocab = list(vocab) + [f"reason_token_{index:02d}" for index in range(len(vocab), num_tokens)]

    top_k = max(1, min(int(top_k), num_tokens))
    top_values, top_indices = torch.topk(probs, k=top_k, dim=-1)

    reasoning_scores = None
    if outputs.get("reasoning_emotion_logits") is not None:
        reasoning_scores = torch.softmax(outputs["reasoning_emotion_logits"], dim=-1).detach().cpu()

    summaries: List[Dict] = []
    for batch_index in range(batch_size):
        emotion_summary: Dict[str, Dict] = {}
        for emotion_index in range(num_emotions):
            if emotion_index >= len(emotion_names):
                break
            token_ids = top_indices[batch_index, emotion_index].tolist()
            token_weights = top_values[batch_index, emotion_index].tolist()
            token_names = [vocab[token_id] for token_id in token_ids]
            parts = [f"{name}({weight:.3f})" for name, weight in zip(token_names, token_weights)]
            emotion_name = emotion_names[emotion_index]
            emotion_summary[emotion_name] = {
                "top_tokens": token_names,
                "top_token_weights": token_weights,
                "reasoning_score": None
                if reasoning_scores is None
                else float(reasoning_scores[batch_index, emotion_index].item()),
                "template": f"{emotion_name} evidence tokens: " + ", ".join(parts),
            }
        summaries.append(emotion_summary)
    return summaries

