"""Owner: Teammate 2. Guide section 14. Never pass German references here.

``translate_batch`` is the pilot's greedy decoder and is kept unchanged.
``beam_search_batch`` adds the paper's beam search (size 4, length penalty 0.6)
for the Table 3 matrix; both share the same masking rules.
"""
import torch
from starter_core import subsequent_mask


@torch.no_grad()
def translate_batch(
    model,
    src,
    src_mask,
    tokenizer,
    max_new_tokens=128
):
    if max_new_tokens < 1:
        raise ValueError(
            "max_new_tokens must be positive"
        )

    model.eval()

    bos = tokenizer.bos_id()
    eos = tokenizer.eos_id()
    pad = tokenizer.pad_id()

    memory = model.encode(src, src_mask)

    generated = torch.full(
        (src.size(0), 1),
        bos,
        dtype=torch.long,
        device=src.device
    )

    finished = torch.zeros(
        src.size(0),
        dtype=torch.bool,
        device=src.device
    )

    for _ in range(max_new_tokens):

        mask = subsequent_mask(
            generated.size(1)
        ).to(src.device)

        hidden = model.decode(
            memory,
            src_mask,
            generated,
            mask
        )

        scores = model.generator(hidden[:, -1])

        scores[:, pad] = float("-inf")
        scores[:, bos] = float("-inf")

        next_id = scores.argmax(dim=-1)

        next_id = torch.where(
            finished,
            torch.full_like(next_id, eos),
            next_id
        )

        generated = torch.cat(
            [generated, next_id[:, None]],
            dim=1
        )

        finished = finished | (next_id == eos)

        if bool(finished.all()):
            break

    outputs = []

    for row in generated.tolist():

        ids = []

        for token in row[1:]:

            if token == eos:
                break

            if token not in (pad, bos):
                ids.append(token)

        outputs.append(tokenizer.decode(ids))

    return outputs


@torch.no_grad()
def beam_search_batch(
    model,
    src,
    src_mask,
    tokenizer,
    beam=4,
    length_penalty=0.6,
    max_new_tokens=128
):
    """Batched beam search with the paper's length penalty.

    All beams of one sentence share the same encoder memory, so only the
    generated token rows are reordered between steps — no memory gather.
    """
    if beam < 1:
        raise ValueError("beam must be positive")
    if max_new_tokens < 1:
        raise ValueError("max_new_tokens must be positive")

    model.eval()

    device = src.device
    size = src.size(0)
    bos = tokenizer.bos_id()
    eos = tokenizer.eos_id()
    pad = tokenizer.pad_id()
    vocab = model.generator.proj.out_features

    memory = model.encode(src, src_mask)
    memory = memory.repeat_interleave(beam, dim=0)
    if src_mask is not None:
        mem_mask = src_mask.repeat_interleave(beam, dim=0)
    else:
        mem_mask = None

    tokens = torch.full(
        (size * beam, 1),
        bos,
        dtype=torch.long,
        device=device
    )
    scores = torch.full((size, beam), -1e9, device=device)
    scores[:, 0] = 0.0
    lengths = torch.ones(size, beam, dtype=torch.long, device=device)
    done = torch.zeros(size, beam, dtype=torch.bool, device=device)

    for _ in range(max_new_tokens):

        mask = subsequent_mask(tokens.size(1)).to(device)

        hidden = model.decode(memory, mem_mask, tokens, mask)

        log_probs = model.generator(hidden[:, -1]).view(size, beam, vocab)
        log_probs = log_probs.clone()
        log_probs[:, :, pad] = -1e9
        log_probs[:, :, bos] = -1e9

        candidates = (scores.unsqueeze(-1) + log_probs).reshape(size, beam * vocab)
        top_scores, top_index = candidates.topk(beam, dim=1)

        parent = top_index // vocab
        next_token = top_index % vocab

        parent_done = done.gather(1, parent)
        next_token = torch.where(parent_done, torch.full_like(next_token, eos), next_token)
        top_scores = torch.where(parent_done, scores.gather(1, parent), top_scores)

        index = parent.unsqueeze(-1).expand(-1, -1, tokens.size(1))
        tokens = tokens.view(size, beam, -1).gather(1, index).reshape(size * beam, -1)
        tokens = torch.cat([tokens, next_token.reshape(size * beam, 1)], dim=1)

        lengths = lengths.gather(1, parent) + (~parent_done).long()
        scores = top_scores
        done = parent_done | (next_token == eos)

        if bool(done.all()):
            break

    penalty = lengths.float().clamp(min=1).pow(length_penalty)
    best = (scores / penalty).argmax(dim=1)
    rows = tokens.view(size, beam, -1)

    outputs = []

    for item in range(size):

        ids = []

        for token in rows[item, int(best[item])].tolist()[1:]:

            if token == eos:
                break

            if token not in (pad, bos):
                ids.append(token)

        outputs.append(tokenizer.decode(ids))

    return outputs

