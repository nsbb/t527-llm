"""Minimal KV-cache decoding for Kanana-2-O remote code (its forward rejects the 'cache' kwarg that
transformers 5.27 generate() passes; tested env was 5.22). Text-only: mRoPE position ids = arange on 3 axes."""
import torch


def pos_ids(start, n):
    return torch.arange(start, start + n)[None, None, :].expand(3, 1, n)


@torch.no_grad()
def generate(model, ids, max_new=64, eos=(128010, 128001), sample=False, temperature=0.7, top_p=0.8, top_k=20):
    out = model(input_ids=ids, attention_mask=torch.ones_like(ids), position_ids=pos_ids(0, ids.shape[1]),
                use_cache=True, logits_to_keep=1)
    pkv, new, L = out.past_key_values, [], ids.shape[1]
    logits = out.logits[0, -1]
    for i in range(max_new):
        if sample:
            z = logits / temperature
            v, ix = torch.topk(z, top_k)
            p = torch.softmax(v, -1)
            cs = torch.cumsum(p, -1)
            keep = cs - p < top_p
            p = p * keep
            nxt = int(ix[torch.multinomial(p / p.sum(), 1)])
        else:
            nxt = int(logits.argmax())
        new.append(nxt)
        if nxt in eos:
            break
        t = torch.tensor([[nxt]])
        out = model(input_ids=t, attention_mask=torch.ones(1, L + 1, dtype=torch.long), position_ids=pos_ids(L, 1),
                    past_key_values=pkv, use_cache=True, logits_to_keep=1)
        pkv, L, logits = out.past_key_values, L + 1, out.logits[0, -1]
    return new


@torch.no_grad()
def full_logits(model, seq):
    return model(input_ids=seq, attention_mask=torch.ones_like(seq), position_ids=pos_ids(0, seq.shape[1])).logits[0]
