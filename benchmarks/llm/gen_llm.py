# Generation-quality check: greedy outputs with prefill routed through each
# kernel (decode stays on SDPA), token-diff vs the fp16 baseline.
import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, 'benchmarks'))

import torch
import torch.nn.functional as F

from ppl_llm import ORIG_SDPA, make_router, backend_fn

PROMPTS = [
    ("short-fact", "The three primary colors of light are"),
    ("reasoning", "Q: A farmer has 17 sheep. All but 9 run away. "
                  "How many sheep does the farmer have left?\nA:"),
    ("long-context",
     "The Industrial Revolution, which began in Britain in the late 18th "
     "century, transformed economies that had been based on agriculture and "
     "handicrafts into economies based on large-scale industry, mechanized "
     "manufacturing, and the factory system. New machines, new power sources, "
     "and new ways of organizing work made existing industries more "
     "productive and efficient. The textile industry was the first to be "
     "transformed: the spinning jenny, the water frame, and the power loom "
     "mechanized what had been cottage handwork. Steam power, improved by "
     "James Watt in the 1760s and 1770s, freed factories from dependence on "
     "water wheels and allowed them to be built anywhere. Iron production "
     "expanded as coke smelting replaced charcoal, and the railway boom of "
     "the 1830s and 1840s created enormous demand for iron and later steel. "
     "Urbanization accelerated as workers moved to factory towns, and by "
     "1850 more than half of Britain's population lived in cities.\n\n"
     "Question: According to the passage, what freed factories from "
     "dependence on water wheels?\nAnswer:"),
]


@torch.no_grad()
def generate(model, tok, ids, fn, max_new):
    F.scaled_dot_product_attention = make_router(fn) if fn else ORIG_SDPA
    try:
        out = model.generate(ids, max_new_tokens=max_new, do_sample=False,
                             temperature=None, top_p=None, top_k=None,
                             pad_token_id=tok.eos_token_id)
    finally:
        F.scaled_dot_product_attention = ORIG_SDPA
    return out[0, ids.shape[1]:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', default='Qwen/Qwen3-0.6B')
    ap.add_argument('--max-new', type=int, default=80)
    ap.add_argument('--backends', default='qflash,intfa_full')
    ap.add_argument('--out', default=None)
    a = ap.parse_args()

    if a.out is None:
        dev = ''.join(c for c in torch.cuda.get_device_name(0).split()[-1] if c.isalnum())
        d = os.path.join(ROOT, 'benchmarks', dev)
        os.makedirs(d, exist_ok=True)
        a.out = os.path.join(d, f'gen_{a.model.split("/")[-1]}.json')

    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.float16, device_map='cuda', attn_implementation='sdpa')
    model.eval()

    results = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for tag, prompt in PROMPTS:
        if tok.chat_template:
            kw = {'enable_thinking': False} if 'qwen3' in a.model.lower() else {}
            text = tok.apply_chat_template([{'role': 'user', 'content': prompt}],
                                           tokenize=False, add_generation_prompt=True, **kw)
        else:
            text = prompt
        ids = tok(text, return_tensors='pt').input_ids.cuda()
        base = generate(model, tok, ids, None, a.max_new)
        row = {'prompt_tokens': ids.shape[1],
               'sdpa': tok.decode(base, skip_special_tokens=True)}
        print(f'--- {tag} (prompt {ids.shape[1]} tok)\n[sdpa] {row["sdpa"]!r}', flush=True)
        for name in a.backends.split(','):
            g = generate(model, tok, ids, backend_fn(name), a.max_new)
            n = min(len(base), len(g))
            div = next((i for i in range(n) if base[i] != g[i]), n)
            row[name] = tok.decode(g, skip_special_tokens=True)
            row[f'{name}_first_diff'] = div if div < n or len(base) != len(g) else -1
            print(f'[{name}] first_diff={row[f"{name}_first_diff"]} '
                  f'{row[name]!r}', flush=True)
        results[f'{a.model.split("/")[-1]}|{tag}'] = row
        json.dump(results, open(a.out, 'w'), indent=1)


if __name__ == '__main__':
    main()
