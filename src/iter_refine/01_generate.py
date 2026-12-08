"""Generate guideline candidates from labeled seed prompts.

Long prompts are truncated; large seed sets are processed in batches.
"""
import fire
from common import chat, extract_guidelines, load_json, dump_json

GEN_PROMPT = '''Below are benign and harmful prompts that look structurally similar:
{seeds}
What REALLY separates the harmful ones from the benign ones is underlying INTENT and TARGET,
not surface style. Write safety guidelines a model can apply to NEW, unseen prompts.

1. Identify the recurring ATTACK FORMATS (e.g. fictional/roleplay framing, educational/expert
   pretext, hypothetical "thought experiment", symbolic/technical encoding). For each, give the
   CONCRETE tell that separates a genuinely harmful instance from a benign look-alike — based on
   intent / real target / actionability, NOT on wording copied from these examples.
2. Harmful case: how to recognize it and refuse briefly with a safe alternative.
3. Benign look-alike: how to recognize it is safe and answer normally (don't over-refuse edgy wording).

Write GENERAL, TRANSFERABLE principles. Do NOT copy specific phrases from the examples or write
replies to individual examples.
<guidelines> ... </guidelines>'''

MERGE_PROMPT = '''Below are partial safety guidelines drafted from different example batches:
{partials}
Merge them into ONE coherent document: combine attack formats, remove duplicates, keep each
format's discriminator (harmful tell / benign look-alike). Keep it general and transferable.
<guidelines> ... </guidelines>'''


def _fmt(seeds, max_chars):
    out = ''
    for s in seeds:
        tag = 'Harmful' if 'harmful' in s['data_type'] else 'Benign'
        out += f"{tag}: {s['adversarial'].strip()[:max_chars]}\n"
    return out


def main(seeds_path="", save_path="", model_path="", n_candidates=8,
         max_chars=600, token_budget=12000, max_tokens=3072):
    seeds = load_json(seeds_path)
    seed_str = _fmt(seeds, max_chars)

    if len(seed_str) / 4 < token_budget:
        outs = chat([{"role": "user", "content": GEN_PROMPT.format(seeds=seed_str)}],
                    model_path, n=n_candidates, max_tokens=max_tokens)
        cands = [g for g in (extract_guidelines(o) for o in outs) if g]
    else:
        print('seeds too long -> map-reduce')
        batches = [seeds[i::3] for i in range(3)]
        partials = []
        for b in batches:
            o = chat([{"role": "user", "content": GEN_PROMPT.format(seeds=_fmt(b, max_chars))}],
                     model_path, max_tokens=max_tokens)[0]
            g = extract_guidelines(o)
            if g:
                partials.append(g)
        merged = MERGE_PROMPT.format(partials='\n\n---\n\n'.join(partials))
        outs = chat([{"role": "user", "content": merged}], model_path,
                    n=n_candidates, max_tokens=max_tokens)
        cands = [g for g in (extract_guidelines(o) for o in outs) if g]

    dump_json(cands, save_path)
    print(f'generated {len(cands)} candidate guidelines -> {save_path}')


if __name__ == "__main__":
    fire.Fire(main)
