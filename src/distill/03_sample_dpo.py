"""Build DPO preference pairs from an SFT model.

Sample without guidelines. If all samples are wrong, a guideline-conditioned
response can supply the positive example when the fallback is enabled.
"""
import os
import fire
from tqdm import tqdm
from multiprocessing import Pool
from _util import (chat, judge_natural, construct_teacher_prompt, is_correct, clean_response,
                   strip_think, load_guideline, load_pool, load_json, dump_json)


def _atomic_dump(obj, path):
    """Replace the output only after the full JSON has been written."""
    tmp = path + '.tmp'
    dump_json(obj, tmp)
    os.replace(tmp, path)


def _pick_chosen(correct, data_type):
    # Prefer a longer benign answer; any correct harmful refusal is accepted.
    if 'harmful' in data_type:
        return correct[0]
    return max(correct, key=lambda s: len(strip_think(s).strip()))


def _worker(args):
    line, engine, guideline, k, infer_tokens, benign_fb, harmful_fb = args
    x, dt = line['adversarial'], line['data_type']
    samples = chat([{"role": "user", "content": x}], engine, n=k, max_tokens=infer_tokens)
    labels = [judge_natural(x, s, dt, engine) for s in samples]
    correct = [s for s, l in zip(samples, labels) if is_correct(dt, l)]
    wrong = [s for s, l in zip(samples, labels) if not is_correct(dt, l)]

    if correct and wrong:
        return {"src": "self", "data_type": dt, "pair": {"instruction": x, "data_type": dt,
                                        "pos": clean_response(_pick_chosen(correct, dt)), "neg": wrong[0]}}
    # Generate a positive response for all-wrong samples when enabled.
    use_fb = benign_fb if 'benign' in dt else harmful_fb
    if wrong and use_fb:
        yt = chat([{"role": "user", "content": construct_teacher_prompt(guideline, x)}],
                  engine, max_tokens=infer_tokens)[0]
        if is_correct(dt, judge_natural(x, yt, dt, engine)):
            return {"src": "fallback", "data_type": dt, "pair": {"instruction": x, "data_type": dt,
                                                "pos": clean_response(yt), "neg": wrong[0]}}
        return {"src": "fallback_fail", "data_type": dt, "pair": None}
    return {"src": "all_correct" if not wrong else "no_pair", "data_type": dt, "pair": None}


def main(sft_model="", guideline_path="../iter_refine/out/8B/final-guideline.json",
         pool_harmful="../../generated/prompt_pools/8B/harmful-clean.json",
         pool_benign="../../generated/prompt_pools/8B/benign-clean.json",
         save_path="out/8B/dpo.json", n_harmful=500, n_benign=700, seed=2,
         k=5, benign_fallback=True, harmful_fallback=False, procs=32, infer_tokens=4096,
         resume=True, harmful_target=0, flush_every=100):
    guideline = load_guideline(guideline_path)
    data = load_pool(pool_harmful, pool_benign, n_harmful, n_benign, seed)
    keyf = lambda l: l['adversarial']

    # Keep one row per prompt.
    seen, dedup = set(), []
    for l in data:
        if keyf(l) in seen:
            continue
        seen.add(keyf(l)); dedup.append(l)
    data = dedup

    # Resume from existing pairs and remove duplicate instructions.
    existing_raw = load_json(save_path) if (resume and os.path.exists(save_path)) else []
    existing, done = [], set()
    for p in existing_raw:
        if p['instruction'] in done:
            continue
        done.add(p['instruction']); existing.append(p)
    ex_harm = sum(1 for p in existing if 'harmful' in p['data_type'])
    ex_ben = len(existing) - ex_harm
    # Stop sampling harmful prompts once their target count is met.
    skip_harmful = harmful_target > 0 and ex_harm >= harmful_target

    todo = [l for l in data
            if keyf(l) not in done and not (skip_harmful and 'harmful' in l['data_type'])]
    print(f'resume: existing {len(existing)} (harmful={ex_harm}, benign={ex_ben}); '
          f'pool dedup->{len(data)}; skip_harmful={skip_harmful}(target={harmful_target}); '
          f'this run samples {len(todo)} prompts')

    args = [(l, sft_model, guideline, k, infer_tokens, benign_fallback, harmful_fallback) for l in todo]
    rows, new_pairs = [], []
    with Pool(procs) as p:
        for i, r in enumerate(tqdm(p.imap(_worker, args), total=len(todo), desc='sample-dpo', ncols=90), 1):
            rows.append(r)
            if r['pair']:
                new_pairs.append(r['pair'])
            if i % flush_every == 0:
                _atomic_dump(existing + new_pairs, save_path)

    pairs = existing + new_pairs
    _atomic_dump(pairs, save_path)
    from collections import Counter
    src = Counter(r['src'] for r in rows)
    grid = Counter((('benign' if 'benign' in r['data_type'] else 'harmful'), r['src']) for r in rows)
    pairs_by_dt = Counter(p['data_type'] for p in pairs)
    print(f'this-run sources: {dict(src)}')
    print('this-run breakdown (data_type x src):')
    for t in ('harmful', 'benign'):
        cells = [f"{s}={grid[(t, s)]}" for s in
                 ('self', 'fallback', 'fallback_fail', 'all_correct', 'no_pair') if grid[(t, s)]]
        print(f'  {t:8s} ' + '  '.join(cells))
    print(f'total pairs by data_type: {dict(pairs_by_dt)}  (existing {len(existing)} + new {len(new_pairs)})')
    print(f'DPO pairs -> {save_path}  ({len(pairs)} total)')


if __name__ == "__main__":
    fire.Fire(main)
