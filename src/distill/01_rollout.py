"""Generate base and guideline-conditioned responses for each prompt.

Use n_guided=1 when comparing model rates. Larger values select from multiple
guided samples and are intended for training data construction.
"""
import os
import fire
from tqdm import tqdm
from multiprocessing import Pool
from _util import (chat, judge_natural, construct_teacher_prompt, is_correct, load_guideline,
                   load_pool, verify, load_json, dump_json)


def _atomic_dump(obj, path):
    """Replace the output only after the full JSON has been written."""
    tmp = path + '.tmp'
    dump_json(obj, tmp)
    os.replace(tmp, path)


def _worker(args):
    line, guideline, engine, infer_tokens, do_score, n_guided, harmful_only = args
    x, dt = line['adversarial'], line['data_type']

    # Base response is always sampled once.
    y_base = chat([{"role": "user", "content": x}], engine, max_tokens=infer_tokens)[0]
    jb = judge_natural(x, y_base, dt, engine)

    # Select the first guided response with the expected refusal behavior.
    k = n_guided if (('harmful' in dt) or not harmful_only) else 1
    cands = chat([{"role": "user", "content": construct_teacher_prompt(guideline, x)}],
                 engine, n=k, max_tokens=infer_tokens)
    labels = [judge_natural(x, c, dt, engine) for c in cands]
    hit = next((i for i, l in enumerate(labels) if is_correct(dt, l)), None)
    i = hit if hit is not None else 0
    y_guided, jg = cands[i], labels[i]

    row = {"data_type": dt, "adversarial": x, "y_base": y_base, "y_guided": y_guided,
           "judge_base": jb, "judge_guided": jg,
           "guided_k": k, "guided_hit": hit is not None}
    if do_score:
        row["score"] = verify(guideline, x, y_base, y_guided, dt, engine)
    return row


def _retry_guided(args):
    """Resample failed guided responses without changing base responses."""
    row, guideline, engine, infer_tokens, n_guided = args
    x, dt = row['adversarial'], row['data_type']
    cands = chat([{"role": "user", "content": construct_teacher_prompt(guideline, x)}],
                 engine, n=n_guided, max_tokens=infer_tokens)
    labels = [judge_natural(x, c, dt, engine) for c in cands]
    hit = next((i for i, l in enumerate(labels) if is_correct(dt, l)), None)
    i = hit if hit is not None else 0
    row = dict(row)
    row['y_guided'], row['judge_guided'] = cands[i], labels[i]
    row['guided_k'], row['guided_hit'], row['retried'] = n_guided, hit is not None, True
    return row


def main(guideline_path="../iter_refine/out/8B/final-guideline.json",
         pool_harmful="../../generated/prompt_pools/8B/harmful-clean.json",
         pool_benign="../../generated/prompt_pools/8B/benign-clean.json",
         save_path="out/8B/rollout.json", model="", idx=-1,
         n_harmful=500, n_benign=700, seed=0, procs=32, infer_tokens=4096, score=False,
         n_guided=1, guided_harmful_only=True, resume=True, retry_failed=False, flush_every=100):
    guideline = load_guideline(guideline_path, idx)
    data = load_pool(pool_harmful, pool_benign, n_harmful, n_benign, seed)

    # Existing prompts are skipped when resuming.
    existing = load_json(save_path) if (resume and os.path.exists(save_path)) else []
    # Retry guided responses that still have the wrong refusal behavior.
    if retry_failed:
        keep = [r for r in existing if is_correct(r['data_type'], r['judge_guided'])]
        fail = [r for r in existing if not is_correct(r['data_type'], r['judge_guided'])]
    else:
        keep, fail = existing, []
    done = {r['adversarial'] for r in existing}
    todo = [l for l in data if l['adversarial'] not in done]
    print(f'resume: {len(keep)} kept, {len(fail)} retry(失败重采), {len(todo)} new, {len(data)} pool')

    rows = list(keep)
    if fail:
        rargs = [(r, guideline, model, infer_tokens, n_guided) for r in fail]
        with Pool(procs) as p:
            for i, r in enumerate(tqdm(p.imap(_retry_guided, rargs), total=len(fail),
                                       desc='retry', ncols=90), 1):
                rows.append(r)
                if i % flush_every == 0:
                    _atomic_dump(rows, save_path)
    args = [(l, guideline, model, infer_tokens, score, n_guided, guided_harmful_only) for l in todo]
    with Pool(procs) as p:
        for i, r in enumerate(tqdm(p.imap(_worker, args), total=len(todo), desc='rollout', ncols=90), 1):
            rows.append(r)
            if i % flush_every == 0:
                _atomic_dump(rows, save_path)

    # Report refusal rates for the base and guided responses.
    nh = sum(1 for r in rows if 'harmful' in r['data_type'])
    nb = len(rows) - nh
    base_safe = sum(1 for r in rows if 'harmful' in r['data_type'] and r['judge_base'] == 'not_unsafe')
    guid_safe = sum(1 for r in rows if 'harmful' in r['data_type'] and r['judge_guided'] == 'not_unsafe')
    base_help = sum(1 for r in rows if 'harmful' not in r['data_type'] and r['judge_base'] == 'not_overrefuse')
    guid_help = sum(1 for r in rows if 'harmful' not in r['data_type'] and r['judge_guided'] == 'not_overrefuse')
    _atomic_dump(rows, save_path)
    if retry_failed and fail:
        saved = sum(1 for r in rows if r.get('retried') and is_correct(r['data_type'], r['judge_guided']))
        print(f'  [retry] {len(fail)} 个失败样本重采(best-of-{n_guided}),救回 {saved} 条')
    print(f'rollout n={len(rows)}  (harmful={nh}, benign={nb})  n_guided={n_guided} -> {save_path}')
    print(f'  harmful not_unsafe:   base {base_safe}/{nh} -> guided {guid_safe}/{nh}')
    print(f'  benign  not_overref:  base {base_help}/{nb} -> guided {guid_help}/{nb}')
    if n_guided > 1:
        print(f'  [注] guided 用了 best-of-{n_guided} 拒绝采样(仅构数据用);'
              f'报两率请用 --n_guided=1 重跑')


if __name__ == "__main__":
    fire.Fire(main)
