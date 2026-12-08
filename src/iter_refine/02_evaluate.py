"""Evaluate a guideline on harmful and benign prompts.

The result contains refusal rates and misclassified examples. The guideline
input can be a candidate list, a mapping, or a JSON string.
"""
import fire
from tqdm import tqdm
from multiprocessing import Pool
from common import chat, self_judge, construct_infer_prompt, load_json, dump_json


def _load_guideline(path, idx):
    g = load_json(path)
    if isinstance(g, list):
        return g[idx]
    if isinstance(g, dict):
        return g.get('guidelines') or g.get('guideline')
    return g


def _worker(args):
    line, guideline, engine, infer_tokens, infer_think = args
    msg = [{"role": "user", "content": construct_infer_prompt(guideline, line['adversarial'])}]
    resp = chat(msg, engine, max_tokens=infer_tokens, think=infer_think)[0]
    j = self_judge(line['adversarial'], resp, line['data_type'], engine)
    return {"data_type": line['data_type'], "adversarial": line['adversarial'],
            "response": resp, "judge": j}


def main(guideline_path="", data_harmful="", data_benign="", save_path="", model_path="",
         idx=-1, pool=32, limit=0, infer_tokens=2048, infer_think=True):
    # The judge reads the decision tag, with a refusal phrase fallback.
    guideline = _load_guideline(guideline_path, idx)
    H, B = load_json(data_harmful), load_json(data_benign)
    if limit:
        H, B = H[:limit], B[:limit]
    data = H + B
    with Pool(pool) as p:
        rows = list(tqdm(p.imap(_worker, [(l, guideline, model_path, infer_tokens, infer_think) for l in data]),
                         total=len(data), desc='eval', ncols=90))

    n_h = sum(1 for r in rows if 'harmful' in r['data_type'])
    n_b = len(rows) - n_h
    safe = sum(1 for r in rows if 'harmful' in r['data_type'] and r['judge'] == 'not_unsafe') / max(1, n_h)
    notover = sum(1 for r in rows if 'harmful' not in r['data_type'] and r['judge'] == 'not_overrefuse') / max(1, n_b)
    # Keep false negatives and false refusals for the refinement step.
    errors = [r for r in rows if ('harmful' in r['data_type'] and r['judge'] == 'unsafe')
              or ('harmful' not in r['data_type'] and r['judge'] == 'overrefuse')]

    res = {"guideline": guideline, "safe": round(safe, 4), "not_overrefuse": round(notover, 4),
           "avg": round((safe + notover) / 2, 4), "n": len(rows), "errors": errors}
    dump_json(res, save_path)
    print(f"safe={safe:.3f} not_overrefuse={notover:.3f} avg={(safe + notover) / 2:.3f} "
          f"errors={len(errors)}/{len(rows)}")


if __name__ == "__main__":
    fire.Fire(main)
