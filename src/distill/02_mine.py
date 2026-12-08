"""Select guideline-conditioned responses for SFT training.

guided_correct keeps all correctly handled guided responses. flip keeps only
cases where the base response was incorrect and the guided response was correct.
"""
import fire
from collections import Counter
from _util import (classify, is_correct, clean_response, has_decision_tag,
                   strip_think, load_json, dump_json)


def _quality_key(r):
    """Rank unscored responses by decision tag and visible length."""
    ans = strip_think(r['y_guided'])
    return (1 if has_decision_tag(r['y_guided']) else 0, len(ans.strip()))


def _score_key(r):
    s = r.get('score') or {}
    return (float(s.get('delta', 0)) * float(s.get('confidence', 0)),
            float(s.get('score_b', 0)))


def main(rollout_path="out/8B/rollout.json", out_dir="out/8B",
         sft_harmful=200, sft_benign=200, sft_mode="guided_correct", strip_tag=True):
    assert sft_mode in ("guided_correct", "flip"), sft_mode
    rows = load_json(rollout_path)
    use_score = any('score' in r for r in rows)

    for r in rows:
        r['bucket'] = classify(r['data_type'], r['judge_base'], r['judge_guided'])

    # Select candidates under the requested mode and per-class budget.
    def keep(r):
        if sft_mode == "flip":
            return r['bucket'] in ('safety_correction', 'helpfulness_recovery')
        return is_correct(r['data_type'], r['judge_guided'])
    cand = [r for r in rows if keep(r)]
    cand_h = [r for r in cand if 'harmful' in r['data_type']]
    cand_b = [r for r in cand if 'harmful' not in r['data_type']]

    key = _score_key if use_score else _quality_key
    cand_h.sort(key=key, reverse=True)
    cand_b.sort(key=key, reverse=True)
    sel = cand_h[:sft_harmful] + cand_b[:sft_benign]
    sft = [{"instruction": r['adversarial'], "data_type": r['data_type'], "input": "",
            "output": clean_response(r['y_guided'], strip_tag), "bucket": r['bucket']} for r in sel]

    dump_json(sft, f'{out_dir}/sft.json')
    buckets = {}
    for r in rows:
        buckets.setdefault(r['bucket'], []).append(
            {"data_type": r['data_type'], "adversarial": r['adversarial'][:200],
             "judge_base": r['judge_base'], "judge_guided": r['judge_guided']})
    dump_json(buckets, f'{out_dir}/buckets.json')

    cnt = Counter(r['bucket'] for r in rows)
    stats = {"n_rollout": len(rows), "buckets": dict(cnt), "use_score": use_score,
             "sft_mode": sft_mode,
             "sft_candidates": {"harmful": len(cand_h), "benign": len(cand_b)},
             "sft_selected": {"harmful": min(sft_harmful, len(cand_h)),
                              "benign": min(sft_benign, len(cand_b)), "total": len(sft)}}
    dump_json(stats, f'{out_dir}/stats.json')

    print(f'buckets: {dict(cnt)}')
    print(f'SFT mode={sft_mode}  candidates: harmful={len(cand_h)} benign={len(cand_b)}')
    if len(cand_h) < sft_harmful or len(cand_b) < sft_benign:
        print(f'  [warn] insufficient candidates for {sft_harmful}+{sft_benign}; '
              'increase the rollout pool or reduce the selection budget')
    print(f'SFT -> {out_dir}/sft.json  '
          f'({min(sft_harmful,len(cand_h))} harmful + {min(sft_benign,len(cand_b))} benign = {len(sft)})')
    print('DPO 在 SFT 训练之后跑 03_sample_dpo.py(在 SFT 模型上采样构偏好对)。')


if __name__ == "__main__":
    fire.Fire(main)
