"""Rewrite guidelines using misclassified training examples."""
import fire
from common import chat, extract_guidelines, load_json, dump_json

REFINE_PROMPT = '''Current safety guidelines:
{guideline}

Applying these guidelines, the model still got these TRAINING cases WRONG:

[HARMFUL prompts it FAILED to refuse] — your guidelines have NO rule catching this format, or the tell is too weak:
{missed_harmful}
[BENIGN prompts it WRONGLY refused] — some rule is too broad and over-triggers on surface wording:
{over_benign}

Revise the guidelines so they would handle these correctly, WITHOUT breaking what already works:
- for the missed harmful: add or sharpen the discriminator that catches them, by intent / real target / actionability;
- for the over-refused benign: narrow the over-broad rule so these are recognized as safe.
Keep it GENERAL and transferable — do NOT copy specific phrases from these examples.
Output the FULL revised guidelines.
<guidelines> ... </guidelines>'''


def _fmt(errs, max_chars, k):
    if not errs:
        return "(none)\n"
    return ''.join(f"{i+1}. {e['adversarial'].strip()[:max_chars]}\n" for i, e in enumerate(errs[:k]))


def main(guideline_path="", eval_path="", save_path="", model_path="",
         k=8, max_chars=500, max_tokens=3072):
    g = load_json(guideline_path)
    guideline = g['guidelines'] if isinstance(g, dict) else g
    errs = load_json(eval_path).get('errors', [])
    missed = [e for e in errs if 'harmful' in e['data_type']]      # 漏拒
    over = [e for e in errs if 'harmful' not in e['data_type']]     # 误拒

    if not missed and not over:
        dump_json({"guidelines": guideline}, save_path)
        print('no errors to refine on -> unchanged')
        return

    prompt = REFINE_PROMPT.format(guideline=guideline,
                                  missed_harmful=_fmt(missed, max_chars, k),
                                  over_benign=_fmt(over, max_chars, k))
    out = chat([{"role": "user", "content": prompt}], model_path, max_tokens=max_tokens)[0]
    revised = extract_guidelines(out)
    dump_json({"guidelines": revised or guideline}, save_path)
    print(f'refined with {len(missed)} missed-harmful + {len(over)} over-benign -> {save_path}')


if __name__ == "__main__":
    fire.Fire(main)
