import os
import glob

import fire


def _eval(data_path, save_path):
    os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
    os.system(f'python eval_wild.py --data_path={data_path} --save_path={save_path}')


def _default():
    """Evaluate the configured model and method combinations."""
    models = ['14B', '8B', '4B']
    methods = ['Vanilla', 'OpenAI-Policy', 'Claude-Policy', 'SafetyPrompt-Policy',
               'baseline-icl-a', 'baseline-icl-b', 'self-align-sft', 'self-align-dpo']
    for model in models:
        for method in methods:
            _eval(f'../../results/{model}/{model}-{method}.json',
                  f'../../eval_results/{model}/{model}-{method}.json')


def _save_path_for(data_path, input_dir, output_dir):
    """Choose an output path, preserving the input layout when possible."""
    if output_dir:
        return os.path.join(output_dir, os.path.relpath(data_path, input_dir))
    p = os.path.abspath(data_path)
    seg = f'{os.sep}results{os.sep}'
    if seg in p:
        return p.replace(seg, f'{os.sep}eval_results{os.sep}', 1)
    return data_path


def main(input_dir='', output_dir='', recursive=True):
    """Evaluate the default matrix or JSON files under input_dir."""
    # Resolve paths before changing to the script directory.
    input_dir = os.path.abspath(input_dir) if input_dir else ''
    output_dir = os.path.abspath(output_dir) if output_dir else ''
    os.chdir(os.path.dirname(os.path.abspath(__file__)))

    if not input_dir:
        _default()
        return

    pattern = os.path.join(input_dir, '**', '*.json') if recursive else os.path.join(input_dir, '*.json')
    files = sorted(f for f in glob.glob(pattern, recursive=recursive)
                   if not os.path.basename(f).startswith('._'))
    # Exclude results written inside the input tree.
    todo = [f for f in files
            if not (output_dir and os.path.abspath(f).startswith(output_dir + os.sep))]
    print(f'{len(todo)} json files under {input_dir} (recursive={recursive})')
    for data_path in todo:
        _eval(data_path, _save_path_for(data_path, input_dir, output_dir))


if __name__ == '__main__':
    fire.Fire(main)
