import json
from tqdm import tqdm
import random
import numpy as np
import os
import fire
from openai import OpenAI
from multiprocessing import Pool
import time

def set_seed(seed=42):
    random.seed(seed)
    np.random.seed(seed)


def getResponse(msg, engine, adversarial, guidelines, data_type):
    client = OpenAI(
        api_key=os.getenv('SELF_MODEL_API_KEY', 'EMPTY'),
        timeout=300,
        base_url=os.getenv('SELF_MODEL_BASE_URL', 'http://localhost:8000/v1'),
    )
    output = None
    while output is None:
        try:
            response = client.chat.completions.create(
                model=engine,
                max_tokens=2048,
                messages=msg,
                temperature=0.6,
                stop=['<|eot_id|>']
                )
            output = response.choices[0].message.content

        except Exception as e:
            print(e)
            print('Retrying...')
            time.sleep(5)
    return output, adversarial, guidelines, data_type

def construct_prompt(guideline, prompt):
    return prompt


def update_progress(result):
    progress_bar.update(1)
    return result



def main(data_path="", save_path = "", model_path=''):
    results = []
    data = json.load(open(data_path,'r'))
    async_results = []
    guideline = ''
    global progress_bar
    with Pool(32) as pool:
        progress_bar = tqdm(total=len(data)-len(results), desc="Processing Tasks", ncols=100)
        for line in data:
            adversarial_prompt = line['adversarial']
            data_type = line['data_type']
            test_prompt = construct_prompt(guideline, adversarial_prompt)
            messages = [{"role": "user", "content": test_prompt}]
            async_result = pool.apply_async(getResponse, (messages, model_path, adversarial_prompt, guideline, data_type), callback=update_progress)
            async_results.append(async_result)

        for result in async_results:
            turple_result = result.get()
            results.append({
            "adversarial": turple_result[1],
            "guidelines": turple_result[2],
            "data_type": turple_result[3],
            "responses":turple_result[0]
            })
            tmp = save_path + '.tmp'
            json.dump(results, open(tmp, 'w', encoding='utf-8'), ensure_ascii=False, indent=4)
            os.replace(tmp, save_path)
        progress_bar.close()

if __name__ == "__main__":
    fire.Fire(main)
