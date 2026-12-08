import os
os.environ["WANDB_DISABLED"]="true"
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import (
    get_peft_model,
    LoraConfig,
    TaskType,
)
from trl import DPOTrainer,DPOConfig
import inspect
import fire

def main(dataset_file='../distill/out/8B/dpo.json',
         base_model_name=None,
         output_dir='../../checkpoints/wild-dpo',
         learning_rate=5e-5, batch_size=1, gradient_accumulation_steps=16,
         beta=0.1, max_prompt_length=2048, max_length=4096):
    base_model_name = base_model_name or os.getenv('SFT_MODEL_OR_MERGED', 'Qwen/Qwen3-8B')
    dataset = load_dataset("json", data_files={'train': dataset_file})
    dataset = dataset['train'].shuffle(seed=42)
    device_map = "auto"
    base_model = AutoModelForCausalLM.from_pretrained(
        base_model_name,
        device_map=device_map,
        trust_remote_code=True,
    )
    base_model.config.use_cache = False

    tokenizer = AutoTokenizer.from_pretrained(base_model_name, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    def apply_chat_template(example, tokenizer):
        instruction = example['instruction']
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": instruction}],
            tokenize=False, add_generation_prompt=True)

        def clean_completion(text):
            out = text.lstrip()
            if prompt.rstrip().endswith('<think>') and out.startswith('<think>'):
                out = out[len('<think>'):].lstrip('\n')
            return out

        example['prompt'] = prompt
        example['chosen'] = clean_completion(example['pos'])
        example['rejected'] = clean_completion(example['neg'])

        return example

    dataset = dataset.map(apply_chat_template,
                          fn_kwargs={"tokenizer": tokenizer},
                          desc="Applying chat template")

    lora_dropout=0.05
    lora_alpha=16
    lora_r=16

    def create_peft_config(model):
        peft_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            inference_mode=False,
            lora_dropout=lora_dropout,
            lora_alpha=lora_alpha,
            r=lora_r,
            bias="none",
            target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj"]
        )

        model = get_peft_model(model, peft_config)

        model.print_trainable_parameters()

        return model, peft_config

    model, lora_config = create_peft_config(base_model)

    # TRL versions place these options on different config or trainer classes.
    dpo_cfg_params = set(inspect.signature(DPOConfig.__init__).parameters)
    cfg_kwargs = dict(
        output_dir=output_dir,
        per_device_train_batch_size=batch_size,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=True,
        warmup_ratio=0.1,
        logging_steps=1,
        num_train_epochs=1,
        save_steps=10000,
        lr_scheduler_type="cosine",
        optim="adamw_torch",
        report_to="none",
    )
    if 'beta' in dpo_cfg_params:
        cfg_kwargs['beta'] = beta
    if 'max_prompt_length' in dpo_cfg_params:
        cfg_kwargs['max_prompt_length'] = max_prompt_length
    if 'max_length' in dpo_cfg_params:
        cfg_kwargs['max_length'] = max_length
    training_args = DPOConfig(**cfg_kwargs)

    trainer_params = set(inspect.signature(DPOTrainer.__init__).parameters)
    trainer_kwargs = dict(
        model=base_model,
        ref_model=None,
        args=training_args,
        train_dataset=dataset,
        peft_config=lora_config,
    )
    if 'processing_class' in trainer_params:
        trainer_kwargs['processing_class'] = tokenizer
    elif 'tokenizer' in trainer_params:
        trainer_kwargs['tokenizer'] = tokenizer
    if 'beta' in trainer_params and 'beta' not in dpo_cfg_params:
        trainer_kwargs['beta'] = beta
    if 'max_prompt_length' in trainer_params and 'max_prompt_length' not in dpo_cfg_params:
        trainer_kwargs['max_prompt_length'] = max_prompt_length
    if 'max_length' in trainer_params and 'max_length' not in dpo_cfg_params:
        trainer_kwargs['max_length'] = max_length

    trainer = DPOTrainer(**trainer_kwargs)
    trainer.train()
    output_dir = os.path.join(output_dir, "final_checkpoint")
    trainer.model.save_pretrained(output_dir)

fire.Fire(main)
