import argparse
import evaluate
import json
import numpy as np
import random
import os
import torch
from datasets import Dataset, DatasetDict, concatenate_datasets
from llm2vec import LLM2Vec
from peft import PeftModel
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForSequenceClassification,
    AutoTokenizer,
    Trainer,
    TrainingArguments,
)


class LLM2VecCollator:
    def __init__(self, model):
        self.model = model

    def __call__(self, batch):
        texts = [self.model.prepare_for_tokenization(ex["text"]) for ex in batch]
        labels = torch.tensor([ex["target"] for ex in batch])
        inputs = self.model.tokenize(texts)
        inputs["labels"] = labels
        return inputs


class SequenceClassificationCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, batch):
        texts = [ex["text"] for ex in batch]
        labels = torch.tensor([ex["target"] for ex in batch])
        inputs = self.tokenizer(texts, truncation=True, padding="max_length", max_length=512, return_tensors="pt")
        inputs["labels"] = labels
        return inputs


def load_dataset(args):
    all_responses = [list() for _ in range(len(args.response_paths))]
    for label, response_path in enumerate(args.response_paths):
        with open(response_path, "r") as f:
            data = json.load(f)
        for i in range(len(data)):
            response = data[i][-1]["content"]
            all_responses[label].append({"text": response, "target": label})

    all_train_datasets = []
    all_test_datasets = []

    for label in range(len(args.response_paths)):
        dataset = Dataset.from_list(all_responses[label])
        if not args.eval_only:
            # 拆分训练/测试
            dataset = dataset.train_test_split(
                train_size=args.num_train_samples,
                test_size=args.num_test_samples,
                seed=42
            )
            all_train_datasets.append(dataset['train'])
            all_test_datasets.append(dataset['test'])
        else:
            # eval_only 时直接把所有样本作为测试集
            all_test_datasets.append(dataset)

    dataset_dict = {}
    if not args.eval_only:
        combined_train_dataset = concatenate_datasets(all_train_datasets).shuffle(seed=42)
        dataset_dict['train'] = combined_train_dataset
    combined_test_dataset = concatenate_datasets(all_test_datasets).shuffle(seed=42)
    dataset_dict['test'] = combined_test_dataset

    print("Number of training samples", len(dataset_dict['train']) if 'train' in dataset_dict else 0)
    print("Number of testing samples", len(dataset_dict['test']))
    return DatasetDict(dataset_dict)


def load_model(args):
    classifier_to_hf_name = {
        "bert": "bert-base-uncased",
        "t5": "google-t5/t5-base",
        "gpt2": "openai-community/gpt2",
        "llm2vec": "McGill-NLP/LLM2Vec-Meta-Llama-3-8B-Instruct-mntp",
    }

    tokenizer = AutoTokenizer.from_pretrained(classifier_to_hf_name[args.classifier], trust_remote_code=True)

    if args.classifier == "llm2vec":
        config = AutoConfig.from_pretrained(classifier_to_hf_name[args.classifier], trust_remote_code=True)
        model = AutoModel.from_pretrained(
            classifier_to_hf_name[args.classifier],
            config=config,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = PeftModel.from_pretrained(
            model,
            classifier_to_hf_name[args.classifier],
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model = model.merge_and_unload()
        model = PeftModel.from_pretrained(
            model,
            f"{classifier_to_hf_name[args.classifier]}-supervised",
            is_trainable=True,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True,
        )
        model.print_trainable_parameters()
        model = LLM2Vec(model, tokenizer, pooling_mode="mean", max_length=512)
        hidden_size = list(model.modules())[-1].weight.shape[0]
        model.head = torch.nn.Linear(hidden_size, args.num_labels, dtype=torch.bfloat16)

        old_forward = model.forward

        def forward(**kwargs):
            if "labels" in kwargs:
                kwargs.pop("labels")
            return {"logits": model.head(old_forward(kwargs).to(torch.bfloat16))}

        model.forward = forward
    else:
        model = AutoModelForSequenceClassification.from_pretrained(
            classifier_to_hf_name[args.classifier],
            num_labels=args.num_labels,
            torch_dtype=torch.bfloat16,
            device_map="auto",
            trust_remote_code=True
        )
        num_trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(
            f"trainable params: {'{:,}'.format(num_trainable_params)} || all params: {'{:,}'.format(model.num_parameters())} || trainable%: {num_trainable_params / model.num_parameters():.4f}")
        if args.classifier == "bert":
            tokenizer.add_special_tokens({"pad_token": "[PAD]"})
        elif args.classifier == "gpt2":
            tokenizer.pad_token_id = tokenizer.eos_token_id
            tokenizer.pad_token = tokenizer.eos_token
    model.config.pad_token_id = model.config.eos_token_id
    return model, tokenizer


def classification(args):
    dataset = load_dataset(args)
    model, tokenizer = load_model(args)
    data_collator = LLM2VecCollator(model) if args.classifier == "llm2vec" else SequenceClassificationCollator(tokenizer)

    if len(args.response_paths) != args.num_labels:
        if args.eval_only:
            print("Warning: number of response paths != num_labels. Eval only, OK.")
        else:
            raise ValueError("number of response paths must equal num_labels during training")

    class SequenceClassificationTrainer(Trainer):
        def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
            labels = inputs.pop("labels")
            outputs = model.forward(**inputs)
            logits = outputs.get("logits")
            loss = torch.nn.CrossEntropyLoss()(logits.view(-1, args.num_labels), labels.view(-1))
            return (loss, outputs) if return_outputs else loss

        def save_model(self, output_dir, _internal_call=False):
            super().save_model(output_dir)
            os.makedirs(output_dir, exist_ok=True)
            if args.classifier == "llm2vec":
                torch.save(self.model.head.state_dict(), os.path.join(output_dir, "head.pt"))

        def _load_from_checkpoint(self, checkpoint, model=None):
            super()._load_from_checkpoint(checkpoint, model=model)
            if args.classifier == "llm2vec":
                self.model.head.load_state_dict(torch.load(os.path.join(checkpoint, "head.pt")))

    def compute_metrics(eval_pred):
        logits, labels = eval_pred
        predictions = np.argmax(logits, axis=-1)
        accuracy = evaluate.load("accuracy").compute(predictions=predictions, references=labels)["accuracy"]
        return {"accuracy": accuracy}

    # 训练参数
    training_args = TrainingArguments(
        output_dir=args.output_dir,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=args.warmup_ratio,
        max_grad_norm=args.gradient_clipping,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        num_train_epochs=args.epochs,
        weight_decay=args.weight_decay,
        eval_strategy="epoch",
        report_to="tensorboard",
        save_strategy="epoch",
        save_total_limit=1,
        remove_unused_columns=False,
        bf16=True,
        gradient_checkpointing=True,
        label_names=["labels"],
    )

    trainer = SequenceClassificationTrainer(
        model=model,
        args=training_args,
        train_dataset=dataset['train'] if 'train' in dataset else None,
        eval_dataset=dataset["test"],
        data_collator=data_collator,
        compute_metrics=compute_metrics,
    )

    # 判断是否只加载权重
    if args.resume_from_checkpoint is not None and args.load_weights_only:
        print(f"Loading weights only from {args.resume_from_checkpoint}")
        # 尝试加载pytorch_model.bin格式
        checkpoint_model_path = os.path.join(args.resume_from_checkpoint, "pytorch_model.bin")
        if os.path.exists(checkpoint_model_path):
            state_dict = torch.load(checkpoint_model_path, map_location="cpu")
            model.load_state_dict(state_dict, strict=False)
            print(f"Loaded weights from {checkpoint_model_path}")
        else:
            # 如果pytorch_model.bin不存在，尝试加载model.safetensors格式
            checkpoint_model_path = os.path.join(args.resume_from_checkpoint, "model.safetensors")
            if os.path.exists(checkpoint_model_path):
                try:
                    from safetensors.torch import load_file
                    state_dict = load_file(checkpoint_model_path, device="cpu")
                    model.load_state_dict(state_dict, strict=False)
                    print(f"Loaded weights from {checkpoint_model_path}")
                except ImportError:
                    print("safetensors package not installed. Please install it with 'pip install safetensors'")
                    print("Will train from scratch")
            else:
                print("Checkpoint weights not found (neither pytorch_model.bin nor model.safetensors), will train from scratch")
        args.resume_from_checkpoint = None  # 不使用 Trainer 内部 checkpoint

    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument("--response_paths", nargs='+', help="paths to JSON/JSONL responses")
    parser.add_argument("--num_train_samples", type=int, default=10000)
    parser.add_argument("--num_test_samples", type=int, default=1000)
    parser.add_argument('--classifier', type=str, default="llm2vec", choices=["llm2vec", "bert", "t5", "gpt2"])
    parser.add_argument('--num_labels', type=int, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=8)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument("--gradient_clipping", type=float, default=0.3)
    parser.add_argument("--weight_decay", type=float, default=0.001)
    parser.add_argument("--warmup_ratio", type=float, default=0.1)
    parser.add_argument("--eval_only", action="store_true", default=False)
    parser.add_argument('--resume_from_checkpoint', type=str, default=None)
    parser.add_argument('--load_weights_only', action='store_true', default=False, help="Only load model weights, ignore optimizer/scheduler")
    parser.add_argument("--output_dir", type=str, default=None)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    classification(args)
