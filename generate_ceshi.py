import argparse
from datasets import load_dataset
import json
import numpy as np
import os
from tqdm import tqdm
import random
import torch
import re
from openai import OpenAI

# —— 创建数据集与 prompt 函数 —— #
def create_dataset(args):
    if args.dataset == "UltraChat":
        dataset = load_dataset("HuggingFaceH4/ultrachat_200k")["train_sft"]
        get_prompt = lambda x: x["prompt"]
    elif args.dataset == "Cosmopedia":
        dataset = load_dataset("HuggingFaceTB/cosmopedia-100k")["train"]
        get_prompt = lambda x: x["prompt"]
    elif args.dataset == "LmsysChat":
        dataset = load_dataset("lmsys/lmsys-chat-1m")["train"]
        get_prompt = lambda x: x["conversation"][0]["content"]
    elif args.dataset == "WildChat":
        dataset = load_dataset("allenai/WildChat")["train"]
        get_prompt = lambda x: x["conversation"][0]["content"]
    elif args.dataset == "FineWeb":
        dataset = load_dataset("HuggingFaceFW/fineweb", name="sample-10BT", split="train")
        get_prompt = lambda x: x["text"]
    elif args.dataset == "MBPP":
        dataset = load_dataset("mbpp", "sanitized", split="test")
        get_prompt = lambda x: x["prompt"]
    elif args.dataset == "CodeAlpaca":
        dataset = load_dataset("HuggingFaceH4/CodeAlpaca_20K", split="train")
        get_prompt = lambda x: x["prompt"]
    else:
        raise ValueError(f"Unsupported dataset: {args.dataset}")
    
    # 如果用户提供了自定义prompt，则使用它包装原始prompt
    if args.custom_prompt:
        original_get_prompt = get_prompt
        get_prompt = lambda x: args.custom_prompt.format(original_prompt=original_get_prompt(x))
        
    return dataset, get_prompt


# —— Chat API 初始化 —— #
def load_chat_api_model(args):
    def postprocess(response: str):
        """只提取代码块，如果存在就返回第一个代码块，否则返回原文"""
        code_blocks = re.findall(r"```(?:\w+)?\n([\s\S]*?)```", response)
        if code_blocks:
            return code_blocks[0].strip()
        return response.strip()

    if args.model == "ChatGPT":
        client = OpenAI(api_key=args.api_key, base_url="https://openrouter.ai/api/v1")
        def api_call(x):
            response = client.chat.completions.create(
                model="openai/gpt-4o-2024-08-06",
                messages=[{"role": "user", "content": x}],
                max_tokens=args.max_tokens,
            ).choices[0].message.content
            return postprocess(response)

    elif args.model == "Claude":
        client = OpenAI(api_key=args.api_key, base_url="https://openrouter.ai/api/v1")
        def api_call(x):
            response = client.chat.completions.create(
                model="anthropic/claude-3.5-sonnet-20241022",
                messages=[{"role": "user", "content": x}],
                max_tokens=args.max_tokens,
            ).choices[0].message.content
            return postprocess(response)

    elif args.model == "Grok":
        client = OpenAI(api_key=args.api_key, base_url="https://openrouter.ai/api/v1")
        def api_call(x):
            response = client.chat.completions.create(
                model="x-ai/grok-3",
                messages=[{"role": "user", "content": x}],
                max_tokens=args.max_tokens,
            ).choices[0].message.content
            return postprocess(response)

    elif args.model == "Gemini":
        client = OpenAI(api_key=args.api_key, base_url="https://openrouter.ai/api/v1")
        def api_call(x):
            response = client.chat.completions.create(
                model="google/gemini-2.5-flash-lite",
                messages=[{"role": "user", "content": x}],
                max_tokens=args.max_tokens,
            ).choices[0].message.content
            return postprocess(response)

    elif args.model == "DeepSeek":
        client = OpenAI(api_key=args.api_key, base_url="https://dashscope.aliyuncs.com/compatible-mode/v1")
        deepseek_model_name = "deepseek-v3"
        def api_call(x):
            response = client.chat.completions.create(
                model=deepseek_model_name,
                messages=[{"role": "user", "content": x}],
                max_tokens=args.max_tokens,
            ).choices[0].message.content
            return postprocess(response)

    else:
        raise ValueError(f"Unsupported Chat API model: {args.model}")

    return api_call


# —— 生成函数（带 checkpoint.json） —— #
def generate_responses_chat_api(args):
    api_call = load_chat_api_model(args)
    dataset, get_prompt = create_dataset(args)

    # ---- 自动设置输出路径（不同模型分文件） ---- #
    if args.output_path is None:
        output_dir = "response_json"
        os.makedirs(output_dir, exist_ok=True)
        args.output_path = os.path.join(output_dir, f"{args.dataset}_{args.model}.json")

    checkpoint_path = args.output_path.replace(".json", "_checkpoint.json")

    # ---- 加载 checkpoint ---- #
    data = []
    start_idx = 0
    if os.path.exists(args.output_path):
        try:
            with open(args.output_path, "r", encoding="utf-8") as f:
                data = json.load(f)
        except json.JSONDecodeError:
            print("输出文件损坏，重新开始")

    if os.path.exists(checkpoint_path):
        try:
            with open(checkpoint_path, "r", encoding="utf-8") as f:
                ckpt = json.load(f)
                start_idx = ckpt.get("last_index", len(data))
        except json.JSONDecodeError:
            print("checkpoint 文件损坏，忽略")

    # ---- 确定采样顺序 ---- #
    indices = list(range(len(dataset)))
    if args.shuffle:
        random.shuffle(indices)

    # ---- 目标总量 ---- #
    target_samples = args.total_samples if args.total_samples else (len(data) + args.num_samples)

    print(f"目标总量: {target_samples} 条，当前已有: {len(data)} 条，起始索引: {start_idx}")

    while len(data) < target_samples and start_idx < len(dataset):
        batch_end = min(start_idx + args.num_samples, target_samples, len(dataset))
        print(f"本批次: {start_idx} ~ {batch_end - 1} (共 {batch_end - start_idx} 条)")

        for idx in tqdm(indices[start_idx:batch_end], desc="Generating responses"):
            prompt = get_prompt(dataset[idx])
            try:
                response = api_call(prompt)
            except Exception as e:
                print(f"API 调用失败 (index={idx}): {e}")
                break

            data.append([
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": response}
            ])

            # 保存数据
            with open(args.output_path, "w", encoding="utf-8") as file:
                json.dump(data, file, ensure_ascii=False, indent=2)

            # 保存 checkpoint
            with open(checkpoint_path, "w", encoding="utf-8") as f:
                json.dump({"last_index": idx + 1, "generated": len(data)}, f, ensure_ascii=False, indent=2)

        start_idx = batch_end
        print(f"批次完成，目前总量 {len(data)} 条")

    print(f"任务完成，已保存到 {args.output_path}，共 {len(data)} 条")
    print(f"进度记录在 {checkpoint_path}")


# —— 主入口 —— #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="CodeAlpaca",
                        choices=["UltraChat", "Cosmopedia", "LmsysChat", "WildChat", "FineWeb", "MBPP", "CodeAlpaca"])
    parser.add_argument("--model", type=str, required=True,
                        choices=["ChatGPT", "Claude", "Grok", "Gemini", "DeepSeek"])
    parser.add_argument("--num_samples", type=int, default=10,
                        help="每批次生成的数量")
    parser.add_argument("--total_samples", type=int, default=None,
                        help="目标总数量（自动分批生成）")
    parser.add_argument("--output_path", type=str, default=None,
                        help="保存路径（默认自动按 数据集+模型 命名）")
    parser.add_argument("--max_tokens", type=int, default=512)
    parser.add_argument("--shuffle", action="store_true", help="是否打乱数据集顺序")
    parser.add_argument("--custom_prompt", type=str, default=None,
                        help="自定义prompt模板，使用{original_prompt}作为原始prompt的占位符")
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    generate_responses_chat_api(args)