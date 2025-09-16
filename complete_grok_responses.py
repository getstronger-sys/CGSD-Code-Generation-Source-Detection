import argparse
import json
import os
import random
import torch
from datasets import load_dataset
from tqdm import tqdm
import numpy as np
from openai import OpenAI
import re

# —— 创建数据集与 prompt 函数 —— #
def create_dataset(args):
    if args.dataset == "CodeAlpaca":
        dataset = load_dataset("HuggingFaceH4/CodeAlpaca_20K", split="train")
        get_prompt = lambda x: x["prompt"]
    else:
        raise ValueError(f"不支持的数据集: {args.dataset}")
    
    return dataset, get_prompt

# —— Chat API 初始化 —— #
def load_chat_api_model(args):
    def postprocess(response: str):
        """只提取代码块，如果存在就返回第一个代码块，否则返回原文"""
        code_blocks = re.findall(r"```(?:\w+)?\n([\s\S]*?)```", response)
        if code_blocks:
            return code_blocks[0].strip()
        return response.strip()

    if args.model == "Grok":
        client = OpenAI(api_key=args.api_key, base_url="https://openrouter.ai/api/v1")
        def api_call(x):
            response = client.chat.completions.create(
                model="x-ai/grok-3",
                messages=[{"role": "user", "content": x}],
                max_tokens=args.max_tokens,
            ).choices[0].message.content
            return postprocess(response)
    else:
        raise ValueError(f"不支持的模型: {args.model}")

    return api_call

# —— 查找缺失的索引 —— #
def find_missing_indices(grok_data, checkpoint, dataset):
    """查找应该生成但实际缺失的索引"""
    # 从checkpoint获取预期生成到的索引
    expected_last_index = checkpoint["last_index"]
    actual_count = len(grok_data)
    
    print(f"预期生成到索引: {expected_last_index}")
    print(f"实际生成数量: {actual_count}")
    
    # 检查是否真的缺少数据
    if actual_count >= expected_last_index:
        print("没有缺失的数据，不需要补充")
        return []
    
    # 需要补充的数据量
    missing_count = expected_last_index - actual_count
    print(f"需要补充 {missing_count} 条数据")
    
    # 创建应该生成的索引列表（0到expected_last_index-1）
    expected_indices = list(range(expected_last_index))
    
    # 如果grok_data少于预期数量，说明在生成过程中遇到了错误
    # 需要从实际生成数量开始，补充到预期的最后索引
    missing_indices = expected_indices[actual_count:]
    
    print(f"需要为索引 {missing_indices[0]} 到 {missing_indices[-1]} 生成响应")
    
    return missing_indices

# —— 生成缺失的响应并插入到正确位置 —— #
def complete_responses(args):
    # 初始化API调用函数
    api_call = load_chat_api_model(args)
    
    # 加载数据集
    dataset, get_prompt = create_dataset(args)
    
    # 设置文件路径
    output_path = os.path.join("response_json", f"{args.dataset}_{args.model}.json")
    checkpoint_path = output_path.replace(".json", "_checkpoint.json")
    
    # 加载现有数据和checkpoint
    try:
        with open(output_path, 'r', encoding='utf-8') as f:
            grok_data = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f"错误: 无法加载现有的响应文件 {output_path}")
        return
    
    try:
        with open(checkpoint_path, 'r', encoding='utf-8') as f:
            checkpoint = json.load(f)
    except (FileNotFoundError, json.JSONDecodeError):
        print(f"错误: 无法加载checkpoint文件 {checkpoint_path}")
        return
    
    # 查找缺失的索引
    missing_indices = find_missing_indices(grok_data, checkpoint, dataset)
    
    if not missing_indices:
        return
    
    # 为缺失的索引生成响应
    print(f"开始为 {len(missing_indices)} 个缺失的索引生成响应...")
    new_responses = []
    
    for idx in tqdm(missing_indices, desc="生成缺失的响应"):
        try:
            prompt = get_prompt(dataset[idx])
            response = api_call(prompt)
            new_responses.append({
                "index": idx,
                "data": [
                    {"role": "user", "content": prompt},
                    {"role": "assistant", "content": response}
                ]
            })
        except Exception as e:
            print(f"API调用失败 (index={idx}): {e}")
            # 保存已经生成的内容
            save_progress(grok_data, new_responses, output_path, checkpoint_path)
            print("程序已中断，请稍后再次运行以继续生成")
            return
    
    # 保存完整的响应
    save_progress(grok_data, new_responses, output_path, checkpoint_path)
    
    print(f"\n响应补充完成！")
    print(f"- 原始响应数量: {len(grok_data)}")
    print(f"- 新增响应数量: {len(new_responses)}")
    print(f"- 总响应数量: {len(grok_data) + len(new_responses)}")
    print(f"- 已保存到: {output_path}")
    
    # 提示用户重新运行filter.py以更新过滤后的文件
    print("\n请运行以下命令来更新过滤后的响应文件:")
    print("python filter.py")

def save_progress(grok_data, new_responses, output_path, checkpoint_path):
    """保存进度，将新生成的响应添加到现有数据中"""
    # 将新生成的响应按顺序添加到现有数据中
    # 由于我们是按照索引顺序生成的，所以可以直接追加
    for item in new_responses:
        grok_data.append(item["data"])
    
    # 保存更新后的响应文件
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(grok_data, f, ensure_ascii=False, indent=2)
    
    # 更新checkpoint
    new_checkpoint = {
        "last_index": checkpoint_path.split('_')[-2],  # 保持原last_index
        "generated": len(grok_data)
    }
    
    with open(checkpoint_path, 'w', encoding='utf-8') as f:
        json.dump(new_checkpoint, f, ensure_ascii=False, indent=2)

# —— 主入口 —— #
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--api_key", type=str, required=True)
    parser.add_argument("--dataset", type=str, default="CodeAlpaca")
    parser.add_argument("--model", type=str, default="Grok")
    parser.add_argument("--max_tokens", type=int, default=512)
    args = parser.parse_args()

    # 设置随机种子
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    # 确保response_json目录存在
    os.makedirs("response_json", exist_ok=True)

    # 开始补充响应
    complete_responses(args)