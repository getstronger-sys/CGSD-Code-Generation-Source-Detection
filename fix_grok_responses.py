import json
import os

# 定义文件路径
grok_json_path = '/home/user1/lwy/llm-idiosyncrasies/response_json/CodeAlpaca_Grok.json'
grok_checkpoint_path = '/home/user1/lwy/llm-idiosyncrasies/response_json/CodeAlpaca_Grok_checkpoint.json'
filtered_grok_path = '/home/user1/lwy/llm-idiosyncrasies/filtered_response/CodeAlpaca_Grok.json'

def check_files():
    """检查相关文件的状态"""
    # 检查响应文件
    with open(grok_json_path, 'r', encoding='utf-8') as f:
        grok_data = json.load(f)
        print(f"Grok原始响应文件: {len(grok_data)} 条")
    
    # 检查checkpoint文件
    with open(grok_checkpoint_path, 'r', encoding='utf-8') as f:
        checkpoint = json.load(f)
        print(f"Checkpoint信息: last_index={checkpoint['last_index']}, generated={checkpoint['generated']}")
    
    # 检查过滤后的文件
    with open(filtered_grok_path, 'r', encoding='utf-8') as f:
        filtered_data = json.load(f)
        print(f"过滤后的Grok文件: {len(filtered_data)} 条")
    
    return grok_data, checkpoint, filtered_data

def fix_checkpoint():
    """修复checkpoint文件，使其能够继续生成剩余的响应"""
    # 读取当前响应文件数量
    with open(grok_json_path, 'r', encoding='utf-8') as f:
        grok_data = json.load(f)
        current_count = len(grok_data)
    
    # 读取checkpoint
    with open(grok_checkpoint_path, 'r', encoding='utf-8') as f:
        checkpoint = json.load(f)
    
    # 更新checkpoint，使其last_index与generated保持一致
    new_checkpoint = {
        "last_index": checkpoint["last_index"],
        "generated": current_count
    }
    
    # 保存更新后的checkpoint
    with open(grok_checkpoint_path, 'w', encoding='utf-8') as f:
        json.dump(new_checkpoint, f, ensure_ascii=False, indent=2)
    
    print(f"已修复checkpoint文件: last_index={new_checkpoint['last_index']}, generated={new_checkpoint['generated']}")
    
    # 提示用户如何继续生成剩余数据
    print("\n要继续生成剩余的响应，请运行以下命令:")
    print("python generate_ceshi.py --api_key YOUR_API_KEY --dataset CodeAlpaca --model Grok --total_samples 5100 --shuffle")

def create_balanced_dataset():
    """为分类任务创建平衡的数据集，复制部分Grok响应以匹配其他模型的5100条"""
    # 读取Grok数据
    with open(filtered_grok_path, 'r', encoding='utf-8') as f:
        grok_data = json.load(f)
    
    current_count = len(grok_data)
    target_count = 5100
    
    if current_count >= target_count:
        print(f"Grok数据已足够: {current_count} 条 >= {target_count} 条")
        return
    
    # 需要复制的数量
    needed = target_count - current_count
    print(f"需要复制 {needed} 条响应以达到 {target_count} 条")
    
    # 复制数据（从现有数据中随机选择）
    import random
    random.seed(42)
    sampled_data = random.sample(grok_data, needed)
    
    # 创建新的平衡数据集
    balanced_data = grok_data + sampled_data
    random.shuffle(balanced_data)  # 打乱顺序
    
    # 保存新数据集
    balanced_path = filtered_grok_path.replace('.json', '_balanced.json')
    with open(balanced_path, 'w', encoding='utf-8') as f:
        json.dump(balanced_data, f, ensure_ascii=False, indent=2)
    
    print(f"已创建平衡数据集: {len(balanced_data)} 条，保存至 {balanced_path}")
    print("\n使用平衡数据集运行分类任务的命令:")
    print(f"NCCL_P2P_DISABLE=1 NCCL_IB_DISABLE=1 CUDA_VISIBLE_DEVICES=0 python classification.py --response_paths /home/user1/lwy/llm-idiosyncrasies/filtered_response/CodeAlpaca_ChatGPT.json /home/user1/lwy/llm-idiosyncrasies/filtered_response/CodeAlpaca_Claude.json /home/user1/lwy/llm-idiosyncrasies/filtered_response/CodeAlpaca_DeepSeek.json /home/user1/lwy/llm-idiosyncrasies/filtered_response/CodeAlpaca_Gemini.json {balanced_path} --classifier llm2vec --num_labels 5 --output_dir /home/user1/lwy/llm-idiosyncrasies/classifier_chat_new --num_train_samples 5000 --num_test_samples 100 --epochs 3 --batch_size 8 --lr 5e-5")

def main():
    print("Grok响应数据修复工具")
    print("=" * 50)
    
    print("\n1. 检查文件状态...")
    try:
        grok_data, checkpoint, filtered_data = check_files()
    except Exception as e:
        print(f"检查文件时出错: {e}")
        return
    
    # 检测问题
    if checkpoint['generated'] != len(grok_data):
        print(f"\n发现问题: checkpoint中的generated数量({checkpoint['generated']})与实际响应文件数量({len(grok_data)})不匹配")
        print("\n2. 修复checkpoint文件...")
        fix_checkpoint()
    else:
        print("\ncheckpoint文件正常")
    
    # 检查分类所需的平衡数据
    print("\n3. 为分类任务准备平衡数据集...")
    create_balanced_dataset()
    
    print("\n4. 修复完成！")
    print("\n问题总结:")
    print("- Grok只生成了5057条响应，而不是预期的5100条")
    print("- 这很可能是因为在生成过程中遇到了API调用失败或其他错误")
    print("- 解决方案1: 继续生成剩余的43条响应")
    print("- 解决方案2: 使用我们创建的平衡数据集进行分类")

if __name__ == "__main__":
    main()