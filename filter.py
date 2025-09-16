import json
import re
import os


# 定义一个过滤函数，只保留代码部分并保持格式

def filter_code_content(content):
    # 用正则提取所有代码块（支持多种语言），修复正则表达式以正确匹配格式
    code_block_pattern = r'```(javascript|python|java|c|cpp|html|css|sql|bash|go|rust|typescript|php|ruby|swift|kotlin|r|matlab)?\s*\n(.*?)(?=```|\Z)'  # 匹配常见编程语言，允许空语言标识
    matches = re.findall(code_block_pattern, content, re.DOTALL)

    # 拼接结果，只保留代码内容，不包含语言标识和代码块标记
    code_content = ""
    if matches:
        # 如果找到代码块，直接提取代码内容
        for _, code in matches:
            # 保留原始代码格式，不添加任何额外内容
            code_content += code + '\n'
    else:
        # 如果没有找到完整的代码块，尝试提取没有包围符号的纯代码
        # 寻找包含函数定义、控制结构等代码特征的文本
        code_pattern = r'(function\s+\w+\s*\(|class\s+\w+|def\s+\w+|\bif\b\s*\(|\bfor\b\s*\(|\bwhile\b\s*\()(.*?)(?=\n\n|\Z)'
        code_matches = re.findall(code_pattern, content, re.DOTALL)
        if code_matches:
            code_text = ''.join([match[0] + match[1] for match in code_matches])
            code_content = code_text
        else:
            # 最后尝试提取所有非空行
            potential_code = [line for line in content.split('\n') if line.strip()]
            if potential_code:
                code_content = '\n'.join(potential_code)

    return code_content.strip()


# 主函数，处理response_json目录下的所有JSON文件
def main():
    # 定义目录路径
    response_dir = 'response_json'
    output_dir = 'filtered_response'
    
    # 确保输出目录存在
    os.makedirs(output_dir, exist_ok=True)
    
    # 获取response_json目录下的所有JSON文件
    json_files = [f for f in os.listdir(response_dir) if f.endswith('.json') and not f.endswith('_checkpoint.json')]
    
    # 处理每个JSON文件
    for json_file in json_files:
        input_path = os.path.join(response_dir, json_file)
        output_path = os.path.join(output_dir, json_file)
        
        try:
            # 读取JSON文件
            with open(input_path, 'r', encoding='utf-8') as infile:
                data = json.load(infile)
            
            # 处理数据
            for item in data:
                for message in item:
                    if message["role"] == "assistant":
                        filtered_content = filter_code_content(message["content"])
                        # 只保留代码块内容，不包含自然语言描述和代码块标记
                        message["content"] = filtered_content
            
            # 输出处理后的数据
            with open(output_path, 'w', encoding='utf-8') as outfile:
                json.dump(data, outfile, ensure_ascii=False, indent=2)
            
            print(f"已处理文件: {json_file}")
        except Exception as e:
            print(f"处理文件 {json_file} 时出错: {str(e)}")
    
    print(f"所有文件处理完成，共处理 {len(json_files)} 个文件")


if __name__ == "__main__":
    main()
