import json
import re
import os
import json
from collections import Counter
import glob

# 支持的编程语言及其变量声明模式
LANGUAGE_PATTERNS = {
    'python': [
        r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=',  # 变量赋值
        r'\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # 函数定义
        r'\bclass\s+([A-Z][a-zA-Z0-9_]*)',  # 类定义
        r'\bfor\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+in',  # 循环变量
        r'\bwith\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+as',  # with语句
    ],
    'javascript': [
        r'\bconst\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # const声明
        r'\blet\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # let声明
        r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # var声明
        r'\bfunction\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # 函数定义
        r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=',  # 变量赋值
    ],
    'java': [
        r'\b(?:int|float|double|boolean|String|Object|List|Map|Set)\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # 变量声明
        r'\bclass\s+([A-Z][a-zA-Z0-9_]*)',  # 类定义
    ],
    'sql': [
        r'SELECT\s+(.*?)\s+FROM',  # 选择的列
        r'SELECT\s+(.*?)\s+AS\s+(\w+)',  # 别名
        r'WHERE\s+(\w+)\s*=',  # WHERE条件中的列
    ],
    # 通用模式，用于检测其他语言中的变量
    'common': [
        r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=',  # 变量赋值
        r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*\.',  # 对象属性访问
    ]
}

# 过滤掉的关键字和常用函数名
KEYWORDS = {
    'python': {'def', 'class', 'if', 'elif', 'else', 'for', 'while', 'in', 'range', 'len', 'print', 'input', 'return', 'yield', 'import', 'from', 'as', 'with', 'try', 'except', 'finally', 'raise', 'assert', 'pass', 'break', 'continue', 'True', 'False', 'None', 'self', '__init__', '__str__', '__repr__', '__eq__', '__ne__', '__lt__', '__gt__', '__le__', '__ge__', '__hash__', '__call__', '__getitem__', '__setitem__', '__delitem__'},  # Python关键字(包含self和特殊方法名)
    'javascript': {'function', 'class', 'if', 'else', 'for', 'while', 'let', 'const', 'var', 'return', 'yield', 'import', 'export', 'as', 'try', 'catch', 'finally', 'throw', 'break', 'continue', 'true', 'false', 'null'},  # JavaScript关键字
    'java': {'public', 'private', 'protected', 'static', 'final', 'void', 'class', 'interface', 'implements', 'extends', 'if', 'else', 'for', 'while', 'do', 'return', 'throw', 'try', 'catch', 'finally', 'import', 'package', 'new', 'true', 'false', 'null'},  # Java关键字
    'sql': {'SELECT', 'FROM', 'WHERE', 'JOIN', 'ON', 'GROUP', 'BY', 'ORDER', 'LIMIT', 'OFFSET', 'INSERT', 'UPDATE', 'DELETE', 'CREATE', 'DROP', 'ALTER', 'TABLE', 'INDEX', 'VIEW', 'AS'},  # SQL关键字
    'common': {'and', 'or', 'not', 'is', 'are', 'was', 'were', 'have', 'has', 'had', 'do', 'does', 'did', 'be', 'been', 'being', 'array'}  # 通用关键字和常用标识符
}

# 通用常用函数名
COMMON_FUNCTIONS = {
    'print', 'println', 'log', 'debug', 'error', 'info', 'warn', 'parseInt', 'parseFloat', 'toString', 'valueOf', 'length', 'size', 'get', 'set', 'add', 'remove', 'contains', 'equals', 'hashCode', 'compareTo', 'clone', 'wait', 'notify', 'notifyAll'
}

def detect_language(code):
    """检测代码的编程语言"""
    # 检查Python特征
    if re.search(r'\bdef\s+\w+\s*\(', code) or re.search(r'\bimport\s+\w+', code) or re.search(r'\bfor\s+\w+\s+in\b', code):
        return 'python'
    # 检查JavaScript特征
    if re.search(r'\bfunction\s+\w+\s*\(', code) or re.search(r'\bconst\s+\w+', code) or re.search(r'\blet\s+\w+', code) or re.search(r'\bvar\s+\w+', code):
        return 'javascript'
    # 检查Java特征
    if re.search(r'\bpublic\s+(?:static\s+)?void\s+main', code) or re.search(r'\bclass\s+\w+', code) and re.search(r'\bpublic\s+class\b', code):
        return 'java'
    # 检查SQL特征
    if re.search(r'\bSELECT\b.*\bFROM\b', code, re.IGNORECASE) or re.search(r'\bINSERT\b.*\bINTO\b', code, re.IGNORECASE):
        return 'sql'
    # 默认返回common
    return 'common'

def extract_variable_names(code, language=None):
    """从代码中提取变量名"""
    if not language:
        language = detect_language(code)
    
    variables = []
    
    # 获取当前语言的所有关键字（包括通用关键字）
    lang_keywords = KEYWORDS.get(language, set())
    all_keywords = lang_keywords.union(KEYWORDS['common'])
    
    # 使用语言特定的模式
    if language in LANGUAGE_PATTERNS:
        for pattern in LANGUAGE_PATTERNS[language]:
            matches = re.finditer(pattern, code)
            for match in matches:
                # 处理捕获组
                for i in range(1, len(match.groups()) + 1):
                    var_name = match.group(i)
                    # 过滤掉多行匹配中的多余部分
                    if '\n' in var_name:
                        var_name = var_name.split('\n')[0].strip()
                    
                    # 确保var_name是有效字符串
                    if not var_name or not isinstance(var_name, str):
                        continue
                    
                    # 过滤关键字（不区分大小写）
                    if var_name.lower() in [kw.lower() for kw in all_keywords] or var_name.lower() in [fn.lower() for fn in COMMON_FUNCTIONS]:
                        continue
                    
                    # 确保是合法的变量名格式（不包含特殊字符）
                    if not re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', var_name):
                        continue
                    
                    # 处理SQL中的多列
                    if language == 'sql' and ',' in var_name:
                        for col in var_name.split(','):
                            col = col.strip()
                            if col and not col.upper() in KEYWORDS['sql'] and col.lower() not in [fn.lower() for fn in COMMON_FUNCTIONS] and re.match(r'^[a-zA-Z_][a-zA-Z0-9_]*$', col):
                                variables.append(col)
                    else:
                        variables.append(var_name)
    
    # 去重但保留顺序（只保留每个变量名的首次出现）
    seen = set()
    unique_variables = []
    for var in variables:
        if var not in seen:
            seen.add(var)
            unique_variables.append(var)
    
    return unique_variables

def process_model_file(file_path):
    """处理单个模型文件，提取变量名并统计频率"""
    print(f"正在处理文件: {file_path}")
    
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        all_variables = []
        
        # 遍历每个对话
        for conversation in data:
            # 查找assistant的回复
            for message in conversation:
                if message.get('role') == 'assistant':
                    content = message.get('content', '')
                    # 提取变量名
                    variables = extract_variable_names(content)
                    all_variables.extend(variables)
        
        # 统计变量名频率
        variable_counts = Counter(all_variables)
        
        # 获取模型名称
        file_name = os.path.basename(file_path)
        model_name = file_name.replace('CodeAlpaca_', '').replace('.json', '')
        
        return model_name, variable_counts
        
    except Exception as e:
        print(f"处理文件 {file_path} 时出错: {e}")
        return None, None

def main():
    """主函数"""
    # 获取filtered_response目录下的所有JSON文件
    filtered_response_dir = os.path.join(os.path.dirname(__file__), 'filtered_response')
    json_files = glob.glob(os.path.join(filtered_response_dir, '*.json'))
    
    if not json_files:
        print("未找到filtered_response目录或其中的JSON文件")
        return
    
    print(f"找到 {len(json_files)} 个模型文件")
    
    # 存储所有模型的变量频率统计结果
    all_model_stats = {}
    
    # 处理每个模型文件
    for file_path in json_files:
        model_name, variable_counts = process_model_file(file_path)
        if model_name and variable_counts:
            # 转换Counter为字典，按频率降序排序
            sorted_variables = {k: v for k, v in sorted(variable_counts.items(), key=lambda item: item[1], reverse=True)}
            all_model_stats[model_name] = sorted_variables
    
    # 保存结果到JSON文件
    output_file = os.path.join(os.path.dirname(__file__), 'variable_frequency_report.json')
    with open(output_file, 'w', encoding='utf-8') as f:
        json.dump(all_model_stats, f, ensure_ascii=False, indent=2)
    
    print(f"变量频率统计完成！结果已保存至 {output_file}")
    
    # 显示每个模型的前10个最常用变量名
    for model_name, variables in all_model_stats.items():
        print(f"\n{model_name} 的前10个最常用变量名:")
        top_10 = list(variables.items())[:10]
        for var_name, count in top_10:
            print(f"  {var_name}: {count}")

if __name__ == "__main__":
    main()