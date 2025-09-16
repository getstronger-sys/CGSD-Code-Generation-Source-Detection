import json
import pandas as pd
import os
import json

# 读取 JSON 文件
json_path = '/home/user1/lwy/llm-idiosyncrasies/code_style_report.json'
excel_path = '/home/user1/lwy/llm-idiosyncrasies/code_style_report.xlsx'

# 检查文件是否存在
if not os.path.exists(json_path):
    print(f"错误: 找不到文件 {json_path}")
    exit(1)

# 读取 JSON 数据
with open(json_path, 'r', encoding='utf-8') as f:
    data = json.load(f)

# 创建一个 ExcelWriter 对象
with pd.ExcelWriter(excel_path, engine='openpyxl') as writer:
    # 1. 创建概览表格 - 包含JSON中的所有核心指标
    overview_data = []
    models = list(data.keys())
    
    # 提取每个模型的所有核心指标
    for model in models:
        if model == 'total_snippets':
            continue
            
        model_data = data[model]
        
        # 获取各维度数据
        naming = model_data.get('naming', {})
        comments = model_data.get('comments', {})
        syntax = model_data.get('syntax', {})
        consistency = model_data.get('consistency', {})
        complexity = model_data.get('complexity', {})
        patterns = model_data.get('patterns', {})
        
        # 提取变量命名数据
        variables = naming.get('variables', {})
        
        # 提取控制流数据
        control_flow = syntax.get('control_flow', {})
        
        # 提取引号使用数据
        quotes = consistency.get('quotes', {})
        
        row = {
            # 基本信息
            '模型': model,
            '代码片段总数': model_data.get('total_snippets', 0),
            
            # 命名风格指标
            '变量总数': variables.get('count', 0),
            '变量平均长度': variables.get('length', {}).get('avg', 0),
            '单字符变量数': variables.get('single_char', 0),
            
            # 注释习惯指标
            '总注释数': comments.get('total_comments', 0),
            '注释密度(%)': comments.get('comment_density', 0),
            '文档字符串数': comments.get('docstrings', 0),
            
            # 语法结构指标
            '函数总数': syntax.get('functions_count', {}).get('_value', 0),
            '类总数': syntax.get('classes_count', {}).get('_value', 0),
            'if语句数': control_flow.get('if_statements', 0),
            'for循环数': control_flow.get('for_loops', 0),
            'try-except数': control_flow.get('try_except', 0),
            '平均缩进空格数': syntax.get('indentation', {}).get('avg_spaces', 0),
            '平均行长度': syntax.get('line_length', {}).get('avg', 0),
            
            # 一致性指标
            '单引号使用数': quotes.get('single_quotes', {}).get('_value', 0),
            '双引号使用数': quotes.get('double_quotes', {}).get('_value', 0),
            
            # 代码复杂度指标
            '圈复杂度': complexity.get('cyclomatic_complexity', 0),
            '最大嵌套深度': complexity.get('max_nesting_depth', 0),
            '平均代码行数': complexity.get('total_lines', 0),
            '平均函数行数': complexity.get('avg_function_lines', 0),
            
            # 编程模式指标
            'try-except使用频率': patterns.get('try_except_count', {}).get('_value', {}).get('_value', 0),
            '早期返回使用频率': patterns.get('early_returns', {}).get('_value', {}).get('_value', 0)
        }
        
        overview_data.append(row)
    
    overview_df = pd.DataFrame(overview_data)
    overview_df.to_excel(writer, sheet_name='概览', index=False)
    
    # 2. 创建命名风格表格
    naming_data = []
    for model in models:
        if model == 'total_snippets':
            continue
            
        model_data = data[model]
        naming = model_data.get('naming', {})
        
        # 变量命名
        variables = naming.get('variables', {})
        # 函数命名
        functions = naming.get('functions', {})
        # 类命名
        classes = naming.get('classes', {})
        
        # 变量长度统计
        var_lengths = variables.get('length', {})
        # 单字符变量
        single_char_vars = variables.get('single_char', 0)
        
        naming_data.append({
            '模型': model,
            '变量总数': variables.get('count', 0),
            '变量-小写': variables.get('cases', {}).get('lowercase', 0),
            '变量-snake_case': variables.get('cases', {}).get('snake_case', 0),
            '变量-camelCase': variables.get('cases', {}).get('camelCase', 0),
            '变量-PascalCase': variables.get('cases', {}).get('PascalCase', 0),
            '单字符变量数': single_char_vars,
            '变量平均长度': var_lengths.get('avg', 0),
            '变量最小长度': var_lengths.get('min', 0),
            '变量最大长度': var_lengths.get('max', 0),
            '函数总数': functions.get('count', 0),
            '函数-snake_case': functions.get('cases', {}).get('snake_case', 0),
            '函数-camelCase': functions.get('cases', {}).get('camelCase', 0),
            '函数平均长度': functions.get('length', {}).get('avg', 0),
            '类总数': classes.get('count', 0),
            '类-PascalCase': classes.get('cases', {}).get('PascalCase', 0),
            '类平均长度': classes.get('length', {}).get('avg', 0)
        })
    
    naming_df = pd.DataFrame(naming_data)
    naming_df.to_excel(writer, sheet_name='命名风格', index=False)
    
    # 3. 创建注释习惯表格
    comments_data = []
    for model in models:
        if model == 'total_snippets':
            continue
            
        model_data = data[model]
        comments = model_data.get('comments', {})
        
        comments_data.append({
            '模型': model,
            '总注释数': comments.get('total_comments', 0),
            '单行注释数': comments.get('single_line_comments', 0),
            'Python注释数': comments.get('python_comments', 0),
            '块注释数': comments.get('block_comments', 0),
            '文档字符串数': comments.get('docstrings', 0),
            '注释密度(%)': comments.get('comment_density', 0)
        })
    
    comments_df = pd.DataFrame(comments_data)
    comments_df.to_excel(writer, sheet_name='注释习惯', index=False)
    
    # 4. 创建语法结构表格 - 包含所有语法相关数据
    syntax_data = []
    for model in models:
        if model == 'total_snippets':
            continue
            
        model_data = data[model]
        syntax = model_data.get('syntax', {})
        control_flow = syntax.get('control_flow', {})
        indentation = syntax.get('indentation', {})
        line_length = syntax.get('line_length', {})
        
        # 安全地访问嵌套数据
        functions_count = syntax.get('functions_count', {})
        classes_count = syntax.get('classes_count', {})
        empty_lines = syntax.get('empty_lines', {})
        
        syntax_data.append({
            '模型': model,
            '函数总数': functions_count.get('_value', 0) if isinstance(functions_count, dict) else functions_count,
            '类总数': classes_count.get('_value', 0) if isinstance(classes_count, dict) else classes_count,
            'if语句数': control_flow.get('if_statements', 0),
            'for循环数': control_flow.get('for_loops', 0),
            'while循环数': control_flow.get('while_loops', 0),
            'try-except数': control_flow.get('try_except', 0),
            'else语句数': control_flow.get('else_statements', 0),
            'elif语句数': control_flow.get('elif_statements', 0),
            'break语句数': control_flow.get('break_statements', 0),
            'continue语句数': control_flow.get('continue_statements', 0),
            'return语句数': control_flow.get('return_statements', 0),
            'pass语句数': control_flow.get('pass_statements', 0),
            '平均缩进空格': indentation.get('avg_spaces', 0),
            '最常用缩进空格': indentation.get('most_common', 0),
            '平均行长度': line_length.get('avg', 0),
            '最大行长度': line_length.get('max', 0),
            '空行数': empty_lines.get('_value', 0) if isinstance(empty_lines, dict) else empty_lines,
            '注释行数': syntax.get('comment_lines', {}).get('_value', 0)
        })
    
    syntax_df = pd.DataFrame(syntax_data)
    syntax_df.to_excel(writer, sheet_name='语法结构', index=False)
    
    # 5. 创建代码复杂度表格 - 包含所有复杂度相关数据
    complexity_data = []
    for model in models:
        if model == 'total_snippets':
            continue
            
        model_data = data[model]
        complexity = model_data.get('complexity', {})
        
        complexity_data.append({
            '模型': model,
            '圈复杂度': complexity.get('cyclomatic_complexity', 0),
            '最大嵌套深度': complexity.get('max_nesting_depth', 0),
            '总代码行数': complexity.get('total_lines', 0),
            '有效代码行数': complexity.get('code_lines', 0),
            '空白行比例(%)': complexity.get('blank_line_ratio', 0),
            '平均函数行数': complexity.get('avg_function_lines', 0),
            '最大函数行数': complexity.get('max_function_lines', 0),
            '参数数量平均值': complexity.get('avg_params_count', 0),
            '参数数量最大值': complexity.get('max_params_count', 0)
        })
    
    complexity_df = pd.DataFrame(complexity_data)
    complexity_df.to_excel(writer, sheet_name='代码复杂度', index=False)
    
    # 6. 创建编程模式表格（包含所有库调用）
    
    # 7. 创建一致性表格
    consistency_data = []
    for model in models:
        if model == 'total_snippets':
            continue
            
        model_data = data[model]
        consistency = model_data.get('consistency', {})
        quotes = consistency.get('quotes', {})
        operator_spacing = consistency.get('operator_spacing', {})
        containers = consistency.get('containers', {})
        
        row = {'模型': model}
        
        # 添加引号使用数据
        row['单引号使用数'] = quotes.get('single_quotes', {}).get('_value', 0)
        row['双引号使用数'] = quotes.get('double_quotes', {}).get('_value', 0)
        
        # 添加运算符空格数据
        operators = ['+', '-', '*', '/', '=', '==', '!=', '>', '<', '>=', '<=']
        for op in operators:
            op_data = operator_spacing.get(op, {})
            row[f'{op}带空格'] = op_data.get('with_spaces', 0)
            row[f'{op}无空格'] = op_data.get('without_spaces', 0)
        
        # 添加容器格式数据
        row['多行容器数'] = containers.get('multi_line', {}).get('_value', 0)
        row['尾随逗号数'] = containers.get('trailing_commas', {}).get('_value', 0)
        
        consistency_data.append(row)
    
    consistency_df = pd.DataFrame(consistency_data)
    consistency_df.to_excel(writer, sheet_name='一致性', index=False)
    patterns_data = []
    
    # 收集所有可能的库调用键
    all_libraries = set()
    for model in models:
        if model == 'total_snippets':
            continue
        model_data = data[model]
        patterns = model_data.get('patterns', {})
        library_calls = patterns.get('library_calls', {})
        all_libraries.update(library_calls.keys())
    
    # 将集合转换为列表以便排序
    all_libraries = sorted(list(all_libraries))
    
    for model in models:
        if model == 'total_snippets':
            continue
            
        model_data = data[model]
        patterns = model_data.get('patterns', {})
        library_calls = patterns.get('library_calls', {})
        
        row = {'模型': model}
        # 添加所有库调用
        for lib in all_libraries:
            row[f'{lib}调用数'] = library_calls.get(lib, {}).get('_value', 0)
        
        # 添加异常处理和返回值习惯
        try_except_count = patterns.get('try_except_count', {})
        if isinstance(try_except_count, dict) and '_value' in try_except_count:
            if isinstance(try_except_count['_value'], dict):
                row['try-except使用频率'] = try_except_count['_value'].get('_value', 0)
            else:
                row['try-except使用频率'] = try_except_count.get('_value', 0)
        else:
            row['try-except使用频率'] = 0
        
        early_returns = patterns.get('early_returns', {})
        if isinstance(early_returns, dict) and '_value' in early_returns:
            if isinstance(early_returns['_value'], dict):
                row['早期返回使用频率'] = early_returns['_value'].get('_value', 0)
            else:
                row['早期返回使用频率'] = early_returns.get('_value', 0)
        else:
            row['早期返回使用频率'] = 0
        
        none_returns = patterns.get('none_returns', {})
        if isinstance(none_returns, dict) and '_value' in none_returns:
            if isinstance(none_returns['_value'], dict):
                row['空返回使用频率'] = none_returns['_value'].get('_value', 0)
            else:
                row['空返回使用频率'] = none_returns.get('_value', 0)
        else:
            row['空返回使用频率'] = 0
        
        patterns_data.append(row)
    
    patterns_df = pd.DataFrame(patterns_data)
    patterns_df.to_excel(writer, sheet_name='编程模式', index=False)
    
print(f"Excel文件已成功生成: {excel_path}")