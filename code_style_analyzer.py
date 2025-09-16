import json
import os
import re
import ast
import statistics
from collections import defaultdict, Counter
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
from typing import Dict, List, Any, Tuple, Optional, Set

class CodeStyleAnalyzer:
    # 支持的18种编程语言
    SUPPORTED_LANGUAGES = {
        'javascript', 'python', 'java', 'c', 'cpp', 'html', 'css', 
        'sql', 'bash', 'go', 'rust', 'typescript', 'php', 'ruby', 
        'swift', 'kotlin', 'r', 'matlab'
    }
    
    def __init__(self, responses_dir: str):
        self.responses_dir = responses_dir
        self.models_data = {}
        self.models_stats = defaultdict(dict)
        self.all_files = []
        # 初始化语言特定的正则表达式模式
        self._init_language_patterns()
        
    def _init_language_patterns(self):
        """初始化各种语言特定的正则表达式模式"""
        # 语言检测模式
        self.language_patterns = {
            'javascript': [r'function\s+\w+\s*\(', r'const\s+\w+\s*=', r'let\s+\w+\s*=', r'var\s+\w+\s*='],
            'python': [r'def\s+\w+\s*\(', r'class\s+\w+', r'\bimport\s+\w+', r'\bfrom\s+\w+\s+import'],
            'java': [r'public\s+class\s+\w+', r'public\s+static\s+void\s+main', r'import\s+java\.'],
            'c': [r'#include\s*<\w+\.h>', r'int\s+main\s*\('],
            'cpp': [r'#include\s*<\w+>', r'using\s+namespace\s+std', r'class\s+\w+\s*\{'],
            'html': [r'<html>', r'<body>', r'<div>', r'<\w+\s*>', r'</\w+>'],
            'css': [r'\w+\s*\{', r':\s*\w+;', r'\.#?\w+\s*\{'],
            'sql': [r'SELECT\s+', r'INSERT\s+INTO', r'UPDATE\s+', r'DELETE\s+FROM', r'CREATE\s+TABLE'],
            'bash': [r'#!/bin/bash', r'echo\s+', r'\$\(\w+\)', r'\$\w+'],
            'go': [r'package\s+\w+', r'func\s+\w+\s*\(', r'import\s+\('],
            'rust': [r'fn\s+\w+\s*\(', r'let\s+\w+\s*=', r'impl\s+\w+', r'use\s+\w+'],
            'typescript': [r'function\s+\w+\s*\(.*?\)\s*:\s*\w+', r'interface\s+\w+', r'type\s+\w+'],
            'php': [r'<\?php', r'function\s+\w+\s*\(', r'echo\s+'],
            'ruby': [r'def\s+\w+', r'class\s+\w+', r'puts\s+', r'require\s+".+"'],
            'swift': [r'func\s+\w+\s*\(', r'class\s+\w+', r'let\s+\w+\s*=', r'var\s+\w+\s*='],
            'kotlin': [r'fun\s+\w+\s*\(', r'class\s+\w+', r'val\s+\w+\s*=', r'var\s+\w+\s*='],
            'r': [r'<-', r'library\(\w+\)', r'function\s*\('],
            'matlab': [r'function\s+\w+\s*=', r'%\s*', r'\w+\s*=\s*\[.*?\]']
        }
        
        # 注释模式
        self.comment_patterns = {
            'javascript': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'python': {'single': [r'#.*$'], 'docstring': [r'"""(.*?)"""', r"'''(.*?)'''"]},
            'java': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'c': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'cpp': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'html': {'comment': [r'<!--.*?-->']},
            'css': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'sql': {'single': [r'--.*$'], 'block': [r'/\*.*?\*/']},
            'bash': {'single': [r'#.*$']},
            'go': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'rust': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'typescript': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'php': {'single': [r'//.*$', r'#.*$'], 'block': [r'/\*.*?\*/']},
            'ruby': {'single': [r'#.*$']},
            'swift': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'kotlin': {'single': [r'//.*$'], 'block': [r'/\*.*?\*/']},
            'r': {'single': [r'#.*$']},
            'matlab': {'single': [r'%.*$'], 'block': [r'%\{.*?%\}']}
        }
        
        # 函数定义模式
        self.function_patterns = {
            'javascript': [r'function\s+(\w+)\s*\('],
            'python': [r'def\s+(\w+)\s*\('],
            'java': [r'(public\s+|private\s+|protected\s+)?\w+\s+(\w+)\s*\('],
            'c': [r'\w+\s+(\w+)\s*\('],
            'cpp': [r'\w+\s+(\w+)\s*\('],
            'go': [r'func\s+(\w+)\s*\('],
            'rust': [r'fn\s+(\w+)\s*\('],
            'typescript': [r'function\s+(\w+)\s*\(.*?\)'],
            'php': [r'function\s+(\w+)\s*\('],
            'ruby': [r'def\s+(\w+)'],
            'swift': [r'func\s+(\w+)\s*\('],
            'kotlin': [r'fun\s+(\w+)\s*\('],
            'r': [r'function\s*\(.*?\)\s*\{'],
            'matlab': [r'function\s+\w+\s*=\s*(\w+)\s*\(']
        }
        
        # 类定义模式
        self.class_patterns = {
            'javascript': [r'class\s+(\w+)'],
            'python': [r'class\s+(\w+)'],
            'java': [r'(public\s+)?class\s+(\w+)'],
            'cpp': [r'class\s+(\w+)\s*\{'],
            'go': [r'type\s+(\w+)\s+struct\s*\{'],
            'rust': [r'struct\s+(\w+)\s*\{'],
            'typescript': [r'class\s+(\w+)', r'interface\s+(\w+)'],
            'php': [r'class\s+(\w+)'],
            'ruby': [r'class\s+(\w+)'],
            'swift': [r'class\s+(\w+)', r'struct\s+(\w+)'],
            'kotlin': [r'class\s+(\w+)'],
            # HTML, CSS, SQL, Bash, R等语言没有类的概念
        }
    
    def load_data(self):
        """加载所有模型的回答数据"""
        for filename in os.listdir(self.responses_dir):
            if filename.endswith('.json'):
                file_path = os.path.join(self.responses_dir, filename)
                self.all_files.append(filename)
                model_name = filename.split('_')[1].split('.')[0]  # 提取模型名称
                
                with open(file_path, 'r', encoding='utf-8') as f:
                    data = json.load(f)
                    self.models_data[model_name] = data
        print(f"Loaded {len(self.models_data)} models' data")
    
    def detect_language(self, code: str) -> str:
        """检测代码的编程语言"""
        # 使用正则表达式检测代码的语言特征
        language_scores = defaultdict(int)
        
        for lang, patterns in self.language_patterns.items():
            for pattern in patterns:
                if re.search(pattern, code, re.IGNORECASE):
                    language_scores[lang] += 1
        
        if language_scores:
            # 返回得分最高的语言
            return max(language_scores.items(), key=lambda x: x[1])[0]
        
        # 如果没有检测到特定语言的特征，尝试使用通用规则
        if re.search(r'<html>|<body>|<div>', code, re.IGNORECASE):
            return 'html'
        elif re.search(r'\w+\s*\{.*?\}', code, re.DOTALL):
            return 'css'
        elif re.search(r'SELECT\s+|INSERT\s+|UPDATE\s+|DELETE\s+', code, re.IGNORECASE):
            return 'sql'
        elif re.search(r'#!/bin/bash|echo\s+', code):
            return 'bash'
        
        # 默认返回空字符串表示未知语言
        return ''
    
    def is_code_snippet(self, text: str) -> bool:
        """判断文本是否为代码片段"""
        # 检查是否包含常见的代码语法元素或特定语言的特征
        if not text or len(text.strip()) < 5:
            return False
        
        # 通用代码特征
        code_patterns = [
            r'function\s+\w+\s*\(', r'def\s+\w+', r'func\s+\w+', r'fn\s+\w+',  # 函数定义
            r'class\s+\w+', r'struct\s+\w+', r'interface\s+\w+',  # 类/结构定义
            r'if\s*\(', r'for\s*\(', r'while\s*\(',  # 控制流
            r'=', r';', r'\{', r'\}', r'\[', r'\]',  # 基本语法符号
            r'\#', r'//', r'\*\/', r'%', r'--',  # 注释符号
            r'<html>', r'<div>', r'\.#?\w+\{',  # HTML/CSS特征
            r'SELECT\s+', r'INSERT\s+', r'UPDATE\s+',  # SQL特征
        ]
        
        # 如果文本中包含任何代码模式，则认为是代码
        for pattern in code_patterns:
            if re.search(pattern, text, re.IGNORECASE):
                return True
        
        # 检查是否为纯SQL语句
        if re.match(r'^(SELECT|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP)\b', text.strip(), re.IGNORECASE):
            return True
        
        return False
    
    def extract_code_snippets(self, model_name: str) -> List[str]:
        """从模型数据中提取代码片段"""
        code_snippets = []
        
        for conversation in self.models_data.get(model_name, []):
            for message in conversation:
                if message.get('role') == 'assistant':
                    content = message.get('content', '')
                    if content and self.is_code_snippet(content):
                        code_snippets.append(content)
        
        return code_snippets
    
    def analyze_naming_style(self, code: str) -> Dict[str, Any]:
        """分析代码的命名风格"""
        # 提取变量、函数和类名
        variable_names = []
        function_names = []
        class_names = []
        
        # 检测代码语言
        language = self.detect_language(code)
        
        # 初始化变量模式
        if language in self.variable_patterns:
            variable_patterns = self.variable_patterns.get(language, [])
        else:
            # 通用变量模式
            variable_patterns = [
                r'\b[a-zA-Z_][a-zA-Z0-9_]*\s*=',  # 变量赋值
                r'\bconst\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # JavaScript const
                r'\blet\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # JavaScript let
                r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # JavaScript var
                r'\bint\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Java/C int
                r'\bString\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Java String
                r'\bfloat\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C/C++ float
                r'\bdouble\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C/C++ double
                r'\bchar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C/C++ char
                r'\bbool\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C++ bool
                r'\bval\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Kotlin val
                r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Kotlin var
                r'\bgo\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Go变量
                r'\blet\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Rust let
                r'\btype\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # TypeScript type
                r'\bfunc\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Swift func
                r'\blibrary\("([a-zA-Z_][a-zA-Z0-9_]*)"\)',  # R library
                r'\bload\("([a-zA-Z_][a-zA-Z0-9_]*)"\)',  # R load
            ]
        
        # 提取变量名
        for pattern in variable_patterns:
            matches = re.finditer(pattern, code)
            for match in matches:
                if len(match.groups()) > 0:
                    variable_names.append(match.group(1))
                else:
                    # 提取变量名部分
                    var_name = match.group(0).split('=')[0].strip()
                    if ' ' in var_name:
                        var_name = var_name.split(' ')[-1]
                    variable_names.append(var_name)
        
        # 初始化函数模式
        if language in self.function_patterns:
            function_patterns = self.function_patterns.get(language, [])
        else:
            # 通用函数模式
            function_patterns = [
                r'\bfunction\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # JavaScript函数
                r'\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Python函数
                r'\bpublic\s+\w+\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Java方法
                r'\bprivate\s+\w+\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Java方法
                r'\bprotected\s+\w+\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Java方法
                r'\bfunc\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Go函数
                r'\bfn\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Rust函数
                r'\bfunction\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(.*?\)',  # TypeScript函数
                r'\bfunction\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # PHP函数
                r'\bdef\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Ruby函数
                r'\bfunc\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Swift函数
                r'\bfun\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(',  # Kotlin函数
                r'\bfunction\s*\(.*?\)\s*\{',  # R函数
                r'\bfunction\s+\w+\s*=',  # MATLAB函数
            ]
        
        # 提取函数名
        for pattern in function_patterns:
            matches = re.finditer(pattern, code)
            for match in matches:
                if len(match.groups()) > 0:
                    function_names.append(match.group(1))
        
        # 初始化类模式
        if language in self.class_patterns:
            class_patterns = self.class_patterns.get(language, [])
        else:
            # 通用类模式
            class_patterns = [
                r'\bclass\s+([A-Z][a-zA-Z0-9_]*)',  # 类名（通常以大写开头）
                r'\binterface\s+([A-Z][a-zA-Z0-9_]*)',  # 接口名
                r'\bstruct\s+([A-Z][a-zA-Z0-9_]*)',  # 结构体名
                r'\benum\s+([A-Z][a-zA-Z0-9_]*)',  # 枚举名
                r'\btype\s+([A-Z][a-zA-Z0-9_]*)\s+struct\s*\{',  # Go结构体
            ]
        
        # 提取类名
        for pattern in class_patterns:
            matches = re.finditer(pattern, code)
            for match in matches:
                if len(match.groups()) > 0:
                    class_names.append(match.group(1))
            matches = re.finditer(pattern, code)
            for match in matches:
                if len(match.groups()) > 0:
                    variable_names.append(match.group(1))
                else:
                    # 提取变量名部分
                    var_name = match.group(0).split('=')[0].strip()
                    if ' ' in var_name:
                        var_name = var_name.split(' ')[-1]
                    variable_names.append(var_name)
        
        for pattern in function_patterns:
            matches = re.finditer(pattern, code)
            for match in matches:
                if len(match.groups()) > 0:
                    function_names.append(match.group(1))
        
        for pattern in class_patterns:
            matches = re.finditer(pattern, code)
            for match in matches:
                if len(match.groups()) > 0:
                    class_names.append(match.group(1))
        
        # 分析命名风格
        def analyze_case(names: List[str]) -> Dict[str, Any]:
            if not names:
                return {'camelCase': 0, 'snake_case': 0, 'PascalCase': 0, 'UPPERCASE': 0, 'lowercase': 0}
            
            case_stats = defaultdict(int)
            for name in names:
                # 确保name是字符串类型
                if not isinstance(name, str):
                    continue
                
                if re.match(r'^[a-z][a-zA-Z0-9]*$', name) and re.search(r'[A-Z]', name):
                    case_stats['camelCase'] += 1
                elif re.match(r'^[a-z][a-z0-9_]*$', name) and '_' in name:
                    case_stats['snake_case'] += 1
                elif re.match(r'^[A-Z][a-zA-Z0-9]*$', name):
                    case_stats['PascalCase'] += 1
                elif re.match(r'^[A-Z_][A-Z0-9_]*$', name):
                    case_stats['UPPERCASE'] += 1
                elif re.match(r'^[a-z][a-z0-9]*$', name):
                    case_stats['lowercase'] += 1
            
            return dict(case_stats)
        
        # 计算命名长度
        def calculate_length_stats(names: List[str]) -> Dict[str, Any]:
            if not names:
                return {'avg': 0, 'min': 0, 'max': 0}
            
            # 确保只计算字符串类型的name的长度
            valid_names = [name for name in names if isinstance(name, str)]
            if not valid_names:
                return {'avg': 0, 'min': 0, 'max': 0}
            
            lengths = [len(name) for name in valid_names]
            return {
                'avg': statistics.mean(lengths),
                'min': min(lengths),
                'max': max(lengths)
            }
        
        # 检查单字符命名
        single_char_vars = sum(1 for name in variable_names if isinstance(name, str) and len(name) == 1 and name.isalpha())
        
        return {
            'variables': {
                'count': len(variable_names),
                'cases': analyze_case(variable_names),
                'length': calculate_length_stats(variable_names),
                'single_char_count': single_char_vars
            },
            'functions': {
                'count': len(function_names),
                'cases': analyze_case(function_names),
                'length': calculate_length_stats(function_names)
            },
            'classes': {
                'count': len(class_names),
                'cases': analyze_case(class_names),
                'length': calculate_length_stats(class_names)
            }
        }
    
    def analyze_comments(self, code: str) -> Dict[str, Any]:
        """分析代码的注释风格"""
        # 计算代码行数
        code_lines = [line for line in code.split('\n') if line.strip()]
        total_code_lines = len(code_lines)
        
        # 检测代码语言
        language = self.detect_language(code)
        
        # 根据语言选择相应的注释模式
        single_line_comments = 0
        block_comments = 0
        docstrings = 0
        
        if language in self.comment_patterns:
            patterns = self.comment_patterns[language]
            if 'single' in patterns:
                for pattern in patterns['single']:
                    single_line_comments += len(re.findall(pattern, code, re.MULTILINE))
            if 'block' in patterns:
                for pattern in patterns['block']:
                    block_comments += len(re.findall(pattern, code, re.DOTALL))
            if 'docstring' in patterns:
                for pattern in patterns['docstring']:
                    docstrings += len(re.findall(pattern, code, re.DOTALL))
            if 'comment' in patterns:
                for pattern in patterns['comment']:
                    block_comments += len(re.findall(pattern, code, re.DOTALL))
        else:
            # 通用注释模式
            single_line_comments = len(re.findall(r'//.*$', code, re.MULTILINE))
            single_line_comments += len(re.findall(r'#.*$', code, re.MULTILINE))
            single_line_comments += len(re.findall(r'%.*$', code, re.MULTILINE))
            single_line_comments += len(re.findall(r'--.*$', code, re.MULTILINE))
            
            block_comments = len(re.findall(r'\/\*.*?\*\/', code, re.DOTALL))
            block_comments += len(re.findall(r'<!--.*?-->', code, re.DOTALL))
            block_comments += len(re.findall(r'%\{.*?%\}', code, re.DOTALL))
            
            docstrings = len(re.findall(r'"""(.*?)"""', code, re.DOTALL))
            docstrings += len(re.findall(r"'''(.*?)'''", code, re.DOTALL))
        
        # 计算Python特定注释
        python_comments = 0
        if language == 'python':
            python_comments = len(re.findall(r'#.*$', code, re.MULTILINE))
            python_comments += len(re.findall(r'"""(.*?)"""', code, re.DOTALL))
            python_comments += len(re.findall(r"'''(.*?)'''", code, re.DOTALL))
        
        # 计算注释密度
        total_comments = single_line_comments + block_comments + docstrings
        comment_density = (total_comments / total_code_lines) * 100 if total_code_lines > 0 else 0
        
        return {
            'total_comments': total_comments,
            'single_line_comments': single_line_comments,
            'python_comments': python_comments,
            'block_comments': block_comments,
            'docstrings': docstrings,
            'comment_density': comment_density
        }
    
    def analyze_syntax_and_structure(self, code: str) -> Dict[str, Any]:
        """分析代码的语法与结构"""
        # 代码块结构
        functions = len(re.findall(r'\bfunction\s+\w+\s*\(|\bdef\s+\w+\s*\(', code))
        classes = len(re.findall(r'\bclass\s+\w+', code))
        
        # 控制流使用
        if_statements = len(re.findall(r'\bif\b\s*\(', code))
        for_loops = len(re.findall(r'\bfor\b\s*\(', code)) + len(re.findall(r'\bfor\s+\w+\s+in\b', code))
        while_loops = len(re.findall(r'\bwhile\b\s*\(', code))
        try_except = len(re.findall(r'\btry\b', code))
        
        # 缩进风格
        lines = code.split('\n')
        leading_spaces = []
        leading_tabs = []
        
        for line in lines:
            stripped = line.lstrip()
            if stripped and not stripped.startswith(('#', '//', '/*', '*')):
                leading_count = len(line) - len(stripped)
                if line.startswith(' '):
                    leading_spaces.append(leading_count)
                elif line.startswith('\t'):
                    leading_tabs.append(leading_count)
        
        # 计算平均缩进
        avg_spaces = statistics.mean(leading_spaces) if leading_spaces else 0
        avg_tabs = statistics.mean(leading_tabs) if leading_tabs else 0
        
        # 行长度
        line_lengths = [len(line) for line in lines]
        avg_line_length = statistics.mean(line_lengths) if line_lengths else 0
        max_line_length = max(line_lengths) if line_lengths else 0
        
        # 空行数量
        empty_lines = sum(1 for line in lines if not line.strip())
        
        return {
            'functions_count': functions,
            'classes_count': classes,
            'control_flow': {
                'if_statements': if_statements,
                'for_loops': for_loops,
                'while_loops': while_loops,
                'try_except': try_except
            },
            'indentation': {
                'avg_spaces': avg_spaces,
                'avg_tabs': avg_tabs,
                'mixes_tabs_spaces': bool(leading_spaces) and bool(leading_tabs)
            },
            'line_length': {
                'avg': avg_line_length,
                'max': max_line_length
            },
            'empty_lines': empty_lines
        }
    
    def analyze_style_consistency(self, code: str) -> Dict[str, Any]:
        """分析代码的风格一致性"""
        # 引号风格
        single_quotes = len(re.findall(r"'[^']*'", code))
        double_quotes = len(re.findall(r'"[^"]*"', code))
        
        # 运算符空格
        # 检查常见运算符前后是否有空格
        operators = ['+', '-', '*', '/', '=', '==', '!=', '>', '<', '>=', '<=']
        operator_spacing = defaultdict(int)
        
        for op in operators:
            # 转义特殊字符
            escaped_op = re.escape(op)
            # 匹配运算符前后有空格的情况
            pattern_with_spaces = fr'\s{escaped_op}\s'
            # 匹配运算符前后没有空格的情况
            pattern_without_spaces = fr'(?<!\s){escaped_op}(?!\s)'
            
            with_spaces = len(re.findall(pattern_with_spaces, code))
            without_spaces = len(re.findall(pattern_without_spaces, code))
            
            operator_spacing[op] = {
                'with_spaces': with_spaces,
                'without_spaces': without_spaces
            }
        
        # 列表/字典/集合表示
        # 检查是否在多行拆分
        multi_line_containers = len(re.findall(r'\[\s*\n|\{\s*\n|\(\s*\n', code))
        
        # 检查是否使用尾逗号
        trailing_commas = len(re.findall(r',\s*\]|,\s*\}|,\s*\)', code))
        
        return {
            'quotes': {
                'single_quotes': single_quotes,
                'double_quotes': double_quotes
            },
            'operator_spacing': dict(operator_spacing),
            'containers': {
                'multi_line': multi_line_containers,
                'trailing_commas': trailing_commas
            }
        }
    
    def analyze_complexity(self, code: str) -> Dict[str, Any]:
        """分析代码的复杂度与可读性"""
        # 圈复杂度（简单估算）
        # 计算决策点数量：if, for, while, &&, ||, ?, catch, case等
        complexity = len(re.findall(r'\bif\b\s*\(|\bfor\b\s*\(|\bwhile\b\s*\(|&&|\|\||\?\s*:|\bcatch\b|\bcase\b', code)) + 1
        
        # 嵌套深度（简单估算）
        # 计算缩进级别变化
        lines = code.split('\n')
        max_indent = 0
        current_indent = 0
        prev_indent = 0
        
        for line in lines:
            stripped = line.lstrip()
            if stripped and not stripped.startswith(('#', '//', '/*', '*')):
                indent = len(line) - len(stripped)
                
                if indent > prev_indent:
                    current_indent += 1
                    max_indent = max(max_indent, current_indent)
                elif indent < prev_indent:
                    current_indent -= max(1, prev_indent - indent)  # 保守估计
                    current_indent = max(0, current_indent)
                
                prev_indent = indent
        
        # 代码行数
        code_lines = [line for line in lines if line.strip()]
        total_lines = len(code_lines)
        
        # 平均函数长度（估算）
        functions = re.findall(r'(\bfunction\s+\w+\s*\(.*?\{.*?\}|\bdef\s+\w+\s*\(.*?:.*?^(?=\bdef\b|\Z))', code, re.DOTALL | re.MULTILINE)
        function_lines = [len(func.split('\n')) for func in functions]
        avg_function_lines = statistics.mean(function_lines) if function_lines else 0
        
        return {
            'cyclomatic_complexity': complexity,
            'max_nesting_depth': max_indent,
            'total_lines': total_lines,
            'avg_function_lines': avg_function_lines
        }
    
    def analyze_special_patterns(self, code: str) -> Dict[str, Any]:
        """分析代码中的特殊模式或习惯"""
        # 检测代码语言
        language = self.detect_language(code)
        
        # 常用库调用（针对不同语言）
        library_calls = defaultdict(int)
        
        if language == 'python':
            python_libs = {
                'numpy': r'\bimport\s+numpy|\bnp\.', 
                'pandas': r'\bimport\s+pandas|\bpd\.',
                'sklearn': r'\bimport\s+sklearn',
                'matplotlib': r'\bimport\s+matplotlib',
                'tensorflow': r'\bimport\s+tensorflow',
                'pytorch': r'\bimport\s+torch',
                'requests': r'\bimport\s+requests'
            }
            for lib, pattern in python_libs.items():
                library_calls[lib] = len(re.findall(pattern, code))
        elif language == 'javascript':
            js_libs = {
                'React': r'\bimport\s+React|\bReact\.',
                'jQuery': r'\$\.|\bjQuery\.',
                'axios': r'\baxios\.',
                'express': r'\bexpress\.',
                'vue': r'\bVue\.',
                'angular': r'\bangular\.'
            }
            for lib, pattern in js_libs.items():
                library_calls[lib] = len(re.findall(pattern, code))
        elif language == 'java':
            java_libs = {
                'Stream': r'\bStream\.',
                'List': r'\bList\.',
                'Map': r'\bMap\.',
                'ArrayList': r'\bArrayList\.',
                'HashMap': r'\bHashMap\.',
                'System': r'\bSystem\.out\.println'
            }
            for lib, pattern in java_libs.items():
                library_calls[lib] = len(re.findall(pattern, code))
        elif language == 'c':
            c_libs = {
                'stdio': r'#include\s*<stdio\.h>',
                'stdlib': r'#include\s*<stdlib\.h>',
                'string': r'#include\s*<string\.h>'
            }
            for lib, pattern in c_libs.items():
                library_calls[lib] = len(re.findall(pattern, code))
        elif language == 'cpp':
            cpp_libs = {
                'iostream': r'#include\s*<iostream>',
                'vector': r'\bvector\s*<',
                'string': r'\bstring\s*',
                'algorithm': r'#include\s*<algorithm>'
            }
            for lib, pattern in cpp_libs.items():
                library_calls[lib] = len(re.findall(pattern, code))
        elif language == 'go':
            go_libs = {
                'fmt': r'import\s+"fmt"',
                'net/http': r'import\s+"net/http"',
                'encoding/json': r'import\s+"encoding/json"'
            }
            for lib, pattern in go_libs.items():
                library_calls[lib] = len(re.findall(pattern, code))
        elif language == 'rust':
            rust_libs = {
                'std': r'use\s+std::',
                'serde': r'use\s+serde::',
                'tokio': r'use\s+tokio::'
            }
            for lib, pattern in rust_libs.items():
                library_calls[lib] = len(re.findall(pattern, code))
        
        # 异常处理习惯
        try_except_count = 0
        if language in ['python', 'javascript', 'java', 'cpp', 'php']:
            try_except_count = len(re.findall(r'\btry\b', code))
        elif language == 'go':
            try_except_count = len(re.findall(r'\bif\s+err\s+!=\s+nil', code))
        elif language == 'rust':
            try_except_count = len(re.findall(r'\bResult\b|\bOk\b|\bErr\b', code))
        
        # 返回值习惯
        early_returns = 0
        none_returns = 0
        
        if language == 'python':
            early_returns = len(re.findall(r'\breturn\b.*?$', code, re.MULTILINE))
            none_returns = len(re.findall(r'\breturn\s+None\b', code))
        else:
            early_returns = len(re.findall(r'\breturn\b.*?;|\breturn\b.*?$', code, re.MULTILINE))
            
            # 针对不同语言的空返回值
            if language == 'javascript':
                none_returns = len(re.findall(r'\breturn\s+null\b|\breturn\s+undefined\b', code))
            elif language in ['java', 'cpp']:
                none_returns = len(re.findall(r'\breturn\s+null\b|\breturn\s+nullptr\b', code))
            elif language == 'go':
                none_returns = len(re.findall(r'\breturn\s+nil\b', code))
            elif language == 'rust':
                none_returns = len(re.findall(r'\breturn\s+None\b|\breturn\s+Err\b', code))
        
        return {
            'library_calls': dict(library_calls),
            'try_except_count': try_except_count,
            'early_returns': early_returns,
            'none_returns': none_returns
        }
    
    def analyze_all(self):
        """分析所有模型的代码风格"""
        # 初始化语言特定的正则表达式模式
        self._init_language_patterns()
        
        # 初始化变量定义模式
        self.variable_patterns = {
            'javascript': [
                r'\bconst\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # JavaScript const
                r'\blet\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # JavaScript let
                r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # JavaScript var
            ],
            'python': [
                r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s*=',  # Python变量赋值
                r'\bimport\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Python import
                r'\bfrom\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+import',  # Python from import
            ],
            'java': [
                r'\bint\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Java int
                r'\bString\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Java String
                r'\bdouble\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Java double
                r'\bboolean\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Java boolean
            ],
            'c': [
                r'\bint\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C int
                r'\bfloat\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C float
                r'\bdouble\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C double
                r'\bchar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C char
            ],
            'cpp': [
                r'\bint\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C++ int
                r'\bstd::string\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C++ string
                r'\bvector<.*?>\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # C++ vector
            ],
            'go': [
                r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Go var
                r'\b([a-zA-Z_][a-zA-Z0-9_]*)\s+:='  # Go short variable declaration
            ],
            'rust': [
                r'\blet\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Rust let
                r'\blet\s+mut\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Rust mutable let
            ],
            'kotlin': [
                r'\bval\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Kotlin val
                r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Kotlin var
            ],
            'swift': [
                r'\blet\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Swift let
                r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # Swift var
            ],
            'typescript': [
                r'\bconst\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # TypeScript const
                r'\blet\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # TypeScript let
                r'\bvar\s+([a-zA-Z_][a-zA-Z0-9_]*)',  # TypeScript var
            ]
        }
        
        for model_name, model_data in self.models_data.items():
            print(f"分析模型: {model_name}")
            
            # 提取代码片段
            code_snippets = self.extract_code_snippets(model_name)
            
            if not code_snippets:
                print(f"警告: 未找到 {model_name} 的有效代码片段")
                continue
            
            # 初始化统计数据
            naming_stats = defaultdict(lambda: {'count': [], 'cases': defaultdict(list), 'length': defaultdict(list), 'single_char_count': []})
            comment_stats = defaultdict(list)
            syntax_stats = defaultdict(lambda: defaultdict(list))
            # 修改consistency_stats的初始化，支持三级嵌套
            consistency_stats = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            complexity_stats = defaultdict(list)
            # 修改pattern_stats的初始化
            pattern_stats = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))
            
            # 分析每个代码片段
            for i, code in enumerate(code_snippets):
                if i % 100 == 0 and i > 0:
                    print(f"  已分析 {i}/{len(code_snippets)} 个代码片段")
                
                # 分析命名风格
                naming = self.analyze_naming_style(code)
                for category, data in naming.items():
                    if 'count' in data:
                        naming_stats[category]['count'].append(data['count'])
                    if 'cases' in data:
                        for case, count in data['cases'].items():
                            naming_stats[category]['cases'][case].append(count)
                    if 'length' in data:
                        for metric, value in data['length'].items():
                            naming_stats[category]['length'][metric].append(value)
                    if 'single_char_count' in data:
                        naming_stats[category]['single_char_count'].append(data['single_char_count'])
                
                # 分析注释风格
                comments = self.analyze_comments(code)
                for metric, value in comments.items():
                    comment_stats[metric].append(value)
                
                    # 分析语法与结构
                syntax = self.analyze_syntax_and_structure(code)
                for category, data in syntax.items():
                    if isinstance(data, dict):
                        for metric, value in data.items():
                            if isinstance(value, dict):
                                for sub_metric, sub_value in value.items():
                                    syntax_stats[category][metric][sub_metric].append(sub_value)
                            else:
                                syntax_stats[category][metric].append(value)
                    else:
                        # 创建一个特殊的键来存储非字典值
                        syntax_stats[category]['_value'].append(data)
                
                # 分析风格一致性
                consistency = self.analyze_style_consistency(code)
                for category, data in consistency.items():
                    if isinstance(data, dict):
                        for metric, value in data.items():
                            if isinstance(value, dict):
                                for sub_metric, sub_value in value.items():
                                    consistency_stats[category][metric][sub_metric].append(sub_value)
                            else:
                                # 创建一个特殊的键来存储非字典值
                                consistency_stats[category][metric]['_value'].append(value)
                    else:
                        # 创建一个特殊的键来存储非字典值
                        consistency_stats[category]['_value']['_value'].append(data)
                
                # 分析复杂度与可读性
                complexity = self.analyze_complexity(code)
                for metric, value in complexity.items():
                    complexity_stats[metric].append(value)
                
                # 分析特殊模式或习惯
                patterns = self.analyze_special_patterns(code)
                for category, data in patterns.items():
                    if isinstance(data, dict):
                        for metric, value in data.items():
                            if isinstance(value, dict):
                                for sub_metric, sub_value in value.items():
                                    pattern_stats[category][metric][sub_metric].append(sub_value)
                            else:
                                # 创建一个特殊的键来存储非字典值
                                pattern_stats[category][metric]['_value'].append(value)
                    else:
                        # 创建一个特殊的键来存储非字典值
                        pattern_stats[category]['_value']['_value'].append(data)
            
            # 计算平均值
            def calculate_averages(stats):
                averages = {}
                for key, values in stats.items():
                    if isinstance(values, list):
                        if values:  # 确保列表不为空
                            averages[key] = statistics.mean(values) if len(values) > 0 else 0
                        else:
                            averages[key] = 0
                    elif isinstance(values, dict):
                        averages[key] = calculate_averages(values)
                return averages
            
            # 保存统计结果
            self.models_stats[model_name] = {
                'naming': calculate_averages(naming_stats),
                'comments': calculate_averages(comment_stats),
                'syntax': calculate_averages(syntax_stats),
                'consistency': calculate_averages(consistency_stats),
                'complexity': calculate_averages(complexity_stats),
                'patterns': calculate_averages(pattern_stats),
                'total_snippets': len(code_snippets)
            }
            
            print(f"  Analysis completed, total {len(code_snippets)} code snippets")
    
    def generate_report(self, output_file: str = 'code_style_report.json'):
        """Generate analysis report"""
        with open(output_file, 'w', encoding='utf-8') as f:
            json.dump(self.models_stats, f, ensure_ascii=False, indent=2)
        print(f"Analysis report saved to {output_file}")
    
    def visualize_comparison(self, output_dir: str = 'visualizations'):
        """Visualize code style comparison between models"""
        # 创建输出目录
        os.makedirs(output_dir, exist_ok=True)
        
        # 准备数据框
        model_names = list(self.models_stats.keys())
        
        # 1. 命名风格对比
        self._visualize_naming_comparison(model_names, output_dir)
        
        # 2. 注释密度对比
        self._visualize_comment_density(model_names, output_dir)
        
        # 3. 复杂度对比
        self._visualize_complexity_comparison(model_names, output_dir)
        
        # 4. 控制流使用对比
        self._visualize_control_flow_comparison(model_names, output_dir)
        
        # 5. 缩进风格对比
        self._visualize_indentation_comparison(model_names, output_dir)
        
        print(f"可视化图表已保存至 {output_dir} 目录")
    
    def _get_model_colors(self):
        """获取用户自定义的模型颜色映射"""
        # 用户自定义的RGB颜色值
        model_colors = {
            'ChatGPT': (255/255, 230/255, 153/255),  # 黄色
            'DeepSeek': (157/255, 195/255, 230/255),  # 浅蓝色
            'Claude': (244/255, 177/255, 131/255),  # 橙色
            'Gemini': (169/255, 209/255, 142/255),  # 绿色
            'Grok': (143/255, 170/255, 220/255)  # 深蓝色
        }
        return model_colors
    
    def _visualize_naming_comparison(self, model_names: List[str], output_dir: str):
        """Visualize naming style comparison"""
        try:
            # 准备数据
            data = []
            for model in model_names:
                stats = self.models_stats[model]
                # 计算主要命名风格的比例
                var_count = stats['naming'].get('variables', {}).get('count', 0)
                if var_count > 0:
                    camel_case = stats['naming'].get('variables', {}).get('cases', {}).get('camelCase', 0)
                    snake_case = stats['naming'].get('variables', {}).get('cases', {}).get('snake_case', 0)
                    pascal_case = stats['naming'].get('variables', {}).get('cases', {}).get('PascalCase', 0)
                    
                    data.append({
                        'model': model,
                        'camelCase': camel_case / var_count * 100,
                        'snake_case': snake_case / var_count * 100,
                        'PascalCase': pascal_case / var_count * 100
                    })
            
            if data:
                df = pd.DataFrame(data)
                plt.figure(figsize=(12, 6))
                # 获取自定义颜色
                model_colors = self._get_model_colors()
                colors = [model_colors.get(model, (0.5, 0.5, 0.5)) for model in df['model']]
                df.set_index('model').plot(kind='bar', stacked=True, color=colors)
                plt.ylabel('Percentage (%)')
                # 放大X轴坐标字体并使用对应模型颜色
                ax = plt.gca()
                xtick_labels = [label.get_text() for label in ax.get_xticklabels()]
                plt.xticks(rotation=45, fontsize=12)
                for i, label in enumerate(ax.get_xticklabels()):
                    model_name = xtick_labels[i]
                    label.set_color(model_colors.get(model_name, (0.5, 0.5, 0.5)))
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'naming_style_comparison.png'))
                plt.close()
        except Exception as e:
            print(f"Error generating naming style comparison chart: {str(e)}")
    
    def _visualize_comment_density(self, model_names: List[str], output_dir: str):
        """Visualize comment density comparison"""
        try:
            data = []
            for model in model_names:
                stats = self.models_stats[model]
                data.append({
                    'model': model,
                    'comment_density': stats['comments'].get('comment_density', 0)
                })
            
            if data:
                df = pd.DataFrame(data)
                plt.figure(figsize=(12, 6))
                # 获取自定义颜色
                model_colors = self._get_model_colors()
                colors = [model_colors.get(model, (0.5, 0.5, 0.5)) for model in df['model']]
                sns.barplot(x='model', y='comment_density', data=df, hue='model', palette=colors, legend=False, width=0.6)
                plt.ylabel('Comment Density (%)')
                # 放大X轴坐标字体并使用对应模型颜色
                ax = plt.gca()
                xtick_labels = [label.get_text() for label in ax.get_xticklabels()]
                plt.xticks(rotation=0, fontsize=20)
                for i, label in enumerate(ax.get_xticklabels()):
                    model_name = xtick_labels[i]
                    label.set_color(model_colors.get(model_name, (0.5, 0.5, 0.5)))
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'comment_density_comparison.png'))
                plt.close()
        except Exception as e:
            print(f"Error generating comment density comparison chart: {str(e)}")
    
    def _visualize_complexity_comparison(self, model_names: List[str], output_dir: str):
        """Visualize complexity comparison"""
        try:
            data = []
            for model in model_names:
                stats = self.models_stats[model]
                data.append({
                    'model': model,
                    'cyclomatic_complexity': stats['complexity'].get('cyclomatic_complexity', 0),
                    'max_nesting_depth': stats['complexity'].get('max_nesting_depth', 0),
                    'avg_function_lines': stats['complexity'].get('avg_function_lines', 0)
                })
            
            if data:
                df = pd.DataFrame(data)
                fig, axes = plt.subplots(3, 1, figsize=(12, 15))
                
                # 获取自定义颜色
                model_colors = self._get_model_colors()
                colors = [model_colors.get(model, (0.5, 0.5, 0.5)) for model in df['model']]
                
                sns.barplot(x='model', y='cyclomatic_complexity', data=df, hue='model', palette=colors, legend=False, ax=axes[0], width=0.6)
                axes[0].tick_params(axis='x', rotation=0, labelsize=20)
                axes[0].set_ylabel('Cyclomatic Complexity')
                # 设置X轴标签颜色
                xtick_labels = [label.get_text() for label in axes[0].get_xticklabels()]
                for i, label in enumerate(axes[0].get_xticklabels()):
                    model_name = xtick_labels[i]
                    label.set_color(model_colors.get(model_name, (0.5, 0.5, 0.5)))
                
                sns.barplot(x='model', y='max_nesting_depth', data=df, hue='model', palette=colors, legend=False, ax=axes[1], width=0.6)
                axes[1].tick_params(axis='x', rotation=0, labelsize=20)
                axes[1].set_ylabel('Max Nesting Depth')
                # 设置X轴标签颜色
                xtick_labels = [label.get_text() for label in axes[1].get_xticklabels()]
                for i, label in enumerate(axes[1].get_xticklabels()):
                    model_name = xtick_labels[i]
                    label.set_color(model_colors.get(model_name, (0.5, 0.5, 0.5)))
                
                sns.barplot(x='model', y='avg_function_lines', data=df, hue='model', palette=colors, legend=False, ax=axes[2], width=0.6)
                axes[2].tick_params(axis='x', rotation=0, labelsize=20)
                axes[2].set_ylabel('Avg Function Lines')
                # 设置X轴标签颜色
                xtick_labels = [label.get_text() for label in axes[2].get_xticklabels()]
                for i, label in enumerate(axes[2].get_xticklabels()):
                    model_name = xtick_labels[i]
                    label.set_color(model_colors.get(model_name, (0.5, 0.5, 0.5)))
                
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'complexity_comparison.png'))
                plt.close()
        except Exception as e:
            print(f"Error generating complexity comparison chart: {str(e)}")
    
    def _visualize_control_flow_comparison(self, model_names: List[str], output_dir: str):
        """Visualize control flow comparison"""
        try:
            data = []
            for model in model_names:
                stats = self.models_stats[model]
                data.append({
                    'model': model,
                    'if_statements': stats['syntax'].get('control_flow', {}).get('if_statements', 0),
                    'for_loops': stats['syntax'].get('control_flow', {}).get('for_loops', 0),
                    'while_loops': stats['syntax'].get('control_flow', {}).get('while_loops', 0),
                    'try_except': stats['syntax'].get('control_flow', {}).get('try_except', 0)
                })
            
            if data:
                df = pd.DataFrame(data)
                plt.figure(figsize=(12, 8))
                # 获取自定义颜色
                model_colors = self._get_model_colors()
                colors = [model_colors.get(model, (0.5, 0.5, 0.5)) for model in df['model']]
                df.set_index('model').plot(kind='bar', color=colors)
                plt.ylabel('Frequency')
                # 放大X轴坐标字体并使用对应模型颜色
                ax = plt.gca()
                xtick_labels = [label.get_text() for label in ax.get_xticklabels()]
                plt.xticks(rotation=45, fontsize=12)
                for i, label in enumerate(ax.get_xticklabels()):
                    model_name = xtick_labels[i]
                    label.set_color(model_colors.get(model_name, (0.5, 0.5, 0.5)))
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'control_flow_comparison.png'))
                plt.close()
        except Exception as e:
            print(f"Error generating control flow comparison chart: {str(e)}")
    
    def _visualize_indentation_comparison(self, model_names: List[str], output_dir: str):
        """Visualize indentation style comparison"""
        try:
            data = []
            for model in model_names:
                stats = self.models_stats[model]
                data.append({
                    'model': model,
                    'avg_spaces': stats['syntax'].get('indentation', {}).get('avg_spaces', 0),
                    'mixes_tabs_spaces': stats['syntax'].get('indentation', {}).get('mixes_tabs_spaces', False)
                })
            
            if data:
                df = pd.DataFrame(data)
                plt.figure(figsize=(12, 6))
                # 获取自定义颜色
                model_colors = self._get_model_colors()
                colors = [model_colors.get(model, (0.5, 0.5, 0.5)) for model in df['model']]
                sns.barplot(x='model', y='avg_spaces', data=df, hue='model', palette=colors, legend=False, width=0.6)
                plt.ylabel('Average Spaces')
                # 放大X轴坐标字体并使用对应模型颜色
                ax = plt.gca()
                xtick_labels = [label.get_text() for label in ax.get_xticklabels()]
                plt.xticks(rotation=0, fontsize=20)
                for i, label in enumerate(ax.get_xticklabels()):
                    model_name = xtick_labels[i]
                    label.set_color(model_colors.get(model_name, (0.5, 0.5, 0.5)))
                plt.tight_layout()
                plt.savefig(os.path.join(output_dir, 'indentation_comparison.png'))
                plt.close()
        except Exception as e:
            print(f"Error generating indentation comparison chart: {str(e)}")


if __name__ == "__main__":
    # 设置解决负号显示问题
    plt.rcParams['axes.unicode_minus'] = False
    
    # 初始化分析器
    analyzer = CodeStyleAnalyzer('filtered_response')
    
    # 加载数据
    print("Loading data...")
    analyzer.load_data()
    
    # 分析代码风格
    print("Analyzing code style...")
    analyzer.analyze_all()
    
    # 生成报告
    print("Generating analysis report...")
    analyzer.generate_report()
    
    # 可视化对比结果
    print("Generating visualization charts...")
    analyzer.visualize_comparison()
    
    print("Code style analysis completed!")
