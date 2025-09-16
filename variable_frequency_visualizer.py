import json
import matplotlib.pyplot as plt
import os
from collections import Counter

# 设置中文字体支持
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号
plt.rcParams['axes.labelsize'] = 16  # 坐标轴标签字体大小调大4倍（默认约4-5）
plt.rcParams['xtick.labelsize'] = 16  # 坐标轴刻度字体大小调大4倍
plt.rcParams['ytick.labelsize'] = 16  # 坐标轴刻度字体大小调大4倍

class VariableFrequencyVisualizer:
    # 模型颜色映射（RGB值除以255转换为matplotlib支持的0-1范围）
    MODEL_COLORS = {
        'ChatGPT': (255/255, 230/255, 153/255),   # 黄色调
        'DeepSeek': (157/255, 195/255, 230/255),  # 蓝色调
        'Claude': (244/255, 177/255, 131/255),    # 橙色调
        'Gemini': (169/255, 209/255, 142/255),    # 绿色调
        'Grok': (143/255, 170/255, 220/255)       # 紫色调
    }
    
    def __init__(self, report_file):
        self.report_file = report_file
        self.data = self.load_data()
        self.output_dir = 'top_10_variables'
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)

    def load_data(self):
        """加载变量频率统计数据"""
        with open(self.report_file, 'r', encoding='utf-8') as f:
            data = json.load(f)
        return data

    def plot_top_variables(self, model_name, top_n=10, figsize=(12, 8)):
        """绘制特定模型的前N个最常用变量名"""
        if model_name not in self.data:
            print(f"未找到模型 {model_name} 的数据")
            return
        
        # 获取前N个变量名
        variables = self.data[model_name]
        top_variables = dict(sorted(variables.items(), key=lambda x: x[1], reverse=True)[:top_n])
        
        # 创建图表
        plt.figure(figsize=figsize)
        # 使用对应模型的颜色
        color = self.MODEL_COLORS.get(model_name, 'skyblue')
        bars = plt.barh(list(top_variables.keys()), list(top_variables.values()), color=color)
        
        # 添加数值标签
        for bar in bars:
            width = bar.get_width()
            plt.text(width + 1, bar.get_y() + bar.get_height()/2, f'{width}', ha='left', va='center')
        
        plt.xlabel('Frequency')
        plt.ylabel('Variable Name')
        plt.tight_layout()
        
        # 保存图表
        output_path = os.path.join(self.output_dir, f'{model_name}_top_{top_n}_variables.png')
        plt.savefig(output_path)
        plt.close()
        
        print(f"图表已保存至: {output_path}")
        return output_path

    def visualize_all(self):
        """为所有模型生成top 10变量的可视化图表"""
        # 为每个模型生成单独的图表
        for model_name in self.data:
            self.plot_top_variables(model_name)

if __name__ == '__main__':
    # 创建可视化器实例
    visualizer = VariableFrequencyVisualizer('variable_frequency_report.json')
    
    # 为所有模型生成可视化
    visualizer.visualize_all()
    
    print("所有top 10变量可视化图表已生成完毕！")