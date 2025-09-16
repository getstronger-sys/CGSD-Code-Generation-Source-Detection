import os
import json
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import matplotlib.pyplot as plt

class CodeSimilarityAnalyzer:
    def __init__(self, response_dir, output_dir='similarity_results'):
        self.response_dir = response_dir
        self.output_dir = output_dir
        if not os.path.exists(self.output_dir):
            os.makedirs(self.output_dir)
        
        self.models_data = self.load_models_data()
        self.model_names = list(self.models_data.keys())
    
    def load_models_data(self):
        """加载所有模型的代码响应数据"""
        models_data = {}
        
        for filename in os.listdir(self.response_dir):
            if filename.endswith('.json'):
                # 从文件名提取模型名称，如"CodeAlpaca_ChatGPT.json" -> "ChatGPT"
                model_name = filename.split('_')[-1].replace('.json', '')
                file_path = os.path.join(self.response_dir, filename)
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        data = json.load(f)
                        # 提取所有assistant的响应代码
                        code_responses = []
                        for conversation in data:
                            for message in conversation:
                                if message.get('role') == 'assistant':
                                    code_responses.append(message.get('content', ''))
                        
                        models_data[model_name] = code_responses
                        print(f"已加载 {model_name} 的 {len(code_responses)} 个代码响应")
                except Exception as e:
                    print(f"加载 {filename} 时出错: {e}")
        
        return models_data
    
    def preprocess_code(self, code):
        """预处理代码文本"""
        # 简单预处理：移除多余空白字符，转换为小写
        import re
        code = code.strip()
        code = re.sub('\s+', ' ', code)
        code = code.lower()
        return code
    
    def calculate_pairwise_similarity(self, model_code1, model_code2, analyzer='char', ngram_range=(3, 3)):
        """计算两个模型代码响应的平均余弦相似度"""
        # 预处理所有代码
        processed_code1 = [self.preprocess_code(code) for code in model_code1]
        processed_code2 = [self.preprocess_code(code) for code in model_code2]
        
        # 合并所有代码用于TF-IDF训练
        all_code = processed_code1 + processed_code2
        
        # 创建TF-IDF向量器
        vectorizer = TfidfVectorizer(
            analyzer=analyzer,  # 'char' 或 'word'
            ngram_range=ngram_range,
            min_df=1,
            max_df=0.95
        )
        
        # 拟合并转换
        tfidf_matrix = vectorizer.fit_transform(all_code)
        
        # 分割为两个模型的TF-IDF矩阵
        tfidf_model1 = tfidf_matrix[:len(processed_code1)]
        tfidf_model2 = tfidf_matrix[len(processed_code1):]
        
        # 计算两个模型代码响应之间的相似度矩阵
        similarity_matrix = cosine_similarity(tfidf_model1, tfidf_model2)
        
        # 返回平均相似度
        return similarity_matrix.mean()
    
    def generate_similarity_matrix(self, analyzer='char', ngram_range=(3, 3)):
        """生成所有模型之间的相似度矩阵"""
        n_models = len(self.model_names)
        similarity_matrix = np.zeros((n_models, n_models))
        
        # 计算每对模型之间的相似度
        for i in range(n_models):
            for j in range(i, n_models):
                model1_name = self.model_names[i]
                model2_name = self.model_names[j]
                
                similarity = 0.0  # 初始化相似度变量
                
                if i == j:
                    similarity = 1.0  # 模型与自身的相似度为1
                else:
                    try:
                        similarity = self.calculate_pairwise_similarity(
                            self.models_data[model1_name],
                            self.models_data[model2_name],
                            analyzer=analyzer,
                            ngram_range=ngram_range
                        )
                    except Exception as e:
                        print(f"Error calculating similarity between {model1_name} and {model2_name}: {e}")
                        similarity = 0.0  # 出错时设置相似度为0
                
                similarity_matrix[i, j] = similarity
                if i != j:
                    similarity_matrix[j, i] = similarity  # 相似度矩阵是对称的
                
                print(f"Similarity between {model1_name} and {model2_name}: {similarity:.4f}")
        
        # 保存相似度矩阵为CSV
        df = pd.DataFrame(similarity_matrix, index=self.model_names, columns=self.model_names)
        csv_path = os.path.join(self.output_dir, f'similarity_matrix_{analyzer}_ngram{ngram_range[0]}-{ngram_range[1]}.csv')
        df.to_csv(csv_path)
        print(f"Similarity matrix saved to: {csv_path}")
        
        # 可视化相似度矩阵为热图
        self.visualize_similarity_matrix(df, analyzer, ngram_range)
        
        return similarity_matrix
    
    def visualize_similarity_matrix(self, similarity_df, analyzer, ngram_range):
        """可视化相似度矩阵为热图"""
        plt.figure(figsize=(10, 8))
        # 自动检测并设置vmin和vmax，基于当前相似度矩阵的实际值范围（排除对角线的1.0）
        # 首先获取所有非对角线元素的值
        non_diag_values = similarity_df.values[~np.eye(similarity_df.shape[0], dtype=bool)]
        
        # 计算vmin和vmax：vmin设为最小值，vmax设为95%分位数（避免极端值影响）
        vmin = non_diag_values.min()
        vmax = np.percentile(non_diag_values, 95)
        
        # 使用viridis色卡，它对于低值域有很好的区分度
        img = plt.imshow(similarity_df, cmap='viridis', interpolation='nearest', vmin=vmin, vmax=vmax)
        plt.colorbar(img, label='Cosine Similarity')
        plt.xticks(range(len(similarity_df.columns)), similarity_df.columns, rotation=45)
        plt.yticks(range(len(similarity_df.index)), similarity_df.index)
        
        # 在热图上显示数值，并根据背景颜色亮度动态调整文本颜色
        for i in range(len(similarity_df.index)):
            for j in range(len(similarity_df.columns)):
                # 获取当前单元格的归一化值（用于确定颜色）
                normalized_value = (similarity_df.iloc[i, j] - vmin) / (vmax - vmin)
                # 对于高亮度区域（接近1.0的值）使用黑色文本，其他区域使用白色文本
                text_color = 'black' if normalized_value > 0.7 else 'white'
                plt.text(j, i, f'{similarity_df.iloc[i, j]:.3f}', ha='center', va='center', color=text_color)
        
        plt.title(f'Model Code Generation Similarity Matrix ({analyzer} n-gram {ngram_range[0]}-{ngram_range[1]})')
        plt.tight_layout()
        
        # 保存热图
        heatmap_path = os.path.join(self.output_dir, f'similarity_heatmap_{analyzer}_ngram{ngram_range[0]}-{ngram_range[1]}.png')
        plt.savefig(heatmap_path)
        plt.close()
        print(f"Similarity heatmap saved to: {heatmap_path}")
    
    def run_all_analyses(self):
        """运行所有类型的相似度分析"""
        # 字符n-gram分析（3-3，4-4，3-5）
        self.generate_similarity_matrix(analyzer='char', ngram_range=(3, 3))
        self.generate_similarity_matrix(analyzer='char', ngram_range=(4, 4))
        self.generate_similarity_matrix(analyzer='char', ngram_range=(3, 5))
        
        # 词n-gram分析（1-1，1-2）
        self.generate_similarity_matrix(analyzer='word', ngram_range=(1, 1))
        self.generate_similarity_matrix(analyzer='word', ngram_range=(1, 2))
    
if __name__ == '__main__':
    # 初始化相似度分析器
    response_dir = 'filtered_response'
    analyzer = CodeSimilarityAnalyzer(response_dir)
    
    # 运行所有分析
    print("Starting code similarity calculation...")
    analyzer.run_all_analyses()
    print("All similarity analyses completed!")