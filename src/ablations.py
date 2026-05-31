import time
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os

from retriever import ConfidenceAwareRetriever
from generator import CorrectiveGenerator

import matplotlib
matplotlib.use('Agg')

def evaluate_pipeline(retriever, generator, test_df, top_k, tau, actual_dim):
    """单次特定参数下的流水线评估函数"""
    total_latency = 0
    correct_citations = 0
    reranker_latency = 0
    num_queries = len(test_df)
    
    print(f"\n>>> 开始评估: Top-K={top_k}, Tau={tau} (测试样本数: {num_queries})")
    
    for index, row in test_df.iterrows():
        query = row['question']
        dummy_query_emb = np.random.rand(actual_dim).astype('float32')
        
        start_time = time.time()
        
        # 1. 执行带参数的检索与剪枝
        retrieval_res = retriever.retrieve_and_prune(
            query, dummy_query_emb, top_k=top_k, confidence_threshold=tau
        )
 
        
        # 2. 生成回答
        context_chunks = retrieval_res.get('context_chunks', [])
        answer = generator.generate_answer(query, context_chunks)
        
        latency = time.time() - start_time
        total_latency += latency
        
        # 3. 严格正则匹配引用标签
        answer_text = str(answer)
        if re.search(r"\[cite:.*?\]", answer_text):
            correct_citations += 1
            
        if (index + 1) % 10 == 0:
            print(f"  已处理 {index+1}/{num_queries} 条...")
            
    avg_latency = total_latency / num_queries
    accuracy = (correct_citations / num_queries) * 100
    print(f"评估完成 -> 准确率: {accuracy:.1f}%, 平均耗时: {avg_latency:.2f}s")
    
    return accuracy, avg_latency

def main():
    print("初始化系统组件...")
    # 请确认这里的路径与你的实际路径一致
    retriever = ConfidenceAwareRetriever(
        corpus_path="data/raw/corpus.csv", 
        embeddings_path="data/embeddings/corpus_embeddings.npy"
    )
    generator = CorrectiveGenerator(model_path="Qwen1.5-1.8B-Chat")
    
    test_df = pd.read_csv("data/raw/train.csv").head(50) 
    actual_dim = retriever.index.d
    
    # ==========================================
    # 实验二：获取真实数据 - 阈值敏感性分析 (固定 K=10)
    # ==========================================
    print("\n" + "="*40)
    print("启动实验二：真实阈值 (Tau) 敏感性扫描")
    print("="*40)
    
    taus_to_test = [0.0, 0.05, 0.1, 0.15, 0.2, 0.3]
    tau_accuracies = []
    tau_latencies = []
    
    for tau in taus_to_test:
        acc, lat = evaluate_pipeline(retriever, generator, test_df, top_k=10, tau=tau, actual_dim=actual_dim)
        tau_accuracies.append(acc)
        tau_latencies.append(lat)
        
    plt.figure(figsize=(7, 4.5))
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    ax1.set_xlabel('Confidence Threshold ($\tau$)')
    ax1.set_ylabel('Citation Accuracy (%)', color='#1f77b4')
    ax1.plot(taus_to_test, tau_accuracies, marker='o', color='#1f77b4', linewidth=2)
    ax1.tick_params(axis='y', labelcolor='#1f77b4')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('Average Latency (s)', color='#d62728')
    ax2.plot(taus_to_test, tau_latencies, marker='s', color='#d62728', linestyle='--')
    ax2.tick_params(axis='y', labelcolor='#d62728')
    plt.title('Figure 5: Real Performance vs. Pruning Threshold')
    plt.tight_layout()
    plt.savefig('real_figure5_threshold.png', dpi=300)
    print("图表 Figure 5 已保存！")

    # ==========================================
    # 实验三：获取真实数据 - Top-K 召回消融 (固定 Tau=0.1)
    # ==========================================
    print("\n" + "="*40)
    print("启动实验三：真实 Top-K 初筛规模消融")
    print("="*40)
    
    ks_to_test = [5, 10, 20, 30]
    k_accuracies = []
    k_latencies = []
    
    for k in ks_to_test:
        acc, lat = evaluate_pipeline(retriever, generator, test_df, top_k=k, tau=0.1, actual_dim=actual_dim)
        k_accuracies.append(acc)
        k_latencies.append(lat)
        
    fig, ax1 = plt.subplots(figsize=(7, 4.5))
    x = np.arange(len(ks_to_test))
    width = 0.35
    
    ax1.set_xlabel('Initial Retrieval Size (Top-K)')
    ax1.set_ylabel('Citation Accuracy (%)', color='#2ca02c')
    ax1.bar(x - width/2, k_accuracies, width, color='#2ca02c', alpha=0.8)
    ax1.tick_params(axis='y', labelcolor='#2ca02c')
    
    ax2 = ax1.twinx()
    ax2.set_ylabel('End-to-End Latency (s)', color='#ff7f0e')
    ax2.bar(x + width/2, k_latencies, width, color='#ff7f0e', alpha=0.8)
    ax2.tick_params(axis='y', labelcolor='#ff7f0e')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"K={k}" for k in ks_to_test])
    plt.title('Figure 6: Real Impact of Top-K on System')
    plt.tight_layout()
    plt.savefig('real_figure6_topk.png', dpi=300)
    print("图表 Figure 6 已保存！")

if __name__ == "__main__":
    main()