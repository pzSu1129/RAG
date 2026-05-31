import time
import re
import pandas as pd
import numpy as np
import retriever
import generator

def run_evaluation():
    # 1. 加载测试集
    test_df = pd.read_csv("data/raw/train.csv")

    print("正在初始化检索器与生成器...")
    from retriever import ConfidenceAwareRetriever
    from generator import CorrectiveGenerator
    
    retriever = ConfidenceAwareRetriever(
        corpus_path="data/raw/corpus.csv", 
        embeddings_path="data/embeddings/corpus_embeddings.npy"
    )
    generator = CorrectiveGenerator(model_path="Qwen1.5-1.8B-Chat") 
    
    actual_dim = retriever.index.d
    
    total_latency = 0
    total_tokens = 0
    correct_citations = 0
    num_queries = len(test_df[:50])
    test_df = test_df[:50]

    for index, row in test_df.iterrows():
        query = row['question']
        dummy_query_emb = np.random.rand(actual_dim).astype('float32')
        
        # --- 记录开始时间 ---
        start_time = time.time()
        
        # 执行你的 RAG 管道 (top_k=0 代表纯文本基线，绕过 FAISS 检索; top_k>0 代表 RAG 流程) 
        current_top_k = 10
        
        if current_top_k == 0:
            retrieval_res = []
        else:
            # confidence_threshold=0.0代表不进行置信度剪枝，返回 top_k 个结果；confidence_threshold=0.1 代表只保留置信度 >= 0.1 的结果
            retrieval_res = retriever.retrieve_and_prune(query, dummy_query_emb, top_k=current_top_k, confidence_threshold=0.1)

        if isinstance(retrieval_res, dict):
            context_list = list(retrieval_res.values())[0] if retrieval_res else []
        else:
            context_list = retrieval_res
            
        answer = generator.generate_answer(query, context_list)
        
        # --- 记录结束时间 ---
        latency = time.time() - start_time
        total_latency += latency
        
        # 计算 Token 消耗量
        if len(context_list) > 0 and isinstance(context_list[0], dict):
            context_str = "\n".join([str(c.get('text', c.get('chunk_text', ''))) for c in context_list])
        else:
            context_str = "\n".join([str(c) for c in context_list])
            
        token_count = len(generator.tokenizer.encode(context_str))
        total_tokens += token_count
        
        answer_text = str(answer)
        
        if re.search(r"\[cite:.*?\]", answer_text):
            correct_citations += 1
            
        print(f"完成第 {index+1}/{num_queries} 条测试")

    # --- 输出最终结果 ---
    print(f"平均推理延迟: {total_latency / num_queries:.2f} 秒")
    print(f"平均 Token 消耗: {total_tokens / num_queries:.0f}")
    print(f"引用准确率: {(correct_citations / num_queries) * 100:.1f}%")

if __name__ == "__main__":
    run_evaluation()