from retriever import ConfidenceAwareRetriever
from generator import CorrectiveGenerator
import numpy as np

def main():
    print("=== 初始化抗幻觉 RAG 系统 ===")
    
    # 1. 初始化检索器
    retriever = ConfidenceAwareRetriever(
        corpus_path="data/raw/corpus.csv", 
        embeddings_path="data/embeddings/corpus_embeddings.npy"
    )
    
    # 2. 初始化生成器
    generator = CorrectiveGenerator(model_path="Qwen1.5-1.8B-Chat")
    
    # 3. 模拟实际的测评流程
    test_query = "What exactly is the AgentEval framework used for?"
    
    # 修复核心：动态读取真实索引的维度，生成绝对匹配的测试向量
    actual_dim = retriever.index.d 
    dummy_query_emb = np.random.rand(actual_dim).astype('float32')
    
    print(f"\n[用户提问]: {test_query}")
    
    # 检索阶段
    print("\n>>> 执行置信度感知检索与剪枝...")
    retrieval_res = retriever.retrieve_and_prune(test_query, dummy_query_emb, top_k=10, confidence_threshold=0.002)
    print(f"保留了 {len(retrieval_res['retrieved_chunks'])} 个高置信度文档块，剪掉了 {retrieval_res['pruned_count']} 个冗余块。")
    
    # 生成阶段
    print("\n>>> 执行自校准反思生成...")
    gen_res = generator.generate_answer(test_query, retrieval_res['retrieved_chunks'])
    
    print("\n=== 最终输出 ===")
    print(gen_res['answer'])
    print("=================")

if __name__ == "__main__":
    main()
