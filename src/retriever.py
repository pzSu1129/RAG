import pandas as pd
import numpy as np
import faiss
import time
from FlagEmbedding import FlagReranker

class ConfidenceAwareRetriever:
    def __init__(self, corpus_path, embeddings_path):
        print("正在加载知识库与预计算向量...")
        self.corpus = pd.read_csv(corpus_path)
        self.doc_embeddings = np.load(embeddings_path).astype('float32')
        
        print("正在加载 BGE-Reranker 交叉编码器模型...")
        self.reranker = FlagReranker('bge-reranker-base', use_fp16=True)
        
        # 构建 FAISS 向量索引进行初筛
        print("正在构建 FAISS 索引...")
        self.index = faiss.IndexFlatIP(self.doc_embeddings.shape[1])
        self.index.add(self.doc_embeddings)
        print("系统初始化完成！")

    def retrieve_and_prune(self, query, query_embedding, top_k=20, confidence_threshold=0.5):
        start_time = time.time()

        distances, indices = self.index.search(np.array([query_embedding]).astype('float32'), top_k)
        
        candidates_text = self.corpus.iloc[indices[0]]['chunk_text'].tolist()
        candidates_ids = self.corpus.iloc[indices[0]]['chunk_id'].tolist()
        
        sentence_pairs = [[query, doc] for doc in candidates_text]
        rerank_scores = self.reranker.compute_score(sentence_pairs, normalize=True)
        
        filtered_context = []
        for doc_id, doc_text, score in zip(candidates_ids, candidates_text, rerank_scores):
            if score >= confidence_threshold:
                filtered_context.append({
                    "chunk_id": doc_id,
                    "text": doc_text,
                    "confidence": score
                })
                
        filtered_context.sort(key=lambda x: x['confidence'], reverse=True)
        
        end_time = time.time()
        
        return {
            "retrieved_chunks": filtered_context,
            "latency": end_time - start_time,
            "pruned_count": top_k - len(filtered_context)
        }

if __name__ == "__main__":
    # 本地测试
    dim = 768
    dummy_query_emb = np.random.rand(dim).astype('float32')
    
    retriever = ConfidenceAwareRetriever(
        corpus_path="data/raw/corpus.csv",
        # 由于样例数据只有100行，我们切片对应的 embedding 模拟一下
        embeddings_path="data/embeddings/corpus_embeddings.npy" 
    )
    
    print("\n开始测试创新检索逻辑...")
    # 模拟真实提问
    test_query = "What is the primary function of the AgentEval framework?"
    results = retriever.retrieve_and_prune(test_query, dummy_query_emb, top_k=10, confidence_threshold=0.1)
    
    print(f"\n耗时: {results['latency']:.4f} 秒")
    print(f"成功剪枝冗余块数量: {results['pruned_count']}")
    print(f"最终保留的高置信度块数量: {len(results['retrieved_chunks'])}")
