import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
import time

class CorrectiveGenerator:
    def __init__(self, model_path="Qwen1.5-1.8B-Chat"):
        print(f"正在加载本地大模型 {model_path} ...")
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path, 
            torch_dtype=torch.bfloat16, 
            device_map="auto",
            trust_remote_code=True
        )
        self.model.eval()
        print("大模型加载完成！")

    def build_prompt(self, query, retrieved_chunks):
        # 将高置信度的上下文拼接起来
        context_str = ""
        for i, chunk in enumerate(retrieved_chunks):
            context_str += f"[文档块 ID: {chunk['chunk_id']}]\n内容: {chunk['text']}\n\n"

        prompt = f"""你是一个严谨的 AI 知识库助手。请根据以下检索到的[文档块]来回答用户的问题。
        
        【严格约束条件】
        1. 你必须且只能使用下面提供的文档块信息来回答。
        2. 你的回答必须在句末准确引用信息的来源，格式为[cite: ID]。
        3. 如果提供的文档块无法回答该问题，请直接回复“信息不足，无法回答”，绝对不能捏造事实（幻觉）。

        【检索到的文档块】
        {context_str}

        【用户问题】
        {query}

        请给出带有引用的严谨回答："""
        return prompt

    def generate_answer(self, query, retrieved_chunks):
        start_time = time.time()
        
        prompt = self.build_prompt(query, retrieved_chunks)
        messages = [
            {"role": "system", "content": "You are a helpful and precise assistant."},
            {"role": "user", "content": prompt}
        ]
        
        text = self.tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True
        )
        
        model_inputs = self.tokenizer([text], return_tensors="pt").to(self.model.device)
        
        with torch.no_grad():
            generated_ids = self.model.generate(
                **model_inputs,
                max_new_tokens=256,
                temperature=0.1, # 极低的温度，保证输出的确定性和严谨性
                repetition_penalty=1.1
            )
            
        generated_ids = [
            output_ids[len(input_ids):] for input_ids, output_ids in zip(model_inputs.input_ids, generated_ids)
        ]
        
        response = self.tokenizer.batch_decode(generated_ids, skip_special_tokens=True)[0]
        end_time = time.time()
        
        return {
            "answer": response,
            "latency": end_time - start_time
        }

if __name__ == "__main__":
    # 模拟 retriever 传过来的高置信度数据
    dummy_chunks = [
        {"chunk_id": "doc_001", "text": "AgentEval is a framework designed to evaluate the grounding and citation capabilities of Large Language Models in RAG systems.", "confidence": 0.95},
        {"chunk_id": "doc_002", "text": "The framework uses a hybrid retrieval mechanism combined with cross-encoder reranking to ensure high precision.", "confidence": 0.88}
    ]
    
    generator = CorrectiveGenerator(model_path="Qwen1.5-1.8B-Chat")
    query = "What is the main purpose of the AgentEval framework?"
    
    print("\n--- 开始生成 ---")
    result = generator.generate_answer(query, dummy_chunks)
    print(f"生成的回答:\n{result['answer']}")
    print(f"\n生成耗时: {result['latency']:.4f} 秒")
