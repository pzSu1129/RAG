## 1. 运行环境配置说明 (Environment Setup)

### 1.1 硬件与系统要求
* **操作系统:** Ubuntu 20.04+ (或兼容的 Linux 发行版)
* **GPU 硬件:** 推荐 NVIDIA RTX 4090 (24GB VRAM) 或同等算力显卡
* **CUDA 版本:** 12.4 (匹配 PyTorch 2.5.1+cu124)

### 1.2 软件环境配置
本项目使用 Python 3.10。请在项目根目录下，使用以下命令一键安装所有所需依赖包：

pip install -r requirements.txt



## 2. 测试输入样例说明

### 2.1 数据的获取渠道

由于完整的 AgentEval 数据集和模型权重文件较大，项目使用本地挂载的数据集进行测试。在运行程序前，请确保 `data/` 目录下包含以下输入文件以及模型权重：

- **测试问答集:** `data/raw/train.csv`

- **外部知识库:** `data/raw/corpus.csv`

- **预先计算的向量索引:** `data/embeddings/corpus_embeddings.npy`

- **Qwen1.5-1.8B-Chat**：项目根目录下

- **bge-reranker-base**：项目根目录下

  注：模型权重已打包在百度网盘链接下：
  https://pan.baidu.com/s/1lRiTWUty28NRLnm2DOVNJw?pwd=uuhp 提取码: uuhp

### 2.2 测试输入样例展示

程序运行时的标准输入样例（来源于 `train.csv`）结构如下，程序会自动读取并解析：

- **question_id:** `q_001`
- **question:** `AgentEval 框架在评估大模型智能体时，其主要评估维度包括哪些？`
- **answer:** `包含任务完成度、工具调用准确率等...`
- **gold_chunk_ids:** `["doc_045", "doc_089"]` (用于后续真实溯源准确率的校验)



如果您只想测试单次 RAG 管线的运行状态，请在终端执行基础评估脚本：
Bash python src/evaluate.py

- **预期输出:** 终端将打印每条测试问题的处理进度、Token 消耗量，以及最终的格式遵循准确率和平均推理延迟。

  

### 执行核心消融实验

要完整复现实验报告中关于“阈值敏感性”**与**“Top-K召回影响”的真实数据与图表，请运行此核心脚本：

Bash python src/ablations.py