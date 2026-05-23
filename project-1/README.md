# 🏢 企业规章制度原生RAG问答系统

基于检索增强生成技术的智能文档问答平台，专为企业规章制度查询优化设计。

## ✨ 系统特性

- 🔄 **双模式运行**: 支持本地Ollama与在线SiliconFlow两种部署方式
- 📄 **智能文档解析**: 完整支持PDF、DOCX格式文档解析
- 🔍 **语义检索**: 基于FAISS的高效相似度搜索
- 🧠 **思维链展示**: 实时显示AI推理过程，提升答案可信度
- 📊 **实时可视化**: 分块处理、向量化全程可视
- ⚙️ **透明配置**: 右上角显示核心配置参数
- 🎨 **现代界面**: 简洁美观的Gradio Web界面

## 🚀 快速开始

### 环境要求

- Python 3.8+
- Ollama服务（本地模式）
- SiliconFlow API Key（在线模式）

### 安装步骤

1. **创建虚拟环境**
```bash
python -m venv venv
source venv/bin/activate  # Linux/Mac
# 或
venv\Scripts\activate  # Windows
```

2. **安装依赖**
```bash
pip install -r requirements.txt
```

3. **配置系统**

编辑 `rag_system/config.py`：
```python
# 本地模式配置
LOCAL_LLM_MODEL = "qwen3:8b"  # 
OLLAMA_BASE_URL = "http://localhost:11434"

# 在线模式配置
SILICONFLOW_API_KEY = "your_api_key_here"

# RAG参数配置
CHUNK_SIZE = 600
CHUNK_OVERLAP = 120
DEFAULT_RETRIEVAL_K = 5
DEFAULT_RETRIEVAL_THRESHOLD = 0.4
```

5. **启动系统**
```bash
python main.py
```

访问：http://localhost:7860

## 🎯 使用指南

### 基本操作流程

1. **选择运行模式**
   - **Ollama**: 本地部署，需要运行Ollama服务
   - **SiliconFlow**: 在线API，需要配置API密钥

2. **上传文档**
   - 支持PDF、DOCX格式
   - 自动解析并分块处理
   - 实时显示处理进度

3. **智能问答**
   - 输入业务问题
   - 系统自动检索相关文档片段
   - 生成带思维链的智能答案

### 测试问题示例

以下是系统验证过的测试问题，展示了不同业务场景的查询能力：



**交通工具选择：**
```
部门主管可以选择什么舱位的机票？一天餐费是多少钱？
```

**住宿费用查询：**
```
M3级别员工去上海出差住宿标准
```

## 🏗️ 系统架构

### 核心组件

```
📁 rag_system/
├── 📄 config.py          # 系统配置
├── 📄 document_parser.py  # 文档解析
├── 📄 text_chunker.py     # 文本分块
├── 📄 vector_indexer.py   # 向量索引
├── 📄 retriever.py        # 检索器
├── 📄 generator.py        # 答案生成
└── 📄 gradio_interface.py # Web界面
```

### 技术栈

- **前端**: Gradio Web界面
- **文档处理**: PyPDF2, python-docx
- **向量检索**: FAISS, BGE嵌入模型
- **大语言模型**: 
  - 本地: Ollama (qwen3:30b)
  - 在线: SiliconFlow (DeepSeek-R1)
- **嵌入模型**:
  - 本地: BAAI/bge-small-zh-v1.5
  - 在线: Qwen/Qwen3-Embedding-8B

## ⚙️ 配置说明

### 模型配置

| 配置项 | 本地模式 | 在线模式 |
|--------|----------|----------|
| LLM模型 | qwen3:8b | deepseek-ai/DeepSeek-R1 |
| 嵌入模型 | BAAI/bge-small-zh-v1.5 | Qwen/Qwen3-Embedding-8B |
| 部署方式 | Ollama本地部署 | SiliconFlow API |

### RAG参数

| 参数 | 默认值 | 说明 |
|------|--------|------|
| 分块大小 | 600 | 文档分块的字符数 |
| 重叠长度 | 120 | 相邻分块的重叠字符数 |
| 检索数量 | 5 | 返回的相关片段数量 |
| 相似度阈值 | 0.4 | 片段筛选的最低相似度 |

## 🎨 界面特性

### 布局设计

- **左侧操作区**: 模式选择、文档上传、问题输入、答案显示
- **右侧可视化区**: 文档分块详情、召回片段展示
- **右上角配置**: 实时显示系统核心参数

### 答案展示

- **问题重述**: 确保理解准确
- **思维过程**: 显示AI推理链条（限制150字符）
- **详细答案**: 基于文档的准确回答
- **性能指标**: 响应时间和检索片段数量

### 检索结果

- **相似度分数**: 可视化进度条显示
- **来源文档**: 清晰标注文档来源
- **完整内容**: 不截断的片段内容
- **矩形边框**: 清晰区分不同片段

## 🔧 故障排除

### 常见问题

1. **本地模式连接失败**
   - 确保Ollama服务正在运行
   - 检查模型是否已下载
   - 验证端口11434是否可访问

2. **在线模式API错误**
   - 确认SiliconFlow API密钥正确
   - 检查网络连接状态
   - 验证API配额是否充足

3. **答案不显示**
   - 检查文档是否成功上传
   - 确认向量索引是否构建完成
   - 查看终端日志排查具体错误

### 性能优化

- **文档大小**: 建议单个文档不超过10MB
- **分块参数**: 根据文档类型调整分块大小
- **模型选择**: 根据精度需求选择合适的模型版本

## 📊 系统监控

界面右上角实时显示：
- **分块大小**: 当前文档分块字符数
- **重叠长度**: 分块重叠配置
- **检索数量**: K值设置
- **相似度阈值**: 筛选阈值设置

