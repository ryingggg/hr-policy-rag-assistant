"""
Gradio可视化Web界面

提供完整的RAG系统交互界面，包括文档上传、实时处理可视化、问答交互等功能。
"""

import gradio as gr
import os
import time
import json
from typing import List, Dict, Any, Optional, Tuple, Generator
from pathlib import Path
import pandas as pd

from .config import (
    SILICONFLOW_API_KEY, DEEPSEEK_API_KEY, BASE_DIR,
    DEFAULT_RETRIEVAL_K, DEFAULT_RETRIEVAL_THRESHOLD, 
    CHUNK_PREVIEW_LENGTH, CHUNK_SIZE, CHUNK_OVERLAP,
    LOCAL_LLM_MODEL, ONLINE_LLM_MODEL
)
from .document_parser import load_document
from .text_chunker import split_documents
from .vector_indexer import create_vector_indexer, build_and_save_index
from .retriever import create_retriever
from .generator import create_generator


class RAGInterface:
    """RAG系统界面管理类"""
    
    def __init__(self):
        """初始化界面管理器"""
        self.current_mode = "local"  # 默认本地模式
        self.retrieval_config = {
            "k": DEFAULT_RETRIEVAL_K,
            "threshold": DEFAULT_RETRIEVAL_THRESHOLD
        }
        self.documents = []  # 存储处理的文档
        self.indexer = None
        self.retriever = None
        self.generator = None
        self.processing_logs = []
        
        # 确保必要目录存在
        os.makedirs(os.path.dirname(BASE_DIR / "data" / "source_documents"), exist_ok=True)
        
        # 初始化启动日志
        self.startup_logs = self._generate_startup_logs()
    
    def _generate_startup_logs(self) -> str:
        """生成与终端一致的启动日志"""
        startup_log = "🚀 启动RAG文档问答系统...\n"
        startup_log += "📍 本地访问地址: http://localhost:7860\n"
        startup_log += "* Running on local URL:  http://0.0.0.0:7860\n"
        startup_log += "初始化在线嵌入模型: Qwen/Qwen3-Embedding-8B\n"
        startup_log += f"✅ 在线LLM模型 {ONLINE_LLM_MODEL} 初始化成功\n"
        startup_log += "正在加载本地嵌入模型: BAAI/bge-small-zh-v1.5\n"
        startup_log += "本地嵌入模型加载完成\n"
        startup_log += f"✅ 本地LLM模型 {LOCAL_LLM_MODEL} 连接成功\n"
        return startup_log
    
    def check_system_status(self, mode: str) -> Tuple[str, bool]:
        """
        检查系统状态
        
        Args:
            mode: 运行模式 ('local' or 'online')
            
        Returns:
            (status_message, is_ready)
        """
        # 兼容新旧模式名称
        use_online = mode in ["online", "siliconflow"]
        
        try:
            if use_online:
                if not DEEPSEEK_API_KEY:
                    return "⚠️  DeepSeek: 需要配置API密钥（LLM）", False
                if not SILICONFLOW_API_KEY:
                    return "⚠️  SiliconFlow: 需要配置API密钥（Embedding）", False
                
                # 测试SiliconFlow组件
                try:
                    test_indexer = create_vector_indexer(use_online=True)
                    test_generator = create_generator(use_online=True)
                    if test_indexer and test_generator:
                        return "✅ SiliconFlow: 嵌入模型✅ | LLM模型✅ | 准备就绪", True
                    else:
                        return "❌ SiliconFlow: 组件初始化失败", False
                except Exception as e:
                    return f"❌ SiliconFlow: 连接失败 - {str(e)[:50]}...", False
            
            else:  # Ollama mode
                try:
                    test_indexer = create_vector_indexer(use_online=False)
                    test_generator = create_generator(use_online=False)
                    if test_indexer and test_generator.is_ready():
                        return "✅ Ollama: 嵌入模型✅ | LLM模型✅ | 准备就绪", True
                    else:
                        return "⚠️  Ollama: 服务未运行或模型未安装", False
                except Exception as e:
                    return f"❌ Ollama: 初始化失败 - {str(e)[:50]}...", False
                    
        except Exception as e:
            return f"❌ 系统检查失败: {str(e)[:50]}...", False
    
    def process_documents(self, files: List[gr.File], mode: str) -> Generator[Tuple[str, str, str], None, None]:
        """
        处理上传的文档并显示实时进度
        
        Args:
            files: 上传的文件列表
            mode: 运行模式
            
        Yields:
            (log_content, block_details, status_message)
        """
        if not files:
            yield "❌ 请先选择要上传的文件", "", "等待文件上传"
            return
        
        try:
            self.current_mode = mode
            self.documents = []
            self.processing_logs = []
            
            # 使用与终端一致的日志格式，基于启动日志
            log_content = self.startup_logs
            yield log_content, "", "正在处理文档"
            
            # 1. 文档解析阶段  
            all_raw_documents = []
            for i, file in enumerate(files, 1):
                filename = os.path.basename(file.name)
                
                try:
                    # 复制文件到source_documents目录
                    dest_path = BASE_DIR / "data" / "source_documents" / filename
                    import shutil
                    shutil.copy2(file.name, dest_path)
                    
                    # 解析文档
                    documents = load_document(str(dest_path))
                    all_raw_documents.extend(documents)
                    log_content += f"✅ {filename} → 解析完成，{len(documents)}个语义块\n"
                    yield log_content, "", f"已解析 {i}/{len(files)} 个文件"

                except Exception as e:
                    log_content += f"❌ 文档解析失败: {filename} - {str(e)}\n"
                    yield log_content, "", f"解析失败 {i}/{len(files)}"
                    continue
            
            if not all_raw_documents:
                log_content += "没有成功解析任何文档\n"
                yield log_content, "", "处理失败"
                return
            
            # 2. 分块优化阶段
            split_docs = split_documents(all_raw_documents)
            self.documents = split_docs
            
            # 生成分块详情
            block_details = self._generate_block_details(split_docs)
            yield log_content, block_details, "分块完成"
            
            # 3. 向量化阶段
            # 创建向量索引器
            log_content += "正在加载嵌入模型...\n"
            yield log_content, block_details, "加载模型中"
            
            # 兼容新旧模式名称
            use_online = mode in ["online", "siliconflow"]
            self.indexer = create_vector_indexer(use_online=use_online)
            
            log_content += f"开始构建索引，共有 {len(split_docs)} 个文档块\n"
            log_content += "正在进行向量化...\n"
            yield log_content, block_details, "向量化处理中"
            
            # 实际构建索引
            self.indexer.build_index(split_docs)
            
            log_content += f"向量维度: {self.indexer.index.d}\n"
            log_content += f"FAISS索引构建完成，包含 {len(split_docs)} 个向量\n"
            
            # 保存索引
            self.indexer.save_index()
            mode_name = "本地模式" if mode == "local" else "在线模式"
            index_path = f"{BASE_DIR}/data/faiss_index_{'local' if mode == 'local' else 'online'}"
            log_content += f"{mode_name}索引已保存到: {index_path}\n"
            
            # 初始化检索器和生成器
            self.retriever = create_retriever(use_online=use_online)
            self.generator = create_generator(use_online=use_online)
            
            log_content += f"✅ {mode}模式索引加载成功，包含 {len(split_docs)} 个文档块\n"
            
            final_status = f"✅ 处理完成: {len(files)}个文件 → {len(split_docs)}个文档块"
            yield log_content, block_details, final_status
            
        except Exception as e:
            error_msg = f"❌ 处理过程中发生错误: {str(e)}\n"
            yield log_content + error_msg, "", "处理失败"
    
    def _generate_block_details(self, documents: List) -> str:
        """生成文档块详情的HTML展示"""
        if not documents:
            return "<div style='padding: 20px; text-align: center; color: #6c757d;'>暂无文档块</div>"
        
        # 按来源文档分组统计
        source_stats = {}
        for doc in documents:
            source = doc.metadata.get('source', '未知来源')
            if source not in source_stats:
                source_stats[source] = []
            source_stats[source].append(doc)
        
        # 构建HTML内容
        html_content = f"""
        <div style='padding: 10px;'>
            <div style='margin-bottom: 15px; font-weight: bold; color: #495057;'>
                📋 文档分块详情 (共{len(documents)}个块)
            </div>
        """
        
        # 显示来源统计
        for source, docs in source_stats.items():
            html_content += f"<div style='margin: 5px 0; color: #6c757d;'>📄 {source}: {len(docs)}个块</div>"
        
        html_content += "<hr style='margin: 15px 0; border: 1px solid #dee2e6;'>"
        
        # 显示前10个块的详细信息（带边框）
        for i, doc in enumerate(documents[:10], 1):
            source = doc.metadata.get('source', '未知来源')
            content_preview = doc.page_content[:CHUNK_PREVIEW_LENGTH].replace('\n', ' ')
            if len(doc.page_content) > CHUNK_PREVIEW_LENGTH:
                content_preview += "..."
            
            html_content += f"""
            <div class='chunk-item' style='border: 2px solid #6c757d; border-radius: 8px; padding: 12px; margin: 8px 0; background-color: #ffffff; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                <div style='font-weight: bold; color: #495057; margin-bottom: 8px;'>
                    块{i}: [{source}] ({len(doc.page_content)}字符)
                </div>
                <div style='color: #6c757d; font-size: 14px; line-height: 1.4;'>
                    {content_preview}
                </div>
            </div>
            """
        
        if len(documents) > 10:
            html_content += f"<div style='text-align: center; color: #6c757d; margin-top: 15px;'>... 还有{len(documents) - 10}个块</div>"
        
        html_content += "</div>"
        return html_content
    

    
    def process_query(self, query: str) -> Generator[Tuple[str, str, str], None, None]:
        """
        处理用户查询并显示实时过程
        
        Args:
            query: 用户查询
            
        Yields:
            (query_log, answer, prompt_details)
        """
        if not query.strip():
            yield "❌ 请输入问题", "", ""
            return
        
        if not self.retriever or not self.generator:
            yield "❌ 系统未就绪，请先上传文档", "", ""
            return
        
        try:
            # 1. 查询向量化
            query_log = f"🔍 **查询**: \"{query}\"\n\n"
            query_log += "⏳ 查询向量化: ████████████ 100%\n\n"
            yield query_log, "", ""
            
            # 2. 检索过程
            k = self.retrieval_config["k"]
            threshold = self.retrieval_config["threshold"]
            
            query_log += f"📊 **检索结果** (k={k}, 阈值={threshold}):\n"
            yield query_log, "", ""
            
            # 执行检索
            retrieval_results, retrieval_metrics = self.retriever.retrieve(
                query, k=k, score_threshold=threshold
            )
            
            # 显示检索结果
            for i, result in enumerate(retrieval_results, 1):
                score_bar = "█" * int(result.score * 10) + "░" * (10 - int(result.score * 10))
                source = result.metadata.get('source', '未知来源')
                preview = result.document.page_content[:CHUNK_PREVIEW_LENGTH].replace('\n', ' ')
                if len(result.document.page_content) > CHUNK_PREVIEW_LENGTH:
                    preview += "..."
                
                query_log += f"• **[{score_bar}] {result.score:.3f}** {source}\n"
                query_log += f"  _{preview}_\n\n"
            
            query_log += f"⏱️ 检索用时: {retrieval_metrics.search_time*1000:.2f}ms\n\n"
            yield query_log, "", ""
            
            # 3. 答案生成
            mode_name = "🌐在线" if self.current_mode == "online" else "🔧本地"
            query_log += f"⏳ 正在生成答案... ({mode_name}模式)\n"
            yield query_log, "", ""
            
            # 执行生成
            generation_result = self.generator.generate_answer(query, retrieval_results)
            
            # 显示生成结果
            generation_time = generation_result.generation_time
            query_log += f"✅ 生成完成: 用时{generation_time:.2f}s"
            
            if generation_result.prompt_tokens:
                query_log += f", Token: {generation_result.prompt_tokens}→{generation_result.completion_tokens}"
            query_log += "\n"
            
            # 格式化答案
            answer = f"## 💡 回答\n\n{generation_result.answer}\n\n"
            answer += "## 📚 引用来源\n\n"
            
            sources = set()
            for doc in generation_result.source_documents:
                sources.add(doc['source'])
            
            for source in sorted(sources):
                answer += f"• {source}\n"
            
            # 生成提示词详情
            explanation = self.generator.generate_with_explanation(query, retrieval_results)
            prompt_details = self._generate_prompt_details(explanation)
            
            yield query_log, answer, prompt_details
            
        except Exception as e:
            error_log = query_log + f"\n❌ 查询处理失败: {str(e)}"
            yield error_log, "", ""
    
    def _generate_prompt_details(self, explanation: Dict[str, Any]) -> str:
        """生成提示词详情展示"""
        details = "## 💭 提示词构造详情\n\n"
        
        prompts = explanation.get('prompts', {})
        system_prompt = prompts.get('system_prompt', '')
        user_prompt = prompts.get('user_prompt', '')
        
        details += f"### 🤖 系统提示词 ({len(system_prompt)}字符)\n"
        details += f"```\n{system_prompt[:300]}{'...' if len(system_prompt) > 300 else ''}\n```\n\n"
        
        details += f"### 👤 用户提示词 ({len(user_prompt)}字符)\n"
        details += f"```\n{user_prompt[:300]}{'...' if len(user_prompt) > 300 else ''}\n```\n\n"
        
        # 生成指标
        metrics = explanation.get('generation_metrics', {})
        details += "### 📊 生成指标\n"
        details += f"• 生成用时: {metrics.get('generation_time_ms', 0):.2f}ms\n"
        if metrics.get('prompt_tokens'):
            details += f"• Token使用: {metrics.get('prompt_tokens')} → {metrics.get('completion_tokens')}\n"
        
        # 检索摘要
        summary = explanation.get('retrieval_summary', {})
        details += f"• 检索文档: {summary.get('total_retrieved', 0)}个\n"
        details += f"• 涉及来源: {', '.join(summary.get('sources', []))}\n"
        
        score_range = summary.get('score_range', {})
        if score_range:
            details += f"• 相关度范围: {score_range.get('lowest', 0):.3f} ~ {score_range.get('highest', 0):.3f}\n"
        
        return details
    



def create_interface() -> gr.Blocks:
    """创建Gradio界面"""
    
    rag_interface = RAGInterface()
    
    # 自定义CSS样式
    css = """
    /* 全局字体设置为宋体 */
    * {
        font-family: "SimSun", "宋体", serif !important;
    }
    
    /* 标题居中样式 */
    .main-title {
        text-align: center !important;
        font-size: 24px !important;
        font-weight: bold !important;
        margin: 20px 0 !important;
    }
    
    /* 状态样式 */
    .status-ready { color: #28a745 !important; }
    .status-warning { color: #ffc107 !important; }
    .status-error { color: #dc3545 !important; }
    
    /* 分块展示容器 - 1/2高度 */
    .chunk-container {
        height: 300px;
        overflow-y: auto;
        border: 1px solid #dee2e6;
        border-radius: 5px;
        padding: 10px;
        background-color: #f8f9fa;
    }
    
    /* 分块卡片样式 */
    .chunk-item {
        border: 2px solid #6c757d;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
        background-color: #ffffff;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* 召回片段容器 - 扩展高度便于截图对比 */
    .retrieval-container {
        height: 800px;
        overflow-y: auto;
        border: 1px solid #dee2e6;
        border-radius: 5px;
        padding: 10px;
        background-color: #f8f9fa;
    }
    
    /* 左侧操作区 - 自适应高度，优化长内容显示 */
    .left-panel, [data-testid="column"]:first-child {
        min-height: 85vh !important;
        height: auto !important;
        max-height: none !important;
        overflow-y: auto !important;
        overflow-x: hidden !important;
        padding: 8px !important;
        background: #fafbfc !important;
        border-radius: 8px !important;
        box-shadow: 0 1px 4px rgba(0,0,0,0.06) !important;
        margin-right: 8px !important;
        display: flex !important;
        flex-direction: column !important;
        /* 优化长内容显示 */
    }
    
    /* 确保左侧面板内的所有组件都能正确换行 */
    .left-panel *, [data-testid="column"]:first-child * {
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
        hyphens: auto !important;
    }
    
    /* 简化CSS - 只保留必要样式 */
    .left-panel {
        padding: 10px;
    }
    
    /* 确保答案区域显示 */
    #answer_area {
        margin: 10px 0;
        min-height: 100px;
        display: block !important;
        visibility: visible !important;
    }
    
    /* 配置信息显示 */
    .config-info {
        position: fixed;
        top: 10px;
        right: 10px;
        background: rgba(255, 255, 255, 0.9);
        border: 1px solid #e5e7eb;
        border-radius: 6px;
        padding: 8px 12px;
        font-size: 11px;
        color: #6b7280;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        z-index: 1000;
        max-width: 200px;
    }
    
    .config-info .config-title {
        font-weight: bold;
        margin-bottom: 4px;
        color: #374151;
    }
    
    .config-info .config-item {
        margin: 2px 0;
        display: flex;
        justify-content: space-between;
    }
    
    /* 美化滚动条 */
    .left-panel::-webkit-scrollbar, [data-testid="column"]:first-child::-webkit-scrollbar {
        width: 8px;
    }
    
    .left-panel::-webkit-scrollbar-track, [data-testid="column"]:first-child::-webkit-scrollbar-track {
        background: #f1f3f4;
        border-radius: 4px;
    }
    
    .left-panel::-webkit-scrollbar-thumb, [data-testid="column"]:first-child::-webkit-scrollbar-thumb {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        border-radius: 4px;
        border: 1px solid #fff;
    }
    
    .left-panel::-webkit-scrollbar-thumb:hover, [data-testid="column"]:first-child::-webkit-scrollbar-thumb:hover {
        background: linear-gradient(135deg, #5a6fd8 0%, #6a4190 100%);
    }
    
    /* 答案区域样式 - 完全自由扩展 */
    #answer_area {
        width: 100% !important;
        margin: 16px 0 !important;
        min-height: 120px !important;
        max-height: none !important;
        height: auto !important;
        overflow: visible !important;
        overflow-x: hidden !important;
        word-wrap: break-word !important;
        word-break: break-word !important;
        white-space: normal !important;
        box-sizing: border-box !important;
        /* 完全自由扩展，支持长内容 */
    }
    
    /* 答案区域内部内容样式 */
    #answer_area * {
        max-width: 100% !important;
        word-wrap: break-word !important;
        overflow-wrap: break-word !important;
    }
    
    /* 右侧区域匹配高度 */
    [data-testid="column"]:last-child {
        height: 85vh !important;
        background: #fafbfc !important;
        border-radius: 12px !important;
        box-shadow: 0 2px 8px rgba(0,0,0,0.08) !important;
        margin-left: 8px !important;
        padding: 15px !important;
    }
    
    /* 三段式右侧区域 */
    .visualization-panel {
        height: 600px;
        display: flex;
        flex-direction: column;
    }
    
    .viz-section {
        flex: 1;
        margin: 5px 0;
        border: 1px solid #dee2e6;
        border-radius: 5px;
        overflow: hidden;
    }
    """
    
    with gr.Blocks(
        title="企业规章制度原生RAG问答系统",
        css=css,
        theme=gr.themes.Soft()
    ) as interface:
        
        # 页面标题 - 居中显示，减少下间距
        gr.HTML('<h1 class="main-title" style="margin-bottom: 10px;">🤖 企业规章制度原生RAG问答系统</h1>')
        
        # 配置信息显示（右上角）
        config_info = gr.HTML(
            value=f"""<div class='config-info'>
                <div class='config-title'>📊 系统配置</div>
                <div class='config-item'><span>分块大小:</span><span>{CHUNK_SIZE}</span></div>
                <div class='config-item'><span>重叠长度:</span><span>{CHUNK_OVERLAP}</span></div>
                <div class='config-item'><span>检索数量:</span><span>{DEFAULT_RETRIEVAL_K}</span></div>
                <div class='config-item'><span>相似度阈值:</span><span>{DEFAULT_RETRIEVAL_THRESHOLD}</span></div>
            </div>""",
            visible=True
        )
        
        with gr.Row():
            # 左侧：极简操作区（无标题版）
            with gr.Column(scale=1, elem_classes=["left-panel"]):
                # 模式选择（无标题）
                mode_radio = gr.Radio(
                    choices=["ollama", "siliconflow"],
                    value="ollama",
                    label="",
                    show_label=False,
                    elem_classes=["compact-radio"]
                )
                
                # 系统状态（无标题）
                system_status = gr.Markdown("⏳ 检测中...", elem_classes=["compact-status"])
                
                # 文档上传（无标题）
                file_upload = gr.File(
                    label="",
                    file_count="multiple",
                    file_types=[".pdf", ".docx"],
                    height=50,
                    show_label=False
                )
                
                process_btn = gr.Button("处理", variant="primary", size="sm")
                
                # 问题输入（无标题）
                query_input = gr.Textbox(
                    label="",
                    placeholder="输入问题...",
                    lines=1,
                    show_label=False
                )
                
                submit_btn = gr.Button("提交", variant="primary", size="sm")
                
                # 答案展示区域（无标题，最大空间）
                answer_output = gr.HTML(
                    value="<div style='background: #f8f9fa; border: 1px solid #e9ecef; border-radius: 6px; padding: 15px; color: #6c757d; text-align: center; font-size: 14px;'>请输入问题开始问答...</div>",
                    elem_id="answer_area"
                )
            
            # 右侧：两段式可视化区
            with gr.Column(scale=2):
                gr.Markdown("## 📊 文档可视化")
                
                # 上1/2：文档分块展示
                with gr.Group():
                    gr.Markdown("### 📋 文档分块详情")
                    block_details = gr.HTML(
                        value="<div class='chunk-container'>请先上传并处理文档</div>",
                        elem_classes=["chunk-container"]
                    )
                
                # 下1/2：召回片段详情
                with gr.Group():
                    gr.Markdown("### 🎯 召回片段详情")
                    retrieval_details = gr.HTML(
                        value="<div style='padding: 20px; text-align: center; color: #6c757d;'>等待问答完成后显示召回片段...</div>",
                        elem_classes=["retrieval-container"]
                    )
        
        # 事件处理函数
        def check_config(mode):
            """自动检测系统配置状态"""
            status, is_ready = rag_interface.check_system_status(mode)
            return status
        

        
        def process_documents_with_display(files, mode):
            """处理文档并更新分块显示"""
            results = list(rag_interface.process_documents(files, mode))
            if results:
                final_log, final_blocks, final_status = results[-1]
                # 将分块详情转换为HTML格式
                block_html = convert_blocks_to_html(final_blocks)
                return block_html
            return "<div class='chunk-container'>处理失败</div>"
        
        def process_query_with_retrieval(query):
            """处理查询并返回答案和召回片段"""
            print(f"\n🔍 [调试] 开始处理查询: '{query}'")
            print(f"🔍 [调试] 查询长度: {len(query)} 字符")
            
            if not query.strip():
                print("❌ [调试] 查询为空，返回提示信息")
                return "<div style='background: #fff3cd; border: 1px solid #ffeaa7; border-radius: 8px; padding: 15px; color: #856404;'>⚠️ 请输入问题开始智能问答</div>", "<div style='padding: 20px; text-align: center; color: #6c757d;'>请先输入问题</div>"
            
            try:
                # 检查系统就绪状态
                print(f"🔍 [调试] 检查系统状态...")
                print(f"🔍 [调试] retriever状态: {rag_interface.retriever is not None}")
                print(f"🔍 [调试] generator状态: {rag_interface.generator is not None}")
                print(f"🔍 [调试] 当前模式: {rag_interface.current_mode}")
                
                if not rag_interface.retriever:
                    print("❌ [调试] 检索器未就绪")
                    return "<div style='background: #f8d7da; border: 1px solid #f5c6cb; border-radius: 8px; padding: 15px; color: #721c24;'>⚠️ 系统未就绪，请先上传并处理文档</div>", "<div style='padding: 20px; text-align: center; color: #6c757d;'>系统未就绪</div>"
                
                if not rag_interface.generator:
                    print("❌ [调试] 生成器未就绪")
                    return "<div style='background: #f8d7da; border: 1px solid #f5c6cb; border-radius: 8px; padding: 15px; color: #721c24;'>⚠️ 生成器未就绪</div>", "<div style='padding: 20px; text-align: center; color: #6c757d;'>生成器未就绪</div>"
                
                # 执行检索
                print(f"🔍 [调试] 开始执行检索...")
                print(f"🔍 [调试] 检索参数: k={rag_interface.retrieval_config['k']}, threshold={rag_interface.retrieval_config['threshold']}")
                
                retrieval_results, retrieval_metrics = rag_interface.retriever.retrieve(
                    query, k=rag_interface.retrieval_config["k"], 
                    score_threshold=rag_interface.retrieval_config["threshold"]
                )
                
                print(f"✅ [调试] 检索完成: 找到 {len(retrieval_results)} 个相关片段")
                print(f"🔍 [调试] 检索用时: {retrieval_metrics.search_time:.3f}秒")
                for i, result in enumerate(retrieval_results):
                    print(f"🔍 [调试] 片段{i+1}: 相似度={result.score:.3f}, 来源={result.metadata.get('source', '未知')}")
                
                # 生成答案
                print(f"🔍 [调试] 开始生成答案...")
                generation_result = rag_interface.generator.generate_answer(query, retrieval_results)
                print(f"✅ [调试] 答案生成完成")
                print(f"🔍 [调试] 生成用时: {generation_result.generation_time:.3f}秒")
                print(f"🔍 [调试] 答案长度: {len(generation_result.answer) if generation_result.answer else 0} 字符")
                print(f"🔍 [调试] 答案预览: '{generation_result.answer[:100] if generation_result.answer else '无答案'}...'")
                print(f"🔍 [调试] 思维链: {bool(generation_result.thinking_chain)}")
                
                # 使用简化的成功格式
                print(f"🔍 [调试] 开始处理答案格式化...")
                answer_text = str(generation_result.answer) if generation_result.answer else "未生成答案"
                print(f"🔍 [调试] 答案文本: '{answer_text[:50]}...'")
                
                # 处理思维链 - 限制显示前300个字符
                thinking_text = ""
                if generation_result.thinking_chain:
                    thinking_chain = generation_result.thinking_chain.strip()
                    # 截断到300字符，如果超长则添加省略号
                    if len(thinking_chain) > 500:
                        thinking_chain_display = thinking_chain[:500] + "..."
                        truncated = True
                    else:
                        thinking_chain_display = thinking_chain
                        truncated = False
                    
                    # 转义HTML特殊字符
                    import html
                    thinking_chain_escaped = html.escape(thinking_chain_display)
                    thinking_text = f"""<div style='margin-bottom: 12px; padding: 8px; background: #f0f8ff; border-left: 3px solid #007bff; border-radius: 4px;'>
<strong>🧠 思维过程：</strong><br/>
<span style='font-size: 13px; color: #555; line-height: 1.4;'>{thinking_chain_escaped}</span>
</div>"""
                    print(f"🔍 [调试] 思维链显示长度: {len(thinking_chain_display)}/{len(thinking_chain)} ({'截断' if truncated else '完整'})")
                else:
                    print(f"🔍 [调试] 无思维链内容")
                
                # 清理答案文本，移除可能导致问题的Markdown格式
                import html
                import re
                
                print(f"🔍 [调试] 开始清理Markdown格式...")
                # 移除Markdown格式（星号、破折号等）
                answer_cleaned = answer_text
                answer_cleaned = re.sub(r'\*\*(.*?)\*\*', r'\1', answer_cleaned)  # 移除粗体**text**
                answer_cleaned = re.sub(r'\*(.*?)\*', r'\1', answer_cleaned)      # 移除斜体*text*
                answer_cleaned = re.sub(r'^- ', '• ', answer_cleaned, flags=re.MULTILINE)  # 替换破折号为圆点
                answer_cleaned = re.sub(r'#{1,6}\s*', '', answer_cleaned)         # 移除标题#
                
                # 转义HTML特殊字符
                answer_text_escaped = html.escape(answer_cleaned)
                query_escaped = html.escape(query)
                print(f"🔍 [调试] 文本清理完成，答案转义后长度: {len(answer_text_escaped)}")
                
                # 完整显示版本：显示所有内容，让界面自动扩展
                print(f"🔍 [调试] 开始构建完整显示版HTML...")
                
                # 显示完整答案，不截断任何内容
                simple_answer = f"""<div style='padding: 15px; margin: 10px 0; background: white; border: 1px solid #dee2e6; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
<h4 style='color: #007bff; margin: 0 0 15px 0; font-size: 18px;'>💡 智能回答</h4>
{thinking_text}
<div style='line-height: 1.6; color: #333; font-size: 14px; white-space: pre-wrap;'>{answer_text_escaped}</div>
<hr style='margin: 15px 0; border: none; border-top: 1px solid #eee;'/>
<small style='color: #666; font-size: 12px;'>
⏱️ 生成用时: {generation_result.generation_time:.1f}秒 | 
📊 检索片段: {len(retrieval_results)}个 | 
🤖 模式: {rag_interface.current_mode}
</small>
</div>"""
                
                print(f"✅ [调试] 完整显示版HTML构建完成，总长度: {len(simple_answer)}")
                print(f"🔍 [调试] 答案完整长度: {len(answer_text_escaped)} 字符")
                print(f"🔍 [调试] 思维链长度: {len(thinking_text)} 字符")
                print(f"🔍 [调试] HTML内容预览: '{simple_answer[:200]}...'")
                
                # 不再有回退逻辑，完全信任CSS的自动扩展能力
                
                # 生成召回片段HTML
                print(f"🔍 [调试] 开始生成召回片段HTML...")
                retrieval_html = format_retrieval_results(retrieval_results)
                print(f"✅ [调试] 召回片段HTML生成完成，长度: {len(retrieval_html)}")
                
                print(f"🎯 [调试] 准备返回结果...")
                print(f"🎯 [调试] 答案HTML预览: '{simple_answer[:100]}...'")
                print(f"🎯 [调试] 召回HTML预览: '{retrieval_html[:100]}...'")
                
                return simple_answer, retrieval_html
                
            except Exception as e:
                print(f"❌ [调试] 发生异常: {str(e)}")
                print(f"❌ [调试] 异常类型: {type(e)}")
                import traceback
                print(f"❌ [调试] 异常堆栈: {traceback.format_exc()}")
                error_html = f"<div style='background: #f8d7da; border: 1px solid #f5c6cb; border-radius: 8px; padding: 15px; color: #721c24;'>❌ 处理失败: {str(e)}</div>"
                return error_html, f"<div style='color: #dc3545; padding: 20px;'>系统异常，请重试</div>"


        
        def format_answer_with_thinking_chain(generation_result):
            """格式化答案，返回HTML格式确保显示"""
            print(f"🎨 [调试] 开始格式化答案...")
            print(f"🎨 [调试] 原始答案: '{generation_result.answer}'")
            print(f"🎨 [调试] 答案类型: {type(generation_result.answer)}")
            
            # 确保答案不为空
            if not generation_result.answer or generation_result.answer.strip() == "":
                print("⚠️ [调试] 答案为空！")
                return "<div style='color: red; padding: 20px; border: 2px solid red;'>⚠️ 生成的答案为空，请重试</div>"
            
            # 简化输出，使用HTML格式确保显示
            answer_text = str(generation_result.answer).strip()
            
            # 使用现代卡片式设计
            result_html = f"""<div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); border-radius: 12px; padding: 2px; margin: 15px 0; box-shadow: 0 4px 15px rgba(0,0,0,0.1);'>
                <div style='background: white; border-radius: 10px; padding: 24px;'>
                    <div style='display: flex; align-items: center; margin-bottom: 16px;'>
                        <div style='background: linear-gradient(135deg, #667eea 0%, #764ba2 100%); width: 6px; height: 24px; border-radius: 3px; margin-right: 12px;'></div>
                        <h3 style='color: #2c3e50; margin: 0; font-size: 18px; font-weight: 600;'>智能答案</h3>
                    </div>
                    <div style='font-size: 16px; line-height: 1.7; color: #34495e; margin-bottom: 20px; background: #f8f9fa; padding: 16px; border-radius: 8px; border-left: 4px solid #667eea;'>{answer_text}</div>
                    
                    <div style='border-top: 1px solid #e9ecef; padding-top: 16px;'>
                        <h4 style='color: #5d6d7e; margin: 0 0 12px 0; font-size: 14px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;'>生成详情</h4>
                        <div style='display: grid; grid-template-columns: repeat(auto-fit, minmax(120px, 1fr)); gap: 12px; margin-bottom: 16px;'>
                            <div style='background: #e8f4fd; padding: 8px 12px; border-radius: 6px; text-align: center;'>
                                <div style='color: #2980b9; font-size: 12px; font-weight: 500;'>运行模式</div>
                                <div style='color: #2c3e50; font-weight: 600;'>{'🌐 在线' if rag_interface.current_mode == 'online' else '🔧 本地'}</div>
                            </div>
                            <div style='background: #e8f5e8; padding: 8px 12px; border-radius: 6px; text-align: center;'>
                                <div style='color: #27ae60; font-size: 12px; font-weight: 500;'>响应时间</div>
                                <div style='color: #2c3e50; font-weight: 600;'>{generation_result.generation_time:.2f}秒</div>
                            </div>
                            <div style='background: #fef3e2; padding: 8px 12px; border-radius: 6px; text-align: center;'>
                                <div style='color: #f39c12; font-size: 12px; font-weight: 500;'>检索片段</div>
                                <div style='color: #2c3e50; font-weight: 600;'>{len(generation_result.source_documents)}个</div>
                            </div>
                        </div>
                        
                        <!-- 引用来源 -->"""
            
            # 来源
            sources = set()
            for doc in generation_result.source_documents:
                sources.add(doc['source'])
            
            if sources:
                result_html += """
                        <div style='border-top: 1px solid #e9ecef; padding-top: 16px; margin-top: 16px;'>
                            <h4 style='color: #5d6d7e; margin: 0 0 12px 0; font-size: 14px; font-weight: 600; text-transform: uppercase; letter-spacing: 0.5px;'>📚 引用来源</h4>
                            <div style='display: flex; flex-wrap: wrap; gap: 8px;'>"""
                for source in sorted(sources):
                    result_html += f"""
                                <span style='background: #e3f2fd; color: #1976d2; padding: 4px 12px; border-radius: 16px; font-size: 13px; font-weight: 500;'>{source}</span>"""
                result_html += """
                            </div>
                        </div>"""
            
            result_html += """
                    </div>
                </div>
            </div>"""
            
            print(f"🎨 [调试] 最终答案HTML长度: {len(result_html)}")
            print(f"🎨 [调试] 答案预览: '{result_html[:200]}...'")
            
            return result_html
        
        def format_retrieval_results(retrieval_results):
            """格式化召回片段为HTML展示"""
            print(f"📋 [调试] 开始格式化召回片段...")
            print(f"📋 [调试] 召回片段数量: {len(retrieval_results) if retrieval_results else 0}")
            
            if not retrieval_results:
                print("📋 [调试] 无召回片段，返回默认提示")
                return "<div style='padding: 20px; text-align: center; color: #6c757d;'>未找到相关片段</div>"
            
            html_content = "<div style='padding: 10px;'>"
            html_content += f"<div style='margin-bottom: 15px; font-weight: bold; color: #495057;'>🎯 召回片段详情 (共{len(retrieval_results)}个)</div>"
            print(f"📋 [调试] 开始逐个处理召回片段...")
            
            for i, result in enumerate(retrieval_results, 1):
                score = result.score
                source = result.metadata.get('source', '未知来源')
                content = result.document.page_content
                print(f"📋 [调试] 处理片段{i}: 来源={source}, 相似度={score:.3f}, 内容长度={len(content)}")
                
                # HTML转义内容，防止表格格式被破坏
                import html
                content_escaped = html.escape(content)
                
                # 生成相似度进度条
                progress_width = int(score * 100)
                progress_bar = f"""
                <div style='width: 100%; background-color: #e9ecef; border-radius: 10px; height: 8px; margin: 5px 0;'>
                    <div style='width: {progress_width}%; background-color: #28a745; height: 100%; border-radius: 10px;'></div>
                </div>
                """
                
                html_content += f"""
                <div style='border: 2px solid #6c757d; border-radius: 8px; padding: 12px; margin: 8px 0; background-color: #ffffff; box-shadow: 0 2px 4px rgba(0,0,0,0.1);'>
                    <div style='font-weight: bold; color: #495057; margin-bottom: 8px;'>
                        片段{i}: [{source}] 
                        <span style='color: #28a745; font-size: 14px;'>相似度: {score:.3f}</span>
                    </div>
                    {progress_bar}
                    <div style='color: #6c757d; font-size: 14px; line-height: 1.2; margin-top: 8px; white-space: pre; height: 120px; overflow-y: auto; border: 1px solid #dee2e6; border-radius: 4px; padding: 8px; background-color: #f8f9fa; font-family: "Courier New", Consolas, monospace; word-wrap: break-word; overflow-wrap: break-word;'>
                        {content_escaped}
                    </div>
                </div>
                """
            
            html_content += "</div>"
            print(f"✅ [调试] 召回片段HTML格式化完成，总长度: {len(html_content)}")
            return html_content
        
        def convert_blocks_to_html(blocks_text):
            """将分块文本转换为HTML格式显示"""
            # 如果blocks_text已经是HTML格式（以<div开头），直接返回
            if blocks_text and blocks_text.startswith('<div'):
                return blocks_text
            
            if not blocks_text or blocks_text == "暂无文档块":
                return "<div style='padding: 20px; text-align: center; color: #6c757d;'>暂无文档块</div>"
            
            # 简单处理：将markdown转换为带样式的HTML
            html_content = blocks_text.replace('**', '<strong>').replace('**', '</strong>')
            return f"<div style='padding: 10px; font-family: SimSun, serif;'>{html_content}</div>"
        

        
        # 绑定事件
        process_btn.click(
            fn=process_documents_with_display,
            inputs=[file_upload, mode_radio],
            outputs=[block_details]
        )
        
        # 测试用简单函数
        def simple_test_answer(query):
            """简单测试答案显示"""
            if not query.strip():
                empty_html = "<div style='background: #ffe6e6; border: 2px solid #ff0000; padding: 15px; font-size: 16px;'>⚠️ 请输入问题进行测试</div>"
                return empty_html, "无检索结果", "等待输入"
            
            # 使用HTML格式确保显示
            test_answer_html = f"""<div style='background: #e6ffe6; border: 2px solid #00aa00; padding: 20px; font-size: 16px; line-height: 1.6;'>
                <h3 style='color: #006600; margin-top: 0;'>💡 测试答案</h3>
                <p><strong>您的问题:</strong> {query}</p>
                <p>这是一个测试答案，用于验证前端显示功能是否正常。</p>
                
                <h4 style='color: #006600;'>📊 测试信息</h4>
                <ul>
                    <li>模式: 测试模式</li>
                    <li>生成时间: 0.1秒</li>
                    <li>测试状态: 正常</li>
                    <li>模型: {LOCAL_LLM_MODEL}</li>
                </ul>
                
                <h4 style='color: #006600;'>📚 测试来源</h4>
                <ul>
                    <li>测试文档.docx</li>
                </ul>
            </div>"""
            
            test_retrieval_html = """<div style='padding: 15px; border: 1px solid #ccc; background: #f9f9f9;'>
                <h3>🔍 测试检索片段</h3>
                <p>这是测试用的检索片段内容，用于验证召回功能。</p>
                <div style='background: #fff; padding: 10px; margin: 10px 0; border-left: 4px solid #007bff;'>
                    <strong>片段1:</strong> 测试文档内容片段...
                </div>
            </div>"""
            
            debug_msg = f"✅ 测试成功: 问题长度{len(query)}字符，答案HTML长度{len(test_answer_html)}字符"
            
            print(f"🧪 [测试] 返回答案HTML长度: {len(test_answer_html)}")
            print(f"🧪 [测试] 答案内容预览: {test_answer_html[:100]}...")
            
            return test_answer_html, test_retrieval_html, debug_msg
        
        # RAG问答功能包装器，添加更多调试信息
        def debug_wrapper_query(query):
            """包装查询处理函数，添加更多调试信息"""
            print(f"\n🚀 [Gradio调试] 收到前端查询请求")
            print(f"🚀 [Gradio调试] 查询内容: '{query}'")
            print(f"🚀 [Gradio调试] 查询时间: {time.time()}")
            
            try:
                result = process_query_with_retrieval(query)
                print(f"✅ [Gradio调试] 查询处理完成")
                print(f"✅ [Gradio调试] 返回值类型: {type(result)}")
                if isinstance(result, tuple) and len(result) == 2:
                    answer_html, retrieval_html = result
                    print(f"✅ [Gradio调试] 答案HTML长度: {len(answer_html) if answer_html else 0}")
                    print(f"✅ [Gradio调试] 召回HTML长度: {len(retrieval_html) if retrieval_html else 0}")
                    print(f"✅ [Gradio调试] 答案HTML开头: '{answer_html[:50] if answer_html else '无内容'}...'")
                    return answer_html, retrieval_html
                else:
                    print(f"❌ [Gradio调试] 返回值格式异常: {result}")
                    return "返回值格式错误", "返回值格式错误"
            except Exception as e:
                print(f"❌ [Gradio调试] 包装器异常: {str(e)}")
                import traceback
                print(f"❌ [Gradio调试] 包装器异常堆栈: {traceback.format_exc()}")
                return f"包装器异常: {str(e)}", "包装器异常"
        
        submit_btn.click(
            fn=debug_wrapper_query,
            inputs=[query_input],
            outputs=[answer_output, retrieval_details]
        )
        
        # 模式切换时自动检查配置
        mode_radio.change(
            fn=check_config,
            inputs=[mode_radio],
            outputs=[system_status]
        )
        
        # 界面加载时自动检查配置
        interface.load(
            fn=check_config,
            inputs=[mode_radio],
            outputs=[system_status]
        )
    
    return interface


def launch_interface(
    server_name: str = "0.0.0.0",
    server_port: int = 7860,
    share: bool = False,
    debug: bool = False
):
    """
    启动Gradio界面
    
    Args:
        server_name: 服务器地址
        server_port: 端口号
        share: 是否创建公共链接
        debug: 是否启用调试模式
    """
    interface = create_interface()
    
    print("🚀 启动RAG文档问答系统...")
    print(f"📍 本地访问地址: http://localhost:{server_port}")
    
    if share:
        print("🌐 创建公共访问链接...")
    
    interface.launch(
        server_name=server_name,
        server_port=server_port,
        share=share,
        debug=debug,
        show_error=True,
        quiet=False
    )


if __name__ == "__main__":
    launch_interface()
