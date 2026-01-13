"""快速启动脚本 - 使用示例数据"""
import json
from pathlib import Path
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.data_preparation.data_cleaner import DataCleaner
from src.data_preparation.text_chunker import TextChunker
from src.vector_db.embedding_model import EmbeddingModel
from src.vector_db.vector_store import VectorStore
from src.rag.retriever import Retriever
from src.rag.generator import Generator
from src.rag.rag_system import RAGSystem
from src.web.gradio_app import GradioApp

logger = setup_logger(__name__)


def quick_setup():
    """快速设置：使用示例数据构建系统"""
    logger.info("=== 快速启动模式 ===")
    
    # 加载配置
    config = load_config("config.yaml")
    
    # 1. 加载示例数据
    sample_file = Path("data/raw/sample_data.json")
    if not sample_file.exists():
        logger.error(f"示例数据文件不存在: {sample_file}")
        logger.info("请先运行 prepare_data.py 准备数据")
        return None
    
    with open(sample_file, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    logger.info(f"加载示例数据: {len(data)} 条")
    
    # 2. 数据清洗
    cleaner = DataCleaner()
    cleaned_data = cleaner.filter_qa_pairs(data)
    logger.info(f"清洗后: {len(cleaned_data)} 条")
    
    # 3. 文本分块
    chunker = TextChunker(
        chunk_size=config['rag']['chunk_size'],
        chunk_overlap=config['rag']['chunk_overlap']
    )
    chunks = chunker.chunk_qa_pairs(cleaned_data, combine_qa=True)
    logger.info(f"分块数量: {len(chunks)}")
    
    # 4. 构建向量数据库
    logger.info("初始化embedding模型...")
    embedding_model = EmbeddingModel(
        model_name=config['model']['embedding_name'],
        device=config['model']['embedding_device']
    )
    
    logger.info("初始化向量数据库...")
    vector_store = VectorStore(
        db_type=config['vector_db']['type'],
        persist_directory=config['vector_db']['persist_directory'],
        collection_name=config['vector_db']['collection_name']
    )
    
    # 检查是否已有数据
    info = vector_store.get_collection_info()
    if info.get('document_count', 0) > 0:
        logger.info(f"向量数据库已有 {info['document_count']} 条数据，跳过构建")
    else:
        logger.info("生成embeddings并添加到向量数据库...")
        texts = [chunk['text'] for chunk in chunks]
        embeddings = embedding_model.encode(texts, show_progress=True)
        
        for i, chunk in enumerate(chunks):
            chunk['id'] = f"chunk_{i}"
        
        vector_store.add_documents(chunks, embeddings=embeddings)
        logger.info("向量数据库构建完成")
    
    # 5. 构建RAG系统
    logger.info("构建RAG系统...")
    retriever = Retriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
        strategy=config['rag']['retrieval_strategy'],
        top_k=config['rag']['top_k'],
        similarity_threshold=config['rag']['similarity_threshold']
    )
    
    generator = Generator(
        model_name=config['model']['llm_name'],
        device=config['model']['llm_device'],
        max_length=config['model']['llm_max_length'],
        temperature=config['model']['llm_temperature'],
        top_p=config['model']['llm_top_p']
    )
    
    rag_system = RAGSystem(
        retriever=retriever,
        generator=generator,
        max_context_length=config['rag']['max_context_length']
    )
    
    logger.info("RAG系统构建完成！")
    return rag_system


def main():
    """主函数"""
    import argparse
    parser = argparse.ArgumentParser(description="快速启动脚本")
    parser.add_argument("--mode", type=str, default="web", 
                       choices=["web", "cli", "test"],
                       help="运行模式")
    args = parser.parse_args()
    
    # 快速设置
    rag_system = quick_setup()
    if not rag_system:
        return
    
    if args.mode == "web":
        # 启动Web界面
        logger.info("启动Web界面...")
        app = GradioApp(rag_system)
        config = load_config("config.yaml")
        app.launch(
            server_port=config['web']['port'],
            share=config['web']['share']
        )
    
    elif args.mode == "cli":
        # 命令行测试
        print("\n=== 快速测试模式 ===")
        test_questions = [
            "什么是高血压？",
            "如何预防心脏病？"
        ]
        
        for question in test_questions:
            print(f"\n问题: {question}")
            result = rag_system.query(question)
            print(f"回答: {result['answer']}")
            if result['sources']:
                print("来源:", [s['source'] for s in result['sources']])
            print("-" * 50)
    
    elif args.mode == "test":
        # 简单测试
        question = "什么是高血压？"
        result = rag_system.query(question)
        print(f"问题: {question}")
        print(f"回答: {result['answer']}")
        print(f"来源: {result['sources']}")
        print(f"拒绝: {result['refused']}")


if __name__ == "__main__":
    main()
