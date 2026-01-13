"""主程序入口"""
import argparse
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger
from src.vector_db.embedding_model import EmbeddingModel
from src.vector_db.vector_store import VectorStore
from src.rag.retriever import Retriever
from src.rag.generator import Generator
from src.rag.rag_system import RAGSystem
from src.web.gradio_app import GradioApp

logger = setup_logger(__name__)


def build_rag_system(config):
    """构建RAG系统"""
    logger.info("初始化RAG系统组件...")
    
    # 1. Embedding模型
    embedding_model = EmbeddingModel(
        model_name=config['model']['embedding_name'],
        device=config['model']['embedding_device']
    )
    
    # 2. 向量数据库
    vector_store = VectorStore(
        db_type=config['vector_db']['type'],
        persist_directory=config['vector_db']['persist_directory'],
        collection_name=config['vector_db']['collection_name']
    )
    
    # 3. 检索器
    retriever = Retriever(
        vector_store=vector_store,
        embedding_model=embedding_model,
        strategy=config['rag']['retrieval_strategy'],
        top_k=config['rag']['top_k'],
        similarity_threshold=config['rag']['similarity_threshold']
    )
    
    # 4. 生成器
    generator = Generator(
        model_name=config['model']['llm_name'],
        device=config['model']['llm_device'],
        max_length=config['model']['llm_max_length'],
        temperature=config['model']['llm_temperature'],
        top_p=config['model']['llm_top_p']
    )
    
    # 5. RAG系统
    rag_system = RAGSystem(
        retriever=retriever,
        generator=generator,
        max_context_length=config['rag']['max_context_length']
    )
    
    logger.info("RAG系统初始化完成")
    return rag_system


def main():
    parser = argparse.ArgumentParser(description="领域特定问答系统")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--mode", type=str, default="web", 
                       choices=["web", "cli", "streamlit", "fastapi"], 
                       help="运行模式: web(gradio)/cli/streamlit/fastapi")
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    logger.info(f"运行模式: {args.mode}")
    
    # 构建RAG系统
    rag_system = build_rag_system(config)
    
    if args.mode == "web":
        # Gradio Web界面模式
        logger.info("启动Gradio Web界面...")
        app = GradioApp(rag_system)
        app.launch(
            server_port=config['web']['port'],
            share=config['web']['share']
        )
    
    elif args.mode == "streamlit":
        # Streamlit Web界面模式
        logger.info("启动Streamlit Web界面...")
        from src.web.streamlit_app import StreamlitApp
        app = StreamlitApp(rag_system)
        app.run()
        # 注意：Streamlit需要单独运行: streamlit run src/web/streamlit_app.py
    
    elif args.mode == "fastapi":
        # FastAPI Web界面模式
        logger.info("启动FastAPI Web服务...")
        from src.web.fastapi_app import app, init_rag_system
        import uvicorn
        
        init_rag_system(rag_system)
        uvicorn.run(
            app,
            host="0.0.0.0",
            port=config['web'].get('fastapi_port', 8000)
        )
    
    elif args.mode == "cli":
        # 命令行交互模式
        logger.info("进入命令行交互模式（输入'quit'退出）")
        print("\n=== 领域特定问答系统 ===")
        print("输入'quit'或'exit'退出\n")
        
        while True:
            question = input("问题: ").strip()
            if question.lower() in ['quit', 'exit', '退出']:
                break
            
            if not question:
                continue
            
            result = rag_system.query(question)
            print(f"\n回答: {result['answer']}")
            
            if result['sources']:
                print("\n参考来源:")
                for i, source in enumerate(result['sources'], 1):
                    print(f"  {i}. {source.get('source', '未知')}")
            
            if result['refused']:
                print("\n⚠️ 系统检测到信息不足")
            
            print("\n" + "-" * 50 + "\n")


if __name__ == "__main__":
    main()
