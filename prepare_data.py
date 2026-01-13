"""数据准备脚本"""
import json
import argparse
from pathlib import Path
from src.data_preparation.data_collector import DataCollector
from src.data_preparation.data_cleaner import DataCleaner
from src.data_preparation.text_chunker import TextChunker
from src.vector_db.embedding_model import EmbeddingModel
from src.vector_db.vector_store import VectorStore
from src.utils.config_loader import load_config
from src.utils.logger import setup_logger

logger = setup_logger(__name__)


def main():
    parser = argparse.ArgumentParser(description="数据准备脚本")
    parser.add_argument("--config", type=str, default="config.yaml", help="配置文件路径")
    parser.add_argument("--num_samples", type=int, default=5000, help="数据样本数量")
    args = parser.parse_args()
    
    # 加载配置
    config = load_config(args.config)
    logger.info("开始数据准备流程...")
    
    # 1. 数据收集
    logger.info("步骤1: 数据收集")
    collector = DataCollector(config['domain']['dataset_path'])
    
    # 收集数据（示例：使用CMedQA）
    data_file = collector.collect_from_cmedqa(num_samples=args.num_samples)
    logger.info(f"数据收集完成: {data_file}")
    
    # 2. 数据清洗
    logger.info("步骤2: 数据清洗")
    cleaner = DataCleaner()
    raw_data = collector.load_json_data(data_file)
    
    cleaned_data = cleaner.filter_qa_pairs(raw_data)
    cleaned_data = cleaner.deduplicate(cleaned_data)
    logger.info(f"清洗后数据量: {len(cleaned_data)}")
    
    # 保存清洗后的数据
    processed_file = Path(config['domain']['processed_path']) / "cleaned_data.json"
    with open(processed_file, 'w', encoding='utf-8') as f:
        json.dump(cleaned_data, f, ensure_ascii=False, indent=2)
    logger.info(f"清洗数据已保存: {processed_file}")
    
    # 3. 文本分块
    logger.info("步骤3: 文本分块")
    chunker = TextChunker(
        chunk_size=config['rag']['chunk_size'],
        chunk_overlap=config['rag']['chunk_overlap']
    )
    
    chunks = chunker.chunk_qa_pairs(cleaned_data, combine_qa=True)
    logger.info(f"分块数量: {len(chunks)}")
    
    # 保存分块数据
    chunks_file = Path(config['domain']['processed_path']) / "chunks.json"
    with open(chunks_file, 'w', encoding='utf-8') as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    logger.info(f"分块数据已保存: {chunks_file}")
    
    # 4. 构建向量数据库
    logger.info("步骤4: 构建向量数据库")
    
    # 初始化embedding模型
    embedding_model = EmbeddingModel(
        model_name=config['model']['embedding_name'],
        device=config['model']['embedding_device']
    )
    
    # 初始化向量数据库
    vector_store = VectorStore(
        db_type=config['vector_db']['type'],
        persist_directory=config['vector_db']['persist_directory'],
        collection_name=config['vector_db']['collection_name']
    )
    
    # 生成embeddings并添加文档
    logger.info("生成embeddings...")
    texts = [chunk['text'] for chunk in chunks]
    embeddings = embedding_model.encode(texts, show_progress=True)
    
    # 为chunks添加id
    for i, chunk in enumerate(chunks):
        chunk['id'] = f"chunk_{i}"
    
    # 添加到向量数据库
    vector_store.add_documents(chunks, embeddings=embeddings)
    
    # 显示统计信息
    info = vector_store.get_collection_info()
    logger.info(f"向量数据库构建完成: {info}")
    
    logger.info("数据准备流程完成！")


if __name__ == "__main__":
    main()
