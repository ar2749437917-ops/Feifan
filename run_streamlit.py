"""Streamlit启动脚本"""
import sys
from pathlib import Path

# 添加项目根目录到路径
sys.path.insert(0, str(Path(__file__).parent))

from src.utils.config_loader import load_config
from main import build_rag_system
from src.web.streamlit_app import StreamlitApp

if __name__ == "__main__":
    # 加载配置
    config = load_config("config.yaml")
    
    # 构建RAG系统
    rag_system = build_rag_system(config)
    
    # 创建并运行Streamlit应用
    app = StreamlitApp(rag_system)
    app.run()
