# 多模态PDF RAG系统 - 调试方法指南

## 🔍 调试概述

本指南提供了多模态PDF RAG系统的完整调试方法，包括常见问题诊断、日志分析、性能调优和错误处理等。

## 🚨 常见问题诊断

### 1. 系统启动问题

#### 问题：Milvus连接失败
```bash
# 症状
ERROR: Failed to connect to Milvus: Connection refused

# 诊断步骤
1. 检查Docker服务状态
docker ps | grep milvus

2. 检查Milvus容器日志
docker logs milvus-standalone

3. 检查端口占用
netstat -tlnp | grep 19530

# 解决方案
# 重启Milvus服务
docker-compose down
docker-compose up -d

# 等待服务启动
sleep 30
docker ps | grep milvus
```

#### 问题：OpenAI API调用失败
```bash
# 症状
ERROR: Error getting OpenAI text embedding: Invalid API key

# 诊断步骤
1. 检查环境变量
echo $OPENAI_API_KEY

2. 检查.env文件
cat .env | grep OPENAI_API_KEY

3. 测试API连接
python -c "import openai; print(openai.api_key)"

# 解决方案
# 更新API密钥
export OPENAI_API_KEY="your_new_api_key"
# 或编辑.env文件
nano .env
```

### 2. 文档处理问题

#### 问题：PDF解析失败
```bash
# 症状
ERROR: Error processing PDF with Unstructured: File not found

# 诊断步骤
1. 检查文件路径
ls -la data/your_document.pdf

2. 检查文件权限
file data/your_document.pdf

3. 验证PDF完整性
python -c "import fitz; doc=fitz.open('data/your_document.pdf'); print(f'Pages: {len(doc)}')"

# 解决方案
# 修复文件路径
cp /correct/path/document.pdf data/

# 修复权限
chmod 644 data/your_document.pdf
```

#### 问题：内存不足
```bash
# 症状
ERROR: MemoryError: Unable to allocate array

# 诊断步骤
1. 检查系统内存
free -h

2. 检查Python进程内存
ps aux | grep python

3. 检查文档大小
ls -lh data/*.pdf

# 解决方案
# 减少批处理大小
# 在config.py中修改
BATCH_SIZE = 50  # 从100减少到50

# 处理大文档时使用流式处理
# 在document_processor.py中添加
def process_large_document(self, file_path: str):
    # 分页处理大文档
    pass
```

### 3. 嵌入生成问题

#### 问题：嵌入维度不匹配
```bash
# 症状
ERROR: Embedding dimension mismatch: expected 1536, got 768

# 诊断步骤
1. 检查嵌入模型配置
grep EMBEDDING_MODEL .env

2. 检查嵌入维度设置
grep EMBEDDING_DIMENSION .env

3. 验证嵌入生成
python -c "from tools.multimodal_embedder import MultimodalEmbedder; e=MultimodalEmbedder(); print(len(e.get_text_embedding('test')))"

# 解决方案
# 更新配置
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536

# 重新创建集合
python -c "from tools.vector_database import VectorDatabase; db=VectorDatabase(); db.delete_collection(); db.create_collection()"
```

## 📊 日志分析

### 1. 日志级别配置

```python
# 在config.py中设置日志级别
LOG_LEVEL = "DEBUG"  # DEBUG, INFO, WARNING, ERROR

# 在main.py中配置详细日志
logger.add(
    "logs/debug.log",
    level="DEBUG",
    format="{time:YYYY-MM-DD HH:mm:ss} | {level} | {name}:{function}:{line} - {message}",
    rotation="10 MB"
)
```

### 2. 关键日志分析

#### 文档处理日志
```bash
# 查看文档处理进度
tail -f logs/rag_system.log | grep "Processing document"

# 查看分块信息
tail -f logs/rag_system.log | grep "Created.*chunks"

# 查看嵌入生成
tail -f logs/rag_system.log | grep "embedding"
```

#### 查询处理日志
```bash
# 查看查询处理
tail -f logs/rag_system.log | grep "Processing query"

# 查看搜索结果
tail -f logs/rag_system.log | grep "Found.*search results"

# 查看Agent响应
tail -f logs/rag_system.log | grep "Agent response"
```

### 3. 性能分析日志

```python
# 在关键函数中添加性能日志
import time
from loguru import logger

def process_document(self, file_path: str):
    start_time = time.time()
    logger.info(f"Starting document processing: {file_path}")
    
    # 处理逻辑
    result = self._process(file_path)
    
    processing_time = time.time() - start_time
    logger.info(f"Document processing completed in {processing_time:.2f} seconds")
    
    return result
```

## 🔧 调试工具

### 1. 系统状态检查

```python
# 创建系统诊断脚本
cat > debug_system.py << 'EOF'
#!/usr/bin/env python3
"""系统诊断工具"""

import os
import sys
from pathlib import Path

def check_environment():
    """检查环境配置"""
    print("🔍 检查环境配置...")
    
    # 检查Python版本
    print(f"Python版本: {sys.version}")
    
    # 检查环境变量
    required_vars = ['OPENAI_API_KEY', 'MILVUS_HOST', 'MILVUS_PORT']
    for var in required_vars:
        value = os.getenv(var)
        if value:
            print(f"✅ {var}: {'*' * len(value)}")
        else:
            print(f"❌ {var}: 未设置")
    
    # 检查目录
    required_dirs = ['data', 'outputs', 'logs']
    for dir_name in required_dirs:
        if Path(dir_name).exists():
            print(f"✅ 目录 {dir_name}: 存在")
        else:
            print(f"❌ 目录 {dir_name}: 不存在")

def check_dependencies():
    """检查依赖包"""
    print("\n🔍 检查依赖包...")
    
    required_packages = [
        'crewai', 'openai', 'pymilvus', 'unstructured',
        'pypdf2', 'pillow', 'transformers', 'loguru'
    ]
    
    for package in required_packages:
        try:
            __import__(package)
            print(f"✅ {package}: 已安装")
        except ImportError:
            print(f"❌ {package}: 未安装")

def check_services():
    """检查服务状态"""
    print("\n🔍 检查服务状态...")
    
    import subprocess
    
    # 检查Docker服务
    try:
        result = subprocess.run(['docker', 'ps'], capture_output=True, text=True)
        if 'milvus-standalone' in result.stdout:
            print("✅ Milvus: 运行中")
        else:
            print("❌ Milvus: 未运行")
    except FileNotFoundError:
        print("❌ Docker: 未安装")

if __name__ == "__main__":
    check_environment()
    check_dependencies()
    check_services()
