# Local Multimodal PDF RAG System

A sophisticated Retrieval-Augmented Generation (RAG) system specifically designed for processing complex PDF documents with text, tables, and images. This system uses **completely local models** and requires no external API services or Docker containers.

## 🚀 Features

### Core Capabilities
- **100% Local Deployment**: No external API dependencies
- **Multimodal Document Processing**: Handles text, tables, and images from PDF documents
- **Hierarchical Chunking**: Parent-Child relationship chunks for improved retrieval precision
- **Intelligent Document Analysis**: Automatic document type detection (technical, legal, news, general)
- **Advanced Text Processing**: Structure-aware chunking with code block protection
- **CrewAI Agent System**: Specialized agents for different content types and analysis tasks

### Local Models Used
- **LLM**: Qwen3-0.6B (Local deployment via ModelScope)
- **Embedding**: BGE-M3 (Local deployment via FlagEmbedding)
- **Vector Database**: ChromaDB (Local persistent storage)

### Technical Features
- **No Docker Required**: Uses local ChromaDB instead of Milvus
- **No Internet Required**: All models run locally after initial download
- **GPU/CPU Support**: Automatic device detection and optimization
- **Document Structure Recognition**: Unstructured library for complex PDF processing
- **Batch Processing**: Efficient processing of multiple documents
- **Comprehensive Logging**: Detailed logging and error handling

## 📁 Project Structure

```
multimodal_pdf_rag/
├── agents/                 # CrewAI agents for document analysis
│   └── local_document_analysis_agents.py
├── tasks/                  # CrewAI flows for document processing
│   └── local_document_flows.py
├── tools/                  # Core processing tools
│   ├── document_processor.py
│   ├── hierarchical_chunker.py
│   ├── local_multimodal_embedder.py
│   ├── local_vector_database.py
│   └── local_llm.py
├── models/                 # Pydantic data models
│   └── document_models.py
├── config/                 # Configuration management
│   └── config.py
├── utils/                  # Utility functions
│   └── helpers.py
├── data/                   # Input PDF documents
├── outputs/                # Processed outputs and images
├── model_cache/            # Local model cache
├── chroma_db/              # Local vector database
├── logs/                   # System logs
├── main.py                 # Main application
├── requirements.txt        # Python dependencies
├── setup.sh               # Quick setup script
└── .env.example           # Environment variables template
```

## 🛠️ Installation

### Prerequisites
- Python 3.10 or later
- 4GB+ RAM (8GB+ recommended)
- GPU with 4GB+ VRAM (optional, CPU supported)

### Quick Setup

1. **Clone and navigate to the project:**
```bash
cd multimodal_pdf_rag
```

2. **Run the setup script:**
```bash
chmod +x setup.sh
./setup.sh
```

3. **Activate virtual environment:**
```bash
source venv/bin/activate
```

4. **Run the application:**
```bash
python main.py
```

### Manual Setup

1. **Install dependencies:**
```bash
pip install -r requirements.txt
```

2. **Create directories:**
```bash
mkdir -p data outputs logs model_cache chroma_db
```

3. **Configure environment (optional):**
```bash
cp .env.example .env
# Edit .env if needed
```

4. **Run the application:**
```bash
python main.py
```

## 📖 Usage

### Interactive Mode

The system provides an interactive command-line interface:

```bash
python main.py
```

**Available options:**
1. **Process Documents**: Add PDF files to the `data/` directory and process them
2. **Ask Questions**: Query your document knowledge base
3. **Check System Status**: View database statistics and system health
4. **Reset Database**: Clear all data and start fresh
5. **Exit**: Close the application

### Programmatic Usage

```python
from main import LocalMultimodalPDFRAG

# Initialize system
rag_system = LocalMultimodalPDFRAG()
rag_system.setup_system()

# Process documents
rag_system.process_document("path/to/document.pdf")

# Query documents
response = rag_system.query_documents("What is the main topic of the document?")
print(response.agent_response)
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with the following variables (optional):

```env
# Local Model Configuration
LLM_MODEL_NAME=Qwen/Qwen3-0.6B
EMBEDDING_MODEL_NAME=BAAI/bge-m3

# Model Settings
USE_FP16=true
DEVICE_MAP=auto
TORCH_DTYPE=auto

# Local Vector Database Configuration
VECTOR_DB_TYPE=chromadb
CHROMA_PERSIST_DIRECTORY=./chroma_db
COLLECTION_NAME=multimodal_pdf_rag

# Directory Configuration
DATA_DIR=data
OUTPUT_DIR=outputs
MODEL_CACHE_DIR=./model_cache

# Performance Settings
ENABLE_GPU=true
MAX_WORKERS=4

# Logging
LOG_LEVEL=INFO
```

### Model Configuration

The system automatically downloads and caches models on first run:

- **Qwen3-0.6B**: ~1.2GB download
- **BGE-M3**: ~1.5GB download
- **Total**: ~2.7GB for all models

Models are cached in the `model_cache/` directory for future use.

## 🏗️ Architecture

### Local Processing Pipeline

1. **Document Discovery**: Scan data directory for PDF files
2. **Document Analysis**: Use Unstructured library for structure detection
3. **Element Extraction**: Separate text, tables, and images
4. **Hierarchical Chunking**: Create parent-child chunk relationships
5. **Local Embedding Generation**: Generate embeddings using BGE-M3
6. **Local Vector Storage**: Store in ChromaDB vector database

### Local Query Processing Pipeline

1. **Query Analysis**: Process user query and generate embedding
2. **Vector Search**: Find relevant chunks using ChromaDB
3. **Agent Processing**: Use specialized CrewAI agents with Qwen3-0.6B
4. **Response Generation**: Synthesize comprehensive response

### Local Agent System

- **Research Agent**: Information retrieval specialist
- **Analysis Agent**: Content analysis expert
- **Response Agent**: Response generation specialist
- **Table Agent**: Specialized table analysis
- **Image Agent**: Visual content analysis

## 📊 Key Features

### Hierarchical Chunking

The system implements a sophisticated chunking strategy:

- **Parent Chunks**: Large chunks (1500 tokens) for context preservation
- **Child Chunks**: Small chunks (300 tokens) for precise retrieval
- **Standalone Chunks**: Special handling for tables and images

### Multimodal Processing

- **Text**: Standard text embedding with structure awareness
- **Tables**: Enhanced processing with header and structure information
- **Images**: Basic image processing with filename-based descriptions

### Document Type Detection

Automatic detection based on content analysis:
- Technical documentation indicators
- Legal document patterns
- News article characteristics
- General document fallback

## 🔍 Performance Considerations

### Hardware Requirements

**Minimum Requirements:**
- 4GB RAM
- 2GB free disk space
- CPU-only processing

**Recommended Requirements:**
- 8GB+ RAM
- 4GB+ VRAM GPU
- 5GB+ free disk space

### Performance Optimization

- **GPU Acceleration**: Automatic GPU detection and usage
- **Model Caching**: Models cached locally after first download
- **Batch Processing**: Efficient batch processing for embeddings
- **Memory Management**: Optimized memory usage for large documents

## 🚨 Troubleshooting

### Common Issues

1. **Model Download Error**:
   - Check internet connection for initial model download
   - Ensure sufficient disk space (5GB+)
   - Verify ModelScope access

2. **GPU Memory Error**:
   - Reduce batch size in config
   - Use CPU-only mode: set `ENABLE_GPU=false` in .env
   - Close other GPU-intensive applications

3. **PDF Processing Error**:
   - Verify PDF file is not corrupted
   - Check file permissions
   - Ensure sufficient disk space

4. **ChromaDB Error**:
   - Check disk space in chroma_db directory
   - Verify write permissions
   - Try resetting database from menu

### Logs

Check system logs in the `logs/` directory:
- `local_rag_system.log`: Main application logs
- Console output: Real-time processing information

## 🔄 Model Updates

To update models:

1. Delete the `model_cache/` directory
2. Restart the application
3. Models will be re-downloaded automatically

## �� Contributing

Contributions are welcome! Please follow these guidelines:

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Add tests if applicable
5. Submit a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 🙏 Acknowledgments

- **CrewAI**: For the agent framework
- **ModelScope**: For Qwen3 model hosting
- **FlagEmbedding**: For BGE-M3 model
- **ChromaDB**: For local vector database functionality
- **Unstructured**: For document processing capabilities
- **PyMuPDF**: For PDF processing

## 📞 Support

For support and questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review the logs for error details

---

**Note**: This system is designed for completely local deployment with no external dependencies after initial setup. All models and data remain on your local machine for maximum privacy and control.
