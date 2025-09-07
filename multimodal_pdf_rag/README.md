# Multimodal PDF RAG System

A sophisticated Retrieval-Augmented Generation (RAG) system specifically designed for processing complex PDF documents with text, tables, and images. This system uses advanced document processing, hierarchical chunking, and CrewAI agents to provide intelligent document analysis and querying capabilities.

## 🚀 Features

### Core Capabilities
- **Multimodal Document Processing**: Handles text, tables, and images from PDF documents
- **Hierarchical Chunking**: Parent-Child relationship chunks for improved retrieval precision
- **Intelligent Document Analysis**: Automatic document type detection (technical, legal, news, general)
- **Advanced Text Processing**: Structure-aware chunking with code block protection
- **CrewAI Agent System**: Specialized agents for different content types and analysis tasks

### Technical Features
- **Vector Database**: Milvus integration for efficient similarity search
- **Multimodal Embeddings**: OpenAI embeddings for text and image content
- **Document Structure Recognition**: Unstructured library for complex PDF processing
- **Batch Processing**: Efficient processing of multiple documents
- **Comprehensive Logging**: Detailed logging and error handling

## 📁 Project Structure

```
multimodal_pdf_rag/
├── agents/                 # CrewAI agents for document analysis
│   └── document_analysis_agents.py
├── tasks/                  # CrewAI flows for document processing
│   └── document_flows.py
├── tools/                  # Core processing tools
│   ├── document_processor.py
│   ├── hierarchical_chunker.py
│   ├── multimodal_embedder.py
│   └── vector_database.py
├── models/                 # Pydantic data models
│   └── document_models.py
├── config/                 # Configuration management
│   └── config.py
├── utils/                  # Utility functions
│   └── helpers.py
├── data/                   # Input PDF documents
├── outputs/                # Processed outputs and images
├── logs/                   # System logs
├── main.py                 # Main application
├── requirements.txt        # Python dependencies
└── .env.example           # Environment variables template
```

## 🛠️ Installation

### Prerequisites
- Python 3.10 or later
- Docker and Docker Compose (for Milvus)
- OpenAI API key

### Setup

1. **Clone and navigate to the project:**
```bash
cd multimodal_pdf_rag
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

3. **Start Milvus vector database:**
```bash
# Copy docker-compose.yml from the original project or create your own
docker-compose up -d
```

4. **Configure environment variables:**
```bash
cp .env.example .env
# Edit .env with your API keys and configuration
```

5. **Run the application:**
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
4. **Exit**: Close the application

### Programmatic Usage

```python
from main import MultimodalPDFRAG

# Initialize system
rag_system = MultimodalPDFRAG()
rag_system.setup_system()

# Process documents
rag_system.process_document("path/to/document.pdf")

# Query documents
response = rag_system.query_documents("What is the main topic of the document?")
print(response.agent_response)
```

## 🔧 Configuration

### Environment Variables

Create a `.env` file with the following variables:

```env
# OpenAI Configuration
OPENAI_API_KEY=your_openai_api_key_here
LLM_MODEL=gpt-4o-mini
EMBEDDING_MODEL=text-embedding-3-small
EMBEDDING_DIMENSION=1536

# Milvus Configuration
MILVUS_HOST=localhost
MILVUS_PORT=19530
MILVUS_COLLECTION_NAME=multimodal_pdf_rag

# Directory Configuration
DATA_DIR=data
OUTPUT_DIR=outputs

# Logging
LOG_LEVEL=INFO
```

### Document Processing Configuration

The system automatically detects document types and applies appropriate chunking strategies:

- **Technical Documents**: 500-800 tokens, 10-15% overlap
- **News Articles**: 300-500 tokens, 15-20% overlap  
- **Legal Documents**: 600-1000 tokens, 20-25% overlap
- **General Documents**: 400 tokens, 15% overlap

## 🏗️ Architecture

### Document Processing Pipeline

1. **Document Discovery**: Scan data directory for PDF files
2. **Document Analysis**: Use Unstructured library for structure detection
3. **Element Extraction**: Separate text, tables, and images
4. **Hierarchical Chunking**: Create parent-child chunk relationships
5. **Embedding Generation**: Generate multimodal embeddings
6. **Vector Storage**: Store in Milvus vector database

### Query Processing Pipeline

1. **Query Analysis**: Process user query and generate embedding
2. **Vector Search**: Find relevant chunks using similarity search
3. **Agent Processing**: Use specialized CrewAI agents for analysis
4. **Response Generation**: Synthesize comprehensive response

### Agent System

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
- **Images**: Visual analysis using OpenAI Vision API

### Document Type Detection

Automatic detection based on content analysis:
- Technical documentation indicators
- Legal document patterns
- News article characteristics
- General document fallback

## 🔍 Advanced Features

### Code Block Protection

The system protects code blocks from being split during chunking:
- Markdown code blocks (```)
- HTML code blocks
- Python functions and classes
- Syntax-aware preservation

### Table Processing

Intelligent table handling:
- Simple tables: Convert to markdown format
- Complex tables: Generate summaries with data links
- Structure preservation and metadata extraction

### Image Processing

Comprehensive image handling:
- Automatic extraction from PDFs
- Resizing and optimization
- Caption generation and context linking
- Visual content analysis

## 🚨 Troubleshooting

### Common Issues

1. **Milvus Connection Error**:
   - Ensure Docker is running
   - Check Milvus container status: `docker ps`
   - Verify port 19530 is available

2. **OpenAI API Error**:
   - Verify API key in `.env` file
   - Check API quota and billing
   - Ensure internet connectivity

3. **PDF Processing Error**:
   - Verify PDF file is not corrupted
   - Check file permissions
   - Ensure sufficient disk space

### Logs

Check system logs in the `logs/` directory:
- `rag_system.log`: Main application logs
- Console output: Real-time processing information

## 🤝 Contributing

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
- **Unstructured**: For document processing capabilities
- **Milvus**: For vector database functionality
- **OpenAI**: For embeddings and language models
- **PyMuPDF**: For PDF processing

## 📞 Support

For support and questions:
- Create an issue in the repository
- Check the troubleshooting section
- Review the logs for error details

---

**Note**: This system is designed for processing complex PDF documents with multiple content types. For best results, ensure your PDFs contain well-structured content with clear text, tables, and images.
