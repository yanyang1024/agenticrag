# Multimodal PDF RAG System - Architecture Overview

## 🏗️ System Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Multimodal PDF RAG System                    │
└─────────────────────────────────────────────────────────────────┘

┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   PDF Input     │    │   Text Input    │    │   Query Input   │
│   (Complex      │    │   (Markdown,    │    │   (User         │
│   Documents)    │    │   Plain Text)   │    │   Questions)    │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          ▼                      ▼                      ▼
┌─────────────────────────────────────────────────────────────────┐
│                    DocumentIngestionFlow                        │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐ ┌─────────────┐│
│  │Initialize   │ │Process      │ │Create       │ │Generate     ││
│  │Processing   │ │Document     │ │Hierarchical │ │Embeddings   ││
│  │             │ │             │ │Chunks       │ │             ││
│  └─────────────┘ └─────────────┘ └─────────────┘ └─────────────┘│
└─────────────────────────────────────────────────────────────────┘
          │                      │                      │
          ▼                      ▼                      ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Unstructured  │    │  Hierarchical   │    │   OpenAI        │
│   (PDF          │    │  Chunker        │    │   Embeddings    │
│   Processing)   │    │  (Parent-Child) │    │   (Text+Image)  │
└─────────┬───────┘    └─────────┬───────┘    └─────────┬───────┘
          │                      │                      │
          └──────────────────────┼──────────────────────┘
                                 ▼
                    ┌─────────────────────────┐
                    │    Milvus Vector DB     │
                    │   (Vector Storage)      │
                    └─────────────────────────┘

┌─────────────────────────────────────────────────────────────────┐
│                    QueryProcessingFlow                          │
│  ┌─────────────┐ ┌─────────────┐ ┌─────────────┐               │
│  │Initialize   │ │Generate     │ │Search       │               │
│  │Query        │ │Query        │ │Knowledge    │               │
│  │             │ │Embedding    │ │Base         │               │
│  └─────────────┘ └─────────────┘ └─────────────┘               │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
                    ┌─────────────────────────┐
                    │     CrewAI Agents       │
                    │ ┌─────────────────────┐ │
                    │ │  Research Agent     │ │
                    │ │  (Information       │ │
                    │ │   Retrieval)        │ │
                    │ └─────────────────────┘ │
                    │ ┌─────────────────────┐ │
                    │ │  Analysis Agent     │ │
                    │ │  (Content           │ │
                    │ │   Analysis)         │ │
                    │ └─────────────────────┘ │
                    │ ┌─────────────────────┐ │
                    │ │  Response Agent     │ │
                    │ │  (Answer            │ │
                    │ │   Generation)       │ │
                    │ └─────────────────────┘ │
                    │ ┌─────────────────────┐ │
                    │ │  Table Agent        │ │
                    │ │  (Table Analysis)   │ │
                    │ └─────────────────────┘ │
                    │ ┌─────────────────────┐ │
                    │ │  Image Agent        │ │
                    │ │  (Visual Analysis)  │ │
                    │ └─────────────────────┘ │
                    └─────────────────────────┘
                              │
                              ▼
                    ┌─────────────────────────┐
                    │    Final Response       │
                    │   (Comprehensive        │
                    │    Answer)              │
                    └─────────────────────────┘
```

## 🔧 Core Components

### 1. Document Processing Pipeline

#### DocumentProcessor
- **Purpose**: Extract and process multimodal content from PDFs
- **Technologies**: Unstructured, PyMuPDF, PIL
- **Features**:
  - Structure-aware PDF parsing
  - Text, table, and image extraction
  - Document type detection
  - Code block protection

#### HierarchicalChunker
- **Purpose**: Create intelligent document chunks with relationships
- **Features**:
  - Parent-Child chunk relationships
  - Document type-specific chunking strategies
  - Structure-aware splitting
  - Code block preservation

### 2. Embedding and Storage

#### MultimodalEmbedder
- **Purpose**: Generate embeddings for text and images
- **Technologies**: OpenAI API, Sentence Transformers
- **Features**:
  - Text embeddings (OpenAI)
  - Image embeddings (Vision API)
  - Batch processing
  - Fallback mechanisms

#### VectorDatabase
- **Purpose**: Store and retrieve vector embeddings
- **Technologies**: Milvus, PyMilvus
- **Features**:
  - Efficient similarity search
  - Hierarchical chunk relationships
  - Metadata storage
  - Collection management

### 3. Agent System

#### DocumentAnalysisAgent
- **Purpose**: Create specialized agents for different tasks
- **Agent Types**:
  - Research Agent: Information retrieval
  - Analysis Agent: Content analysis
  - Response Agent: Answer generation
  - Table Agent: Table analysis
  - Image Agent: Visual analysis

#### DocumentCrewManager
- **Purpose**: Orchestrate agent workflows
- **Features**:
  - Standard crew for general queries
  - Multimodal crew for complex analysis
  - Dynamic agent selection
  - Task coordination

### 4. Flow Management

#### DocumentIngestionFlow
- **Purpose**: Process documents through the complete pipeline
- **Stages**:
  1. Initialize processing
  2. Process document
  3. Create hierarchical chunks
  4. Generate embeddings
  5. Store in database

#### QueryProcessingFlow
- **Purpose**: Handle user queries and generate responses
- **Stages**:
  1. Initialize query
  2. Generate query embedding
  3. Search knowledge base
  4. Generate agent response

## 📊 Data Flow

### Document Ingestion Flow
```
PDF Document → DocumentProcessor → Elements → HierarchicalChunker → Chunks → MultimodalEmbedder → Embeddings → VectorDatabase
```

### Query Processing Flow
```
User Query → QueryEmbedding → VectorSearch → SearchResults → CrewAI Agents → Final Response
```

## 🎯 Key Features

### 1. Multimodal Processing
- **Text**: Structure-aware processing with code protection
- **Tables**: Intelligent extraction and analysis
- **Images**: Visual content analysis and description

### 2. Hierarchical Chunking
- **Parent Chunks**: Large chunks (1500 tokens) for context
- **Child Chunks**: Small chunks (300 tokens) for precision
- **Standalone Chunks**: Special handling for tables/images

### 3. Intelligent Document Analysis
- **Type Detection**: Technical, legal, news, general
- **Structure Recognition**: Headers, paragraphs, lists
- **Content Classification**: Text, table, image, code

### 4. Advanced Agent System
- **Specialized Agents**: Different agents for different content types
- **Crew Coordination**: Multi-agent collaboration
- **Context Awareness**: Agents understand document structure

## 🔍 Technical Specifications

### Chunking Strategies
- **Technical Documents**: 500-800 tokens, 10-15% overlap
- **News Articles**: 300-500 tokens, 15-20% overlap
- **Legal Documents**: 600-1000 tokens, 20-25% overlap
- **General Documents**: 400 tokens, 15% overlap

### Embedding Models
- **Text**: OpenAI text-embedding-3-small (1536 dimensions)
- **Images**: OpenAI Vision API with text description
- **Fallback**: Local Sentence Transformers model

### Vector Database
- **Engine**: Milvus v2.3.0
- **Index**: IVF_FLAT with L2 distance
- **Storage**: Persistent with etcd and MinIO

## 🚀 Performance Optimizations

### Batch Processing
- Embedding generation in batches of 100
- Document processing with progress tracking
- Efficient memory management

### Caching and Reuse
- Connection pooling for Milvus
- Embedding caching for repeated queries
- Document processing logs for change detection

### Error Handling
- Comprehensive error logging
- Graceful fallbacks for API failures
- Retry mechanisms for transient errors

## 🔧 Configuration

### Environment Variables
- OpenAI API configuration
- Milvus connection settings
- Directory paths and logging levels
- Model and embedding parameters

### Document Processing Settings
- Chunk size configurations by document type
- Image processing parameters
- Table complexity thresholds
- Code block detection patterns

## 📈 Scalability Considerations

### Horizontal Scaling
- Multiple Milvus nodes for large datasets
- Distributed embedding generation
- Load balancing for agent processing

### Vertical Scaling
- GPU acceleration for embedding generation
- Increased memory for large documents
- Optimized batch sizes for processing

## 🔒 Security and Privacy

### Data Protection
- Local processing for sensitive documents
- API key management through environment variables
- Secure vector database connections

### Privacy Considerations
- No data persistence in external APIs
- Local embedding generation options
- Configurable data retention policies
