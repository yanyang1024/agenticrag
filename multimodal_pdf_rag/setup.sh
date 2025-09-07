#!/bin/bash

# Local Multimodal PDF RAG System Setup Script

echo "🚀 Setting up Local Multimodal PDF RAG System..."

# Check if Python 3.10+ is installed
python_version=$(python3 --version 2>&1 | awk '{print $2}' | cut -d. -f1,2)
required_version="3.10"

if [ "$(printf '%s\n' "$required_version" "$python_version" | sort -V | head -n1)" != "$required_version" ]; then
    echo "❌ Python 3.10+ is required. Current version: $python_version"
    exit 1
fi

echo "✅ Python version check passed: $python_version"

# Create virtual environment
echo "📦 Creating virtual environment..."
python3 -m venv venv
source venv/bin/activate

# Install dependencies
echo "📚 Installing dependencies..."
pip install --upgrade pip
pip install -r requirements.txt

# Create necessary directories
echo "📁 Creating directories..."
mkdir -p data outputs logs model_cache chroma_db

# Copy environment file if it doesn't exist
if [ ! -f .env ]; then
    echo "⚙️ Creating .env file from template..."
    cp .env.example .env
    echo "📝 Please edit .env file with your configuration if needed"
fi

# Check GPU availability
echo "🔍 Checking GPU availability..."
python3 -c "
import torch
if torch.cuda.is_available():
    print(f'✅ GPU available: {torch.cuda.get_device_name(0)}')
    print(f'   CUDA version: {torch.version.cuda}')
    print(f'   GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB')
else:
    print('⚠️ GPU not available, will use CPU')
"

echo ""
echo "🎉 Setup completed successfully!"
echo ""
echo "System Configuration:"
echo "  📚 LLM Model: Qwen/Qwen3-0.6B"
echo "  🧠 Embedding Model: BAAI/bge-m3"
echo "  💾 Vector Database: ChromaDB (Local)"
echo "  📁 Data Directory: data/"
echo "  💾 Model Cache: model_cache/"
echo "  🗄️ Vector DB: chroma_db/"
echo ""
echo "Next steps:"
echo "1. Add PDF files to the 'data' directory"
echo "2. Run: python main.py"
echo "3. The system will automatically download models on first run"
echo ""
echo "Note: First run may take longer due to model downloading"
echo "For more information, see README.md"
