#!/usr/bin/env python3
"""
Test script for Local Multimodal PDF RAG System
"""

import os
import sys
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    """Test if all modules can be imported"""
    print("🧪 Testing imports...")
    
    try:
        from config.config import config
        print("✅ Config imported successfully")
        
        from models.document_models import DocumentChunk, ContentType
        print("✅ Models imported successfully")
        
        from tools.local_vector_database import LocalVectorDatabase
        print("✅ Local vector database imported successfully")
        
        from tools.local_multimodal_embedder import LocalMultimodalEmbedder
        print("✅ Local embedder imported successfully")
        
        from tools.local_llm import LocalLLM
        print("✅ Local LLM imported successfully")
        
        from tools.document_processor import DocumentProcessor
        print("✅ Document processor imported successfully")
        
        from tools.hierarchical_chunker import HierarchicalChunker
        print("✅ Hierarchical chunker imported successfully")
        
        return True
        
    except Exception as e:
        print(f"❌ Import error: {e}")
        return False

def test_config():
    """Test configuration"""
    print("\n🔧 Testing configuration...")
    
    try:
        from config.config import config
        
        print(f"  LLM Model: {config.LLM_MODEL_NAME}")
        print(f"  Embedding Model: {config.EMBEDDING_MODEL_NAME}")
        print(f"  Vector DB Type: {config.VECTOR_DB_TYPE}")
        print(f"  Data Directory: {config.DATA_DIR}")
        print(f"  Model Cache: {config.MODEL_CACHE_DIR}")
        print(f"  Chroma DB: {config.CHROMA_PERSIST_DIRECTORY}")
        
        return True
        
    except Exception as e:
        print(f"❌ Configuration error: {e}")
        return False

def test_directories():
    """Test directory creation"""
    print("\n📁 Testing directories...")
    
    try:
        from config.config import config
        
        directories = [
            config.DATA_DIR,
            config.OUTPUT_DIR,
            config.MODEL_CACHE_DIR,
            config.CHROMA_PERSIST_DIRECTORY,
            "logs"
        ]
        
        for directory in directories:
            os.makedirs(directory, exist_ok=True)
            if os.path.exists(directory):
                print(f"✅ Directory exists: {directory}")
            else:
                print(f"❌ Directory missing: {directory}")
                return False
        
        return True
        
    except Exception as e:
        print(f"❌ Directory error: {e}")
        return False

def test_vector_database():
    """Test vector database connection"""
    print("\n💾 Testing vector database...")
    
    try:
        from tools.local_vector_database import LocalVectorDatabase
        
        # Test connection
        vector_db = LocalVectorDatabase()
        vector_db.connect()
        print("✅ Vector database connection successful")
        
        # Test collection creation
        vector_db.create_collection()
        print("✅ Collection creation successful")
        
        # Test stats
        stats = vector_db.get_collection_stats()
        print(f"✅ Collection stats: {stats}")
        
        return True
        
    except Exception as e:
        print(f"❌ Vector database error: {e}")
        return False

def test_embedder():
    """Test embedder initialization"""
    print("\n🧠 Testing embedder...")
    
    try:
        from tools.local_multimodal_embedder import LocalMultimodalEmbedder
        
        # This will download the model if not present
        print("  Initializing BGE-M3 model (this may take a while on first run)...")
        embedder = LocalMultimodalEmbedder()
        print("✅ Embedder initialized successfully")
        
        # Test embedding
        test_text = "This is a test sentence."
        embedding = embedder.get_text_embedding(test_text)
        print(f"✅ Text embedding generated: {len(embedding)} dimensions")
        
        return True
        
    except Exception as e:
        print(f"❌ Embedder error: {e}")
        return False

def test_llm():
    """Test LLM initialization"""
    print("\n🤖 Testing LLM...")
    
    try:
        from tools.local_llm import LocalLLM
        
        # This will download the model if not present
        print("  Initializing Qwen3-0.6B model (this may take a while on first run)...")
        llm = LocalLLM()
        print("✅ LLM initialized successfully")
        
        # Test generation
        test_prompt = "Hello, how are you?"
        response = llm.generate_response(test_prompt, max_tokens=50)
        print(f"✅ LLM response generated: {response[:100]}...")
        
        return True
        
    except Exception as e:
        print(f"❌ LLM error: {e}")
        return False

def main():
    """Run all tests"""
    print("🚀 Starting Local Multimodal PDF RAG System Tests")
    print("=" * 60)
    
    tests = [
        ("Import Test", test_imports),
        ("Configuration Test", test_config),
        ("Directory Test", test_directories),
        ("Vector Database Test", test_vector_database),
        ("Embedder Test", test_embedder),
        ("LLM Test", test_llm)
    ]
    
    results = []
    
    for test_name, test_func in tests:
        try:
            result = test_func()
            results.append((test_name, result))
        except Exception as e:
            print(f"❌ {test_name} failed with exception: {e}")
            results.append((test_name, False))
    
    # Summary
    print("\n" + "=" * 60)
    print("📊 Test Results Summary:")
    
    passed = 0
    total = len(results)
    
    for test_name, result in results:
        status = "✅ PASSED" if result else "❌ FAILED"
        print(f"  {test_name}: {status}")
        if result:
            passed += 1
    
    print(f"\nOverall: {passed}/{total} tests passed")
    
    if passed == total:
        print("🎉 All tests passed! System is ready to use.")
        print("\nNext steps:")
        print("1. Add PDF files to the 'data' directory")
        print("2. Run: python main.py")
    else:
        print("⚠️ Some tests failed. Please check the errors above.")
        print("Make sure all dependencies are installed correctly.")

if __name__ == "__main__":
    main()
