#!/usr/bin/env python3
"""
Local Multimodal PDF RAG System
A sophisticated RAG system for processing PDF documents with text, tables, and images
Using local models: Qwen3-0.6B and BGE-M3
"""

import os
import sys
import time
import glob
from pathlib import Path
from typing import List, Dict, Any, Optional
from loguru import logger

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from config.config import config
from models.document_models import QueryRequest, QueryResponse
from tasks.local_document_flows import LocalDocumentIngestionFlow, LocalQueryProcessingFlow
from tools.local_vector_database import LocalVectorDatabase

class LocalMultimodalPDFRAG:
    """Main application class for Local Multimodal PDF RAG system"""
    
    def __init__(self):
        self.vector_db = LocalVectorDatabase()
        self.ingestion_flow = LocalDocumentIngestionFlow()
        self.query_flow = LocalQueryProcessingFlow()
        
        # Setup logging
        logger.remove()
        logger.add(
            sys.stdout,
            level=config.LOG_LEVEL,
            format="<green>{time:YYYY-MM-DD HH:mm:ss}</green> | <level>{level: <8}</level> | <cyan>{name}</cyan>:<cyan>{function}</cyan>:<cyan>{line}</cyan> - <level>{message}</level>"
        )
        logger.add(
            "logs/local_rag_system.log",
            level=config.LOG_LEVEL,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level: <8} | {name}:{function}:{line} - {message}",
            rotation="10 MB",
            retention="7 days"
        )
    
    def setup_system(self):
        """Setup the system and ensure database is ready"""
        logger.info("Setting up Local Multimodal PDF RAG system")
        
        try:
            # Create necessary directories
            os.makedirs(config.DATA_DIR, exist_ok=True)
            os.makedirs(config.OUTPUT_DIR, exist_ok=True)
            os.makedirs("logs", exist_ok=True)
            os.makedirs(config.MODEL_CACHE_DIR, exist_ok=True)
            os.makedirs(config.CHROMA_PERSIST_DIRECTORY, exist_ok=True)
            
            # Initialize local vector database
            self.vector_db.connect()
            self.vector_db.create_collection()
            
            logger.info("Local system setup completed successfully")
            return True
            
        except Exception as e:
            logger.error(f"Error setting up system: {e}")
            return False
    
    def check_system_status(self) -> Dict[str, Any]:
        """Check system status and return information"""
        try:
            stats = self.vector_db.get_collection_stats()
            return {
                "status": "ready" if stats.get("row_count", 0) > 0 else "empty",
                "collection_stats": stats,
                "data_directory": config.DATA_DIR,
                "output_directory": config.OUTPUT_DIR,
                "model_cache_directory": config.MODEL_CACHE_DIR,
                "vector_db_directory": config.CHROMA_PERSIST_DIRECTORY,
                "llm_model": config.LLM_MODEL_NAME,
                "embedding_model": config.EMBEDDING_MODEL_NAME
            }
        except Exception as e:
            logger.error(f"Error checking system status: {e}")
            return {"status": "error", "error": str(e)}
    
    def discover_documents(self) -> List[str]:
        """Discover PDF documents in the data directory"""
        data_dir = Path(config.DATA_DIR)
        if not data_dir.exists():
            logger.warning(f"Data directory not found: {data_dir}")
            return []
        
        pdf_files = list(data_dir.glob("*.pdf"))
        logger.info(f"Discovered {len(pdf_files)} PDF files")
        return [str(f) for f in pdf_files]
    
    def process_document(self, file_path: str) -> bool:
        """Process a single document through the ingestion flow"""
        logger.info(f"Processing document: {file_path}")
        
        try:
            # Start ingestion flow
            initial_state = self.ingestion_flow.initialize_processing(file_path)
            
            # Execute flow steps manually (since Flow auto-execution may not work as expected)
            if initial_state.processing_stage == "initialized":
                processed_state = self.ingestion_flow.process_document(initial_state)
                
                if processed_state.processing_stage == "document_processed":
                    chunked_state = self.ingestion_flow.create_hierarchical_chunks(processed_state)
                    
                    if chunked_state.processing_stage == "chunks_created":
                        embedded_state = self.ingestion_flow.generate_embeddings(chunked_state)
                        
                        if embedded_state.processing_stage == "embeddings_generated":
                            final_state = self.ingestion_flow.store_in_database(embedded_state)
                            
                            if final_state.processing_stage == "completed":
                                logger.info(f"Successfully processed document: {file_path}")
                                return True
            
            # If we reach here, there was an error
            error_state = initial_state
            if hasattr(locals(), 'processed_state') and processed_state.error_message:
                error_state = processed_state
            elif hasattr(locals(), 'chunked_state') and chunked_state.error_message:
                error_state = chunked_state
            elif hasattr(locals(), 'embedded_state') and embedded_state.error_message:
                error_state = embedded_state
            elif hasattr(locals(), 'final_state') and final_state.error_message:
                error_state = final_state
            
            logger.error(f"Error processing document {file_path}: {error_state.error_message}")
            return False
            
        except Exception as e:
            logger.error(f"Exception processing document {file_path}: {e}")
            return False
    
    def process_all_documents(self) -> Dict[str, Any]:
        """Process all documents in the data directory"""
        logger.info("Processing all documents in data directory")
        
        pdf_files = self.discover_documents()
        if not pdf_files:
            return {"status": "no_documents", "message": "No PDF files found in data directory"}
        
        results = {
            "total_files": len(pdf_files),
            "processed": 0,
            "failed": 0,
            "errors": []
        }
        
        for file_path in pdf_files:
            try:
                if self.process_document(file_path):
                    results["processed"] += 1
                else:
                    results["failed"] += 1
                    results["errors"].append(f"Failed to process: {file_path}")
            except Exception as e:
                results["failed"] += 1
                results["errors"].append(f"Error processing {file_path}: {str(e)}")
        
        logger.info(f"Document processing completed: {results['processed']} processed, {results['failed']} failed")
        return results
    
    def query_documents(self, query: str, multimodal: bool = False) -> QueryResponse:
        """Query the document knowledge base"""
        logger.info(f"Processing query: {query}")
        
        try:
            start_time = time.time()
            
            # Start query flow
            initial_state = self.query_flow.initialize_query(query)
            
            if initial_state.error_message:
                return QueryResponse(
                    query=query,
                    results=[],
                    total_results=0,
                    processing_time=time.time() - start_time,
                    agent_response=f"Error: {initial_state.error_message}"
                )
            
            # Execute flow steps manually
            embedding_state = self.query_flow.generate_query_embedding(initial_state)
            
            if embedding_state.error_message:
                return QueryResponse(
                    query=query,
                    results=[],
                    total_results=0,
                    processing_time=time.time() - start_time,
                    agent_response=f"Error: {embedding_state.error_message}"
                )
            
            search_state = self.query_flow.search_knowledge_base(embedding_state)
            
            if search_state.error_message:
                return QueryResponse(
                    query=query,
                    results=[],
                    total_results=0,
                    processing_time=time.time() - start_time,
                    agent_response=f"Error: {search_state.error_message}"
                )
            
            response_state = self.query_flow.generate_agent_response(search_state)
            
            processing_time = time.time() - start_time
            
            return QueryResponse(
                query=query,
                results=search_state.search_results,
                total_results=len(search_state.search_results),
                processing_time=processing_time,
                agent_response=response_state.agent_response
            )
            
        except Exception as e:
            logger.error(f"Error processing query: {e}")
            return QueryResponse(
                query=query,
                results=[],
                total_results=0,
                processing_time=time.time() - start_time,
                agent_response=f"Error processing query: {str(e)}"
            )
    
    def interactive_mode(self):
        """Run interactive mode for user queries"""
        print("\n🤖 Welcome to Local Multimodal PDF RAG System!")
        print("=" * 60)
        print("Using Local Models:")
        print(f"  📚 LLM: {config.LLM_MODEL_NAME}")
        print(f"  🧠 Embedding: {config.EMBEDDING_MODEL_NAME}")
        print(f"  💾 Vector DB: ChromaDB (Local)")
        print("=" * 60)
        
        while True:
            print("\nWhat would you like to do?")
            print("1. 📄 Process documents")
            print("2. 💬 Ask a question")
            print("3. 📊 Check system status")
            print("4. 🔄 Reset database")
            print("5. 🚪 Exit")
            
            choice = input("\nEnter your choice (1-5): ").strip()
            
            if choice == "1":
                print("\n📄 Processing documents...")
                results = self.process_all_documents()
                print(f"✅ Processed {results['processed']} documents")
                if results['failed'] > 0:
                    print(f"❌ Failed to process {results['failed']} documents")
                    for error in results['errors']:
                        print(f"   - {error}")
            
            elif choice == "2":
                query = input("\n💬 Enter your question: ").strip()
                if query:
                    print("\n🤔 Processing...")
                    response = self.query_documents(query)
                    print(f"\n🤖 Response:\n{response.agent_response}")
                    print(f"\n📊 Found {response.total_results} relevant results")
                    print(f"⏱️ Processing time: {response.processing_time:.2f} seconds")
            
            elif choice == "3":
                status = self.check_system_status()
                print(f"\n📊 System Status: {status['status']}")
                if 'collection_stats' in status:
                    stats = status['collection_stats']
                    print(f"📚 Documents in database: {stats.get('row_count', 0)}")
                    print(f"🗂️ Collection: {stats.get('collection_name', 'N/A')}")
                    print(f"💾 Vector DB Directory: {status.get('vector_db_directory', 'N/A')}")
                    print(f"🧠 Model Cache: {status.get('model_cache_directory', 'N/A')}")
            
            elif choice == "4":
                confirm = input("\n⚠️ Are you sure you want to reset the database? (y/n): ").strip().lower()
                if confirm == 'y':
                    try:
                        self.vector_db.reset_collection()
                        print("✅ Database reset successfully")
                    except Exception as e:
                        print(f"❌ Error resetting database: {e}")
            
            elif choice == "5":
                print("\n👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please enter 1-5.")

def main():
    """Main application entry point"""
    try:
        # Initialize system
        rag_system = LocalMultimodalPDFRAG()
        
        # Setup system
        if not rag_system.setup_system():
            print("❌ Failed to setup system. Please check configuration and try again.")
            return
        
        # Check if we have documents to process
        status = rag_system.check_system_status()
        if status['status'] == 'empty':
            print("\n⚠️ No documents found in database.")
            print("Please add PDF files to the 'data' directory and process them first.")
            
            # Ask if user wants to process documents
            process_now = input("\nWould you like to process documents now? (y/n): ").strip().lower()
            if process_now == 'y':
                results = rag_system.process_all_documents()
                if results['processed'] > 0:
                    print(f"✅ Successfully processed {results['processed']} documents!")
                else:
                    print("❌ No documents were processed successfully.")
                    return
        
        # Start interactive mode
        rag_system.interactive_mode()
        
    except KeyboardInterrupt:
        print("\n\n👋 Goodbye!")
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        print(f"❌ Fatal error: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()
