#!/usr/bin/env python3
"""
Local Multimodal PDF RAG System with Comprehensive Monitoring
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

# Import monitoring modules
from monitoring.system_monitor import monitor
from monitoring.session_manager import session_manager, agent_state_manager
from monitoring.performance_monitor import performance_monitor
from monitoring.agent_monitor import agent_monitor

class LocalMultimodalPDFRAG:
    """Main application class for Local Multimodal PDF RAG system with monitoring"""
    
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
        
        # Start performance monitoring
        performance_monitor.start_monitoring()
        
        logger.info("Initialized Local Multimodal PDF RAG system with comprehensive monitoring")
    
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
            os.makedirs("monitoring/sessions", exist_ok=True)
            os.makedirs("monitoring/logs", exist_ok=True)
            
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
            system_metrics = monitor.get_system_metrics()
            performance_summary = performance_monitor.get_system_summary()
            
            return {
                "status": "ready" if stats.get("row_count", 0) > 0 else "empty",
                "collection_stats": stats,
                "data_directory": config.DATA_DIR,
                "output_directory": config.OUTPUT_DIR,
                "model_cache_directory": config.MODEL_CACHE_DIR,
                "vector_db_directory": config.CHROMA_PERSIST_DIRECTORY,
                "llm_model": config.LLM_MODEL_NAME,
                "embedding_model": config.EMBEDDING_MODEL_NAME,
                "monitoring": {
                    "active_sessions": system_metrics.get("active_sessions", 0),
                    "total_queries": system_metrics.get("total_queries", 0),
                    "avg_response_time": system_metrics.get("avg_response_time", 0),
                    "error_rate": system_metrics.get("error_rate", 0)
                },
                "performance": performance_summary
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
        """Process a single document through the ingestion flow with monitoring"""
        logger.info(f"Processing document: {file_path}")
        
        # Start monitoring session
        session_id = monitor.start_session(f"Document processing: {file_path}", "system")
        
        try:
            # Monitor document processing steps
            with monitor.monitor_step(session_id, "document_parsing"):
                initial_state = self.ingestion_flow.initialize_processing(file_path)
            
            if initial_state.processing_stage == "initialized":
                with monitor.monitor_step(session_id, "document_processing"):
                    processed_state = self.ingestion_flow.process_document(initial_state)
                
                if processed_state.processing_stage == "document_processed":
                    with monitor.monitor_step(session_id, "chunking"):
                        chunked_state = self.ingestion_flow.create_hierarchical_chunks(processed_state)
                    
                    if chunked_state.processing_stage == "chunks_created":
                        with monitor.monitor_step(session_id, "embedding_generation"):
                            embedded_state = self.ingestion_flow.generate_embeddings(chunked_state)
                        
                        if embedded_state.processing_stage == "embeddings_generated":
                            with monitor.monitor_step(session_id, "database_storage"):
                                final_state = self.ingestion_flow.store_in_database(embedded_state)
                            
                            if final_state.processing_stage == "completed":
                                monitor.complete_session(session_id, "completed", {
                                    "document_path": file_path,
                                    "elements_processed": len(processed_state.document_elements),
                                    "chunks_created": len(chunked_state.chunks),
                                    "embeddings_generated": len(embedded_state.embedded_chunks)
                                })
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
            
            monitor.complete_session(session_id, "failed", {"error": error_state.error_message})
            logger.error(f"Error processing document {file_path}: {error_state.error_message}")
            return False
            
        except Exception as e:
            monitor.complete_session(session_id, "failed", {"exception": str(e)})
            logger.error(f"Exception processing document {file_path}: {e}")
            return False
    
    def process_all_documents(self) -> Dict[str, Any]:
        """Process all documents in the data directory with monitoring"""
        logger.info("Processing all documents in data directory")
        
        pdf_files = self.discover_documents()
        if not pdf_files:
            return {"status": "no_documents", "message": "No PDF files found in data directory"}
        
        # Start batch processing session
        batch_session_id = monitor.start_session("Batch document processing", "system")
        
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
        
        monitor.complete_session(batch_session_id, "completed", results)
        logger.info(f"Document processing completed: {results['processed']} processed, {results['failed']} failed")
        return results
    
    def query_documents(self, query: str, multimodal: bool = False, user_id: Optional[str] = None) -> QueryResponse:
        """Query the document knowledge base with comprehensive monitoring"""
        logger.info(f"Processing query: {query}")
        
        # Create user session
        session_id = session_manager.create_session(user_id)
        
        # Start conversation flow
        flow_id = agent_monitor.start_conversation_flow(session_id, query)
        
        # Start monitoring session
        monitor_session_id = monitor.start_session(query, user_id)
        
        try:
            start_time = time.time()
            
            # Monitor query processing steps
            with monitor.monitor_step(monitor_session_id, "query_initialization"):
                initial_state = self.query_flow.initialize_query(query)
            
            if initial_state.error_message:
                monitor.complete_session(monitor_session_id, "failed", {"error": initial_state.error_message})
                agent_monitor.complete_conversation_flow(flow_id, "", "failed")
                return QueryResponse(
                    query=query,
                    results=[],
                    total_results=0,
                    processing_time=time.time() - start_time,
                    agent_response=f"Error: {initial_state.error_message}"
                )
            
            with monitor.monitor_step(monitor_session_id, "embedding_generation"):
                embedding_state = self.query_flow.generate_query_embedding(initial_state)
            
            if embedding_state.error_message:
                monitor.complete_session(monitor_session_id, "failed", {"error": embedding_state.error_message})
                agent_monitor.complete_conversation_flow(flow_id, "", "failed")
                return QueryResponse(
                    query=query,
                    results=[],
                    total_results=0,
                    processing_time=time.time() - start_time,
                    agent_response=f"Error: {embedding_state.error_message}"
                )
            
            with monitor.monitor_step(monitor_session_id, "vector_search"):
                search_state = self.query_flow.search_knowledge_base(embedding_state)
            
            if search_state.error_message:
                monitor.complete_session(monitor_session_id, "failed", {"error": search_state.error_message})
                agent_monitor.complete_conversation_flow(flow_id, "", "failed")
                return QueryResponse(
                    query=query,
                    results=[],
                    total_results=0,
                    processing_time=time.time() - start_time,
                    agent_response=f"Error: {search_state.error_message}"
                )
            
            # Log retrieval metrics
            monitor.log_retrieval_metrics(
                monitor_session_id,
                query_embedding_time=0.1,  # Placeholder - should be measured
                search_time=0.2,  # Placeholder - should be measured
                results_count=len(search_state.search_results),
                similarity_scores=[r.get("score", 0.0) for r in search_state.search_results],
                metadata={"query": query, "multimodal": multimodal}
            )
            
            with monitor.monitor_step(monitor_session_id, "response_generation"):
                response_state = self.query_flow.generate_agent_response(search_state)
            
            processing_time = time.time() - start_time
            
            # Add conversation turn to session
            session_manager.add_conversation_turn(
                session_id, query, response_state.agent_response,
                processing_time, 0, 0  # Token counts would be tracked in actual implementation
            )
            
            # Complete monitoring sessions
            monitor.complete_session(monitor_session_id, "completed", {
                "results_count": len(search_state.search_results),
                "processing_time": processing_time,
                "multimodal": multimodal
            })
            
            agent_monitor.complete_conversation_flow(flow_id, response_state.agent_response, "completed")
            
            return QueryResponse(
                query=query,
                results=search_state.search_results,
                total_results=len(search_state.search_results),
                processing_time=processing_time,
                agent_response=response_state.agent_response
            )
            
        except Exception as e:
            monitor.complete_session(monitor_session_id, "failed", {"exception": str(e)})
            agent_monitor.complete_conversation_flow(flow_id, "", "failed")
            logger.error(f"Error processing query: {e}")
            return QueryResponse(
                query=query,
                results=[],
                total_results=0,
                processing_time=time.time() - start_time,
                agent_response=f"Error processing query: {str(e)}"
            )
    
    def interactive_mode(self):
        """Run interactive mode for user queries with monitoring"""
        print("\n🤖 Welcome to Local Multimodal PDF RAG System!")
        print("=" * 60)
        print("Using Local Models:")
        print(f"  📚 LLM: {config.LLM_MODEL_NAME}")
        print(f"  🧠 Embedding: {config.EMBEDDING_MODEL_NAME}")
        print(f"  💾 Vector DB: ChromaDB (Local)")
        print(f"  �� Monitoring: Enabled")
        print("=" * 60)
        
        while True:
            print("\nWhat would you like to do?")
            print("1. �� Process documents")
            print("2. 💬 Ask a question")
            print("3. 📊 Check system status")
            print("4. 🔄 Reset database")
            print("5. 📈 View monitoring dashboard")
            print("6. 🚪 Exit")
            
            choice = input("\nEnter your choice (1-6): ").strip()
            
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
                    user_id = input("👤 Enter user ID (optional): ").strip() or None
                    print("\n🤔 Processing...")
                    response = self.query_documents(query, user_id=user_id)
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
                
                if 'monitoring' in status:
                    monitoring = status['monitoring']
                    print(f"\n📈 Monitoring Metrics:")
                    print(f"  Active Sessions: {monitoring.get('active_sessions', 0)}")
                    print(f"  Total Queries: {monitoring.get('total_queries', 0)}")
                    print(f"  Avg Response Time: {monitoring.get('avg_response_time', 0):.2f}s")
                    print(f"  Error Rate: {monitoring.get('error_rate', 0)*100:.1f}%")
            
            elif choice == "4":
                confirm = input("\n⚠️ Are you sure you want to reset the database? (y/n): ").strip().lower()
                if confirm == 'y':
                    try:
                        self.vector_db.reset_collection()
                        print("✅ Database reset successfully")
                    except Exception as e:
                        print(f"❌ Error resetting database: {e}")
            
            elif choice == "5":
                print("\n📈 Starting monitoring dashboard...")
                print("Dashboard will be available at: http://localhost:8080")
                print("Press Ctrl+C to stop the dashboard and return to main menu")
                try:
                    from monitoring.dashboard.monitoring_dashboard import MonitoringDashboard
                    dashboard = MonitoringDashboard()
                    dashboard.start()
                    while True:
                        time.sleep(1)
                except KeyboardInterrupt:
                    print("\nDashboard stopped")
                except Exception as e:
                    print(f"❌ Error starting dashboard: {e}")
            
            elif choice == "6":
                print("\n👋 Goodbye!")
                break
            
            else:
                print("❌ Invalid choice. Please enter 1-6.")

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
