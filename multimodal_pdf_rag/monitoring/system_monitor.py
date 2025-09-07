import sqlite3
"""
System Monitoring Module
Comprehensive monitoring for the entire RAG pipeline
"""

import os
import json
import time
import uuid
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field, asdict
from pathlib import Path
import threading
from collections import defaultdict, deque
import sqlite3
from contextlib import contextmanager

from loguru import logger
import numpy as np

@dataclass
class ProcessingStep:
    """Individual processing step in the pipeline"""
    step_name: str
    start_time: float
    end_time: Optional[float] = None
    duration: Optional[float] = None
    status: str = "running"  # running, completed, failed
    input_size: Optional[int] = None
    output_size: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)
    error_message: Optional[str] = None

@dataclass
class QuerySession:
    """Complete query session tracking"""
    session_id: str
    user_id: Optional[str] = None
    query: str = ""
    query_type: str = "text"  # text, multimodal
    start_time: float = field(default_factory=time.time)
    end_time: Optional[float] = None
    total_duration: Optional[float] = None
    status: str = "active"  # active, completed, failed
    steps: List[ProcessingStep] = field(default_factory=list)
    input_tokens: int = 0
    output_tokens: int = 0
    cost_estimate: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AgentInteraction:
    """Agent interaction tracking"""
    interaction_id: str
    session_id: str
    agent_name: str
    agent_role: str
    input_prompt: str
    output_response: str
    input_tokens: int
    output_tokens: int
    processing_time: float
    timestamp: float = field(default_factory=time.time)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class RetrievalMetrics:
    """Vector retrieval metrics"""
    query_embedding_time: float
    search_time: float
    results_count: int
    similarity_scores: List[float]
    rerank_time: Optional[float] = None
    rerank_scores: Optional[List[float]] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class SystemMetrics:
    """System performance metrics"""
    timestamp: float = field(default_factory=time.time)
    cpu_usage: float = 0.0
    memory_usage: float = 0.0
    gpu_usage: Optional[float] = None
    active_sessions: int = 0
    total_queries: int = 0
    avg_response_time: float = 0.0
    error_rate: float = 0.0
    metadata: Dict[str, Any] = field(default_factory=dict)

class SystemMonitor:
    """Comprehensive system monitoring"""
    
    def __init__(self, db_path: str = "monitoring/sessions/monitoring.db"):
        self.db_path = db_path
        self.sessions: Dict[str, QuerySession] = {}
        self.agent_interactions: List[AgentInteraction] = []
        self.system_metrics: deque = deque(maxlen=1000)
        self.retrieval_metrics: List[RetrievalMetrics] = []
        
        # Performance tracking
        self.response_times: deque = deque(maxlen=100)
        self.error_counts: Dict[str, int] = defaultdict(int)
        self.token_usage: Dict[str, int] = defaultdict(int)
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Initialize database
        self._init_database()
        
        # Setup logging
        self._setup_logging()
    
    def _init_database(self):
        """Initialize SQLite database for persistent storage"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS query_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    query TEXT,
                    query_type TEXT,
                    start_time REAL,
                    end_time REAL,
                    total_duration REAL,
                    status TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    cost_estimate REAL,
                    metadata TEXT
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS processing_steps (
                    step_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    step_name TEXT,
                    start_time REAL,
                    end_time REAL,
                    duration REAL,
                    status TEXT,
                    input_size INTEGER,
                    output_size INTEGER,
                    metadata TEXT,
                    error_message TEXT,
                    FOREIGN KEY (session_id) REFERENCES query_sessions (session_id)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_interactions (
                    interaction_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    agent_name TEXT,
                    agent_role TEXT,
                    input_prompt TEXT,
                    output_response TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    processing_time REAL,
                    timestamp REAL,
                    metadata TEXT,
                    FOREIGN KEY (session_id) REFERENCES query_sessions (session_id)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS retrieval_metrics (
                    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    session_id TEXT,
                    query_embedding_time REAL,
                    search_time REAL,
                    results_count INTEGER,
                    similarity_scores TEXT,
                    rerank_time REAL,
                    rerank_scores TEXT,
                    metadata TEXT,
                    FOREIGN KEY (session_id) REFERENCES query_sessions (session_id)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS system_metrics (
                    metric_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp REAL,
                    cpu_usage REAL,
                    memory_usage REAL,
                    gpu_usage REAL,
                    active_sessions INTEGER,
                    total_queries INTEGER,
                    avg_response_time REAL,
                    error_rate REAL,
                    metadata TEXT
                )
            """)
    
    def _setup_logging(self):
        """Setup detailed logging"""
        log_dir = "monitoring/logs"
        os.makedirs(log_dir, exist_ok=True)
        
        # Session logs
        logger.add(
            f"{log_dir}/sessions.log",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
            rotation="10 MB",
            retention="30 days",
            filter=lambda record: "SESSION" in record["message"]
        )
        
        # Agent logs
        logger.add(
            f"{log_dir}/agents.log",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
            rotation="10 MB",
            retention="30 days",
            filter=lambda record: "AGENT" in record["message"]
        )
        
        # Performance logs
        logger.add(
            f"{log_dir}/performance.log",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
            rotation="10 MB",
            retention="30 days",
            filter=lambda record: "PERF" in record["message"]
        )
        
        # Error logs
        logger.add(
            f"{log_dir}/errors.log",
            level="ERROR",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
            rotation="10 MB",
            retention="30 days"
        )
    
    def start_session(self, query: str, user_id: Optional[str] = None, 
                     query_type: str = "text") -> str:
        """Start a new query session"""
        session_id = str(uuid.uuid4())
        
        session = QuerySession(
            session_id=session_id,
            user_id=user_id,
            query=query,
            query_type=query_type,
            start_time=time.time()
        )
        
        with self._lock:
            self.sessions[session_id] = session
        
        logger.info(f"SESSION | Started session {session_id} | Query: {query[:100]}...")
        return session_id
    
    def add_processing_step(self, session_id: str, step_name: str, 
                           input_size: Optional[int] = None) -> str:
        """Add a processing step to a session"""
        step = ProcessingStep(
            step_name=step_name,
            start_time=time.time(),
            input_size=input_size
        )
        
        with self._lock:
            if session_id in self.sessions:
                self.sessions[session_id].steps.append(step)
        
        logger.info(f"SESSION | {session_id} | Started step: {step_name}")
        return step.step_name
    
    def complete_processing_step(self, session_id: str, step_name: str, 
                                output_size: Optional[int] = None,
                                metadata: Optional[Dict[str, Any]] = None,
                                error_message: Optional[str] = None):
        """Complete a processing step"""
        with self._lock:
            if session_id in self.sessions:
                session = self.sessions[session_id]
                for step in session.steps:
                    if step.step_name == step_name and step.status == "running":
                        step.end_time = time.time()
                        step.duration = step.end_time - step.start_time
                        step.status = "failed" if error_message else "completed"
                        step.output_size = output_size
                        step.metadata.update(metadata or {})
                        step.error_message = error_message
                        
                        if error_message:
                            logger.error(f"SESSION | {session_id} | Step {step_name} failed: {error_message}")
                        else:
                            logger.info(f"SESSION | {session_id} | Completed step: {step_name} | Duration: {step.duration:.3f}s")
                        break
    
    def log_agent_interaction(self, session_id: str, agent_name: str, 
                            agent_role: str, input_prompt: str, 
                            output_response: str, input_tokens: int, 
                            output_tokens: int, processing_time: float,
                            metadata: Optional[Dict[str, Any]] = None):
        """Log agent interaction"""
        interaction = AgentInteraction(
            interaction_id=str(uuid.uuid4()),
            session_id=session_id,
            agent_name=agent_name,
            agent_role=agent_role,
            input_prompt=input_prompt,
            output_response=output_response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            processing_time=processing_time,
            metadata=metadata or {}
        )
        
        with self._lock:
            self.agent_interactions.append(interaction)
            
            # Update session token counts
            if session_id in self.sessions:
                self.sessions[session_id].input_tokens += input_tokens
                self.sessions[session_id].output_tokens += output_tokens
        
        logger.info(f"AGENT | {session_id} | {agent_name} | Input: {input_tokens} tokens | Output: {output_tokens} tokens | Time: {processing_time:.3f}s")
    
    def log_retrieval_metrics(self, session_id: str, query_embedding_time: float,
                            search_time: float, results_count: int,
                            similarity_scores: List[float],
                            rerank_time: Optional[float] = None,
                            rerank_scores: Optional[List[float]] = None,
                            metadata: Optional[Dict[str, Any]] = None):
        """Log vector retrieval metrics"""
        metrics = RetrievalMetrics(
            query_embedding_time=query_embedding_time,
            search_time=search_time,
            results_count=results_count,
            similarity_scores=similarity_scores,
            rerank_time=rerank_time,
            rerank_scores=rerank_scores,
            metadata=metadata or {}
        )
        
        with self._lock:
            self.retrieval_metrics.append(metrics)
        
        logger.info(f"PERF | {session_id} | Retrieval | Embedding: {query_embedding_time:.3f}s | Search: {search_time:.3f}s | Results: {results_count}")
    
    def complete_session(self, session_id: str, status: str = "completed",
                        metadata: Optional[Dict[str, Any]] = None):
        """Complete a query session"""
        with self._lock:
            if session_id in self.sessions:
                session = self.sessions[session_id]
                session.end_time = time.time()
                session.total_duration = session.end_time - session.start_time
                session.status = status
                session.metadata.update(metadata or {})
                
                # Update performance metrics
                self.response_times.append(session.total_duration)
                if status == "failed":
                    self.error_counts["total"] += 1
                
                # Save to database
                self._save_session_to_db(session)
                
                logger.info(f"SESSION | {session_id} | Completed | Duration: {session.total_duration:.3f}s | Status: {status}")
    
    def _save_session_to_db(self, session: QuerySession):
        """Save session to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Save session
                conn.execute("""
                    INSERT OR REPLACE INTO query_sessions 
                    (session_id, user_id, query, query_type, start_time, end_time, 
                     total_duration, status, input_tokens, output_tokens, cost_estimate, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    session.session_id, session.user_id, session.query, session.query_type,
                    session.start_time, session.end_time, session.total_duration, session.status,
                    session.input_tokens, session.output_tokens, session.cost_estimate,
                    json.dumps(session.metadata)
                ))
                
                # Save processing steps
                for step in session.steps:
                    conn.execute("""
                        INSERT INTO processing_steps 
                        (session_id, step_name, start_time, end_time, duration, status,
                         input_size, output_size, metadata, error_message)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        session.session_id, step.step_name, step.start_time, step.end_time,
                        step.duration, step.status, step.input_size, step.output_size,
                        json.dumps(step.metadata), step.error_message
                    ))
        except Exception as e:
            logger.error(f"Failed to save session to database: {e}")
    
    def get_session_metrics(self, session_id: str) -> Optional[Dict[str, Any]]:
        """Get metrics for a specific session"""
        with self._lock:
            if session_id in self.sessions:
                session = self.sessions[session_id]
                return {
                    "session_id": session.session_id,
                    "query": session.query,
                    "duration": session.total_duration,
                    "status": session.status,
                    "input_tokens": session.input_tokens,
                    "output_tokens": session.output_tokens,
                    "steps": [asdict(step) for step in session.steps],
                    "metadata": session.metadata
                }
        return None
    
    def get_system_metrics(self) -> Dict[str, Any]:
        """Get current system metrics"""
        with self._lock:
            active_sessions = len([s for s in self.sessions.values() if s.status == "active"])
            total_queries = len(self.sessions)
            avg_response_time = np.mean(self.response_times) if self.response_times else 0.0
            error_rate = self.error_counts.get("total", 0) / max(total_queries, 1)
            
            return {
                "active_sessions": active_sessions,
                "total_queries": total_queries,
                "avg_response_time": avg_response_time,
                "error_rate": error_rate,
                "total_tokens_input": sum(self.token_usage.values()),
                "recent_response_times": list(self.response_times)[-10:],
                "error_counts": dict(self.error_counts)
            }
    
    def get_agent_performance(self, agent_name: Optional[str] = None) -> Dict[str, Any]:
        """Get agent performance metrics"""
        with self._lock:
            interactions = self.agent_interactions
            if agent_name:
                interactions = [i for i in interactions if i.agent_name == agent_name]
            
            if not interactions:
                return {"total_interactions": 0}
            
            total_interactions = len(interactions)
            avg_processing_time = np.mean([i.processing_time for i in interactions])
            total_input_tokens = sum([i.input_tokens for i in interactions])
            total_output_tokens = sum([i.output_tokens for i in interactions])
            
            return {
                "total_interactions": total_interactions,
                "avg_processing_time": avg_processing_time,
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "avg_input_tokens": total_input_tokens / total_interactions,
                "avg_output_tokens": total_output_tokens / total_interactions
            }
    
    @contextmanager
    def monitor_step(self, session_id: str, step_name: str, input_size: Optional[int] = None):
        """Context manager for monitoring processing steps"""
        self.add_processing_step(session_id, step_name, input_size)
        start_time = time.time()
        error_message = None
        
        try:
            yield
        except Exception as e:
            error_message = str(e)
            raise
        finally:
            output_size = None
            if hasattr(self, '_current_output_size'):
                output_size = self._current_output_size
            self.complete_processing_step(session_id, step_name, output_size, error_message=error_message)
    
    def export_metrics(self, output_path: str):
        """Export all metrics to JSON file"""
        with self._lock:
            data = {
                "sessions": [asdict(session) for session in self.sessions.values()],
                "agent_interactions": [asdict(interaction) for interaction in self.agent_interactions],
                "system_metrics": self.get_system_metrics(),
                "export_timestamp": time.time()
            }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Exported metrics to {output_path}")

# Global monitor instance
monitor = SystemMonitor()
