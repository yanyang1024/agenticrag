"""
Agent and LLM Monitoring Module
Tracks agent interactions, LLM input/output, and conversation flow
"""

import os
import time
import json
import uuid
import sqlite3
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Union, Callable
from dataclasses import dataclass, field, asdict
from pathlib import Path
import threading
from collections import defaultdict, deque
import hashlib

from loguru import logger

@dataclass
class LLMInteraction:
    """LLM interaction tracking"""
    interaction_id: str
    session_id: str
    model_name: str
    input_prompt: str
    output_response: str
    input_tokens: int
    output_tokens: int
    total_tokens: int
    processing_time: float
    timestamp: float
    temperature: Optional[float] = None
    max_tokens: Optional[int] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AgentExecution:
    """Agent execution tracking"""
    execution_id: str
    session_id: str
    agent_name: str
    agent_role: str
    task_description: str
    input_context: str
    output_result: str = ""
    execution_time: float = 0.0
    timestamp: float = field(default_factory=time.time)
    status: str = "completed"  # completed, failed, timeout
    error_message: Optional[str] = None
    tools_used: List[str] = field(default_factory=list)
    llm_interactions: List[LLMInteraction] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ConversationFlow:
    """Conversation flow tracking"""
    flow_id: str
    session_id: str
    start_time: float
    end_time: Optional[float] = None
    total_duration: Optional[float] = None
    user_input: str = ""
    final_response: str = ""
    agent_executions: List[AgentExecution] = field(default_factory=list)
    retrieval_results: List[Dict[str, Any]] = field(default_factory=list)
    rerank_results: List[Dict[str, Any]] = field(default_factory=list)
    status: str = "active"  # active, completed, failed
    metadata: Dict[str, Any] = field(default_factory=dict)

class AgentMonitor:
    """Comprehensive agent and LLM monitoring"""
    
    def __init__(self, db_path: str = "monitoring/sessions/agent_monitoring.db"):
        self.db_path = db_path
        self.active_flows: Dict[str, ConversationFlow] = {}
        self.agent_executions: List[AgentExecution] = []
        self.llm_interactions: List[LLMInteraction] = []
        
        # Performance tracking
        self.agent_performance: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        self.model_performance: Dict[str, deque] = defaultdict(lambda: deque(maxlen=100))
        self.conversation_patterns: Dict[str, int] = defaultdict(int)
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Initialize database
        self._init_database()
        
        # Setup logging
        self._setup_logging()
    
    def _init_database(self):
        """Initialize SQLite database for agent monitoring"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_flows (
                    flow_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    start_time REAL,
                    end_time REAL,
                    total_duration REAL,
                    user_input TEXT,
                    final_response TEXT,
                    status TEXT,
                    metadata TEXT
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_executions (
                    execution_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    flow_id TEXT,
                    agent_name TEXT,
                    agent_role TEXT,
                    task_description TEXT,
                    input_context TEXT,
                    output_result TEXT,
                    execution_time REAL,
                    timestamp REAL,
                    status TEXT,
                    error_message TEXT,
                    tools_used TEXT,
                    metadata TEXT,
                    FOREIGN KEY (flow_id) REFERENCES conversation_flows (flow_id)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS llm_interactions (
                    interaction_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    execution_id TEXT,
                    model_name TEXT,
                    input_prompt TEXT,
                    output_response TEXT,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    total_tokens INTEGER,
                    processing_time REAL,
                    timestamp REAL,
                    temperature REAL,
                    max_tokens INTEGER,
                    metadata TEXT,
                    FOREIGN KEY (execution_id) REFERENCES agent_executions (execution_id)
                )
            """)
    
    def _setup_logging(self):
        """Setup agent-specific logging"""
        log_dir = "monitoring/logs"
        os.makedirs(log_dir, exist_ok=True)
        
        # Agent execution logs
        logger.add(
            f"{log_dir}/agent_executions.log",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
            rotation="10 MB",
            retention="30 days",
            filter=lambda record: "AGENT_EXEC" in record["message"]
        )
        
        # LLM interaction logs
        logger.add(
            f"{log_dir}/llm_interactions.log",
            level="INFO",
            format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level} | {message}",
            rotation="10 MB",
            retention="30 days",
            filter=lambda record: "LLM_INTERACT" in record["message"]
        )
    
    def start_conversation_flow(self, session_id: str, user_input: str) -> str:
        """Start a new conversation flow"""
        flow_id = str(uuid.uuid4())
        
        flow = ConversationFlow(
            flow_id=flow_id,
            session_id=session_id,
            start_time=time.time(),
            user_input=user_input
        )
        
        with self._lock:
            self.active_flows[flow_id] = flow
        
        logger.info(f"AGENT_EXEC | Started conversation flow {flow_id} | Input: {user_input[:100]}...")
        return flow_id
    
    def add_agent_execution(self, flow_id: str, agent_name: str, agent_role: str,
                           task_description: str, input_context: str) -> str:
        """Add agent execution to conversation flow"""
        execution_id = str(uuid.uuid4())
        
        execution = AgentExecution(
            execution_id=execution_id,
            session_id=self.active_flows[flow_id].session_id if flow_id in self.active_flows else "",
            agent_name=agent_name,
            agent_role=agent_role,
            task_description=task_description,
            input_context=input_context
        )
        
        with self._lock:
            if flow_id in self.active_flows:
                self.active_flows[flow_id].agent_executions.append(execution)
            self.agent_executions.append(execution)
        
        logger.info(f"AGENT_EXEC | {execution_id} | Started {agent_name} execution | Task: {task_description[:50]}...")
        return execution_id
    
    def complete_agent_execution(self, execution_id: str, output_result: str,
                                execution_time: float, status: str = "completed",
                                error_message: Optional[str] = None,
                                tools_used: Optional[List[str]] = None,
                                metadata: Optional[Dict[str, Any]] = None):
        """Complete agent execution"""
        with self._lock:
            for execution in self.agent_executions:
                if execution.execution_id == execution_id:
                    execution.output_result = output_result
                    execution.execution_time = execution_time
                    execution.status = status
                    execution.error_message = error_message
                    execution.tools_used = tools_used or []
                    execution.metadata.update(metadata or {})
                    break
        
        if status == "failed":
            logger.error(f"AGENT_EXEC | {execution_id} | Failed: {error_message}")
        else:
            logger.info(f"AGENT_EXEC | {execution_id} | Completed in {execution_time:.3f}s | Tools: {tools_used or []}")
    
    def log_llm_interaction(self, execution_id: str, model_name: str,
                           input_prompt: str, output_response: str,
                           input_tokens: int, output_tokens: int,
                           processing_time: float, temperature: Optional[float] = None,
                           max_tokens: Optional[int] = None,
                           metadata: Optional[Dict[str, Any]] = None) -> str:
        """Log LLM interaction"""
        interaction_id = str(uuid.uuid4())
        total_tokens = input_tokens + output_tokens
        
        interaction = LLMInteraction(
            interaction_id=interaction_id,
            session_id="",  # Will be filled from execution
            model_name=model_name,
            input_prompt=input_prompt,
            output_response=output_response,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            total_tokens=total_tokens,
            processing_time=processing_time,
            timestamp=time.time(),
            temperature=temperature,
            max_tokens=max_tokens,
            metadata=metadata or {}
        )
        
        with self._lock:
            # Find execution and update session_id
            for execution in self.agent_executions:
                if execution.execution_id == execution_id:
                    interaction.session_id = execution.session_id
                    execution.llm_interactions.append(interaction)
                    break
            
            self.llm_interactions.append(interaction)
        
        logger.info(f"LLM_INTERACT | {interaction_id} | {model_name} | Input: {input_tokens} tokens | Output: {output_tokens} tokens | Time: {processing_time:.3f}s")
        return interaction_id
    
    def complete_conversation_flow(self, flow_id: str, final_response: str,
                                  status: str = "completed",
                                  metadata: Optional[Dict[str, Any]] = None):
        """Complete conversation flow"""
        with self._lock:
            if flow_id in self.active_flows:
                flow = self.active_flows[flow_id]
                flow.end_time = time.time()
                flow.total_duration = flow.end_time - flow.start_time
                flow.final_response = final_response
                flow.status = status
                flow.metadata.update(metadata or {})
                
                # Save to database
                self._save_flow_to_db(flow)
                
                # Remove from active flows
                del self.active_flows[flow_id]
        
        logger.info(f"AGENT_EXEC | Completed conversation flow {flow_id} | Duration: {flow.total_duration:.3f}s | Status: {status}")
    
    def _save_flow_to_db(self, flow: ConversationFlow):
        """Save conversation flow to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                # Save flow
                conn.execute("""
                    INSERT OR REPLACE INTO conversation_flows 
                    (flow_id, session_id, start_time, end_time, total_duration,
                     user_input, final_response, status, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    flow.flow_id, flow.session_id, flow.start_time, flow.end_time,
                    flow.total_duration, flow.user_input, flow.final_response,
                    flow.status, json.dumps(flow.metadata)
                ))
                
                # Save agent executions
                for execution in flow.agent_executions:
                    conn.execute("""
                        INSERT OR REPLACE INTO agent_executions 
                        (execution_id, session_id, flow_id, agent_name, agent_role,
                         task_description, input_context, output_result, execution_time,
                         timestamp, status, error_message, tools_used, metadata)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """, (
                        execution.execution_id, execution.session_id, flow.flow_id,
                        execution.agent_name, execution.agent_role, execution.task_description,
                        execution.input_context, execution.output_result, execution.execution_time,
                        execution.timestamp, execution.status, execution.error_message,
                        json.dumps(execution.tools_used), json.dumps(execution.metadata)
                    ))
                    
                    # Save LLM interactions
                    for interaction in execution.llm_interactions:
                        conn.execute("""
                            INSERT OR REPLACE INTO llm_interactions 
                            (interaction_id, session_id, execution_id, model_name,
                             input_prompt, output_response, input_tokens, output_tokens,
                             total_tokens, processing_time, timestamp, temperature,
                             max_tokens, metadata)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """, (
                            interaction.interaction_id, interaction.session_id, execution.execution_id,
                            interaction.model_name, interaction.input_prompt, interaction.output_response,
                            interaction.input_tokens, interaction.output_tokens, interaction.total_tokens,
                            interaction.processing_time, interaction.timestamp, interaction.temperature,
                            interaction.max_tokens, json.dumps(interaction.metadata)
                        ))
        except Exception as e:
            logger.error(f"Failed to save conversation flow to database: {e}")
    
    def get_agent_performance_summary(self, agent_name: Optional[str] = None) -> Dict[str, Any]:
        """Get agent performance summary"""
        with self._lock:
            executions = self.agent_executions
            if agent_name:
                executions = [e for e in executions if e.agent_name == agent_name]
            
            if not executions:
                return {"total_executions": 0}
            
            total_executions = len(executions)
            successful_executions = len([e for e in executions if e.status == "completed"])
            avg_execution_time = sum([e.execution_time for e in executions]) / total_executions
            
            # Tool usage analysis
            tool_usage = defaultdict(int)
            for execution in executions:
                for tool in execution.tools_used:
                    tool_usage[tool] += 1
            
            # LLM interaction analysis
            total_llm_interactions = sum([len(e.llm_interactions) for e in executions])
            total_tokens = sum([sum([i.total_tokens for i in e.llm_interactions]) for e in executions])
            
            return {
                "agent_name": agent_name or "all_agents",
                "total_executions": total_executions,
                "successful_executions": successful_executions,
                "success_rate": successful_executions / total_executions,
                "avg_execution_time": avg_execution_time,
                "total_llm_interactions": total_llm_interactions,
                "total_tokens_used": total_tokens,
                "tool_usage": dict(tool_usage),
                "recent_executions": [
                    {
                        "execution_id": e.execution_id,
                        "timestamp": e.timestamp,
                        "execution_time": e.execution_time,
                        "status": e.status,
                        "tools_used": e.tools_used
                    } for e in executions[-10:]
                ]
            }
    
    def get_model_performance_summary(self, model_name: Optional[str] = None) -> Dict[str, Any]:
        """Get model performance summary"""
        with self._lock:
            interactions = self.llm_interactions
            if model_name:
                interactions = [i for i in interactions if i.model_name == model_name]
            
            if not interactions:
                return {"total_interactions": 0}
            
            total_interactions = len(interactions)
            total_input_tokens = sum([i.input_tokens for i in interactions])
            total_output_tokens = sum([i.output_tokens for i in interactions])
            total_processing_time = sum([i.processing_time for i in interactions])
            
            avg_processing_time = total_processing_time / total_interactions
            avg_input_tokens = total_input_tokens / total_interactions
            avg_output_tokens = total_output_tokens / total_interactions
            tokens_per_second = (total_input_tokens + total_output_tokens) / total_processing_time if total_processing_time > 0 else 0
            
            return {
                "model_name": model_name or "all_models",
                "total_interactions": total_interactions,
                "total_input_tokens": total_input_tokens,
                "total_output_tokens": total_output_tokens,
                "total_processing_time": total_processing_time,
                "avg_processing_time": avg_processing_time,
                "avg_input_tokens": avg_input_tokens,
                "avg_output_tokens": avg_output_tokens,
                "tokens_per_second": tokens_per_second,
                "recent_interactions": [
                    {
                        "interaction_id": i.interaction_id,
                        "timestamp": i.timestamp,
                        "processing_time": i.processing_time,
                        "input_tokens": i.input_tokens,
                        "output_tokens": i.output_tokens,
                        "temperature": i.temperature
                    } for i in interactions[-10:]
                ]
            }
    
    def get_conversation_flow_summary(self) -> Dict[str, Any]:
        """Get conversation flow summary"""
        with self._lock:
            active_flows = len(self.active_flows)
            completed_flows = len([f for f in self.active_flows.values() if f.status == "completed"])
            
            # Analyze conversation patterns
            flow_durations = [f.total_duration for f in self.active_flows.values() if f.total_duration]
            avg_flow_duration = sum(flow_durations) / len(flow_durations) if flow_durations else 0
            
            # Agent usage patterns
            agent_usage = defaultdict(int)
            for flow in self.active_flows.values():
                for execution in flow.agent_executions:
                    agent_usage[execution.agent_name] += 1
            
            return {
                "active_flows": active_flows,
                "completed_flows": completed_flows,
                "avg_flow_duration": avg_flow_duration,
                "agent_usage": dict(agent_usage),
                "recent_flows": [
                    {
                        "flow_id": f.flow_id,
                        "session_id": f.session_id,
                        "start_time": f.start_time,
                        "duration": f.total_duration,
                        "status": f.status,
                        "agent_count": len(f.agent_executions)
                    } for f in list(self.active_flows.values())[-10:]
                ]
            }
    
    def analyze_conversation_patterns(self) -> Dict[str, Any]:
        """Analyze conversation patterns and user behavior"""
        with self._lock:
            # Analyze input patterns
            input_lengths = [len(f.user_input) for f in self.active_flows.values()]
            avg_input_length = sum(input_lengths) / len(input_lengths) if input_lengths else 0
            
            # Analyze response patterns
            response_lengths = [len(f.final_response) for f in self.active_flows.values() if f.final_response]
            avg_response_length = sum(response_lengths) / len(response_lengths) if response_lengths else 0
            
            # Analyze agent collaboration patterns
            collaboration_patterns = defaultdict(int)
            for flow in self.active_flows.values():
                agent_sequence = [e.agent_name for e in flow.agent_executions]
                if len(agent_sequence) > 1:
                    pattern = " -> ".join(agent_sequence)
                    collaboration_patterns[pattern] += 1
            
            return {
                "avg_input_length": avg_input_length,
                "avg_response_length": avg_response_length,
                "collaboration_patterns": dict(collaboration_patterns),
                "total_flows_analyzed": len(self.active_flows)
            }
    
    def export_agent_metrics(self, output_path: str):
        """Export agent metrics to JSON file"""
        with self._lock:
            data = {
                "conversation_flows": [asdict(flow) for flow in self.active_flows.values()],
                "agent_executions": [asdict(execution) for execution in self.agent_executions],
                "llm_interactions": [asdict(interaction) for interaction in self.llm_interactions],
                "performance_summaries": {
                    "agents": self.get_agent_performance_summary(),
                    "models": self.get_model_performance_summary(),
                    "conversation_flows": self.get_conversation_flow_summary(),
                    "conversation_patterns": self.analyze_conversation_patterns()
                },
                "export_timestamp": time.time()
            }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Exported agent metrics to {output_path}")

# Global agent monitor instance
agent_monitor = AgentMonitor()
