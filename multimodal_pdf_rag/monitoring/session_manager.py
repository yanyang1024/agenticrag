import sqlite3
"""
Session Management Module
Handles user sessions, conversation history, and state management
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

from loguru import logger

@dataclass
class ConversationTurn:
    """Single turn in a conversation"""
    turn_id: str
    timestamp: float
    user_input: str
    system_response: str
    processing_time: float
    input_tokens: int
    output_tokens: int
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class UserSession:
    """User session with conversation history"""
    session_id: str
    user_id: Optional[str]
    created_at: float
    last_activity: float
    conversation_history: List[ConversationTurn] = field(default_factory=list)
    context: Dict[str, Any] = field(default_factory=dict)
    preferences: Dict[str, Any] = field(default_factory=dict)
    status: str = "active"  # active, paused, ended
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class AgentState:
    """Agent state tracking"""
    agent_name: str
    current_task: Optional[str] = None
    task_history: List[Dict[str, Any]] = field(default_factory=list)
    memory: Dict[str, Any] = field(default_factory=dict)
    performance_metrics: Dict[str, Any] = field(default_factory=dict)
    last_activity: float = field(default_factory=time.time)

class SessionManager:
    """Manages user sessions and conversation state"""
    
    def __init__(self, db_path: str = "monitoring/sessions/sessions.db"):
        self.db_path = db_path
        self.active_sessions: Dict[str, UserSession] = {}
        self.agent_states: Dict[str, AgentState] = {}
        self.user_preferences: Dict[str, Dict[str, Any]] = {}
        
        # Thread safety
        self._lock = threading.Lock()
        
        # Session configuration
        self.max_conversation_history = 50
        self.session_timeout = 3600  # 1 hour
        self.max_sessions_per_user = 10
        
        # Initialize database
        self._init_database()
        
        # Start cleanup thread
        self._start_cleanup_thread()
    
    def _init_database(self):
        """Initialize SQLite database for session storage"""
        os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        
        with sqlite3.connect(self.db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS user_sessions (
                    session_id TEXT PRIMARY KEY,
                    user_id TEXT,
                    created_at REAL,
                    last_activity REAL,
                    context TEXT,
                    preferences TEXT,
                    status TEXT,
                    metadata TEXT
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS conversation_turns (
                    turn_id TEXT PRIMARY KEY,
                    session_id TEXT,
                    timestamp REAL,
                    user_input TEXT,
                    system_response TEXT,
                    processing_time REAL,
                    input_tokens INTEGER,
                    output_tokens INTEGER,
                    metadata TEXT,
                    FOREIGN KEY (session_id) REFERENCES user_sessions (session_id)
                )
            """)
            
            conn.execute("""
                CREATE TABLE IF NOT EXISTS agent_states (
                    agent_name TEXT PRIMARY KEY,
                    current_task TEXT,
                    task_history TEXT,
                    memory TEXT,
                    performance_metrics TEXT,
                    last_activity REAL
                )
            """)
    
    def _start_cleanup_thread(self):
        """Start background thread for session cleanup"""
        def cleanup_worker():
            while True:
                try:
                    time.sleep(300)  # Run every 5 minutes
                    self._cleanup_expired_sessions()
                except Exception as e:
                    logger.error(f"Session cleanup error: {e}")
        
        cleanup_thread = threading.Thread(target=cleanup_worker, daemon=True)
        cleanup_thread.start()
    
    def _cleanup_expired_sessions(self):
        """Clean up expired sessions"""
        current_time = time.time()
        expired_sessions = []
        
        with self._lock:
            for session_id, session in self.active_sessions.items():
                if current_time - session.last_activity > self.session_timeout:
                    expired_sessions.append(session_id)
        
        for session_id in expired_sessions:
            self.end_session(session_id, "timeout")
            logger.info(f"Cleaned up expired session: {session_id}")
    
    def create_session(self, user_id: Optional[str] = None, 
                      preferences: Optional[Dict[str, Any]] = None) -> str:
        """Create a new user session"""
        session_id = str(uuid.uuid4())
        current_time = time.time()
        
        # Check user session limit
        if user_id:
            user_sessions = [s for s in self.active_sessions.values() if s.user_id == user_id]
            if len(user_sessions) >= self.max_sessions_per_user:
                # End oldest session
                oldest_session = min(user_sessions, key=lambda s: s.created_at)
                self.end_session(oldest_session.session_id, "limit_reached")
        
        session = UserSession(
            session_id=session_id,
            user_id=user_id,
            created_at=current_time,
            last_activity=current_time,
            preferences=preferences or {}
        )
        
        with self._lock:
            self.active_sessions[session_id] = session
        
        # Save to database
        self._save_session_to_db(session)
        
        logger.info(f"Created new session: {session_id} for user: {user_id}")
        return session_id
    
    def get_session(self, session_id: str) -> Optional[UserSession]:
        """Get session by ID"""
        with self._lock:
            return self.active_sessions.get(session_id)
    
    def update_session_activity(self, session_id: str):
        """Update session last activity time"""
        with self._lock:
            if session_id in self.active_sessions:
                self.active_sessions[session_id].last_activity = time.time()
    
    def add_conversation_turn(self, session_id: str, user_input: str, 
                            system_response: str, processing_time: float,
                            input_tokens: int, output_tokens: int,
                            metadata: Optional[Dict[str, Any]] = None) -> str:
        """Add a conversation turn to session"""
        turn_id = str(uuid.uuid4())
        current_time = time.time()
        
        turn = ConversationTurn(
            turn_id=turn_id,
            timestamp=current_time,
            user_input=user_input,
            system_response=system_response,
            processing_time=processing_time,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            metadata=metadata or {}
        )
        
        with self._lock:
            if session_id in self.active_sessions:
                session = self.active_sessions[session_id]
                session.conversation_history.append(turn)
                session.last_activity = current_time
                
                # Limit conversation history
                if len(session.conversation_history) > self.max_conversation_history:
                    session.conversation_history = session.conversation_history[-self.max_conversation_history:]
        
        # Save to database
        self._save_turn_to_db(turn, session_id)
        
        logger.info(f"Added conversation turn to session {session_id}")
        return turn_id
    
    def get_conversation_history(self, session_id: str, 
                               limit: Optional[int] = None) -> List[ConversationTurn]:
        """Get conversation history for session"""
        with self._lock:
            if session_id in self.active_sessions:
                history = self.active_sessions[session_id].conversation_history
                if limit:
                    return history[-limit:]
                return history
        return []
    
    def get_session_context(self, session_id: str) -> Dict[str, Any]:
        """Get session context"""
        with self._lock:
            if session_id in self.active_sessions:
                return self.active_sessions[session_id].context
        return {}
    
    def update_session_context(self, session_id: str, context_updates: Dict[str, Any]):
        """Update session context"""
        with self._lock:
            if session_id in self.active_sessions:
                session = self.active_sessions[session_id]
                session.context.update(context_updates)
                session.last_activity = time.time()
        
        logger.info(f"Updated context for session {session_id}")
    
    def get_user_preferences(self, user_id: str) -> Dict[str, Any]:
        """Get user preferences"""
        with self._lock:
            return self.user_preferences.get(user_id, {})
    
    def update_user_preferences(self, user_id: str, preferences: Dict[str, Any]):
        """Update user preferences"""
        with self._lock:
            if user_id not in self.user_preferences:
                self.user_preferences[user_id] = {}
            self.user_preferences[user_id].update(preferences)
        
        logger.info(f"Updated preferences for user {user_id}")
    
    def end_session(self, session_id: str, reason: str = "user_request"):
        """End a session"""
        with self._lock:
            if session_id in self.active_sessions:
                session = self.active_sessions[session_id]
                session.status = "ended"
                session.metadata["end_reason"] = reason
                session.metadata["end_time"] = time.time()
                
                # Save final state
                self._save_session_to_db(session)
                
                # Remove from active sessions
                del self.active_sessions[session_id]
        
        logger.info(f"Ended session {session_id}, reason: {reason}")
    
    def get_active_sessions(self) -> List[UserSession]:
        """Get all active sessions"""
        with self._lock:
            return list(self.active_sessions.values())
    
    def get_session_statistics(self) -> Dict[str, Any]:
        """Get session statistics"""
        with self._lock:
            active_count = len(self.active_sessions)
            total_turns = sum(len(s.conversation_history) for s in self.active_sessions.values())
            avg_turns_per_session = total_turns / max(active_count, 1)
            
            return {
                "active_sessions": active_count,
                "total_conversation_turns": total_turns,
                "avg_turns_per_session": avg_turns_per_session,
                "session_timeout": self.session_timeout,
                "max_conversation_history": self.max_conversation_history
            }
    
    def _save_session_to_db(self, session: UserSession):
        """Save session to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT OR REPLACE INTO user_sessions 
                    (session_id, user_id, created_at, last_activity, context, 
                     preferences, status, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    session.session_id, session.user_id, session.created_at,
                    session.last_activity, json.dumps(session.context),
                    json.dumps(session.preferences), session.status,
                    json.dumps(session.metadata)
                ))
        except Exception as e:
            logger.error(f"Failed to save session to database: {e}")
    
    def _save_turn_to_db(self, turn: ConversationTurn, session_id: str):
        """Save conversation turn to database"""
        try:
            with sqlite3.connect(self.db_path) as conn:
                conn.execute("""
                    INSERT INTO conversation_turns 
                    (turn_id, session_id, timestamp, user_input, system_response,
                     processing_time, input_tokens, output_tokens, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """, (
                    turn.turn_id, session_id, turn.timestamp, turn.user_input,
                    turn.system_response, turn.processing_time, turn.input_tokens,
                    turn.output_tokens, json.dumps(turn.metadata)
                ))
        except Exception as e:
            logger.error(f"Failed to save conversation turn to database: {e}")

class AgentStateManager:
    """Manages agent states and memory"""
    
    def __init__(self, session_manager: SessionManager):
        self.session_manager = session_manager
        self.agent_states: Dict[str, AgentState] = {}
        self._lock = threading.Lock()
    
    def get_agent_state(self, agent_name: str) -> AgentState:
        """Get or create agent state"""
        with self._lock:
            if agent_name not in self.agent_states:
                self.agent_states[agent_name] = AgentState(agent_name=agent_name)
            return self.agent_states[agent_name]
    
    def update_agent_task(self, agent_name: str, task: str, metadata: Optional[Dict[str, Any]] = None):
        """Update agent current task"""
        with self._lock:
            state = self.get_agent_state(agent_name)
            state.current_task = task
            state.last_activity = time.time()
            
            # Add to task history
            task_record = {
                "task": task,
                "timestamp": time.time(),
                "metadata": metadata or {}
            }
            state.task_history.append(task_record)
            
            # Limit task history
            if len(state.task_history) > 100:
                state.task_history = state.task_history[-100:]
    
    def update_agent_memory(self, agent_name: str, key: str, value: Any):
        """Update agent memory"""
        with self._lock:
            state = self.get_agent_state(agent_name)
            state.memory[key] = value
            state.last_activity = time.time()
    
    def get_agent_memory(self, agent_name: str, key: str) -> Any:
        """Get agent memory value"""
        with self._lock:
            state = self.get_agent_state(agent_name)
            return state.memory.get(key)
    
    def update_agent_performance(self, agent_name: str, metrics: Dict[str, Any]):
        """Update agent performance metrics"""
        with self._lock:
            state = self.get_agent_state(agent_name)
            state.performance_metrics.update(metrics)
            state.last_activity = time.time()
    
    def get_agent_performance(self, agent_name: str) -> Dict[str, Any]:
        """Get agent performance metrics"""
        with self._lock:
            state = self.get_agent_state(agent_name)
            return state.performance_metrics.copy()
    
    def get_all_agent_states(self) -> Dict[str, AgentState]:
        """Get all agent states"""
        with self._lock:
            return {name: state for name, state in self.agent_states.items()}

# Global instances
session_manager = SessionManager()
agent_state_manager = AgentStateManager(session_manager)
