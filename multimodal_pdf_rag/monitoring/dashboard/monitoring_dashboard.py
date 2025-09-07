"""
Monitoring Dashboard
Web-based dashboard for real-time system monitoring
"""

import os
import json
import time
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional
from pathlib import Path
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
import urllib.parse

from loguru import logger

# Import monitoring modules
import sys
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from system_monitor import monitor
from session_manager import session_manager
from performance_monitor import performance_monitor
from agent_monitor import agent_monitor

class MonitoringDashboard:
    """Web-based monitoring dashboard"""
    
    def __init__(self, host: str = "localhost", port: int = 8080):
        self.host = host
        self.port = port
        self.server = None
        self.is_running = False
        
        # Start performance monitoring
        performance_monitor.start_monitoring()
        
        logger.info(f"Monitoring dashboard initialized on {host}:{port}")
    
    def start(self):
        """Start the monitoring dashboard server"""
        if self.is_running:
            return
        
        self.server = HTTPServer((self.host, self.port), DashboardHandler)
        self.is_running = True
        
        # Start server in a separate thread
        server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        server_thread.start()
        
        logger.info(f"Monitoring dashboard started at http://{self.host}:{self.port}")
    
    def stop(self):
        """Stop the monitoring dashboard server"""
        if self.server and self.is_running:
            self.server.shutdown()
            self.is_running = False
            performance_monitor.stop_monitoring()
            logger.info("Monitoring dashboard stopped")

class DashboardHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the dashboard"""
    
    def do_GET(self):
        """Handle GET requests"""
        try:
            parsed_path = urllib.parse.urlparse(self.path)
            path = parsed_path.path
            
            if path == "/" or path == "/dashboard":
                self._serve_dashboard()
            elif path == "/api/system":
                self._serve_system_metrics()
            elif path == "/api/sessions":
                self._serve_session_metrics()
            elif path == "/api/performance":
                self._serve_performance_metrics()
            elif path == "/api/agents":
                self._serve_agent_metrics()
            elif path == "/api/alerts":
                self._serve_alerts()
            elif path.startswith("/api/session/"):
                session_id = path.split("/")[-1]
                self._serve_session_details(session_id)
            else:
                self._serve_404()
        
        except Exception as e:
            logger.error(f"Dashboard request error: {e}")
            self._serve_500()
    
    def _serve_dashboard(self):
        """Serve the main dashboard HTML"""
        html_content = self._generate_dashboard_html()
        self._send_response(200, "text/html", html_content)
    
    def _serve_system_metrics(self):
        """Serve system metrics API"""
        metrics = monitor.get_system_metrics()
        self._send_json_response(200, metrics)
    
    def _serve_session_metrics(self):
        """Serve session metrics API"""
        stats = session_manager.get_session_statistics()
        active_sessions = session_manager.get_active_sessions()
        
        response = {
            "statistics": stats,
            "active_sessions": [
                {
                    "session_id": s.session_id,
                    "user_id": s.user_id,
                    "created_at": s.created_at,
                    "last_activity": s.last_activity,
                    "conversation_turns": len(s.conversation_history),
                    "status": s.status
                } for s in active_sessions
            ]
        }
        self._send_json_response(200, response)
    
    def _serve_performance_metrics(self):
        """Serve performance metrics API"""
        system_summary = performance_monitor.get_system_summary()
        alerts = performance_monitor.get_performance_alerts()
        
        response = {
            "system_summary": system_summary,
            "alerts": alerts,
            "timestamp": time.time()
        }
        self._send_json_response(200, response)
    
    def _serve_agent_metrics(self):
        """Serve agent metrics API"""
        agent_summary = agent_monitor.get_agent_performance_summary()
        model_summary = agent_monitor.get_model_performance_summary()
        flow_summary = agent_monitor.get_conversation_flow_summary()
        patterns = agent_monitor.analyze_conversation_patterns()
        
        response = {
            "agent_performance": agent_summary,
            "model_performance": model_summary,
            "conversation_flows": flow_summary,
            "conversation_patterns": patterns
        }
        self._send_json_response(200, response)
    
    def _serve_alerts(self):
        """Serve system alerts"""
        alerts = performance_monitor.get_performance_alerts()
        self._send_json_response(200, {"alerts": alerts})
    
    def _serve_session_details(self, session_id: str):
        """Serve detailed session information"""
        session = session_manager.get_session(session_id)
        if not session:
            self._serve_404()
            return
        
        history = session_manager.get_conversation_history(session_id)
        context = session_manager.get_session_context(session_id)
        
        response = {
            "session": {
                "session_id": session.session_id,
                "user_id": session.user_id,
                "created_at": session.created_at,
                "last_activity": session.last_activity,
                "status": session.status,
                "preferences": session.preferences,
                "context": context,
                "metadata": session.metadata
            },
            "conversation_history": [
                {
                    "turn_id": turn.turn_id,
                    "timestamp": turn.timestamp,
                    "user_input": turn.user_input,
                    "system_response": turn.system_response,
                    "processing_time": turn.processing_time,
                    "input_tokens": turn.input_tokens,
                    "output_tokens": turn.output_tokens,
                    "metadata": turn.metadata
                } for turn in history
            ]
        }
        self._send_json_response(200, response)
    
    def _serve_404(self):
        """Serve 404 error page"""
        html_content = """
        <!DOCTYPE html>
        <html>
        <head><title>404 - Not Found</title></head>
        <body>
            <h1>404 - Page Not Found</h1>
            <p>The requested page could not be found.</p>
            <a href="/">Return to Dashboard</a>
        </body>
        </html>
        """
        self._send_response(404, "text/html", html_content)
    
    def _serve_500(self):
        """Serve 500 error page"""
        html_content = """
        <!DOCTYPE html>
        <html>
        <head><title>500 - Internal Server Error</title></head>
        <body>
            <h1>500 - Internal Server Error</h1>
            <p>An internal server error occurred.</p>
            <a href="/">Return to Dashboard</a>
        </body>
        </html>
        """
        self._send_response(500, "text/html", html_content)
    
    def _send_response(self, status_code: int, content_type: str, content: str):
        """Send HTTP response"""
        self.send_response(status_code)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(content.encode('utf-8'))))
        self.end_headers()
        self.wfile.write(content.encode('utf-8'))
    
    def _send_json_response(self, status_code: int, data: Dict[str, Any]):
        """Send JSON response"""
        json_content = json.dumps(data, indent=2, default=str)
        self._send_response(status_code, "application/json", json_content)
    
    def _generate_dashboard_html(self) -> str:
        """Generate the main dashboard HTML"""
        return """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Local Multimodal PDF RAG - Monitoring Dashboard</title>
    <style>
        * { margin: 0; padding: 0; box-sizing: border-box; }
        body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #f5f5f5; }
        .header { background: #2c3e50; color: white; padding: 1rem; text-align: center; }
        .container { max-width: 1200px; margin: 0 auto; padding: 1rem; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(300px, 1fr)); gap: 1rem; margin-bottom: 2rem; }
        .card { background: white; border-radius: 8px; padding: 1.5rem; box-shadow: 0 2px 4px rgba(0,0,0,0.1); }
        .card h3 { color: #2c3e50; margin-bottom: 1rem; border-bottom: 2px solid #3498db; padding-bottom: 0.5rem; }
        .metric { display: flex; justify-content: space-between; margin: 0.5rem 0; }
        .metric-value { font-weight: bold; color: #27ae60; }
        .alert { background: #e74c3c; color: white; padding: 0.5rem; border-radius: 4px; margin: 0.5rem 0; }
        .warning { background: #f39c12; color: white; padding: 0.5rem; border-radius: 4px; margin: 0.5rem 0; }
        .success { background: #27ae60; color: white; padding: 0.5rem; border-radius: 4px; margin: 0.5rem 0; }
        .refresh-btn { background: #3498db; color: white; border: none; padding: 0.5rem 1rem; border-radius: 4px; cursor: pointer; margin: 1rem 0; }
        .refresh-btn:hover { background: #2980b9; }
        .status-indicator { display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 0.5rem; }
        .status-active { background: #27ae60; }
        .status-inactive { background: #95a5a6; }
        .status-error { background: #e74c3c; }
        table { width: 100%; border-collapse: collapse; margin-top: 1rem; }
        th, td { padding: 0.5rem; text-align: left; border-bottom: 1px solid #ddd; }
        th { background: #f8f9fa; font-weight: bold; }
        .loading { text-align: center; color: #7f8c8d; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🤖 Local Multimodal PDF RAG - Monitoring Dashboard</h1>
        <p>Real-time system monitoring and performance metrics</p>
    </div>
    
    <div class="container">
        <button class="refresh-btn" onclick="refreshAll()">🔄 Refresh All</button>
        
        <div class="grid">
            <!-- System Overview -->
            <div class="card">
                <h3>📊 System Overview</h3>
                <div id="system-overview" class="loading">Loading...</div>
            </div>
            
            <!-- Performance Metrics -->
            <div class="card">
                <h3>⚡ Performance Metrics</h3>
                <div id="performance-metrics" class="loading">Loading...</div>
            </div>
            
            <!-- Session Statistics -->
            <div class="card">
                <h3>👥 Session Statistics</h3>
                <div id="session-stats" class="loading">Loading...</div>
            </div>
            
            <!-- Agent Performance -->
            <div class="card">
                <h3>🤖 Agent Performance</h3>
                <div id="agent-performance" class="loading">Loading...</div>
            </div>
            
            <!-- System Alerts -->
            <div class="card">
                <h3>🚨 System Alerts</h3>
                <div id="system-alerts" class="loading">Loading...</div>
            </div>
            
            <!-- Active Sessions -->
            <div class="card">
                <h3>💬 Active Sessions</h3>
                <div id="active-sessions" class="loading">Loading...</div>
            </div>
        </div>
    </div>
    
    <script>
        // Auto-refresh every 5 seconds
        setInterval(refreshAll, 5000);
        
        async function fetchData(url) {
            try {
                const response = await fetch(url);
                return await response.json();
            } catch (error) {
                console.error('Error fetching data:', error);
                return null;
            }
        }
        
        async function refreshSystemOverview() {
            const data = await fetchData('/api/system');
            if (data) {
                document.getElementById('system-overview').innerHTML = `
                    <div class="metric">
                        <span>Active Sessions:</span>
                        <span class="metric-value">${data.active_sessions}</span>
                    </div>
                    <div class="metric">
                        <span>Total Queries:</span>
                        <span class="metric-value">${data.total_queries}</span>
                    </div>
                    <div class="metric">
                        <span>Avg Response Time:</span>
                        <span class="metric-value">${data.avg_response_time.toFixed(2)}s</span>
                    </div>
                    <div class="metric">
                        <span>Error Rate:</span>
                        <span class="metric-value">${(data.error_rate * 100).toFixed(1)}%</span>
                    </div>
                `;
            }
        }
        
        async function refreshPerformanceMetrics() {
            const data = await fetchData('/api/performance');
            if (data && data.system_summary) {
                const summary = data.system_summary;
                document.getElementById('performance-metrics').innerHTML = `
                    <div class="metric">
                        <span>CPU Usage:</span>
                        <span class="metric-value">${summary.current.cpu_percent.toFixed(1)}%</span>
                    </div>
                    <div class="metric">
                        <span>Memory Usage:</span>
                        <span class="metric-value">${summary.current.memory_percent.toFixed(1)}%</span>
                    </div>
                    <div class="metric">
                        <span>Memory Used:</span>
                        <span class="metric-value">${summary.current.memory_used_mb.toFixed(0)} MB</span>
                    </div>
                    ${summary.current.gpu_usage ? `
                    <div class="metric">
                        <span>GPU Usage:</span>
                        <span class="metric-value">${summary.current.gpu_usage.toFixed(1)}%</span>
                    </div>
                    ` : ''}
                    <div class="metric">
                        <span>Disk Usage:</span>
                        <span class="metric-value">${summary.current.disk_usage_percent.toFixed(1)}%</span>
                    </div>
                `;
            }
        }
        
        async function refreshSessionStats() {
            const data = await fetchData('/api/sessions');
            if (data && data.statistics) {
                const stats = data.statistics;
                document.getElementById('session-stats').innerHTML = `
                    <div class="metric">
                        <span>Active Sessions:</span>
                        <span class="metric-value">${stats.active_sessions}</span>
                    </div>
                    <div class="metric">
                        <span>Total Turns:</span>
                        <span class="metric-value">${stats.total_conversation_turns}</span>
                    </div>
                    <div class="metric">
                        <span>Avg Turns/Session:</span>
                        <span class="metric-value">${stats.avg_turns_per_session.toFixed(1)}</span>
                    </div>
                    <div class="metric">
                        <span>Session Timeout:</span>
                        <span class="metric-value">${Math.floor(stats.session_timeout / 60)} min</span>
                    </div>
                `;
            }
        }
        
        async function refreshAgentPerformance() {
            const data = await fetchData('/api/agents');
            if (data && data.agent_performance) {
                const perf = data.agent_performance;
                document.getElementById('agent-performance').innerHTML = `
                    <div class="metric">
                        <span>Total Executions:</span>
                        <span class="metric-value">${perf.total_executions}</span>
                    </div>
                    <div class="metric">
                        <span>Success Rate:</span>
                        <span class="metric-value">${(perf.success_rate * 100).toFixed(1)}%</span>
                    </div>
                    <div class="metric">
                        <span>Avg Execution Time:</span>
                        <span class="metric-value">${perf.avg_execution_time.toFixed(2)}s</span>
                    </div>
                    <div class="metric">
                        <span>Total LLM Interactions:</span>
                        <span class="metric-value">${perf.total_llm_interactions}</span>
                    </div>
                    <div class="metric">
                        <span>Total Tokens Used:</span>
                        <span class="metric-value">${perf.total_tokens_used.toLocaleString()}</span>
                    </div>
                `;
            }
        }
        
        async function refreshSystemAlerts() {
            const data = await fetchData('/api/alerts');
            if (data && data.alerts) {
                const alerts = data.alerts;
                if (alerts.length === 0) {
                    document.getElementById('system-alerts').innerHTML = '<div class="success">✅ No alerts</div>';
                } else {
                    let alertsHtml = '';
                    alerts.forEach(alert => {
                        const alertClass = alert.severity === 'critical' ? 'alert' : 'warning';
                        alertsHtml += `<div class="${alertClass}">${alert.message}</div>`;
                    });
                    document.getElementById('system-alerts').innerHTML = alertsHtml;
                }
            }
        }
        
        async function refreshActiveSessions() {
            const data = await fetchData('/api/sessions');
            if (data && data.active_sessions) {
                const sessions = data.active_sessions;
                if (sessions.length === 0) {
                    document.getElementById('active-sessions').innerHTML = '<div class="loading">No active sessions</div>';
                } else {
                    let sessionsHtml = '<table><tr><th>Session ID</th><th>User</th><th>Turns</th><th>Last Activity</th></tr>';
                    sessions.forEach(session => {
                        const lastActivity = new Date(session.last_activity * 1000).toLocaleString();
                        sessionsHtml += `
                            <tr>
                                <td><a href="/api/session/${session.session_id}" target="_blank">${session.session_id.substring(0, 8)}...</a></td>
                                <td>${session.user_id || 'Anonymous'}</td>
                                <td>${session.conversation_turns}</td>
                                <td>${lastActivity}</td>
                            </tr>
                        `;
                    });
                    sessionsHtml += '</table>';
                    document.getElementById('active-sessions').innerHTML = sessionsHtml;
                }
            }
        }
        
        async function refreshAll() {
            await Promise.all([
                refreshSystemOverview(),
                refreshPerformanceMetrics(),
                refreshSessionStats(),
                refreshAgentPerformance(),
                refreshSystemAlerts(),
                refreshActiveSessions()
            ]);
        }
        
        // Initial load
        refreshAll();
    </script>
</body>
</html>
        """
    
    def log_message(self, format, *args):
        """Override to reduce log noise"""
        pass

def main():
    """Main function to start the dashboard"""
    dashboard = MonitoringDashboard()
    try:
        dashboard.start()
        print(f"Monitoring dashboard running at http://localhost:8080")
        print("Press Ctrl+C to stop")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopping dashboard...")
        dashboard.stop()

if __name__ == "__main__":
    main()
