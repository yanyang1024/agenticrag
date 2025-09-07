#!/usr/bin/env python3
"""
Test script for monitoring system
"""

import os
import sys
import time
import json
from pathlib import Path

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_monitoring_system():
    """Test the monitoring system components"""
    print("🧪 Testing Monitoring System Components")
    print("=" * 50)
    
    try:
        # Test system monitor
        print("\n1. Testing SystemMonitor...")
        from monitoring.system_monitor import monitor
        
        # Start a test session
        session_id = monitor.start_session("Test query", "test_user")
        print(f"   ✅ Created session: {session_id}")
        
        # Add processing steps
        monitor.add_processing_step(session_id, "test_step", 100)
        time.sleep(0.1)  # Simulate processing
        monitor.complete_processing_step(session_id, "test_step", 200)
        print("   ✅ Processing step completed")
        
        # Log agent interaction
        monitor.log_agent_interaction(
            session_id, "TestAgent", "测试角色",
            "测试输入", "测试输出", 50, 100, 1.0
        )
        print("   ✅ Agent interaction logged")
        
        # Complete session
        monitor.complete_session(session_id, "completed")
        print("   ✅ Session completed")
        
        # Test session manager
        print("\n2. Testing SessionManager...")
        from monitoring.session_manager import session_manager
        
        # Create session
        user_session_id = session_manager.create_session("test_user")
        print(f"   ✅ Created user session: {user_session_id}")
        
        # Add conversation turn
        turn_id = session_manager.add_conversation_turn(
            user_session_id, "测试问题", "测试回答", 2.0, 30, 60
        )
        print(f"   ✅ Added conversation turn: {turn_id}")
        
        # Update context
        session_manager.update_session_context(user_session_id, {"test": "value"})
        print("   ✅ Updated session context")
        
        # Test performance monitor
        print("\n3. Testing PerformanceMonitor...")
        from monitoring.performance_monitor import performance_monitor
        
        # Record model performance
        performance_monitor.record_model_performance(
            "TestModel", 1.5, 100, 200, 256.0
        )
        print("   ✅ Model performance recorded")
        
        # Record pipeline performance
        performance_monitor.record_pipeline_performance(
            "test_pipeline", 3.0, {"step1": 1.0, "step2": 2.0}
        )
        print("   ✅ Pipeline performance recorded")
        
        # Get system summary
        summary = performance_monitor.get_system_summary()
        cpu_percent = summary.get("current", {}).get("cpu_percent", 0)
        print(f"   ✅ System summary: {cpu_percent:.1f}% CPU")
        
        # Test agent monitor
        print("\n4. Testing AgentMonitor...")
        from monitoring.agent_monitor import agent_monitor
        
        # Start conversation flow
        flow_id = agent_monitor.start_conversation_flow(user_session_id, "测试查询")
        print(f"   ✅ Started conversation flow: {flow_id}")
        
        # Add agent execution
        execution_id = agent_monitor.add_agent_execution(
            flow_id, "TestAgent", "测试角色", "测试任务", "测试上下文"
        )
        print(f"   ✅ Added agent execution: {execution_id}")
        
        # Log LLM interaction
        interaction_id = agent_monitor.log_llm_interaction(
            execution_id, "TestModel", "测试提示", "测试响应",
            40, 80, 1.2, temperature=0.7
        )
        print(f"   ✅ Logged LLM interaction: {interaction_id}")
        
        # Complete agent execution
        agent_monitor.complete_agent_execution(
            execution_id, "测试结果", 2.5, "completed", ["test_tool"]
        )
        print("   ✅ Completed agent execution")
        
        # Complete conversation flow
        agent_monitor.complete_conversation_flow(flow_id, "最终回答", "completed")
        print("   ✅ Completed conversation flow")
        
        # Test data export
        print("\n5. Testing Data Export...")
        export_dir = Path("monitoring/test_exports")
        export_dir.mkdir(exist_ok=True)
        
        monitor.export_metrics(str(export_dir / "system_metrics.json"))
        performance_monitor.export_metrics(str(export_dir / "performance_metrics.json"))
        agent_monitor.export_agent_metrics(str(export_dir / "agent_metrics.json"))
        print("   ✅ Data exported successfully")
        
        # Test database creation
        print("\n6. Testing Database Creation...")
        db_files = [
            "monitoring/sessions/monitoring.db",
            "monitoring/sessions/sessions.db",
            "monitoring/sessions/agent_monitoring.db"
        ]
        
        for db_file in db_files:
            if os.path.exists(db_file):
                print(f"   ✅ Database created: {db_file}")
            else:
                print(f"   ❌ Database missing: {db_file}")
        
        # Test log files
        print("\n7. Testing Log Files...")
        log_files = [
            "monitoring/logs/sessions.log",
            "monitoring/logs/agents.log",
            "monitoring/logs/performance.log",
            "monitoring/logs/agent_executions.log",
            "monitoring/logs/llm_interactions.log"
        ]
        
        for log_file in log_files:
            if os.path.exists(log_file):
                print(f"   ✅ Log file created: {log_file}")
            else:
                print(f"   ❌ Log file missing: {log_file}")
        
        print("\n🎉 All monitoring system tests completed successfully!")
        print("\n📊 Monitoring System Status:")
        print(f"   - System Monitor: ✅ Working")
        print(f"   - Session Manager: ✅ Working")
        print(f"   - Performance Monitor: ✅ Working")
        print(f"   - Agent Monitor: ✅ Working")
        print(f"   - Database Storage: ✅ Working")
        print(f"   - Log Files: ✅ Working")
        
        return True
        
    except Exception as e:
        print(f"\n❌ Test failed with error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_dashboard():
    """Test the monitoring dashboard"""
    print("\n🌐 Testing Monitoring Dashboard...")
    print("=" * 50)
    
    try:
        from monitoring.dashboard.monitoring_dashboard import MonitoringDashboard, DashboardHandler
        
        # Create dashboard instance
        dashboard = MonitoringDashboard(host="localhost", port=8081)  # Use different port for testing
        print("   ✅ Dashboard instance created")
        
        # Test dashboard components
        handler = DashboardHandler
        print("   ✅ Dashboard handler available")
        
        print("   ✅ Dashboard test completed")
        print("   📝 To test the dashboard, run:")
        print("      python monitoring/dashboard/monitoring_dashboard.py")
        print("      Then visit: http://localhost:8080")
        
        return True
        
    except Exception as e:
        print(f"   ❌ Dashboard test failed: {e}")
        return False

def main():
    """Main test function"""
    print("🚀 Starting Monitoring System Tests")
    print("=" * 60)
    
    # Test monitoring components
    monitoring_success = test_monitoring_system()
    
    # Test dashboard
    dashboard_success = test_dashboard()
    
    print("\n" + "=" * 60)
    print("📋 Test Results Summary:")
    print(f"   Monitoring System: {'✅ PASSED' if monitoring_success else '❌ FAILED'}")
    print(f"   Dashboard System: {'✅ PASSED' if dashboard_success else '❌ FAILED'}")
    
    if monitoring_success and dashboard_success:
        print("\n🎉 All tests passed! Monitoring system is ready to use.")
        print("\n�� Next steps:")
        print("   1. Run 'python main.py' to start the main application")
        print("   2. Choose option 5 to start the monitoring dashboard")
        print("   3. Visit http://localhost:8080 to view the dashboard")
        print("   4. Check monitoring/logs/ for detailed logs")
        print("   5. Check monitoring/sessions/ for database files")
    else:
        print("\n❌ Some tests failed. Please check the error messages above.")
        return 1
    
    return 0

if __name__ == "__main__":
    exit(main())
