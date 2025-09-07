# 📊 监控系统使用指南

## 🎯 监控系统概述

本系统提供了全面的监控和观测功能，覆盖从用户输入、向量检索、Rerank到最终生成的每个环节，包括Agent和LLM的输入输出监控、会话管理和状态管理。

## 🏗️ 监控架构

### 核心组件

1. **SystemMonitor** - 系统级监控
2. **SessionManager** - 会话管理
3. **PerformanceMonitor** - 性能监控
4. **AgentMonitor** - Agent和LLM监控
5. **MonitoringDashboard** - Web仪表板

### 监控流程

```
用户输入 → 会话创建 → 流程跟踪 → Agent执行 → LLM交互 → 性能记录 → 结果输出
    ↓           ↓           ↓           ↓           ↓           ↓
会话管理    状态管理    步骤监控    交互记录    性能指标    日志记录
```

## 📋 监控功能详解

### 1. 系统级监控 (SystemMonitor)

**功能：**
- 查询会话跟踪
- 处理步骤监控
- Agent交互记录
- 检索指标记录

**使用示例：**
```python
from monitoring.system_monitor import monitor

# 开始会话
session_id = monitor.start_session("用户查询", "user123")

# 监控处理步骤
with monitor.monitor_step(session_id, "文档解析"):
    # 执行文档解析
    result = process_document()

# 记录Agent交互
monitor.log_agent_interaction(
    session_id, "ResearchAgent", "研究分析",
    "分析用户查询", "分析结果", 100, 200, 1.5
)

# 记录检索指标
monitor.log_retrieval_metrics(
    session_id, 0.1, 0.2, 5, [0.9, 0.8, 0.7, 0.6, 0.5]
)

# 完成会话
monitor.complete_session(session_id, "completed")
```

### 2. 会话管理 (SessionManager)

**功能：**
- 用户会话创建和管理
- 对话历史记录
- 会话上下文管理
- 用户偏好设置

**使用示例：**
```python
from monitoring.session_manager import session_manager

# 创建会话
session_id = session_manager.create_session("user123")

# 添加对话轮次
turn_id = session_manager.add_conversation_turn(
    session_id, "用户问题", "系统回答", 2.5, 50, 100
)

# 更新会话上下文
session_manager.update_session_context(session_id, {
    "current_topic": "技术文档",
    "user_preference": "详细回答"
})

# 获取对话历史
history = session_manager.get_conversation_history(session_id, limit=10)
```

### 3. 性能监控 (PerformanceMonitor)

**功能：**
- 系统资源监控 (CPU, 内存, GPU)
- 模型性能指标
- 管道性能分析
- 性能告警

**使用示例：**
```python
from monitoring.performance_monitor import performance_monitor

# 记录模型性能
performance_monitor.record_model_performance(
    "Qwen3-0.6B", 1.2, 100, 200, 512.5
)

# 记录管道性能
performance_monitor.record_pipeline_performance(
    "document_processing", 5.0,
    {"parsing": 1.0, "chunking": 2.0, "embedding": 2.0},
    input_size=1000, output_size=500
)

# 获取系统摘要
summary = performance_monitor.get_system_summary()
print(f"CPU使用率: {summary['current']['cpu_percent']}%")
print(f"内存使用率: {summary['current']['memory_percent']}%")

# 获取性能告警
alerts = performance_monitor.get_performance_alerts()
for alert in alerts:
    print(f"告警: {alert['message']}")
```

### 4. Agent监控 (AgentMonitor)

**功能：**
- Agent执行跟踪
- LLM交互记录
- 对话流程分析
- 协作模式分析

**使用示例：**
```python
from monitoring.agent_monitor import agent_monitor

# 开始对话流程
flow_id = agent_monitor.start_conversation_flow(session_id, "用户查询")

# 添加Agent执行
execution_id = agent_monitor.add_agent_execution(
    flow_id, "ResearchAgent", "研究分析", "分析用户查询", "输入上下文"
)

# 记录LLM交互
interaction_id = agent_monitor.log_llm_interaction(
    execution_id, "Qwen3-0.6B", "输入提示", "输出响应",
    100, 200, 1.5, temperature=0.7
)

# 完成Agent执行
agent_monitor.complete_agent_execution(
    execution_id, "分析结果", 2.0, "completed", tools_used=["search", "analyze"]
)

# 完成对话流程
agent_monitor.complete_conversation_flow(flow_id, "最终回答", "completed")
```

## 🌐 Web监控仪表板

### 启动仪表板

```bash
# 方法1: 通过主程序
python main.py
# 选择选项 5: View monitoring dashboard

# 方法2: 直接启动
python monitoring/dashboard/monitoring_dashboard.py
```

### 仪表板功能

**访问地址：** http://localhost:8080

**主要页面：**

1. **系统概览**
   - 活跃会话数
   - 总查询数
   - 平均响应时间
   - 错误率

2. **性能指标**
   - CPU使用率
   - 内存使用率
   - GPU使用率（如果可用）
   - 磁盘使用率

3. **会话统计**
   - 活跃会话
   - 总对话轮次
   - 平均每会话轮次
   - 会话超时设置

4. **Agent性能**
   - 总执行次数
   - 成功率
   - 平均执行时间
   - LLM交互次数
   - Token使用量

5. **系统告警**
   - 实时告警信息
   - 告警级别（警告/严重）
   - 告警详情

6. **活跃会话**
   - 当前活跃会话列表
   - 会话详情链接
   - 用户信息
   - 最后活动时间

## 📊 监控数据存储

### 数据库结构

**SQLite数据库位置：**
- `monitoring/sessions/monitoring.db` - 系统监控数据
- `monitoring/sessions/sessions.db` - 会话管理数据
- `monitoring/sessions/agent_monitoring.db` - Agent监控数据

**主要表结构：**

1. **query_sessions** - 查询会话
2. **processing_steps** - 处理步骤
3. **agent_interactions** - Agent交互
4. **retrieval_metrics** - 检索指标
5. **user_sessions** - 用户会话
6. **conversation_turns** - 对话轮次
7. **agent_executions** - Agent执行
8. **llm_interactions** - LLM交互

### 日志文件

**日志位置：** `monitoring/logs/`

**日志类型：**
- `sessions.log` - 会话日志
- `agents.log` - Agent日志
- `performance.log` - 性能日志
- `errors.log` - 错误日志
- `agent_executions.log` - Agent执行日志
- `llm_interactions.log` - LLM交互日志

## 🔧 配置和自定义

### 监控配置

```python
# 在 config/config.py 中添加监控配置
class Config:
    # 监控配置
    MONITORING_ENABLED = True
    MONITORING_INTERVAL = 5.0  # 性能监控间隔（秒）
    SESSION_TIMEOUT = 3600     # 会话超时（秒）
    MAX_CONVERSATION_HISTORY = 50  # 最大对话历史
    MAX_SESSIONS_PER_USER = 10     # 每用户最大会话数
```

### 自定义监控指标

```python
# 添加自定义指标
def custom_metric_tracker():
    # 记录自定义业务指标
    monitor.log_custom_metric("business_metric", value, metadata)
    
    # 记录自定义性能指标
    performance_monitor.record_custom_performance(
        "custom_pipeline", metrics_dict
    )
```

## 📈 性能优化建议

### 1. 监控开销控制

```python
# 调整监控频率
performance_monitor.monitoring_interval = 10.0  # 降低监控频率

# 限制历史数据
monitor.response_times = deque(maxlen=50)  # 减少内存使用
```

### 2. 数据库优化

```python
# 定期清理历史数据
def cleanup_old_data():
    # 删除30天前的数据
    cutoff_time = time.time() - (30 * 24 * 3600)
    # 执行清理操作
```

### 3. 日志轮转

```python
# 配置日志轮转
logger.add(
    "monitoring/logs/system.log",
    rotation="10 MB",      # 10MB轮转
    retention="7 days",    # 保留7天
    compression="zip"      # 压缩旧日志
)
```

## 🚨 告警和通知

### 告警类型

1. **系统资源告警**
   - CPU使用率 > 80%
   - 内存使用率 > 85%
   - GPU内存使用率 > 90%
   - 磁盘空间 < 10%

2. **性能告警**
   - 响应时间 > 10秒
   - 错误率 > 5%
   - 吞吐量下降 > 50%

3. **业务告警**
   - 会话超时
   - Agent执行失败
   - LLM交互异常

### 告警处理

```python
# 获取告警
alerts = performance_monitor.get_performance_alerts()

# 处理告警
for alert in alerts:
    if alert['severity'] == 'critical':
        # 发送紧急通知
        send_critical_alert(alert)
    elif alert['severity'] == 'warning':
        # 记录警告
        log_warning(alert)
```

## 📋 最佳实践

### 1. 监控策略

- **关键路径监控**：重点监控用户查询到响应的完整流程
- **性能基线**：建立性能基线，及时发现异常
- **告警阈值**：设置合理的告警阈值，避免告警疲劳
- **数据保留**：合理设置数据保留期，平衡存储和查询需求

### 2. 故障排查

```python
# 查看特定会话的详细信息
session_metrics = monitor.get_session_metrics(session_id)

# 分析Agent性能
agent_perf = agent_monitor.get_agent_performance_summary("ResearchAgent")

# 检查系统资源
system_summary = performance_monitor.get_system_summary()
```

### 3. 性能分析

```python
# 导出监控数据进行分析
monitor.export_metrics("monitoring_export.json")
performance_monitor.export_metrics("performance_export.json")
agent_monitor.export_agent_metrics("agent_export.json")
```

## 🎯 总结

监控系统提供了：

✅ **全程监控**：从用户输入到最终响应的完整链路监控
✅ **会话管理**：完整的用户会话和对话历史管理
✅ **性能观测**：系统资源、模型性能、管道性能的全面监控
✅ **Agent跟踪**：Agent执行和LLM交互的详细记录
✅ **实时仪表板**：Web界面实时查看系统状态
✅ **告警机制**：自动检测和告警系统异常
✅ **数据持久化**：SQLite数据库存储监控数据
✅ **日志记录**：详细的日志记录和轮转机制

通过这套监控系统，您可以：
- 实时了解系统运行状态
- 快速定位性能瓶颈
- 分析用户行为模式
- 优化系统性能
- 确保系统稳定运行

监控系统已完全集成到主应用程序中，启动后即可使用！
