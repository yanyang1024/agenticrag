"""
Performance Monitoring Module
Tracks system performance, resource usage, and optimization metrics
"""

import os
import time
import psutil
import threading
from datetime import datetime, timedelta
from typing import Dict, List, Any, Optional, Union
from dataclasses import dataclass, field
from collections import deque, defaultdict
import json
import numpy as np

from loguru import logger

@dataclass
class PerformanceMetrics:
    """System performance metrics"""
    timestamp: float
    cpu_percent: float
    memory_percent: float
    memory_used_mb: float
    memory_available_mb: float
    gpu_usage: Optional[float] = None
    gpu_memory_used: Optional[float] = None
    gpu_memory_total: Optional[float] = None
    disk_usage_percent: float = 0.0
    network_io: Dict[str, float] = field(default_factory=dict)
    active_connections: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class ModelPerformanceMetrics:
    """Model-specific performance metrics"""
    model_name: str
    timestamp: float
    inference_time: float
    tokens_per_second: float
    memory_usage_mb: float
    gpu_utilization: Optional[float] = None
    batch_size: int = 1
    input_length: int = 0
    output_length: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

@dataclass
class PipelineMetrics:
    """End-to-end pipeline metrics"""
    pipeline_name: str
    timestamp: float
    total_time: float
    step_times: Dict[str, float] = field(default_factory=dict)
    input_size: int = 0
    output_size: int = 0
    throughput: float = 0.0
    error_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

class PerformanceMonitor:
    """Comprehensive performance monitoring"""
    
    def __init__(self, monitoring_interval: float = 5.0):
        self.monitoring_interval = monitoring_interval
        self.is_monitoring = False
        self.monitor_thread = None
        
        # Metrics storage
        self.system_metrics: deque = deque(maxlen=1000)
        self.model_metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
        self.pipeline_metrics: Dict[str, deque] = defaultdict(lambda: deque(maxlen=500))
        
        # Performance tracking
        self.response_times: deque = deque(maxlen=1000)
        self.error_rates: deque = deque(maxlen=100)
        self.throughput_history: deque = deque(maxlen=100)
        
        # Resource tracking
        self.peak_memory_usage = 0.0
        self.peak_cpu_usage = 0.0
        self.total_requests = 0
        self.total_errors = 0
        
        # Thread safety
        self._lock = threading.Lock()
        
        # GPU monitoring (if available)
        self.gpu_available = self._check_gpu_availability()
    
    def _check_gpu_availability(self) -> bool:
        """Check if GPU monitoring is available"""
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False
    
    def _get_gpu_metrics(self) -> Dict[str, Optional[float]]:
        """Get GPU metrics if available"""
        if not self.gpu_available:
            return {"gpu_usage": None, "gpu_memory_used": None, "gpu_memory_total": None}
        
        try:
            import torch
            if torch.cuda.is_available():
                gpu_usage = torch.cuda.utilization(0) if torch.cuda.device_count() > 0 else None
                gpu_memory_used = torch.cuda.memory_allocated(0) / 1024**2 if torch.cuda.device_count() > 0 else None
                gpu_memory_total = torch.cuda.get_device_properties(0).total_memory / 1024**2 if torch.cuda.device_count() > 0 else None
                
                return {
                    "gpu_usage": gpu_usage,
                    "gpu_memory_used": gpu_memory_used,
                    "gpu_memory_total": gpu_memory_total
                }
        except Exception as e:
            logger.warning(f"Failed to get GPU metrics: {e}")
        
        return {"gpu_usage": None, "gpu_memory_used": None, "gpu_memory_total": None}
    
    def _collect_system_metrics(self) -> PerformanceMetrics:
        """Collect current system metrics"""
        # CPU and Memory
        cpu_percent = psutil.cpu_percent(interval=1)
        memory = psutil.virtual_memory()
        memory_percent = memory.percent
        memory_used_mb = memory.used / 1024**2
        memory_available_mb = memory.available / 1024**2
        
        # Disk usage
        disk_usage = psutil.disk_usage('/')
        disk_usage_percent = (disk_usage.used / disk_usage.total) * 100
        
        # Network I/O
        network_io = psutil.net_io_counters()
        network_metrics = {
            "bytes_sent": network_io.bytes_sent,
            "bytes_recv": network_io.bytes_recv,
            "packets_sent": network_io.packets_sent,
            "packets_recv": network_io.packets_recv
        }
        
        # GPU metrics
        gpu_metrics = self._get_gpu_metrics()
        
        # Active connections
        try:
            connections = len(psutil.net_connections())
        except (psutil.AccessDenied, psutil.NoSuchProcess):
            connections = 0
        
        return PerformanceMetrics(
            timestamp=time.time(),
            cpu_percent=cpu_percent,
            memory_percent=memory_percent,
            memory_used_mb=memory_used_mb,
            memory_available_mb=memory_available_mb,
            gpu_usage=gpu_metrics["gpu_usage"],
            gpu_memory_used=gpu_metrics["gpu_memory_used"],
            gpu_memory_total=gpu_metrics["gpu_memory_total"],
            disk_usage_percent=disk_usage_percent,
            network_io=network_metrics,
            active_connections=connections
        )
    
    def start_monitoring(self):
        """Start continuous performance monitoring"""
        if self.is_monitoring:
            return
        
        self.is_monitoring = True
        self.monitor_thread = threading.Thread(target=self._monitoring_loop, daemon=True)
        self.monitor_thread.start()
        logger.info("Started performance monitoring")
    
    def stop_monitoring(self):
        """Stop performance monitoring"""
        self.is_monitoring = False
        if self.monitor_thread:
            self.monitor_thread.join()
        logger.info("Stopped performance monitoring")
    
    def _monitoring_loop(self):
        """Main monitoring loop"""
        while self.is_monitoring:
            try:
                metrics = self._collect_system_metrics()
                
                with self._lock:
                    self.system_metrics.append(metrics)
                    
                    # Update peak values
                    self.peak_cpu_usage = max(self.peak_cpu_usage, metrics.cpu_percent)
                    self.peak_memory_usage = max(self.peak_memory_usage, metrics.memory_percent)
                
                time.sleep(self.monitoring_interval)
            except Exception as e:
                logger.error(f"Performance monitoring error: {e}")
                time.sleep(self.monitoring_interval)
    
    def record_model_performance(self, model_name: str, inference_time: float,
                               input_length: int, output_length: int,
                               memory_usage_mb: float, batch_size: int = 1,
                               metadata: Optional[Dict[str, Any]] = None):
        """Record model performance metrics"""
        tokens_per_second = (input_length + output_length) / inference_time if inference_time > 0 else 0
        
        gpu_metrics = self._get_gpu_metrics()
        
        metrics = ModelPerformanceMetrics(
            model_name=model_name,
            timestamp=time.time(),
            inference_time=inference_time,
            tokens_per_second=tokens_per_second,
            memory_usage_mb=memory_usage_mb,
            gpu_utilization=gpu_metrics["gpu_usage"],
            batch_size=batch_size,
            input_length=input_length,
            output_length=output_length,
            metadata=metadata or {}
        )
        
        with self._lock:
            self.model_metrics[model_name].append(metrics)
        
        logger.info(f"PERF | Model {model_name} | Time: {inference_time:.3f}s | Tokens/s: {tokens_per_second:.1f} | Memory: {memory_usage_mb:.1f}MB")
    
    def record_pipeline_performance(self, pipeline_name: str, total_time: float,
                                  step_times: Dict[str, float], input_size: int = 0,
                                  output_size: int = 0, error_count: int = 0,
                                  metadata: Optional[Dict[str, Any]] = None):
        """Record pipeline performance metrics"""
        throughput = output_size / total_time if total_time > 0 else 0
        
        metrics = PipelineMetrics(
            pipeline_name=pipeline_name,
            timestamp=time.time(),
            total_time=total_time,
            step_times=step_times,
            input_size=input_size,
            output_size=output_size,
            throughput=throughput,
            error_count=error_count,
            metadata=metadata or {}
        )
        
        with self._lock:
            self.pipeline_metrics[pipeline_name].append(metrics)
            self.response_times.append(total_time)
            if error_count > 0:
                self.total_errors += error_count
            self.total_requests += 1
        
        logger.info(f"PERF | Pipeline {pipeline_name} | Time: {total_time:.3f}s | Throughput: {throughput:.1f} items/s")
    
    def get_system_summary(self) -> Dict[str, Any]:
        """Get system performance summary"""
        with self._lock:
            if not self.system_metrics:
                return {"status": "no_data"}
            
            recent_metrics = list(self.system_metrics)[-10:]  # Last 10 measurements
            
            avg_cpu = np.mean([m.cpu_percent for m in recent_metrics])
            avg_memory = np.mean([m.memory_percent for m in recent_metrics])
            avg_memory_mb = np.mean([m.memory_used_mb for m in recent_metrics])
            
            current_metrics = recent_metrics[-1] if recent_metrics else None
            
            return {
                "current": {
                    "cpu_percent": current_metrics.cpu_percent if current_metrics else 0,
                    "memory_percent": current_metrics.memory_percent if current_metrics else 0,
                    "memory_used_mb": current_metrics.memory_used_mb if current_metrics else 0,
                    "gpu_usage": current_metrics.gpu_usage if current_metrics else None,
                    "gpu_memory_used": current_metrics.gpu_memory_used if current_metrics else None,
                    "disk_usage_percent": current_metrics.disk_usage_percent if current_metrics else 0
                },
                "averages": {
                    "cpu_percent": avg_cpu,
                    "memory_percent": avg_memory,
                    "memory_used_mb": avg_memory_mb
                },
                "peaks": {
                    "cpu_percent": self.peak_cpu_usage,
                    "memory_percent": self.peak_memory_usage
                },
                "totals": {
                    "total_requests": self.total_requests,
                    "total_errors": self.total_errors,
                    "error_rate": self.total_errors / max(self.total_requests, 1)
                }
            }
    
    def get_model_performance_summary(self, model_name: str) -> Dict[str, Any]:
        """Get model performance summary"""
        with self._lock:
            if model_name not in self.model_metrics or not self.model_metrics[model_name]:
                return {"status": "no_data"}
            
            metrics = list(self.model_metrics[model_name])
            recent_metrics = metrics[-10:]  # Last 10 measurements
            
            avg_inference_time = np.mean([m.inference_time for m in recent_metrics])
            avg_tokens_per_second = np.mean([m.tokens_per_second for m in recent_metrics])
            avg_memory_usage = np.mean([m.memory_usage_mb for m in recent_metrics])
            avg_gpu_utilization = np.mean([m.gpu_utilization for m in recent_metrics if m.gpu_utilization is not None])
            
            return {
                "model_name": model_name,
                "total_inferences": len(metrics),
                "averages": {
                    "inference_time": avg_inference_time,
                    "tokens_per_second": avg_tokens_per_second,
                    "memory_usage_mb": avg_memory_usage,
                    "gpu_utilization": avg_gpu_utilization if not np.isnan(avg_gpu_utilization) else None
                },
                "recent_performance": [
                    {
                        "timestamp": m.timestamp,
                        "inference_time": m.inference_time,
                        "tokens_per_second": m.tokens_per_second,
                        "memory_usage_mb": m.memory_usage_mb
                    } for m in recent_metrics
                ]
            }
    
    def get_pipeline_performance_summary(self, pipeline_name: str) -> Dict[str, Any]:
        """Get pipeline performance summary"""
        with self._lock:
            if pipeline_name not in self.pipeline_metrics or not self.pipeline_metrics[pipeline_name]:
                return {"status": "no_data"}
            
            metrics = list(self.pipeline_metrics[pipeline_name])
            recent_metrics = metrics[-10:]  # Last 10 measurements
            
            avg_total_time = np.mean([m.total_time for m in recent_metrics])
            avg_throughput = np.mean([m.throughput for m in recent_metrics])
            total_errors = sum([m.error_count for m in metrics])
            
            # Analyze step times
            step_times_analysis = {}
            for metric in recent_metrics:
                for step_name, step_time in metric.step_times.items():
                    if step_name not in step_times_analysis:
                        step_times_analysis[step_name] = []
                    step_times_analysis[step_name].append(step_time)
            
            avg_step_times = {
                step_name: np.mean(times) 
                for step_name, times in step_times_analysis.items()
            }
            
            return {
                "pipeline_name": pipeline_name,
                "total_executions": len(metrics),
                "averages": {
                    "total_time": avg_total_time,
                    "throughput": avg_throughput,
                    "step_times": avg_step_times
                },
                "error_rate": total_errors / len(metrics),
                "recent_performance": [
                    {
                        "timestamp": m.timestamp,
                        "total_time": m.total_time,
                        "throughput": m.throughput,
                        "error_count": m.error_count
                    } for m in recent_metrics
                ]
            }
    
    def get_performance_alerts(self) -> List[Dict[str, Any]]:
        """Get performance alerts based on thresholds"""
        alerts = []
        
        with self._lock:
            if not self.system_metrics:
                return alerts
            
            current_metrics = self.system_metrics[-1]
            
            # CPU alert
            if current_metrics.cpu_percent > 80:
                alerts.append({
                    "type": "high_cpu",
                    "severity": "warning" if current_metrics.cpu_percent < 90 else "critical",
                    "message": f"High CPU usage: {current_metrics.cpu_percent:.1f}%",
                    "value": current_metrics.cpu_percent,
                    "threshold": 80
                })
            
            # Memory alert
            if current_metrics.memory_percent > 85:
                alerts.append({
                    "type": "high_memory",
                    "severity": "warning" if current_metrics.memory_percent < 95 else "critical",
                    "message": f"High memory usage: {current_metrics.memory_percent:.1f}%",
                    "value": current_metrics.memory_percent,
                    "threshold": 85
                })
            
            # GPU memory alert
            if current_metrics.gpu_memory_used and current_metrics.gpu_memory_total:
                gpu_memory_percent = (current_metrics.gpu_memory_used / current_metrics.gpu_memory_total) * 100
                if gpu_memory_percent > 90:
                    alerts.append({
                        "type": "high_gpu_memory",
                        "severity": "warning" if gpu_memory_percent < 95 else "critical",
                        "message": f"High GPU memory usage: {gpu_memory_percent:.1f}%",
                        "value": gpu_memory_percent,
                        "threshold": 90
                    })
            
            # Disk space alert
            if current_metrics.disk_usage_percent > 90:
                alerts.append({
                    "type": "low_disk_space",
                    "severity": "warning" if current_metrics.disk_usage_percent < 95 else "critical",
                    "message": f"Low disk space: {current_metrics.disk_usage_percent:.1f}% used",
                    "value": current_metrics.disk_usage_percent,
                    "threshold": 90
                })
        
        return alerts
    
    def export_metrics(self, output_path: str):
        """Export all metrics to JSON file"""
        with self._lock:
            data = {
                "system_metrics": [
                    {
                        "timestamp": m.timestamp,
                        "cpu_percent": m.cpu_percent,
                        "memory_percent": m.memory_percent,
                        "memory_used_mb": m.memory_used_mb,
                        "gpu_usage": m.gpu_usage,
                        "gpu_memory_used": m.gpu_memory_used,
                        "disk_usage_percent": m.disk_usage_percent
                    } for m in self.system_metrics
                ],
                "model_metrics": {
                    model_name: [
                        {
                            "timestamp": m.timestamp,
                            "inference_time": m.inference_time,
                            "tokens_per_second": m.tokens_per_second,
                            "memory_usage_mb": m.memory_usage_mb,
                            "gpu_utilization": m.gpu_utilization
                        } for m in metrics
                    ] for model_name, metrics in self.model_metrics.items()
                },
                "pipeline_metrics": {
                    pipeline_name: [
                        {
                            "timestamp": m.timestamp,
                            "total_time": m.total_time,
                            "throughput": m.throughput,
                            "error_count": m.error_count,
                            "step_times": m.step_times
                        } for m in metrics
                    ] for pipeline_name, metrics in self.pipeline_metrics.items()
                },
                "summary": {
                    "peak_cpu_usage": self.peak_cpu_usage,
                    "peak_memory_usage": self.peak_memory_usage,
                    "total_requests": self.total_requests,
                    "total_errors": self.total_errors,
                    "error_rate": self.total_errors / max(self.total_requests, 1)
                },
                "export_timestamp": time.time()
            }
        
        with open(output_path, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Exported performance metrics to {output_path}")

# Global performance monitor instance
performance_monitor = PerformanceMonitor()
