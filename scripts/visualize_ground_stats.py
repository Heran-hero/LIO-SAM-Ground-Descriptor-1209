#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
地面分割可视化统计脚本
实时显示处理性能和分割质量
"""

import rospy
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
import numpy as np
from collections import deque
import sys

class GroundStatsVisualizer:
    def __init__(self):
        rospy.init_node('ground_stats_visualizer', anonymous=True)
        
        # 滑动窗口统计（保存最近100帧）
        self.window_size = 100
        self.processing_times = deque(maxlen=self.window_size)
        self.ground_ratios = deque(maxlen=self.window_size)
        self.total_points_list = deque(maxlen=self.window_size)
        
        # 当前帧数据
        self.current_ground_points = 0
        self.current_non_ground_points = 0
        self.frame_count = 0
        self.last_input_time = None
        
        # 订阅
        self.input_sub = rospy.Subscriber('/velodyne_points', PointCloud2, self.input_callback, queue_size=1)
        self.ground_sub = rospy.Subscriber('/lio_sam/feature/ground_cloud', PointCloud2, self.ground_callback, queue_size=1)
        self.non_ground_sub = rospy.Subscriber('/lio_sam/feature/non_ground_cloud', PointCloud2, self.non_ground_callback, queue_size=1)
        
        # 定时显示
        self.timer = rospy.Timer(rospy.Duration(2.0), self.display_stats)
        
        print("\033[2J\033[H")  # 清屏
        print("=" * 100)
        print("🔍 地面分割实时监控 - Patchwork++".center(100))
        print("=" * 100)
        
    def input_callback(self, msg):
        self.last_input_time = rospy.Time.now()
        
    def ground_callback(self, msg):
        if self.last_input_time is None:
            return
            
        # 计算处理时间
        process_time = (rospy.Time.now() - self.last_input_time).to_sec() * 1000
        self.processing_times.append(process_time)
        
        # 统计地面点数
        self.current_ground_points = sum(1 for _ in pc2.read_points(msg, skip_nans=True))
        
    def non_ground_callback(self, msg):
        # 统计非地面点数
        self.current_non_ground_points = sum(1 for _ in pc2.read_points(msg, skip_nans=True))
        
        # 计算比例
        total_points = self.current_ground_points + self.current_non_ground_points
        if total_points > 0:
            ratio = self.current_ground_points / float(total_points) * 100
            self.ground_ratios.append(ratio)
            self.total_points_list.append(total_points)
            self.frame_count += 1
            
    def display_stats(self, event):
        if len(self.processing_times) == 0:
            return
            
        # 计算统计指标
        avg_time = np.mean(self.processing_times)
        std_time = np.std(self.processing_times)
        min_time = np.min(self.processing_times)
        max_time = np.max(self.processing_times)
        
        avg_ratio = np.mean(self.ground_ratios) if self.ground_ratios else 0
        std_ratio = np.std(self.ground_ratios) if self.ground_ratios else 0
        
        avg_points = np.mean(self.total_points_list) if self.total_points_list else 0
        
        fps = 1000.0 / avg_time if avg_time > 0 else 0
        
        # 清屏并显示
        print("\033[2J\033[H")  # 清屏
        print("=" * 100)
        print(f"🔍 地面分割实时监控 - Patchwork++".center(100))
        print("=" * 100)
        print()
        
        print(f"📊 帧数统计")
        print("-" * 100)
        print(f"  已处理帧数: {self.frame_count}  |  统计窗口: 最近 {len(self.processing_times)} 帧")
        print()
        
        print(f"⏱️  处理性能")
        print("-" * 100)
        print(f"  平均处理时间: {avg_time:6.2f} ms  (标准差: ±{std_time:.2f} ms)")
        print(f"  时间范围: {min_time:6.2f} ms ~ {max_time:6.2f} ms")
        print(f"  处理帧率: {fps:6.1f} Hz")
        
        # 性能条形图
        if avg_time < 20:
            bar = "█" * 10 + "░" * 0
            status = "⭐⭐⭐⭐⭐ 优秀"
        elif avg_time < 30:
            bar = "█" * 8 + "░" * 2
            status = "⭐⭐⭐⭐ 良好"
        elif avg_time < 50:
            bar = "█" * 6 + "░" * 4
            status = "⭐⭐⭐ 一般"
        else:
            bar = "█" * 4 + "░" * 6
            status = "⭐⭐ 需优化"
        print(f"  性能评级: [{bar}] {status}")
        print()
        
        print(f"📈 地面分割质量")
        print("-" * 100)
        print(f"  当前帧总点数: {self.current_ground_points + self.current_non_ground_points:8,}")
        print(f"  当前帧地面点: {self.current_ground_points:8,}  |  非地面点: {self.current_non_ground_points:8,}")
        print(f"  平均地面点比例: {avg_ratio:5.1f}% (标准差: ±{std_ratio:.1f}%)")
        print(f"  平均每帧点数: {int(avg_points):8,}")
        
        # 地面比例可视化
        ground_bar_len = int(avg_ratio / 2)  # 最大50个字符
        non_ground_bar_len = 50 - ground_bar_len
        print(f"  比例分布: [{'█' * ground_bar_len}{'░' * non_ground_bar_len}] 地面:{avg_ratio:.1f}% | 非地面:{100-avg_ratio:.1f}%")
        print()
        
        print(f"🎯 质量评估")
        print("-" * 100)
        
        # 稳定性评估
        if std_time < 5:
            stability = "⭐⭐⭐⭐⭐ 非常稳定"
        elif std_time < 10:
            stability = "⭐⭐⭐⭐ 稳定"
        else:
            stability = "⭐⭐⭐ 波动较大"
        print(f"  处理稳定性: {stability}  (标准差: {std_time:.2f} ms)")
        
        # 地面检测合理性
        if 30 <= avg_ratio <= 60:
            ratio_quality = "⭐⭐⭐⭐⭐ 合理范围"
        elif 20 <= avg_ratio <= 70:
            ratio_quality = "⭐⭐⭐⭐ 可接受"
        else:
            ratio_quality = "⭐⭐⭐ 需要检查"
        print(f"  地面比例合理性: {ratio_quality}  ({avg_ratio:.1f}%)")
        
        print()
        print("=" * 100)
        print("💡 提示: 按 Ctrl+C 结束监控并生成完整报告")
        print("=" * 100)
        sys.stdout.flush()
        
    def run(self):
        rospy.spin()

if __name__ == '__main__':
    try:
        visualizer = GroundStatsVisualizer()
        visualizer.run()
    except rospy.ROSInterruptException:
        pass


