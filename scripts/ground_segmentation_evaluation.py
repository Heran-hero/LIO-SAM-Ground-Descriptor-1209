#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
地面分割定量评估脚本
用于评估Patchwork++算法在walking_dataset上的性能
"""

import rospy
import numpy as np
from sensor_msgs.msg import PointCloud2
import sensor_msgs.point_cloud2 as pc2
from std_msgs.msg import Header
import time
import sys
import os

class GroundSegmentationEvaluator:
    def __init__(self):
        rospy.init_node('ground_segmentation_evaluator', anonymous=True)
        
        # 统计数据
        self.stats = {
            'total_frames': 0,
            'total_points': 0,
            'ground_points': 0,
            'non_ground_points': 0,
            'ground_ratio': [],
            'processing_time': [],
            'points_per_frame': [],
            'ground_points_per_frame': [],
            'non_ground_points_per_frame': []
        }
        
        # 时间戳记录
        self.last_input_time = None
        self.last_ground_time = None
        
        # 订阅话题
        self.input_sub = rospy.Subscriber('/velodyne_points', PointCloud2, self.input_callback, queue_size=1)
        self.ground_sub = rospy.Subscriber('/lio_sam/feature/ground_cloud', PointCloud2, self.ground_callback, queue_size=1)
        self.non_ground_sub = rospy.Subscriber('/lio_sam/feature/non_ground_cloud', PointCloud2, self.non_ground_callback, queue_size=1)
        
        rospy.loginfo("=" * 60)
        rospy.loginfo("地面分割定量评估器已启动")
        rospy.loginfo("=" * 60)
        rospy.loginfo("监听话题:")
        rospy.loginfo("  - 输入点云: /velodyne_points")
        rospy.loginfo("  - 地面点云: /lio_sam/feature/ground_cloud")
        rospy.loginfo("  - 非地面点云: /lio_sam/feature/non_ground_cloud")
        rospy.loginfo("=" * 60)
        
    def input_callback(self, msg):
        """处理输入点云"""
        self.last_input_time = rospy.Time.now()
        
    def ground_callback(self, msg):
        """处理地面点云"""
        if self.last_input_time is None:
            return
            
        # 计算处理时间
        current_time = rospy.Time.now()
        processing_time = (current_time - self.last_input_time).to_sec() * 1000  # ms
        
        # 统计点数
        ground_points = sum(1 for _ in pc2.read_points(msg, skip_nans=True))
        
        self.stats['total_frames'] += 1
        self.stats['ground_points'] += ground_points
        self.stats['ground_points_per_frame'].append(ground_points)
        self.stats['processing_time'].append(processing_time)
        
        # 每10帧输出一次统计
        if self.stats['total_frames'] % 10 == 0:
            self.print_stats()
            
    def non_ground_callback(self, msg):
        """处理非地面点云"""
        non_ground_points = sum(1 for _ in pc2.read_points(msg, skip_nans=True))
        self.stats['non_ground_points'] += non_ground_points
        self.stats['non_ground_points_per_frame'].append(non_ground_points)
        
        # 计算当前帧的统计
        if len(self.stats['ground_points_per_frame']) > 0:
            frame_idx = len(self.stats['non_ground_points_per_frame']) - 1
            if frame_idx < len(self.stats['ground_points_per_frame']):
                ground_pts = self.stats['ground_points_per_frame'][frame_idx]
                total_pts = ground_pts + non_ground_points
                if total_pts > 0:
                    ratio = ground_pts / float(total_pts) * 100
                    self.stats['ground_ratio'].append(ratio)
                    self.stats['points_per_frame'].append(total_pts)
        
    def print_stats(self):
        """打印统计信息"""
        if self.stats['total_frames'] == 0:
            return
            
        avg_processing_time = np.mean(self.stats['processing_time']) if self.stats['processing_time'] else 0
        avg_ground_ratio = np.mean(self.stats['ground_ratio']) if self.stats['ground_ratio'] else 0
        avg_points = np.mean(self.stats['points_per_frame']) if self.stats['points_per_frame'] else 0
        
        rospy.loginfo("\n" + "=" * 60)
        rospy.loginfo(f"📊 实时统计 (第 {self.stats['total_frames']} 帧)")
        rospy.loginfo("=" * 60)
        rospy.loginfo(f"⏱️  平均处理时间: {avg_processing_time:.2f} ms")
        rospy.loginfo(f"📈 平均地面点比例: {avg_ground_ratio:.1f}%")
        rospy.loginfo(f"🔢 平均每帧点数: {int(avg_points)}")
        rospy.loginfo(f"🟢 累计地面点数: {self.stats['ground_points']}")
        rospy.loginfo(f"⚪ 累计非地面点数: {self.stats['non_ground_points']}")
        rospy.loginfo("=" * 60)
        
    def generate_report(self):
        """生成最终报告"""
        rospy.loginfo("\n" + "=" * 80)
        rospy.loginfo("📋 地面分割定量评估报告")
        rospy.loginfo("=" * 80)
        
        if self.stats['total_frames'] == 0:
            rospy.logwarn("⚠️  没有接收到数据！")
            return
            
        # 计算统计指标
        total_points = self.stats['ground_points'] + self.stats['non_ground_points']
        ground_ratio = self.stats['ground_points'] / float(total_points) * 100 if total_points > 0 else 0
        
        avg_processing_time = np.mean(self.stats['processing_time'])
        std_processing_time = np.std(self.stats['processing_time'])
        min_processing_time = np.min(self.stats['processing_time'])
        max_processing_time = np.max(self.stats['processing_time'])
        
        avg_ground_ratio = np.mean(self.stats['ground_ratio'])
        std_ground_ratio = np.std(self.stats['ground_ratio'])
        
        avg_points = np.mean(self.stats['points_per_frame'])
        
        # 打印报告
        rospy.loginfo("\n📊 1. 基本统计")
        rospy.loginfo("-" * 80)
        rospy.loginfo(f"   总帧数: {self.stats['total_frames']}")
        rospy.loginfo(f"   总点数: {total_points:,}")
        rospy.loginfo(f"   地面点数: {self.stats['ground_points']:,} ({ground_ratio:.1f}%)")
        rospy.loginfo(f"   非地面点数: {self.stats['non_ground_points']:,} ({100-ground_ratio:.1f}%)")
        rospy.loginfo(f"   平均每帧点数: {int(avg_points):,}")
        
        rospy.loginfo("\n⏱️  2. 处理性能")
        rospy.loginfo("-" * 80)
        rospy.loginfo(f"   平均处理时间: {avg_processing_time:.2f} ± {std_processing_time:.2f} ms")
        rospy.loginfo(f"   最小处理时间: {min_processing_time:.2f} ms")
        rospy.loginfo(f"   最大处理时间: {max_processing_time:.2f} ms")
        rospy.loginfo(f"   处理帧率: {1000.0/avg_processing_time:.1f} Hz")
        
        rospy.loginfo("\n📈 3. 地面分割质量")
        rospy.loginfo("-" * 80)
        rospy.loginfo(f"   平均地面点比例: {avg_ground_ratio:.1f} ± {std_ground_ratio:.1f}%")
        rospy.loginfo(f"   地面点比例范围: {np.min(self.stats['ground_ratio']):.1f}% - {np.max(self.stats['ground_ratio']):.1f}%")
        
        # 性能评级
        rospy.loginfo("\n⭐ 4. 性能评级")
        rospy.loginfo("-" * 80)
        
        # 处理速度评级
        if avg_processing_time < 20:
            speed_rating = "⭐⭐⭐⭐⭐ 优秀"
        elif avg_processing_time < 30:
            speed_rating = "⭐⭐⭐⭐ 良好"
        elif avg_processing_time < 50:
            speed_rating = "⭐⭐⭐ 一般"
        else:
            speed_rating = "⭐⭐ 需要优化"
        rospy.loginfo(f"   处理速度: {speed_rating}")
        
        # 稳定性评级
        if std_processing_time < 5:
            stability_rating = "⭐⭐⭐⭐⭐ 非常稳定"
        elif std_processing_time < 10:
            stability_rating = "⭐⭐⭐⭐ 稳定"
        elif std_processing_time < 15:
            stability_rating = "⭐⭐⭐ 较稳定"
        else:
            stability_rating = "⭐⭐ 波动较大"
        rospy.loginfo(f"   稳定性: {stability_rating}")
        
        # 地面检测比例评级
        if 30 <= avg_ground_ratio <= 60:
            ratio_rating = "⭐⭐⭐⭐⭐ 合理"
        elif 20 <= avg_ground_ratio <= 70:
            ratio_rating = "⭐⭐⭐⭐ 可接受"
        else:
            ratio_rating = "⭐⭐⭐ 需要检查"
        rospy.loginfo(f"   地面检测比例: {ratio_rating}")
        
        rospy.loginfo("\n" + "=" * 80)
        rospy.loginfo("✅ 评估完成!")
        rospy.loginfo("=" * 80 + "\n")
        
        # 保存到文件
        self.save_report(avg_processing_time, std_processing_time, avg_ground_ratio, 
                        std_ground_ratio, total_points, ground_ratio)
        
    def save_report(self, avg_time, std_time, avg_ratio, std_ratio, total_pts, ground_pct):
        """保存报告到文件"""
        report_file = "/home/slam/lio_ws/ground_segmentation_report.txt"
        
        with open(report_file, 'w') as f:
            f.write("=" * 80 + "\n")
            f.write("地面分割定量评估报告 - Patchwork++\n")
            f.write(f"数据集: walking_dataset.bag\n")
            f.write(f"评估时间: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write("=" * 80 + "\n\n")
            
            f.write("1. 基本统计\n")
            f.write("-" * 80 + "\n")
            f.write(f"总帧数: {self.stats['total_frames']}\n")
            f.write(f"总点数: {total_pts:,}\n")
            f.write(f"地面点数: {self.stats['ground_points']:,} ({ground_pct:.1f}%)\n")
            f.write(f"非地面点数: {self.stats['non_ground_points']:,} ({100-ground_pct:.1f}%)\n\n")
            
            f.write("2. 处理性能\n")
            f.write("-" * 80 + "\n")
            f.write(f"平均处理时间: {avg_time:.2f} ± {std_time:.2f} ms\n")
            f.write(f"处理帧率: {1000.0/avg_time:.1f} Hz\n\n")
            
            f.write("3. 地面分割质量\n")
            f.write("-" * 80 + "\n")
            f.write(f"平均地面点比例: {avg_ratio:.1f} ± {std_ratio:.1f}%\n")
            
        rospy.loginfo(f"📝 报告已保存到: {report_file}")
        
    def run(self):
        """运行评估器"""
        rospy.spin()

if __name__ == '__main__':
    try:
        evaluator = GroundSegmentationEvaluator()
        
        # 等待Ctrl+C
        rospy.on_shutdown(evaluator.generate_report)
        evaluator.run()
        
    except rospy.ROSInterruptException:
        pass


