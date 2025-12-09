#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
LIO-SAM轨迹保存节点
用于保存KITTI格式的轨迹文件，便于EVO评估
"""

import rospy
import numpy as np
import tf
import argparse
from nav_msgs.msg import Odometry
from geometry_msgs.msg import PoseStamped
import os

class TrajectorySaver:
    def __init__(self, output_file):
        self.output_file = output_file
        self.trajectory_data = []
        
        # 创建输出目录
        output_dir = os.path.dirname(output_file)
        if output_dir and not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        # 订阅LIO-SAM的里程计话题
        self.odom_sub = rospy.Subscriber(
            '/lio_sam/mapping/odometry', 
            Odometry, 
            self.odometry_callback
        )
        
        rospy.loginfo(f"轨迹保存节点已启动，输出文件: {output_file}")
        rospy.loginfo("等待LIO-SAM里程计数据...")
    
    def odometry_callback(self, msg):
        """处理里程计数据并保存为KITTI格式"""
        try:
            # 提取位置
            x = msg.pose.pose.position.x
            y = msg.pose.pose.position.y
            z = msg.pose.pose.position.z
            
            # 提取四元数
            qx = msg.pose.pose.orientation.x
            qy = msg.pose.pose.orientation.y
            qz = msg.pose.pose.orientation.z
            qw = msg.pose.pose.orientation.w
            
            # 转换为旋转矩阵
            quaternion = [qx, qy, qz, qw]
            rotation_matrix = tf.transformations.quaternion_matrix(quaternion)[:3, :3]
            
            # 构建KITTI格式的变换矩阵
            # KITTI格式: 3x4矩阵 [R|t]
            transform_matrix = np.hstack([rotation_matrix, np.array([[x], [y], [z]])])
            
            # 保存轨迹数据
            self.trajectory_data.append(transform_matrix.flatten())
            
            # 实时保存到文件
            self.save_trajectory()
            
        except Exception as e:
            rospy.logerr(f"处理里程计数据时出错: {e}")
    
    def save_trajectory(self):
        """保存轨迹到文件"""
        try:
            with open(self.output_file, 'w') as f:
                for transform in self.trajectory_data:
                    # 写入KITTI格式的轨迹数据
                    # 每行12个数字：3x4变换矩阵
                    line = ' '.join([f'{val:.6f}' for val in transform])
                    f.write(line + '\n')
        except Exception as e:
            rospy.logerr(f"保存轨迹文件时出错: {e}")
    
    def shutdown_callback(self):
        """节点关闭时的回调"""
        rospy.loginfo(f"轨迹保存完成，共保存 {len(self.trajectory_data)} 个位姿")
        rospy.loginfo(f"轨迹文件: {self.output_file}")

def main():
    parser = argparse.ArgumentParser(description='LIO-SAM轨迹保存节点')
    parser.add_argument('--output', '-o', 
                       default='/tmp/lio_sam_trajectory.txt',
                       help='输出轨迹文件路径')
    
    args = parser.parse_args()
    
    # 初始化ROS节点
    rospy.init_node('trajectory_saver', anonymous=True)
    
    # 创建轨迹保存器
    saver = TrajectorySaver(args.output)
    
    # 设置关闭回调
    rospy.on_shutdown(saver.shutdown_callback)
    
    try:
        rospy.spin()
    except rospy.ROSInterruptException:
        rospy.loginfo("轨迹保存节点被中断")
    except KeyboardInterrupt:
        rospy.loginfo("轨迹保存节点被用户中断")

if __name__ == '__main__':
    main()
