#ifndef DYNAMIC_POINT_REMOVAL_H
#define DYNAMIC_POINT_REMOVAL_H

#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <vector>
#include <Eigen/Dense>
#include <deque>
#include <map>
#include <algorithm>
#include <numeric>
#include <ros/ros.h>

// Patchwork++ 相关结构体
template <typename PointT>
struct RevertCandidate
{
    int concentric_idx;
    int sector_idx;
    double ground_flatness;
    double line_variable;
    Eigen::Vector4f pc_mean;
    pcl::PointCloud<PointT> regionwise_ground;

    RevertCandidate(int _c_idx, int _s_idx, double _flatness, double _line_var, 
                   Eigen::Vector4f _pc_mean, pcl::PointCloud<PointT> _ground)
     : concentric_idx(_c_idx), sector_idx(_s_idx), ground_flatness(_flatness), 
       line_variable(_line_var), pc_mean(_pc_mean), regionwise_ground(_ground) {}
};

// ✅ 新增：地面描述子结构（用于回环检测）- 需要在类外部定义，以便其他类访问
struct GroundDescriptor {
    // 全局统计特征
    Eigen::Vector3f mean_normal;          // 平均法向量
    double mean_elevation;                // 平均高程
    double mean_flatness;                 // 平均平坦度
    double mean_roughness;                // 平均粗糙度
    double elevation_variance;            // 高程方差（地形起伏）
    double elevation_range;               // 高程范围
    
    // 空间分布特征（直方图）
    std::vector<double> elevation_histogram;   // 高程直方图（10个bin）
    std::vector<double> flatness_histogram;    // 平坦度直方图（10个bin）
    std::vector<double> normal_z_histogram;    // 法向量Z分量直方图（10个bin）
    
    // 关键地面区域描述（最平坦的5个区域）
    struct KeyGroundRegion {
        Eigen::Vector3f center;           // 区域中心（XY平面）
        double elevation;                 // 高程
        double flatness;                  // 平坦度
        double area;                      // 面积
        double confidence;                // 置信度
    };
    std::vector<KeyGroundRegion> key_regions;  // 最多5个关键区域
    
    // 时间戳
    ros::Time timestamp;
    
    // 描述子是否有效
    bool is_valid;
    
    GroundDescriptor() : is_valid(false) {
        elevation_histogram.resize(10, 0.0);
        flatness_histogram.resize(10, 0.0);
        normal_z_histogram.resize(10, 0.0);
    }
};

class DynamicPointRemoval {
public:
    typedef std::vector<pcl::PointCloud<pcl::PointXYZI>> Ring;
    typedef std::vector<Ring> Zone;

    struct GeometryCheckResult {
        bool isDynamicCandidate;
        bool isLargeStatic;
        pcl::PointXYZI center;
        GeometryCheckResult()
            : isDynamicCandidate(false),
              isLargeStatic(false)
        {
            center.x = center.y = center.z = center.intensity = 0.0f;
        }
    };

    // 构造函数
    DynamicPointRemoval();

    // 使用Patchwork++进行地面分割
    void segmentGroundAndNonGroundPatchwork(const pcl::PointCloud<pcl::PointXYZI>::Ptr& inputCloud,
                                           pcl::PointCloud<pcl::PointXYZI>::Ptr& groundCloud,
                                           pcl::PointCloud<pcl::PointXYZI>::Ptr& nonGroundCloud);

    // 原RANSAC地面分割（保留作为备用）(未使用 - 已被Patchwork++替代)
    /*
    void segmentGroundAndNonGround(const pcl::PointCloud<pcl::PointXYZI>::Ptr& inputCloud,
                                   pcl::PointCloud<pcl::PointXYZI>::Ptr& groundCloud,
                                   pcl::PointCloud<pcl::PointXYZI>::Ptr& nonGroundCloud);
    */

    // 自适应 DBSCAN 聚类
    std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> adaptiveDBSCANClustering(
        const pcl::PointCloud<pcl::PointXYZI>::Ptr& nonGroundCloud);

    // Mean Shift 二次优化 (未使用 - DBSCAN聚类已足够)
    /*
    std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> meanShiftOptimization(
        const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& clusters);
    */

    // 基于地面法向量的动态点移除
    void removeDynamicClustersWithGroundNormal(std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& clusters);
    
    // 动态点检测主函数（在世界坐标系中进行时序验证）
    bool isClusterDynamic(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
                         const Eigen::Affine3f& lidar_to_odom,
                         const ros::Time& currentTimestamp,          // ✅ 新增：当前帧时间戳（用于准确的速度计算）
                         bool* out_isGeometricCandidate = nullptr,  // ✅ 输出：是否为几何疑似动态
                         bool* out_isTemporalDynamic = nullptr,      // ✅ 输出：时序判定结果
                         double* out_maxSpeed = nullptr,             // ✅ 输出：最大速度
                         double* out_minDistance = nullptr);         // ✅ 输出：最小距离

    // 时序和地图匹配剔除动态目标 (未使用 - 已被removeDynamicClustersWithGroundNormal替代)
    /*
    void removeDynamicClusters(std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& clusters);
    */

    // 添加 setter 方法
    void setGroundThreshold(double threshold) { groundThreshold = threshold; }
    void setDbscanEps(double eps) { dbscanEps = eps; }
    void setDbscanMinPts(int minPts) { dbscanMinPts = minPts; }
    // void setMeanShiftBandwidth(double bandwidth) { meanShiftBandwidth = bandwidth; }  // 未使用

    // 获取地面法向量
    Eigen::Vector3f getGroundNormal() const { return ground_normal_; }

    // 更新历史点云（带时间戳和位姿用于世界坐标系计算）
    void updateCloudHistory(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, 
                           const ros::Time& timestamp,
                           const Eigen::Affine3f& lidar_to_odom = Eigen::Affine3f::Identity());
    
    // ✅ 方案3新增：更新原始点云历史（在动态移除之前调用）
    // 用于时序验证，避免使用已过滤的静态历史造成误判传播
    void updateRawCloudHistory(const pcl::PointCloud<pcl::PointXYZI>::Ptr& rawCloud,
                              const ros::Time& timestamp,
                              const Eigen::Affine3f& lidar_to_odom = Eigen::Affine3f::Identity());
    
    // ✅ 新增：提取地面描述子（用于回环检测）
    GroundDescriptor extractGroundDescriptor() const;
    
    // ✅ 新增：获取地面bin数量（用于判断描述子是否有效）
    size_t getGroundBinCount() const { return ground_bin_map_.size(); }
    
    // ✅ 新增：运动模式分析结构
    struct MotionPattern {
        double maxSpeed;           // 最大速度
        double avgSpeed;           // 平均速度
        bool isConsistentMotion;   // 是否一致运动
        double motionDirection;    // 运动方向（角度）
        double acceleration;       // 加速度（方案4新增）
        double positionVariance;   // 位置方差（方案4新增：用于判断位置稳定性）
    };
    
    // ✅ 新增：分析多帧运动模式（用于更准确的动态判断）
    MotionPattern analyzeMotionPattern(const std::vector<Eigen::Vector3f>& positions, 
                                       const std::vector<double>& timestamps);
    
    // ✅ 方案4新增：更新聚类位置历史（public，供外部调用）
    void updateClusterPositionHistory(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
                                     const Eigen::Affine3f& lidar_to_odom,
                                     const ros::Time& timestamp);

private:
    // 参数配置
    double groundThreshold; // 地面分割阈值
    double dbscanEps;       // DBSCAN 聚类半径
    int dbscanMinPts;       // DBSCAN 最小点数
    double meanShiftBandwidth; // Mean Shift 带宽

    // Patchwork++ 参数
    double sensor_height_;
    int num_iter_;
    int num_lpr_;
    int num_min_pts_;
    double th_seeds_;
    double th_dist_;
    double th_seeds_v_;
    double th_dist_v_;
    double max_range_;
    double min_range_;
    double uprightness_thr_;
    double adaptive_seed_selection_margin_;
    
    // 地面法向量和平面参数
    Eigen::Vector3f ground_normal_;
    Eigen::Vector4f pc_mean_;
    float d_;
    
    // 地面bin信息结构体
    struct GroundBinInfo {
        // 位置信息
        int zone_idx, ring_idx, sector_idx;        // bin在同心圆模型中的位置
        Eigen::Vector3f bin_center;                // bin中心点坐标
        
        // 地面特征
        Eigen::Vector3f normal;                    // 地面法向量
        double elevation;                          // 地面高程
        double flatness;                           // 地面平坦度（最小奇异值）
        double roughness;                          // 地面粗糙度
        double confidence;                         // 地面置信度
        
        // 几何特征
        double area;                              // bin覆盖面积
        int point_count;                          // 地面点数量
        bool is_reliable;                         // 是否可靠
        
        // 时间戳（用于动态更新）
        ros::Time timestamp;
    };
    
    // 存储所有地面bin信息
    std::vector<GroundBinInfo> ground_bin_map_;
    
    // 同心圆模型
    int num_zones_;
    std::vector<int> num_sectors_each_zone_;
    std::vector<int> num_rings_each_zone_;
    std::vector<double> sector_sizes_;
    std::vector<double> ring_sizes_;
    std::vector<double> min_ranges_;
    std::vector<double> elevation_thr_;
    std::vector<double> flatness_thr_;
    std::vector<Zone> ConcentricZoneModel_;
    
    // 自适应阈值更新
    std::vector<std::vector<double>> update_elevation_;
    std::vector<std::vector<double>> update_flatness_;
    int max_flatness_storage_;
    int max_elevation_storage_;
    
    // 时序一致性验证
    std::deque<pcl::PointCloud<pcl::PointXYZI>::Ptr> cloudHistory_;  // 静态点云历史（用于其他用途）
    std::deque<ros::Time> timeHistory_;
    int maxHistorySize_;
    
    // ✅ 机器人位姿历史（用于世界坐标系计算）
    struct PoseRecord {
        Eigen::Affine3f transform;  // LiDAR -> Odom的变换矩阵
        ros::Time timestamp;
    };
    
    std::deque<PoseRecord> poseHistory_;
    static const int MAX_POSE_HISTORY = 10;  // 最多保留10帧位姿
    
    // ✅ 方案3新增：原始点云历史（用于时序验证，避免误判传播）
    std::deque<pcl::PointCloud<pcl::PointXYZI>::Ptr> rawCloudHistory_;  // 原始点云历史（动态移除前）
    std::deque<ros::Time> rawTimeHistory_;  // 原始点云时间戳
    std::deque<PoseRecord> rawPoseHistory_;  // 原始点云对应的位姿历史

    // Patchwork++ 核心方法
    void initializePatchworkParams();
    void initialize_zone(Zone &z, int num_sectors, int num_rings);
    void flush_patches(std::vector<Zone> &czm);
    void pc2czm(const pcl::PointCloud<pcl::PointXYZI> &src, std::vector<Zone> &czm, 
                pcl::PointCloud<pcl::PointXYZI> &cloud_nonground);
    void extract_piecewiseground(const int zone_idx, const pcl::PointCloud<pcl::PointXYZI> &src,
                                pcl::PointCloud<pcl::PointXYZI> &dst,
                                pcl::PointCloud<pcl::PointXYZI> &non_ground_dst);
    void extract_initial_seeds(const int zone_idx, const pcl::PointCloud<pcl::PointXYZI> &p_sorted,
                              pcl::PointCloud<pcl::PointXYZI> &init_seeds);
    void estimate_plane(const pcl::PointCloud<pcl::PointXYZI> &ground);
    
    // 自适应阈值更新
    void updateElevationThreshold();
    void updateFlatnessThreshold();
    void calcMeanStdev(const std::vector<double>& vec, double& mean, double& stdev);
    
    // 动态点检测辅助方法
    GeometryCheckResult isClusterDynamicByNormal(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster);
    bool isClusterDynamicByTemporal(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
                                   const Eigen::Affine3f& lidar_to_odom,
                                   const ros::Time& currentTimestamp,     // ✅ 新增：当前帧时间戳（用于准确的速度计算）
                                   double* out_maxSpeed = nullptr,        // ✅ 输出：最大速度
                                   double* out_avgSpeed = nullptr,        // ✅ 输出：平均速度
                                   double* out_minDistance = nullptr,     // ✅ 输出：最小距离
                                   bool* out_foundInHistory = nullptr);   // ✅ 输出：是否在历史中找到
    
    // 工具方法
    double xy2theta(const double &x, const double &y);
    double xy2radius(const double &x, const double &y);
    pcl::PointXYZI calculateClusterCenter(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster);
    
    // 地面bin信息相关方法
    Eigen::Vector3f calculateBinCenter(int zone_idx, int ring_idx, int sector_idx);
    double calculateGroundRoughness(const pcl::PointCloud<pcl::PointXYZI>& ground_points);
    double calculateBinConfidence(const pcl::PointCloud<pcl::PointXYZI>& ground_points, double flatness);
    double calculateBinArea(int zone_idx, int ring_idx, int sector_idx);
    GroundBinInfo findRelevantGroundBin(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster);
    double calculateDetectionSensitivity(const GroundBinInfo& bin_info);
    double calculateAngleThreshold(const GroundBinInfo& bin_info);  // 保留但不再用于动态判断
    
    // ✅ 新增：基于地面高程的物体底部距离验证
    bool validateClusterGroundContact(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
                                      const GroundBinInfo& relevant_bin);
    
    // ✅ 新增：计算自适应高度阈值（基于地面平坦度和粗糙度）
    double calculateAdaptiveHeightThreshold(const GroundBinInfo& bin_info);

private:
    // ✅ 方案4新增：聚类位置历史记录（移到private，避免外部直接访问）
    struct ClusterPositionRecord {
        Eigen::Vector3f position;  // 聚类中心位置（世界坐标系）
        ros::Time timestamp;       // 时间戳
        int clusterId;             // 聚类ID（用于匹配）
        size_t clusterSize;        // 聚类大小（用于匹配验证）
    };
    
    // ✅ 方案4新增：聚类位置历史映射（聚类特征 -> 位置历史）
    // 使用聚类中心位置+大小的组合作为key，避免相同位置不同聚类的问题
    struct ClusterKey {
        Eigen::Vector3f center;    // 聚类中心（在某一参考帧中，用于初始匹配）
        size_t size;               // 聚类大小
        bool operator<(const ClusterKey& other) const {
            if (center.x() != other.center.x()) return center.x() < other.center.x();
            if (center.y() != other.center.y()) return center.y() < other.center.y();
            if (center.z() != other.center.z()) return center.z() < other.center.z();
            return size < other.size;
        }
    };
    
    // ✅ 方案4新增：聚类位置历史存储（最多保留每个聚类最近10帧位置）
    std::map<ClusterKey, std::deque<ClusterPositionRecord>> clusterPositionHistory_;
    static const int MAX_POSITION_HISTORY = 10;  // 每个聚类最多保留10帧位置
};

#endif // DYNAMIC_POINT_REMOVAL_H
