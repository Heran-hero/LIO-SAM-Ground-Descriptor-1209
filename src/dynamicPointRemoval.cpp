#include "dynamicPointRemoval.h"
#include <pcl/segmentation/sac_segmentation.h>
#include <pcl/filters/extract_indices.h>
#include <pcl/filters/voxel_grid.h>
#include <pcl/segmentation/extract_clusters.h>
#include <pcl/kdtree/kdtree.h>
#include <pcl/common/centroid.h>
#include <pcl/common/common.h>
#include <pcl/common/transforms.h>  // ✅ 新增：用于坐标转换
#include <algorithm>
#include <cmath>

// 构造函数 - 优化参数
DynamicPointRemoval::DynamicPointRemoval() 
    : groundThreshold(0.3), dbscanEps(0.3), dbscanMinPts(5), meanShiftBandwidth(0.3),
      maxHistorySize_(10)
{
    initializePatchworkParams();
}

// 初始化Patchwork++参数
void DynamicPointRemoval::initializePatchworkParams() {
    // Patchwork++ 默认参数
    sensor_height_ = 1.723;
    num_iter_ = 3;
    num_lpr_ = 20;
    num_min_pts_ = 10;
    th_seeds_ = 0.3;
    th_dist_ = 0.125;
    th_seeds_v_ = 0.25;
    th_dist_v_ = 0.1;
    max_range_ = 80.0;
    min_range_ = 2.7;
    uprightness_thr_ = 0.707;
    adaptive_seed_selection_margin_ = -1.2;
    
    // 同心圆模型参数
    num_zones_ = 4;
    num_sectors_each_zone_ = {16, 32, 54, 32};
    num_rings_each_zone_ = {2, 4, 4, 4};
    elevation_thr_ = {0.0, 0.0, 0.0, 0.0};
    flatness_thr_ = {0.0, 0.0, 0.0, 0.0};
    
    // 计算区域范围
    double min_range_z2_ = (7 * min_range_ + max_range_) / 8.0;
    double min_range_z3_ = (3 * min_range_ + max_range_) / 4.0;
    double min_range_z4_ = (min_range_ + max_range_) / 2.0;
    
    min_ranges_ = {min_range_, min_range_z2_, min_range_z3_, min_range_z4_};
    ring_sizes_ = {(min_range_z2_ - min_range_) / num_rings_each_zone_[0],
                  (min_range_z3_ - min_range_z2_) / num_rings_each_zone_[1],
                  (min_range_z4_ - min_range_z3_) / num_rings_each_zone_[2],
                  (max_range_ - min_range_z4_) / num_rings_each_zone_[3]};
    sector_sizes_ = {2 * M_PI / num_sectors_each_zone_[0], 2 * M_PI / num_sectors_each_zone_[1],
                    2 * M_PI / num_sectors_each_zone_[2], 2 * M_PI / num_sectors_each_zone_[3]};
    
    // 初始化同心圆模型
    for (int i = 0; i < num_zones_; i++) {
        Zone z;
        initialize_zone(z, num_sectors_each_zone_[i], num_rings_each_zone_[i]);
        ConcentricZoneModel_.push_back(z);
    }
    
    // 初始化地面法向量
    ground_normal_ = Eigen::Vector3f(0, 0, 1);
    
    // 初始化自适应阈值存储
    max_flatness_storage_ = 1000;
    max_elevation_storage_ = 1000;
    update_elevation_.resize(4);
    update_flatness_.resize(4);
}

// 地面分割 - 使用RANSAC平面分割 (未使用 - 已被Patchwork++替代)
/*
void DynamicPointRemoval::segmentGroundAndNonGround(const pcl::PointCloud<pcl::PointXYZI>::Ptr& inputCloud,
                                                   pcl::PointCloud<pcl::PointXYZI>::Ptr& groundCloud,
                                                   pcl::PointCloud<pcl::PointXYZI>::Ptr& nonGroundCloud)
{
    groundCloud->clear();
    nonGroundCloud->clear();

    if (inputCloud->empty()) return;

    // 使用RANSAC进行平面分割
    pcl::SACSegmentation<pcl::PointXYZI> seg;
    pcl::PointIndices::Ptr inliers(new pcl::PointIndices);
    pcl::ModelCoefficients::Ptr coefficients(new pcl::ModelCoefficients);

    seg.setOptimizeCoefficients(true);
    seg.setModelType(pcl::SACMODEL_PLANE);
    seg.setMethodType(pcl::SAC_RANSAC);
    seg.setMaxIterations(1000);
    seg.setDistanceThreshold(groundThreshold);

    seg.setInputCloud(inputCloud);
    seg.segment(*inliers, *coefficients);

    if (inliers->indices.empty()) {
        // 如果没有找到平面，将所有点作为非地面点
        *nonGroundCloud = *inputCloud;
        return;
    }

    // 分离地面点和非地面点
    pcl::ExtractIndices<pcl::PointXYZI> extract;
    extract.setInputCloud(inputCloud);
    extract.setIndices(inliers);
    extract.setNegative(false);
    extract.filter(*groundCloud);

    extract.setNegative(true);
    extract.filter(*nonGroundCloud);
}
*/

// 使用Patchwork++进行地面分割
void DynamicPointRemoval::segmentGroundAndNonGroundPatchwork(const pcl::PointCloud<pcl::PointXYZI>::Ptr& inputCloud,
                                                            pcl::PointCloud<pcl::PointXYZI>::Ptr& groundCloud,
                                                            pcl::PointCloud<pcl::PointXYZI>::Ptr& nonGroundCloud) {
    groundCloud->clear();
    nonGroundCloud->clear();
    ground_bin_map_.clear();  // 清空之前的地面bin信息
    
    if (inputCloud->empty()) return;
    
    // 1. 清空同心圆模型
    flush_patches(ConcentricZoneModel_);
    
    // 2. 将点云分配到同心圆模型
    pc2czm(*inputCloud, ConcentricZoneModel_, *nonGroundCloud);
    
    // 3. 对每个区域进行地面分割
    int concentric_idx = 0;
    for (int zone_idx = 0; zone_idx < num_zones_; ++zone_idx) {
        auto& zone = ConcentricZoneModel_[zone_idx];
        
        for (int ring_idx = 0; ring_idx < num_rings_each_zone_[zone_idx]; ++ring_idx) {
            for (int sector_idx = 0; sector_idx < num_sectors_each_zone_[zone_idx]; ++sector_idx) {
                
                if (zone[ring_idx][sector_idx].points.size() < num_min_pts_) {
                    *nonGroundCloud += zone[ring_idx][sector_idx];
                    continue;
                }
                
                // 按Z值排序
                std::sort(zone[ring_idx][sector_idx].points.begin(), 
                         zone[ring_idx][sector_idx].points.end(),
                         [](const pcl::PointXYZI& a, const pcl::PointXYZI& b) {
                             return a.z < b.z;
                         });
                
                // 分段地面拟合
                pcl::PointCloud<pcl::PointXYZI> regionwise_ground, regionwise_nonground;
                extract_piecewiseground(zone_idx, zone[ring_idx][sector_idx], 
                                      regionwise_ground, regionwise_nonground);
                
                // 计算地面平面参数
                estimate_plane(regionwise_ground);
                
                // 地面判断条件
                const double ground_uprightness = ground_normal_(2);
                const double ground_elevation = pc_mean_(2, 0);
                
                // 计算地面平坦度（最小奇异值）
                Eigen::Matrix3f cov;
                pcl::computeMeanAndCovarianceMatrix(regionwise_ground, cov, pc_mean_);
                Eigen::JacobiSVD<Eigen::MatrixXf> svd(cov, Eigen::ComputeFullU);
                Eigen::VectorXf singular_values = svd.singularValues();
                const double ground_flatness = singular_values.minCoeff();
                
                bool is_upright = ground_uprightness > uprightness_thr_;
                bool is_not_elevated = ground_elevation < elevation_thr_[std::min(concentric_idx, 3)];
                bool is_flat = ground_flatness < flatness_thr_[std::min(concentric_idx, 3)];
                
                // 收集数据用于自适应更新
                int ring_idx_for_update = std::min(concentric_idx, 3);
                if (is_upright && is_not_elevated) {
                    update_elevation_[ring_idx_for_update].push_back(ground_elevation);
                    update_flatness_[ring_idx_for_update].push_back(ground_flatness);
                }
                
                // 根据条件分类
                if (is_upright && (is_not_elevated || is_flat)) {
                    // 保存地面bin信息
                    GroundBinInfo bin_info;
                    bin_info.zone_idx = zone_idx;
                    bin_info.ring_idx = ring_idx;
                    bin_info.sector_idx = sector_idx;
                    
                    // 计算bin中心点
                    bin_info.bin_center = calculateBinCenter(zone_idx, ring_idx, sector_idx);
                    bin_info.bin_center(2) = pc_mean_(2, 0);  // 使用实际地面高程
                    
                    // 保存地面特征
                    bin_info.normal = ground_normal_;
                    bin_info.elevation = pc_mean_(2, 0);
                    bin_info.flatness = ground_flatness;
                    bin_info.roughness = calculateGroundRoughness(regionwise_ground);
                    bin_info.confidence = calculateBinConfidence(regionwise_ground, ground_flatness);
                    
                    // 保存几何特征
                    bin_info.area = calculateBinArea(zone_idx, ring_idx, sector_idx);
                    bin_info.point_count = regionwise_ground.size();
                    bin_info.is_reliable = (bin_info.confidence > 0.7);
                    bin_info.timestamp = ros::Time::now();
                    
                    // 添加到地图
                    ground_bin_map_.push_back(bin_info);
                    
                    *groundCloud += regionwise_ground;
                } else {
                    *nonGroundCloud += regionwise_ground;
                }
                
                *nonGroundCloud += regionwise_nonground;
            }
            concentric_idx++;
        }
    }
    
    // 更新自适应阈值
    updateElevationThreshold();
    updateFlatnessThreshold();
}

// 自适应DBSCAN聚类
std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> DynamicPointRemoval::adaptiveDBSCANClustering(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& nonGroundCloud)
{
    std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> clusters;
    
    if (nonGroundCloud->empty()) return clusters;

    // 创建KD树用于搜索
    pcl::search::KdTree<pcl::PointXYZI>::Ptr tree(new pcl::search::KdTree<pcl::PointXYZI>);
    tree->setInputCloud(nonGroundCloud);

    // 使用DBSCAN聚类
    std::vector<pcl::PointIndices> clusterIndices;
    pcl::EuclideanClusterExtraction<pcl::PointXYZI> ec;
    ec.setClusterTolerance(dbscanEps);
    ec.setMinClusterSize(dbscanMinPts);
    ec.setMaxClusterSize(25000);
    ec.setSearchMethod(tree);
    ec.setInputCloud(nonGroundCloud);
    ec.extract(clusterIndices);

    // 提取聚类
    for (const auto& indices : clusterIndices) {
        pcl::PointCloud<pcl::PointXYZI>::Ptr cluster(new pcl::PointCloud<pcl::PointXYZI>);
        for (int index : indices.indices) {
            cluster->push_back(nonGroundCloud->points[index]);
        }
        clusters.push_back(cluster);
    }

    return clusters;
}

// Mean Shift优化 - 简化版本，减少计算量 (未使用 - DBSCAN聚类已足够)
/*
std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> DynamicPointRemoval::meanShiftOptimization(
    const std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& clusters)
{
    std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr> optimizedClusters;
    
    for (const auto& cluster : clusters) {
        if (cluster->size() < 3) {
            optimizedClusters.push_back(cluster);
            continue;
        }

        // 对于小聚类，直接返回原聚类，减少计算
        if (cluster->size() < 20) {
            optimizedClusters.push_back(cluster);
            continue;
        }

        // 计算聚类中心
        Eigen::Vector4f centroid;
        pcl::compute3DCentroid(*cluster, centroid);

        // 简化的Mean Shift：只进行一次迭代
        pcl::PointCloud<pcl::PointXYZI>::Ptr optimizedCluster(new pcl::PointCloud<pcl::PointXYZI>);
        
        for (const auto& point : cluster->points) {
            pcl::PointXYZI optimizedPoint = point;
            
            // 计算到中心的距离
            float distance = sqrt(pow(point.x - centroid[0], 2) + 
                                pow(point.y - centroid[1], 2) + 
                                pow(point.z - centroid[2], 2));
            
            // 如果距离大于带宽，向中心移动（只移动一次）
            if (distance > meanShiftBandwidth) {
                float factor = meanShiftBandwidth / distance;
                optimizedPoint.x = centroid[0] + (point.x - centroid[0]) * factor;
                optimizedPoint.y = centroid[1] + (point.y - centroid[1]) * factor;
                optimizedPoint.z = centroid[2] + (point.z - centroid[2]) * factor;
            }
            
            optimizedCluster->push_back(optimizedPoint);
        }
        
        optimizedClusters.push_back(optimizedCluster);
    }

    return optimizedClusters;
}
*/

// 移除动态聚类 - 主要针对行人 (未使用 - 已被removeDynamicClustersWithGroundNormal替代)
/*
void DynamicPointRemoval::removeDynamicClusters(std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& clusters)
{
    // 基于聚类大小和形状过滤动态聚类
    auto it = clusters.begin();
    while (it != clusters.end()) {
        const auto& cluster = *it;
        
        // 过滤太小的聚类
        if (cluster->size() < 3) {
            it = clusters.erase(it);
            continue;
        }
        
        // 计算聚类的边界框
        pcl::PointXYZI minPt, maxPt;
        pcl::getMinMax3D(*cluster, minPt, maxPt);
        
        float width = maxPt.x - minPt.x;
        float height = maxPt.y - minPt.y;
        float depth = maxPt.z - minPt.z;
        
        // 过滤异常大的聚类（可能是车辆或建筑物）
        if (width > 5.0 || height > 5.0 || depth > 5.0) {
            it = clusters.erase(it);
            continue;
        }
        
        // 行人特征检测：高度1.2-2.2m，宽度0.2-1.0m，深度0.2-1.0m
        bool isPersonSize = (height >= 1.2 && height <= 2.2) && 
                           (width >= 0.2 && width <= 1.0) && 
                           (depth >= 0.2 && depth <= 1.0);
        
        // 如果符合行人尺寸，标记为动态（移除）
        if (isPersonSize) {
            it = clusters.erase(it);
            continue;
        }
        
        ++it;
    }
}
*/

// Patchwork++ 核心方法实现

// 初始化区域
void DynamicPointRemoval::initialize_zone(Zone &z, int num_sectors, int num_rings) {
    z.clear();
    pcl::PointCloud<pcl::PointXYZI> cloud;
    cloud.reserve(1000);
    Ring ring;
    for (int i = 0; i < num_sectors; i++) {
        ring.emplace_back(cloud);
    }
    for (int j = 0; j < num_rings; j++) {
        z.emplace_back(ring);
    }
}

// 清空所有区域
void DynamicPointRemoval::flush_patches(std::vector<Zone> &czm) {
    for (int k = 0; k < num_zones_; k++) {
        for (int i = 0; i < num_rings_each_zone_[k]; i++) {
            for (int j = 0; j < num_sectors_each_zone_[k]; j++) {
                if (!czm[k][i][j].points.empty()) czm[k][i][j].points.clear();
            }
        }
    }
}

// 将点云分配到同心圆模型
void DynamicPointRemoval::pc2czm(const pcl::PointCloud<pcl::PointXYZI> &src, 
                                 std::vector<Zone> &czm, 
                                 pcl::PointCloud<pcl::PointXYZI> &cloud_nonground) {
    for (int i = 0; i < src.size(); i++) {
        pcl::PointXYZI pt = src.points[i];
        
        double r = xy2radius(pt.x, pt.y);
        if ((r <= max_range_) && (r > min_range_)) {
            double theta = xy2theta(pt.x, pt.y);
            
            int zone_idx = 0;
            if (r < min_ranges_[1]) zone_idx = 0;
            else if (r < min_ranges_[2]) zone_idx = 1;
            else if (r < min_ranges_[3]) zone_idx = 2;
            else zone_idx = 3;
            
            int ring_idx = std::min(static_cast<int>(((r - min_ranges_[zone_idx]) / ring_sizes_[zone_idx])), 
                                   num_rings_each_zone_[zone_idx] - 1);
            int sector_idx = std::min(static_cast<int>((theta / sector_sizes_[zone_idx])), 
                                     num_sectors_each_zone_[zone_idx] - 1);
            
            czm[zone_idx][ring_idx][sector_idx].points.emplace_back(pt);
        } else {
            cloud_nonground.push_back(pt);
        }
    }
}

// 提取初始种子点
void DynamicPointRemoval::extract_initial_seeds(const int zone_idx, 
                                               const pcl::PointCloud<pcl::PointXYZI> &p_sorted,
                                               pcl::PointCloud<pcl::PointXYZI> &init_seeds) {
    init_seeds.points.clear();
    
    double sum = 0;
    int cnt = 0;
    
    int init_idx = 0;
    if (zone_idx == 0) {
        for (int i = 0; i < p_sorted.points.size(); i++) {
            if (p_sorted.points[i].z < adaptive_seed_selection_margin_ * sensor_height_) {
                ++init_idx;
            } else {
                break;
            }
        }
    }
    
    // 计算平均高度值
    for (int i = init_idx; i < p_sorted.points.size() && cnt < num_lpr_; i++) {
        sum += p_sorted.points[i].z;
        cnt++;
    }
    double lpr_height = cnt != 0 ? sum / cnt : 0;
    
    // 筛选种子点
    for (int i = 0; i < p_sorted.points.size(); i++) {
        if (p_sorted.points[i].z < lpr_height + th_seeds_) {
            init_seeds.points.push_back(p_sorted.points[i]);
        }
    }
}

// 估计地面平面
void DynamicPointRemoval::estimate_plane(const pcl::PointCloud<pcl::PointXYZI> &ground) {
    if (ground.points.size() < 3) return;
    
    Eigen::Matrix3f cov;
    pcl::computeMeanAndCovarianceMatrix(ground, cov, pc_mean_);
    
    // 奇异值分解
    Eigen::JacobiSVD<Eigen::MatrixXf> svd(cov, Eigen::ComputeFullU);
    Eigen::VectorXf singular_values = svd.singularValues();
    
    // 使用最小奇异值对应的向量作为法向量
    ground_normal_ = (svd.matrixU().col(2));
    
    if (ground_normal_(2) < 0) {
        for (int i = 0; i < 3; i++) ground_normal_(i) *= -1;
    }
    
    // 计算平面参数d
    Eigen::Vector3f seeds_mean = pc_mean_.head<3>();
    d_ = -(ground_normal_.transpose() * seeds_mean)(0, 0);
}

// 分段地面拟合
void DynamicPointRemoval::extract_piecewiseground(const int zone_idx, 
                                                 const pcl::PointCloud<pcl::PointXYZI> &src,
                                                 pcl::PointCloud<pcl::PointXYZI> &dst,
                                                 pcl::PointCloud<pcl::PointXYZI> &non_ground_dst) {
    dst.clear();
    non_ground_dst.clear();
    
    if (src.points.empty()) return;
    
    pcl::PointCloud<pcl::PointXYZI> ground_pc;
    
    // 提取初始种子点
    extract_initial_seeds(zone_idx, src, ground_pc);
    estimate_plane(ground_pc);
    
    // 点云转换为矩阵
    Eigen::MatrixXf points(src.points.size(), 3);
    int j = 0;
    for (const auto &p : src.points) {
        points.row(j++) << p.x, p.y, p.z;
    }
    
    // 迭代拟合
    for (int i = 0; i < num_iter_; i++) {
        ground_pc.clear();
        
        // 计算到平面的距离
        Eigen::VectorXf result = points * ground_normal_;
        
        // 阈值过滤
        for (int r = 0; r < result.rows(); r++) {
            if (i < num_iter_ - 1) {
                if (result[r] < th_dist_ - d_) {
                    ground_pc.points.push_back(src[r]);
                }
            } else { // 最后一次迭代
                if (result[r] < th_dist_ - d_) {
                    dst.points.push_back(src[r]);
                } else {
                    non_ground_dst.points.push_back(src[r]);
                }
            }
        }
        
        if (i < num_iter_ - 1) estimate_plane(ground_pc);
        else estimate_plane(dst);
    }
}

// 工具方法
double DynamicPointRemoval::xy2theta(const double &x, const double &y) {
    double angle = atan2(y, x);
    return angle > 0 ? angle : 2 * M_PI + angle;
}

double DynamicPointRemoval::xy2radius(const double &x, const double &y) {
    return sqrt(pow(x, 2) + pow(y, 2));
}

// 基于地面法向量的动态点移除 (未使用 - 该方法需要时间戳和位姿信息)
// ✅ 修复：此函数已不再使用，如果需要使用，需要传入位姿和时间戳参数
void DynamicPointRemoval::removeDynamicClustersWithGroundNormal(std::vector<pcl::PointCloud<pcl::PointXYZI>::Ptr>& clusters) {
    // ⚠️ 警告：此函数已废弃，isClusterDynamic需要位姿和时间戳参数
    // 如果需要使用此函数，请使用新的接口：isClusterDynamic(cluster, lidar_to_odom, currentTimestamp)
    ROS_WARN_ONCE("removeDynamicClustersWithGroundNormal is deprecated. Use separateStaticDynamicPoints instead.");
    
    auto it = clusters.begin();
    while (it != clusters.end()) {
        const auto& cluster = *it;
        
        // 过滤太小的聚类
        if (cluster->size() < 3) {
            it = clusters.erase(it);
            continue;
        }
        
        // ⚠️ 注意：此调用已不可用，因为isClusterDynamic需要位姿和时间戳
        // 如果此函数仍被调用，应该重构调用者使用新的接口
        // 临时解决方案：仅使用几何判定
        GeometryCheckResult geometryResult = isClusterDynamicByNormal(cluster);
        if (geometryResult.isDynamicCandidate && !geometryResult.isLargeStatic) {
            // 无法进行时序判定（缺少时间戳和位姿），保守判定为静态
            ++it;
        } else {
            ++it;
        }
    }
}

// ✅ 修复：按照用户需求的设计流程
// 1. 几何判断生成疑似动态簇
// 2. 对疑似动态簇进行时序验证
// 3. 根据时序验证结果最终判定
bool DynamicPointRemoval::isClusterDynamic(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
                                           const Eigen::Affine3f& lidar_to_odom,
                                           const ros::Time& currentTimestamp,
                                           bool* out_isGeometricCandidate,
                                           bool* out_isTemporalDynamic,
                                           double* out_maxSpeed,
                                           double* out_minDistance) {
    // ✅ 初始化输出参数
    if (out_isGeometricCandidate) *out_isGeometricCandidate = false;
    if (out_isTemporalDynamic) *out_isTemporalDynamic = false;
    if (out_maxSpeed) *out_maxSpeed = 0.0;
    if (out_minDistance) *out_minDistance = std::numeric_limits<double>::max();
    
    // ✅ 第一步：几何判断生成疑似动态簇
    GeometryCheckResult geometryResult = isClusterDynamicByNormal(cluster);
    bool isGeometricCandidate = geometryResult.isDynamicCandidate && !geometryResult.isLargeStatic;

    // ✅ 输出几何判定结果
    if (out_isGeometricCandidate) *out_isGeometricCandidate = isGeometricCandidate;

    // ✅ 静态大物体直接排除（不可能是动态）
    if (geometryResult.isLargeStatic) {
        return false;  // 静态物体
    }

    // ✅ 如果几何判断不是疑似动态，直接判定为静态
    if (!geometryResult.isDynamicCandidate) {
        return false;  // 不是疑似动态，判定为静态
    }

    // ✅ 第二步：对于疑似动态簇，进行时序验证（在世界坐标系中）
    // ✅ 修改：如果历史不足或位姿不足，无法进行时序验证，以几何判定结果为准
    // 因为几何判定已经提供了足够的判断依据，历史不足时应该信任几何判定结果
    if (cloudHistory_.size() < 2 || poseHistory_.size() < 2) {
        if (out_minDistance) *out_minDistance = -1.0;  // 标记为历史不足
        // ✅ 历史不足时，以几何判定结果为准：如果几何判定为疑似动态，则判定为动态
        return isGeometricCandidate;  // 返回几何判定的疑似动态结果
    }

    // ✅ 第三步：时序验证，最终判定（传入位姿和当前时间戳，在世界坐标系中计算）
    // isClusterDynamicByTemporal 返回 true 表示动态，false 表示静态
    double maxSpeed = 0.0, minDistance = std::numeric_limits<double>::max();
    bool foundInHistory = false;
    bool isDynamicByTemporal = isClusterDynamicByTemporal(cluster, lidar_to_odom, currentTimestamp,
                                                          &maxSpeed, nullptr, &minDistance, &foundInHistory);
    
    // ✅ 输出时序判定结果
    if (out_isTemporalDynamic) *out_isTemporalDynamic = isDynamicByTemporal;
    if (out_maxSpeed) *out_maxSpeed = maxSpeed;
    if (out_minDistance) *out_minDistance = minDistance;
    
    // ✅ 根据时序验证结果最终判定
    // 如果时序验证确认是静态（在世界坐标系中速度很低），判定为静态
    // 否则判定为动态
    return isDynamicByTemporal;
}

// ✅ 改进：基于地面高程的疑似动态聚类检测（移除法向量阈值判断）
DynamicPointRemoval::GeometryCheckResult DynamicPointRemoval::isClusterDynamicByNormal(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster) {
    GeometryCheckResult result;
    if (cluster->size() < 3) return result;
    
    // 1. 找到最相关的地面bin
    GroundBinInfo relevant_bin = findRelevantGroundBin(cluster);
    
    // 2. 计算聚类特征
    pcl::PointXYZI minPt, maxPt;
    pcl::getMinMax3D(*cluster, minPt, maxPt);
    
    float width = maxPt.x - minPt.x;
    float height = maxPt.y - minPt.y;
    float depth = maxPt.z - minPt.z;
    
    pcl::PointXYZI center = calculateClusterCenter(cluster);
    
    // 3. 根据地面bin信息调整检测参数
    double detection_sensitivity = calculateDetectionSensitivity(relevant_bin);
    
    // 4. 尺寸特征判断（添加车辆尺寸检测）
    bool isPersonSize = (height >= 1.0 * detection_sensitivity && height <= 2.5) && 
                       (width >= 0.1 && width <= 1.2 * detection_sensitivity) && 
                       (depth >= 0.1 && depth <= 1.2 * detection_sensitivity);
    
    bool isSmallObject = (width < 0.8 * detection_sensitivity && 
                         height < 0.8 * detection_sensitivity && 
                         depth < 0.8 * detection_sensitivity);
    
    // ✅ 新增：车辆尺寸检测（不依赖法向量）
    bool isVehicleSize = (height >= 1.2 && height <= 2.5) &&  // 车辆高度
                         ((width >= 1.0 && width <= 2.5 && depth >= 2.0 && depth <= 5.5) ||  // 长宽组合1
                          (depth >= 1.0 && depth <= 2.5 && width >= 2.0 && width <= 5.5));   // 长宽组合2
    
    // 5. ✅ 改进：使用自适应高度阈值（基于地面平坦度和粗糙度）
    double local_ground_height = relevant_bin.elevation;
    double adaptive_threshold = calculateAdaptiveHeightThreshold(relevant_bin);
    bool isElevated = (center.z > local_ground_height + adaptive_threshold) && 
                     (center.z < local_ground_height + 2.5);
    
    // ❌ 移除：不再使用法向量阈值判断
    // 法向量反映几何形状，而非运动性，因此不用于动态判断
    
    // 6. 地面粗糙度判断（用于调整检测参数）
    bool isOnRoughGround = (relevant_bin.roughness > 0.05);
    
    // 7. ✅ 改进：静态大物体过滤（使用简单的尺寸和高程判断，不依赖法向量）
    bool looksLikeWall = false;
    if (height > 2.8f && (width > 1.5f || depth > 1.5f)) {
        // ✅ 使用底部距离判断是否为墙体（代替法向量判断）
        double bottom_z = minPt.z;
        double ground_distance = std::abs(bottom_z - local_ground_height);
        bool isTallVertical = (height > 2.8f) && (ground_distance < 0.2);  // 底部接近地面
        double volume = std::max(width * height * depth, 1e-3f);
        double point_density = static_cast<double>(cluster->size()) / volume;
        bool isDense = point_density > 100.0;  // 点密度高
        looksLikeWall = isTallVertical && isDense;
    }

    if (looksLikeWall) {
        result.isLargeStatic = true;
        result.isDynamicCandidate = false;
        return result;
    }

    // 8. 其他大静态物体判断（不依赖法向量）
    bool isLargeStaticObject = false;
    if (height > 3.0f && (width > 3.0f || depth > 3.0f)) {
        double bottom_z = minPt.z;
        double ground_distance = std::abs(bottom_z - local_ground_height);
        bool isTallVertical = (height > 3.0f) && (ground_distance < 0.15);
        double volume = std::max(width * height * depth, 1e-3f);
        double point_density = static_cast<double>(cluster->size()) / volume;
        bool isDense = point_density > 120.0;
        isLargeStaticObject = isTallVertical && isDense;
    }
    result.isLargeStatic = isLargeStaticObject;

    result.center = center;

    // ✅ 改进：基于地面高程的物体底部距离验证（核心改进）
    bool hasValidGroundContact = validateClusterGroundContact(cluster, relevant_bin);

    // ✅ 改进：疑似动态聚类判断（不依赖法向量）
    // 人类候选：尺寸 + 高度 + 地面接触（严格）
    bool humanCandidate = (isPersonSize || isSmallObject) && 
                         isElevated && 
                         hasValidGroundContact &&  // ✅ 使用底部距离验证
                         !isLargeStaticObject;
    
    // ✅ 车辆候选：车辆尺寸 + 高度（放宽地面接触要求，因为车辆可能从不同角度扫描）
    // 对于车辆，如果尺寸和高度都符合，即使底部距离验证不完全满足，也倾向于判定为动态
    bool vehicleCandidateStrict = isVehicleSize && 
                                   isElevated && 
                                   hasValidGroundContact &&  // ✅ 严格版本
                                   !isLargeStaticObject;
    
    // ✅ 车辆宽松版本：允许底部距离验证有一定误差（车辆可能从顶部/侧面扫描）
    bool vehicleCandidateRelaxed = isVehicleSize && 
                                    isElevated && 
                                    // ✅ 放宽：不强制要求hasValidGroundContact，只要底部距离合理即可
                                    (hasValidGroundContact || (center.z > local_ground_height + 0.05 && center.z < local_ground_height + 2.5)) &&
                                    !isLargeStaticObject;

    // ✅ 综合判断：人类或车辆候选（优先使用严格版本，但允许宽松版本）
    bool basic_dynamic = humanCandidate || vehicleCandidateStrict || vehicleCandidateRelaxed;
    
    // ✅ 在粗糙地面上，降低动态判断的严格程度
    if (isOnRoughGround) {
        basic_dynamic = basic_dynamic || 
                       (((isPersonSize || isSmallObject || isVehicleSize) && 
                        isElevated && 
                        (hasValidGroundContact || (center.z > local_ground_height + 0.05 && center.z < local_ground_height + 2.5))) && 
                        !isLargeStaticObject);
    }

    result.isDynamicCandidate = basic_dynamic;
    return result;
}

// ✅ 改进：基于地面高程的物体底部距离验证（放宽阈值）
bool DynamicPointRemoval::validateClusterGroundContact(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
                                                       const GroundBinInfo& relevant_bin) {
    if (cluster->size() < 3) return false;
    
    // 1. 计算聚类底部点
    pcl::PointXYZI minPt, maxPt;
    pcl::getMinMax3D(*cluster, minPt, maxPt);
    double cluster_bottom = minPt.z;
    double cluster_top = maxPt.z;
    pcl::PointXYZI center = calculateClusterCenter(cluster);
    
    // 计算聚类尺寸（用于判断是否为大物体）
    double width = maxPt.x - minPt.x;
    double height = maxPt.y - minPt.y;
    double depth = maxPt.z - minPt.z;
    double cluster_size = std::max({width, height, depth});
    
    // 2. ✅ 使用两种方法计算距离（提高鲁棒性）
    Eigen::Vector3f bottom_point(minPt.x, minPt.y, minPt.z);
    Eigen::Vector3f ground_point = relevant_bin.bin_center;
    
    // 方法1：投影到法向量（考虑倾斜地面）
    Eigen::Vector3f vec_to_ground = bottom_point - ground_point;
    double ground_distance_projected = vec_to_ground.dot(relevant_bin.normal);
    
    // 方法2：直接Z方向距离（简单但有效）
    double ground_distance_z = bottom_point.z() - ground_point.z();
    
    // ✅ 使用较小的距离（更宽松）
    double ground_distance = std::min(std::abs(ground_distance_projected), std::abs(ground_distance_z));
    
    // ✅ 放宽阈值
    double contact_threshold = 0.5;  // 从0.25增加到0.5
    contact_threshold += (1.0 - relevant_bin.confidence) * 0.2;  // 从0.1增加到0.2
    
    if (relevant_bin.roughness > 0.05) {
        contact_threshold += 0.2;  // 从0.1增加到0.2
    }
    
    // ✅ 允许更大的接触范围：-0.2m到0.9m（进一步放宽，特别是对于车辆）
    // 对于车辆等大物体，底部可能不完全接触地面（由于扫描角度或地面不平）
    double max_allowed_distance = contact_threshold;
    // ✅ 对于大物体（可能是车辆），进一步放宽
    if (cluster_size > 2.0) {  // 大物体（可能是车辆）
        max_allowed_distance += 0.2;  // 额外放宽0.2m
    }
    
    bool hasValidGroundContact = (ground_distance >= -0.2 && ground_distance < max_allowed_distance);
    
    // ✅ 高度合理性验证（放宽）
    bool hasReasonableHeight = (cluster_top - cluster_bottom < 4.0) &&  // 从3.5改为4.0
                               (center.z < relevant_bin.elevation + 3.0);  // 从2.8改为3.0
    
    return hasValidGroundContact && hasReasonableHeight;
}

// ✅ 新增：计算自适应高度阈值（基于地面平坦度和粗糙度）
double DynamicPointRemoval::calculateAdaptiveHeightThreshold(const GroundBinInfo& bin_info) {
    double base_threshold = 0.1;  // 基础阈值
    
    // 1. 根据平坦度调整（平坦地面：严格；不平坦：宽松）
    if (bin_info.flatness < 0.01) {  // 非常平坦
        base_threshold = 0.15;  // 严格
    } else if (bin_info.flatness < 0.05) {  // 较平坦
        base_threshold = 0.2;
    } else {  // 粗糙
        base_threshold = 0.3;  // 宽松
    }
    
    // 2. 根据粗糙度调整
    if (bin_info.roughness > 0.05) {
        base_threshold += 0.1;  // 粗糙地面再放宽
    }
    
    // 3. 根据置信度调整（低置信度放宽）
    base_threshold += (1.0 - bin_info.confidence) * 0.1;
    
    // 限制阈值范围：0.1m - 0.5m
    return std::max(0.1, std::min(0.5, base_threshold));
}

// ✅ 方法一：基于点云匹配的时序一致性验证（标准方法）
// 直接检查聚类中的点是否在历史静态点云中存在，使用多帧一致性统计判断动态性
// 返回 true 表示动态，false 表示静态
bool DynamicPointRemoval::isClusterDynamicByTemporal(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
                                                     const Eigen::Affine3f& lidar_to_odom,
                                                     const ros::Time& currentTimestamp,
                                                     double* out_maxSpeed,
                                                     double* out_avgSpeed,
                                                     double* out_minDistance,
                                                     bool* out_foundInHistory) {
    // ✅ 初始化输出参数
    if (out_maxSpeed) *out_maxSpeed = 0.0;
    if (out_avgSpeed) *out_avgSpeed = 0.0;
    if (out_minDistance) *out_minDistance = std::numeric_limits<double>::max();
    if (out_foundInHistory) *out_foundInHistory = false;
    
    // ✅ 方案3修改：检查原始历史帧是否充足（使用原始历史而非静态历史）
    if (rawCloudHistory_.size() < 2 || rawPoseHistory_.size() < 2) {
        if (out_minDistance) *out_minDistance = -1.0;  // 标记为历史不足
        return false;  // 历史不足，保守判定为静态
    }
    
    // ✅ 步骤1：将当前聚类转换到世界坐标系
    pcl::PointCloud<pcl::PointXYZI>::Ptr clusterWorld(new pcl::PointCloud<pcl::PointXYZI>);
    pcl::transformPointCloud(*cluster, *clusterWorld, lidar_to_odom);
    
    if (clusterWorld->empty()) {
        return false;  // 空聚类，判定为静态
    }
    
    // ✅ 步骤2：计算聚类尺寸和类型（用于调整参数）
    pcl::PointXYZI minPt, maxPt;
    pcl::getMinMax3D(*cluster, minPt, maxPt);
    float width = maxPt.x - minPt.x;
    float height = maxPt.y - minPt.y;
    float depth = maxPt.z - minPt.z;
    bool isVehicleSize = (height >= 1.2 && height <= 2.5) && 
                        ((width >= 1.0 && width <= 2.5 && depth >= 2.0 && depth <= 5.5) || 
                         (depth >= 1.0 && depth <= 2.5 && width >= 2.0 && width <= 5.5));
    
    // ✅ 步骤3：时序一致性检查参数
    const double matchDistanceThreshold = 0.3;  // 30cm匹配阈值（在历史帧中找到对应点的距离阈值）
    const double matchRatioThreshold = 0.3;     // 30%匹配比例（至少30%的点匹配才认为在历史帧中找到）
    const int framesToCheck = 5;                // 检查最近5帧历史
    const double consistencyThreshold = 0.6;    // 60%一致性阈值（在60%以上的历史帧中找到匹配 → 静态）
    
    // ✅ 方案3+4新增：计算当前聚类中心（世界坐标系），用于运动模式分析
    pcl::PointXYZI center_curr = calculateClusterCenter(cluster);
    Eigen::Vector3f center_curr_vec(center_curr.x, center_curr.y, center_curr.z);
    Eigen::Vector3f center_curr_world = lidar_to_odom * center_curr_vec;
    
    // ✅ 方案4新增：查找聚类位置历史
    ClusterKey clusterKey;
    clusterKey.center = center_curr_world;
    clusterKey.size = cluster->size();
    
    // 查找匹配的历史记录
    std::deque<ClusterPositionRecord>* positionHistory = nullptr;
    double minMatchDist = std::numeric_limits<double>::max();
    
    for (auto& histPair : clusterPositionHistory_) {
        if (histPair.second.empty()) continue;
        
        const auto& lastRecord = histPair.second.back();
        double dist = (center_curr_world - lastRecord.position).head<2>().norm();
        double sizeDiff = std::abs(static_cast<int>(clusterKey.size) - static_cast<int>(lastRecord.clusterSize));
        
        // 距离 < 1m 且大小相似（差异 < 30%）
        if (dist < 1.0 && sizeDiff < clusterKey.size * 0.3) {
            if (dist < minMatchDist) {
                minMatchDist = dist;
                positionHistory = &histPair.second;
            }
        }
    }
    
    // ✅ 方案4新增：如果有足够的位置历史，进行运动模式分析
    bool hasMotionPattern = false;
    MotionPattern motionPattern;
    
    if (positionHistory != nullptr && positionHistory->size() >= 2) {
        // 构建位置和时间戳向量
        std::vector<Eigen::Vector3f> positions;
        std::vector<double> timestamps;
        
        for (const auto& record : *positionHistory) {
            positions.push_back(record.position);
            timestamps.push_back(record.timestamp.toSec());
        }
        // 添加当前帧
        positions.push_back(center_curr_world);
        timestamps.push_back(currentTimestamp.toSec());
        
        // 分析运动模式
        motionPattern = analyzeMotionPattern(positions, timestamps);
        hasMotionPattern = true;
        
        // ✅ 基于运动模式判定：如果速度高且一致运动，判定为动态
        if (motionPattern.avgSpeed > 1.0 && motionPattern.isConsistentMotion) {
            if (out_maxSpeed) *out_maxSpeed = motionPattern.maxSpeed;
            if (out_avgSpeed) *out_avgSpeed = motionPattern.avgSpeed;
            if (out_minDistance) *out_minDistance = minMatchDist;
            if (out_foundInHistory) *out_foundInHistory = true;
            return true;  // 明确的动态运动模式
        }
        
        // ✅ 位置方差很小且速度低 → 静态
        if (motionPattern.positionVariance < 0.1 && motionPattern.avgSpeed < 0.3) {
            if (out_maxSpeed) *out_maxSpeed = motionPattern.avgSpeed;
            if (out_avgSpeed) *out_avgSpeed = motionPattern.avgSpeed;
            if (out_minDistance) *out_minDistance = minMatchDist;
            if (out_foundInHistory) *out_foundInHistory = true;
            return false;  // 明确静态（位置稳定）
        }
    }
    
    // ✅ 步骤4：在多个历史帧中检查点云匹配情况（方案3：使用原始历史）
    int historySize = static_cast<int>(rawCloudHistory_.size());  // 改为 rawCloudHistory_
    int startIdx = std::max(0, historySize - framesToCheck);
    
    int matchCount = 0;        // 在历史帧中找到匹配的帧数
    int totalChecked = 0;      // 实际检查的历史帧数
    double minDistance = std::numeric_limits<double>::max();  // 所有历史帧中的最小距离
    double maxDistance = 0.0;   // 所有历史帧中的最大距离
    std::vector<double> frameDistances;  // 存储每帧的最小距离
    std::vector<double> frameTimeDiffs;  // ✅ 方案4新增：存储时间差，用于速度计算
    
    // ✅ 遍历历史帧进行匹配检查（方案3：使用原始历史）
    for (int i = startIdx; i < historySize; ++i) {
        // ✅ 检查历史帧、位姿和时间戳的同步性（使用原始历史）
        if (rawCloudHistory_[i]->empty() ||  // 改为 rawCloudHistory_
            i >= static_cast<int>(rawPoseHistory_.size()) ||  // 改为 rawPoseHistory_
            i >= static_cast<int>(rawTimeHistory_.size())) {  // 改为 rawTimeHistory_
            continue;
        }
        
        totalChecked++;
        
        // ✅ 方案4新增：计算时间差（用于速度计算）
        double timeDiff = (currentTimestamp - rawTimeHistory_[i]).toSec();  // 改为 rawTimeHistory_
        if (timeDiff <= 0.0 || timeDiff > 10.0) {  // 过滤异常时间差
            continue;
        }
        frameTimeDiffs.push_back(timeDiff);
        
        // ✅ 将历史帧转换到世界坐标系（使用原始历史的位姿）
        const Eigen::Affine3f& hist_lidar_to_odom = rawPoseHistory_[i].transform;  // 改为 rawPoseHistory_
        pcl::PointCloud<pcl::PointXYZI>::Ptr hist_cloud_world(new pcl::PointCloud<pcl::PointXYZI>);
        pcl::transformPointCloud(*rawCloudHistory_[i], *hist_cloud_world, hist_lidar_to_odom);  // 改为 rawCloudHistory_
        
        if (hist_cloud_world->empty()) {
            continue;
        }
        
        // ✅ 创建KdTree用于快速最近邻搜索
        pcl::KdTreeFLANN<pcl::PointXYZI> kdtree;
        kdtree.setInputCloud(hist_cloud_world);
        
        // ✅ 检查聚类中的点是否在历史帧中存在
        int pointsMatched = 0;  // 在当前历史帧中匹配的点数
        double frameMinDistance = std::numeric_limits<double>::max();  // 当前帧的最小距离
        
        // ✅ 对聚类中的每个点进行匹配检查（采样以提高效率）
        int sampleStep = std::max(1, static_cast<int>(clusterWorld->size() / 50));  // 最多检查50个点
        int sampledPoints = 0;
        
        for (size_t j = 0; j < clusterWorld->size(); j += sampleStep) {
            const auto& point = clusterWorld->points[j];
            sampledPoints++;
            
            // ✅ 在历史帧中搜索最近邻点（XY平面距离，忽略Z方向）
            std::vector<int> pointIdxNKNSearch(1);
            std::vector<float> pointNKNSquaredDistance(1);
            
            if (kdtree.nearestKSearch(point, 1, pointIdxNKNSearch, pointNKNSquaredDistance) > 0) {
                // ✅ 计算XY平面距离（忽略Z方向）
                const auto& nearestPoint = hist_cloud_world->points[pointIdxNKNSearch[0]];
                Eigen::Vector2f pointXY(point.x, point.y);
                Eigen::Vector2f nearestXY(nearestPoint.x, nearestPoint.y);
                double distanceXY = (pointXY - nearestXY).norm();
                
                // ✅ 判断是否匹配
                if (distanceXY < matchDistanceThreshold) {
                    pointsMatched++;
                }
                
                // ✅ 更新当前帧的最小距离
                if (distanceXY < frameMinDistance) {
                    frameMinDistance = distanceXY;
                }
            }
        }
        
        // ✅ 计算匹配比例（基于采样点数）
        double matchRatio = (sampledPoints > 0) ? 
                           static_cast<double>(pointsMatched) / sampledPoints : 0.0;
        
        // ✅ 方案4新增：计算速度（基于位置变化和时间差）
        double estimatedSpeed = 0.0;
        if (frameMinDistance < std::numeric_limits<double>::max() && 
            frameTimeDiffs.size() > 0 && 
            (i - startIdx) < static_cast<int>(frameTimeDiffs.size())) {
            double timeDiff = frameTimeDiffs[i - startIdx];
            if (timeDiff > 0.01 && timeDiff < 2.0) {  // 合理的时间差范围
                estimatedSpeed = frameMinDistance / timeDiff;
            }
        }
        
        // ✅ 方案4修改：如果匹配比例高，但速度超过阈值，不认为是静态匹配
        // 这可以避免快速移动的动态物体被误判为静态
        const double maxStaticSpeed = 0.5;  // 静态物体的最大速度阈值（m/s）
        bool isValidMatch = (matchRatio >= matchRatioThreshold);
        
        // ✅ 如果速度过快，即使有匹配也认为可能是动态物体
        if (estimatedSpeed > maxStaticSpeed) {
            // 降低匹配置信度：如果速度 > 1.0 m/s，完全不信任匹配
            if (estimatedSpeed > 1.0) {
                isValidMatch = false;
            } else {
                // 速度在 0.5-1.0 m/s 之间，需要更高的匹配比例
                isValidMatch = (matchRatio >= 0.5);  // 提高阈值到50%
            }
        }
        
        // ✅ 如果匹配比例足够高且速度合理，认为在历史帧中找到了对应
        if (isValidMatch) {
            matchCount++;
            frameDistances.push_back(frameMinDistance);
            
            // ✅ 更新全局最小和最大距离
            if (frameMinDistance < minDistance) {
                minDistance = frameMinDistance;
            }
            if (frameMinDistance > maxDistance) {
                maxDistance = frameMinDistance;
            }
        } else {
            // ✅ 即使在历史帧中没找到足够的匹配，也记录距离（用于判断）
            frameDistances.push_back(frameMinDistance);
            if (frameMinDistance < minDistance) {
                minDistance = frameMinDistance;
            }
        }
    }
    
    // ✅ 步骤5：计算时序一致性比率
    double consistencyRatio = (totalChecked > 0) ? 
                              static_cast<double>(matchCount) / totalChecked : 0.0;
    
    // ✅ 更新输出参数
    if (out_minDistance) *out_minDistance = minDistance;
    if (out_foundInHistory) *out_foundInHistory = (matchCount > 0);
    
    // ✅ 步骤6：基于时序一致性判定动态性
    // ✅ 标准判定规则：
    // 1. 一致性高（大部分历史帧都能找到匹配） + 距离近 → 静态（时序一致）
    // 2. 一致性低（很少历史帧找到匹配）或距离远 → 动态（时序不一致）
    
    // ✅ 判定规则1：明确的静态证据（时序一致）
    // 在60%以上的历史帧中都能找到匹配，且最小距离 < 30cm → 静态
    if (consistencyRatio >= consistencyThreshold && minDistance < matchDistanceThreshold) {
        // ✅ 计算粗略速度（用于统计，不影响判定）
        if (totalChecked > 0 && frameDistances.size() >= 2) {
            // 计算平均距离变化率作为粗略速度估计
            double avgDistance = 0.0;
            for (double d : frameDistances) {
                avgDistance += d;
            }
            avgDistance /= frameDistances.size();
            
            double estimatedSpeed = avgDistance / 0.1;  // 假设帧间隔约0.1秒
            if (out_maxSpeed) *out_maxSpeed = estimatedSpeed;
            if (out_avgSpeed) *out_avgSpeed = estimatedSpeed;
        }
        return false;  // 静态（时序一致）
    }
    
    // ✅ 判定规则2：明确的动态证据（时序不一致）
    // 一致性 < 30% 或最小距离 > 80cm → 动态
    if (consistencyRatio < 0.3 || minDistance > 0.8) {
        // ✅ 计算粗略速度（基于最小距离和时间间隔）
        if (minDistance < std::numeric_limits<double>::max()) {
            double timeDiff = (totalChecked > 1) ? 0.1 * totalChecked : 0.1;  // 粗略时间差
            double estimatedSpeed = minDistance / timeDiff;
            if (out_maxSpeed) *out_maxSpeed = estimatedSpeed;
            if (out_avgSpeed) *out_avgSpeed = estimatedSpeed;
        }
        return true;  // 动态（时序不一致）
    }
    
    // ✅ 判定规则3：中间情况（一致性中等，距离中等）
    // 需要结合距离和一致性进行判断
    
    // ✅ 子规则3.1：距离很近但一致性中等 → 可能是静态（测量误差）
    if (minDistance < 0.4 && consistencyRatio >= 0.4) {
        double estimatedSpeed = minDistance / 0.1;
        if (out_maxSpeed) *out_maxSpeed = estimatedSpeed;
        if (out_avgSpeed) *out_avgSpeed = estimatedSpeed;
        return false;  // 距离很近 → 静态
    }
    
    // ✅ 子规则3.2：距离中等且一致性中等 → 根据物体类型判断
    if (minDistance >= 0.3 && minDistance <= 0.7 && consistencyRatio >= 0.3 && consistencyRatio < 0.6) {
        if (isVehicleSize) {
            // ✅ 车辆尺寸：距离中等更可能是静态（位置略有变化）
            double estimatedSpeed = minDistance / 0.1;
            if (out_maxSpeed) *out_maxSpeed = estimatedSpeed;
            if (out_avgSpeed) *out_avgSpeed = estimatedSpeed;
            return false;  // 车辆距离中等 → 保守判定为静态
        } else {
            // ✅ 小物体：距离中等更可能是动态（在移动）
            double estimatedSpeed = minDistance / 0.1;
            if (out_maxSpeed) *out_maxSpeed = estimatedSpeed;
            if (out_avgSpeed) *out_avgSpeed = estimatedSpeed;
            return true;  // 小物体距离中等 → 可能是动态
        }
    }
    
    // ✅ 判定规则4：找不到匹配的处理（保守策略）
    if (matchCount == 0) {
        // ✅ 如果是车辆尺寸，找不到匹配可能是新出现的静态车辆，保守判定为静态
        if (isVehicleSize) {
            if (out_minDistance) *out_minDistance = minDistance;
            if (out_foundInHistory) *out_foundInHistory = false;
            return false;  // 车辆尺寸但找不到匹配 → 保守判定为静态
        }
        // ✅ 小物体找不到匹配 → 可能是动态物体
        double estimatedSpeed = (minDistance < std::numeric_limits<double>::max()) ? 
                               minDistance / 0.1 : 0.0;
        if (out_maxSpeed) *out_maxSpeed = estimatedSpeed;
        if (out_avgSpeed) *out_avgSpeed = estimatedSpeed;
        return true;  // 动态
    }
    
    // ✅ 默认情况：根据距离判断（保守策略）
    // 如果距离 < 50cm，判定为静态；否则判定为动态
    double estimatedSpeed = minDistance / 0.1;
    if (out_maxSpeed) *out_maxSpeed = estimatedSpeed;
    if (out_avgSpeed) *out_avgSpeed = estimatedSpeed;
    
    return (minDistance > 0.5);  // 距离 > 50cm → 动态；否则 → 静态
}

// 计算聚类中心
pcl::PointXYZI DynamicPointRemoval::calculateClusterCenter(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster) {
    pcl::PointXYZI center;
    center.x = center.y = center.z = 0.0;
    
    for (const auto& point : cluster->points) {
        center.x += point.x;
        center.y += point.y;
        center.z += point.z;
    }
    
    center.x /= cluster->size();
    center.y /= cluster->size();
    center.z /= cluster->size();
    
    return center;
}

// ✅ 改进：更新历史点云（带时间戳和位姿用于世界坐标系计算）
void DynamicPointRemoval::updateCloudHistory(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cloud, 
                                            const ros::Time& timestamp,
                                            const Eigen::Affine3f& lidar_to_odom) {
    if (cloud->empty()) return;
    
    // 降采样以减少内存使用
    pcl::PointCloud<pcl::PointXYZI>::Ptr downsampled(new pcl::PointCloud<pcl::PointXYZI>);
    
    // 使用体素滤波降采样
    pcl::VoxelGrid<pcl::PointXYZI> voxelFilter;
    voxelFilter.setInputCloud(cloud);
    voxelFilter.setLeafSize(0.2f, 0.2f, 0.2f);  // 20cm体素大小
    voxelFilter.filter(*downsampled);
    
    // 添加到历史
    cloudHistory_.push_back(downsampled);
    timeHistory_.push_back(timestamp);  // ✅ 存储时间戳
    
    // ✅ 新增：存储位姿历史
    PoseRecord pose_record;
    pose_record.transform = lidar_to_odom;
    pose_record.timestamp = timestamp;
    poseHistory_.push_back(pose_record);
    
    // 维护历史帧数量
    if (cloudHistory_.size() > static_cast<size_t>(maxHistorySize_)) {
        cloudHistory_.pop_front();
        timeHistory_.pop_front();  // ✅ 同时移除时间戳
        poseHistory_.pop_front();  // ✅ 同步删除位姿历史
    }
}

// ✅ 方案3新增：更新原始点云历史（在动态移除之前调用）
void DynamicPointRemoval::updateRawCloudHistory(const pcl::PointCloud<pcl::PointXYZI>::Ptr& rawCloud,
                                                 const ros::Time& timestamp,
                                                 const Eigen::Affine3f& lidar_to_odom) {
    if (rawCloud->empty()) return;
    
    // 降采样以减少内存使用（体素大小可以比静态历史稍大，因为需要保留更多信息）
    pcl::PointCloud<pcl::PointXYZI>::Ptr downsampled(new pcl::PointCloud<pcl::PointXYZI>);
    
    // 使用体素滤波降采样
    pcl::VoxelGrid<pcl::PointXYZI> voxelFilter;
    voxelFilter.setInputCloud(rawCloud);
    voxelFilter.setLeafSize(0.25f, 0.25f, 0.25f);  // 25cm体素大小（比静态历史的20cm稍大）
    voxelFilter.filter(*downsampled);
    
    // 添加到原始历史
    rawCloudHistory_.push_back(downsampled);
    rawTimeHistory_.push_back(timestamp);
    
    // ✅ 存储位姿历史
    PoseRecord pose_record;
    pose_record.transform = lidar_to_odom;
    pose_record.timestamp = timestamp;
    rawPoseHistory_.push_back(pose_record);
    
    // 维护历史帧数量
    if (rawCloudHistory_.size() > static_cast<size_t>(maxHistorySize_)) {
        rawCloudHistory_.pop_front();
        rawTimeHistory_.pop_front();
        rawPoseHistory_.pop_front();
    }
}

// 计算均值和标准差
void DynamicPointRemoval::calcMeanStdev(const std::vector<double>& vec, double& mean, double& stdev) {
    if (vec.size() <= 1) {
        mean = 0;
        stdev = 0;
        return;
    }
    
    mean = std::accumulate(vec.begin(), vec.end(), 0.0) / vec.size();
    
    stdev = 0;
    for (size_t i = 0; i < vec.size(); i++) {
        stdev += (vec[i] - mean) * (vec[i] - mean);
    }
    stdev /= (vec.size() - 1);
    stdev = sqrt(stdev);
}

// 更新高程阈值
void DynamicPointRemoval::updateElevationThreshold() {
    for (int i = 0; i < 4; i++) {
        if (update_elevation_[i].empty()) continue;
        
        double update_mean = 0.0, update_stdev = 0.0;
        calcMeanStdev(update_elevation_[i], update_mean, update_stdev);
        
        if (i == 0) {
            elevation_thr_[i] = update_mean + 3.0 * update_stdev;
            sensor_height_ = -update_mean;  // 更新传感器高度
        } else {
            elevation_thr_[i] = update_mean + 2.0 * update_stdev;
        }
        
        // 限制存储数量
        int exceed_num = update_elevation_[i].size() - max_elevation_storage_;
        if (exceed_num > 0) {
            update_elevation_[i].erase(update_elevation_[i].begin(), 
                                      update_elevation_[i].begin() + exceed_num);
        }
    }
}

// 更新平坦度阈值
void DynamicPointRemoval::updateFlatnessThreshold() {
    for (int i = 0; i < 4; i++) {
        if (update_flatness_[i].empty()) continue;
        if (update_flatness_[i].size() <= 1) continue;
        
        double update_mean = 0.0, update_stdev = 0.0;
        calcMeanStdev(update_flatness_[i], update_mean, update_stdev);
        flatness_thr_[i] = update_mean + update_stdev;
        
        // 限制存储数量
        int exceed_num = update_flatness_[i].size() - max_flatness_storage_;
        if (exceed_num > 0) {
            update_flatness_[i].erase(update_flatness_[i].begin(), 
                                     update_flatness_[i].begin() + exceed_num);
        }
    }
}

// 计算bin中心点
Eigen::Vector3f DynamicPointRemoval::calculateBinCenter(int zone_idx, int ring_idx, int sector_idx) {
    // 计算bin的几何中心
    double r_min = min_ranges_[zone_idx] + ring_idx * ring_sizes_[zone_idx];
    double r_max = min_ranges_[zone_idx] + (ring_idx + 1) * ring_sizes_[zone_idx];
    double r_center = (r_min + r_max) / 2.0;
    
    double theta_min = sector_idx * sector_sizes_[zone_idx];
    double theta_max = (sector_idx + 1) * sector_sizes_[zone_idx];
    double theta_center = (theta_min + theta_max) / 2.0;
    
    Eigen::Vector3f center;
    center.x() = r_center * cos(theta_center);
    center.y() = r_center * sin(theta_center);
    center.z() = 0.0;  // 将在后续更新为实际地面高程
    
    return center;
}

// 计算地面粗糙度
double DynamicPointRemoval::calculateGroundRoughness(const pcl::PointCloud<pcl::PointXYZI>& ground_points) {
    if (ground_points.size() < 3) return 0.0;
    
    // 计算点到拟合平面的平均距离
    double total_distance = 0.0;
    for (const auto& point : ground_points.points) {
        Eigen::Vector3f p(point.x, point.y, point.z);
        double distance = std::abs(ground_normal_.dot(p) + d_);
        total_distance += distance;
    }
    
    return total_distance / ground_points.size();
}

// 计算bin置信度
double DynamicPointRemoval::calculateBinConfidence(const pcl::PointCloud<pcl::PointXYZI>& ground_points, double flatness) {
    double point_score = std::min(1.0, ground_points.size() / 50.0);  // 点数评分
    double flatness_score = std::max(0.0, 1.0 - flatness / 0.1);     // 平坦度评分
    double roughness_score = std::max(0.0, 1.0 - calculateGroundRoughness(ground_points) / 0.05);
    
    return (point_score + flatness_score + roughness_score) / 3.0;
}

// 计算bin覆盖面积
double DynamicPointRemoval::calculateBinArea(int zone_idx, int ring_idx, int sector_idx) {
    double r_min = min_ranges_[zone_idx] + ring_idx * ring_sizes_[zone_idx];
    double r_max = min_ranges_[zone_idx] + (ring_idx + 1) * ring_sizes_[zone_idx];
    double sector_angle = sector_sizes_[zone_idx];
    
    // 扇形面积计算
    double area = 0.5 * sector_angle * (r_max * r_max - r_min * r_min);
    return area;
}

// 根据聚类位置找到最相关的地面bin
DynamicPointRemoval::GroundBinInfo DynamicPointRemoval::findRelevantGroundBin(const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster) {
    if (ground_bin_map_.empty()) {
        // 返回安全的默认值
        GroundBinInfo default_bin;
        default_bin.zone_idx = 0;
        default_bin.ring_idx = 0;
        default_bin.sector_idx = 0;
        default_bin.bin_center = Eigen::Vector3f(0, 0, 0);
        default_bin.normal = Eigen::Vector3f(0, 0, 1);  // 默认垂直向上
        default_bin.elevation = 0.0;
        default_bin.flatness = 0.0;
        default_bin.roughness = 0.0;
        default_bin.confidence = 0.5;
        default_bin.area = 1.0;
        default_bin.point_count = 0;
        default_bin.is_reliable = false;
        default_bin.timestamp = ros::Time::now();
        return default_bin;
    }
    
    // 计算聚类中心
    pcl::PointXYZI cluster_center = calculateClusterCenter(cluster);
    Eigen::Vector3f center(cluster_center.x, cluster_center.y, cluster_center.z);
    
    double best_score = 0.0;
    GroundBinInfo best_bin;
    // 初始化为安全的默认值
    best_bin.zone_idx = 0;
    best_bin.ring_idx = 0;
    best_bin.sector_idx = 0;
    best_bin.bin_center = Eigen::Vector3f(0, 0, 0);
    best_bin.normal = Eigen::Vector3f(0, 0, 1);
    best_bin.elevation = 0.0;
    best_bin.flatness = 0.0;
    best_bin.roughness = 0.0;
    best_bin.confidence = 0.5;
    best_bin.area = 1.0;
    best_bin.point_count = 0;
    best_bin.is_reliable = false;
    best_bin.timestamp = ros::Time::now();
    
    for (const auto& bin_info : ground_bin_map_) {
        if (!bin_info.is_reliable) continue;
        
        // 计算距离
        double distance = (center - bin_info.bin_center).norm();
        
        // 计算角度相关性（考虑传感器视角）
        double angle_factor = 1.0;
        if (distance > 0) {
            Eigen::Vector3f direction = (center - bin_info.bin_center).normalized();
            double angle = std::acos(std::abs(direction.dot(Eigen::Vector3f(0, 0, 1))));
            angle_factor = std::cos(angle);  // 垂直方向权重更高
        }
        
        // 综合评分：距离、置信度、角度相关性
        double score = bin_info.confidence * angle_factor / (1.0 + distance * 0.1);
        
        if (score > best_score) {
            best_score = score;
            best_bin = bin_info;
        }
    }
    
    return best_bin;
}

// 计算检测敏感度
double DynamicPointRemoval::calculateDetectionSensitivity(const GroundBinInfo& bin_info) {
    double base_sensitivity = 1.0;
    
    // 根据地面平坦度调整
    if (bin_info.flatness > 0.1) {
        base_sensitivity *= 0.8;  // 粗糙地面降低敏感度
    }
    
    // 根据地面置信度调整
    base_sensitivity *= bin_info.confidence;
    
    // 根据地面粗糙度调整
    if (bin_info.roughness > 0.05) {
        base_sensitivity *= 0.85;  // 粗糙地面降低敏感度
    }
    
    return std::max(0.3, std::min(1.0, base_sensitivity));
}

// 计算角度阈值
double DynamicPointRemoval::calculateAngleThreshold(const GroundBinInfo& bin_info) {
    double base_threshold = 20.0;//60
    
    // 根据地面平坦度调整
    if (bin_info.flatness > 0.1) {
        base_threshold = 10.0;  // 粗糙地面降低角度阈值//50
    }
    
    // 根据地面法向量偏离程度调整
    double vertical_component = std::abs(bin_info.normal(2));
    if (vertical_component < 0.9) {  // 坡地
        base_threshold = 15.0;  // 坡地降低角度阈值//45
    }
    
    return base_threshold;
}

// ✅ 新增：分析多帧运动模式（用于更准确的动态判断）
DynamicPointRemoval::MotionPattern DynamicPointRemoval::analyzeMotionPattern(
    const std::vector<Eigen::Vector3f>& positions,
    const std::vector<double>& timestamps) {
    
    MotionPattern pattern;
    pattern.maxSpeed = 0.0;
    pattern.avgSpeed = 0.0;
    pattern.isConsistentMotion = false;
    pattern.motionDirection = 0.0;
    
    if (positions.size() < 2) {
        return pattern;
    }
    
    std::vector<double> speeds;
    std::vector<double> directions;
    
    // ✅ 计算相邻帧之间的速度和方向
    for (size_t i = 0; i < positions.size() - 1; ++i) {
        Eigen::Vector2f displacement = positions[i+1].head<2>() - positions[i].head<2>();
        double distance = displacement.norm();
        double timeDiff = std::abs(timestamps[i+1] - timestamps[i]);
        
        if (timeDiff > 0.05) {
            double speed = distance / timeDiff;
            speeds.push_back(speed);
            pattern.maxSpeed = std::max(pattern.maxSpeed, speed);
            
            // ✅ 计算运动方向
            if (distance > 0.1) {  // 至少移动10cm才计算方向
                double direction = std::atan2(displacement.y(), displacement.x());
                directions.push_back(direction);
            }
        }
    }
    
    // ✅ 计算平均速度
    if (!speeds.empty()) {
        double sumSpeed = 0.0;
        for (double speed : speeds) {
            sumSpeed += speed;
        }
        pattern.avgSpeed = sumSpeed / speeds.size();
    }
    
    // ✅ 判断是否一致运动：速度持续且方向一致
    if (speeds.size() >= 2) {
        // 检查速度是否持续（变化不大）
        double speedVariance = 0.0;
        for (double speed : speeds) {
            speedVariance += std::pow(speed - pattern.avgSpeed, 2);
        }
        speedVariance /= speeds.size();
        bool speedConsistent = speedVariance < 1.0;  // 速度方差 < 1.0 (m/s)^2
        
        // 检查方向是否一致（角度差不大）
        bool directionConsistent = true;
        if (directions.size() >= 2) {
            for (size_t i = 0; i < directions.size() - 1; ++i) {
                double angleDiff = std::abs(directions[i+1] - directions[i]);
                if (angleDiff > M_PI) angleDiff = 2 * M_PI - angleDiff;
                if (angleDiff > M_PI / 4) {  // 角度差 > 45度
                    directionConsistent = false;
                    break;
                }
            }
        }
        
        pattern.isConsistentMotion = speedConsistent && directionConsistent && 
                                      pattern.avgSpeed > 0.5;  // 平均速度 > 0.5 m/s
    }
    
    // ✅ 计算平均运动方向
    if (!directions.empty()) {
        // 使用单位向量求平均方向
        double sumSin = 0.0, sumCos = 0.0;
        for (double dir : directions) {
            sumSin += std::sin(dir);
            sumCos += std::cos(dir);
        }
        pattern.motionDirection = std::atan2(sumSin / directions.size(), 
                                              sumCos / directions.size());
    }
    
    // ✅ 方案4新增：计算加速度（速度变化率）
    pattern.acceleration = 0.0;
    if (speeds.size() >= 2) {
        double maxAccel = 0.0;
        for (size_t i = 1; i < speeds.size(); ++i) {
            double timeDiff = std::abs(timestamps[i+1] - timestamps[i-1]);  // 两帧的时间差
            if (timeDiff > 0.01 && timeDiff < 2.0) {
                double accel = std::abs(speeds[i] - speeds[i-1]) / (timeDiff / 2.0);
                if (accel > maxAccel) maxAccel = accel;
            }
        }
        pattern.acceleration = maxAccel;
    }
    
    // ✅ 方案4新增：计算位置方差（用于判断位置稳定性）
    pattern.positionVariance = 0.0;
    if (positions.size() >= 2) {
        Eigen::Vector3f meanPos = Eigen::Vector3f::Zero();
        for (const auto& pos : positions) {
            meanPos += pos;
        }
        meanPos /= positions.size();
        
        double variance = 0.0;
        for (const auto& pos : positions) {
            double dist = (pos - meanPos).head<2>().norm();  // XY平面距离
            variance += dist * dist;
        }
        variance /= positions.size();
        pattern.positionVariance = variance;
    }
    
    return pattern;
}

// ✅ 新增：提取地面描述子（用于回环检测）
GroundDescriptor DynamicPointRemoval::extractGroundDescriptor() const {
    GroundDescriptor desc;
    desc.timestamp = ros::Time::now();
    desc.is_valid = false;
    
    if (ground_bin_map_.empty()) {
        // 返回默认描述子（无效）
        desc.mean_normal = Eigen::Vector3f(0, 0, 1);
        desc.mean_elevation = 0.0;
        desc.mean_flatness = 1.0;
        desc.mean_roughness = 0.0;
        desc.elevation_variance = 0.0;
        desc.elevation_range = 0.0;
        return desc;
    }
    
    // ✅ 步骤1：筛选可靠的地面bin
    std::vector<GroundBinInfo> reliable_bins;
    for (const auto& bin : ground_bin_map_) {
        if (bin.is_reliable && bin.point_count > 0 && bin.area > 0.1) {
            reliable_bins.push_back(bin);
        }
    }
    
    if (reliable_bins.size() < 5) {
        // 可靠bin太少，返回无效描述子
        return desc;
    }
    
    desc.is_valid = true;
    
    // ✅ 步骤2：计算全局统计特征
    double sum_elevation = 0.0;
    double sum_flatness = 0.0;
    double sum_roughness = 0.0;
    Eigen::Vector3f sum_normal = Eigen::Vector3f::Zero();
    std::vector<double> elevations;
    std::vector<double> flatnesses;
    std::vector<double> normal_zs;
    
    double min_elev = std::numeric_limits<double>::max();
    double max_elev = std::numeric_limits<double>::lowest();
    
    for (const auto& bin : reliable_bins) {
        sum_elevation += bin.elevation;
        sum_flatness += bin.flatness;
        sum_roughness += bin.roughness;
        sum_normal += bin.normal * bin.confidence;  // 加权平均（置信度高的权重更大）
        
        elevations.push_back(bin.elevation);
        flatnesses.push_back(bin.flatness);
        normal_zs.push_back(bin.normal(2));
        
        if (bin.elevation < min_elev) min_elev = bin.elevation;
        if (bin.elevation > max_elev) max_elev = bin.elevation;
    }
    
    size_t bin_count = reliable_bins.size();
    desc.mean_elevation = sum_elevation / bin_count;
    desc.mean_flatness = sum_flatness / bin_count;
    desc.mean_roughness = sum_roughness / bin_count;
    desc.mean_normal = (sum_normal / bin_count).normalized();
    desc.elevation_range = max_elev - min_elev;
    
    // 计算高程方差
    if (elevations.size() > 1) {
        double sum_sq_diff = 0.0;
        for (double e : elevations) {
            double diff = e - desc.mean_elevation;
            sum_sq_diff += diff * diff;
        }
        desc.elevation_variance = sum_sq_diff / elevations.size();
    }
    
    // ✅ 步骤3：构建直方图（归一化到[0,1]）
    const int hist_bins = 10;
    
    // 高程直方图
    if (desc.elevation_range > 1e-6) {
        for (double e : elevations) {
            int bin_idx = std::min(static_cast<int>((e - min_elev) / desc.elevation_range * hist_bins), hist_bins - 1);
            if (bin_idx >= 0 && bin_idx < hist_bins) {
                desc.elevation_histogram[bin_idx] += 1.0;
            }
        }
        // 归一化
        for (auto& val : desc.elevation_histogram) {
            val /= elevations.size();
        }
    }
    
    // 平坦度直方图
    if (!flatnesses.empty()) {
        double min_flat = *std::min_element(flatnesses.begin(), flatnesses.end());
        double max_flat = *std::max_element(flatnesses.begin(), flatnesses.end());
        double flat_range = max_flat - min_flat;
        
        if (flat_range > 1e-6) {
            for (double f : flatnesses) {
                int bin_idx = std::min(static_cast<int>((f - min_flat) / flat_range * hist_bins), hist_bins - 1);
                if (bin_idx >= 0 && bin_idx < hist_bins) {
                    desc.flatness_histogram[bin_idx] += 1.0;
                }
            }
            // 归一化
            for (auto& val : desc.flatness_histogram) {
                val /= flatnesses.size();
            }
        }
    }
    
    // 法向量Z分量直方图（表示地面倾斜程度）
    if (!normal_zs.empty()) {
        double min_z = *std::min_element(normal_zs.begin(), normal_zs.end());
        double max_z = *std::max_element(normal_zs.begin(), normal_zs.end());
        double z_range = max_z - min_z;
        
        if (z_range > 1e-6) {
            for (double z : normal_zs) {
                int bin_idx = std::min(static_cast<int>((z - min_z) / z_range * hist_bins), hist_bins - 1);
                if (bin_idx >= 0 && bin_idx < hist_bins) {
                    desc.normal_z_histogram[bin_idx] += 1.0;
                }
            }
            // 归一化
            for (auto& val : desc.normal_z_histogram) {
                val /= normal_zs.size();
            }
        }
    }
    
    // ✅ 步骤4：提取关键地面区域（最平坦的前5个区域）
    std::vector<std::pair<double, GroundBinInfo>> sorted_bins;
    for (const auto& bin : reliable_bins) {
        if (bin.area > 0.5) {  // 面积大于0.5平方米的区域
            sorted_bins.push_back({bin.flatness, bin});
        }
    }
    
    // 按平坦度排序（从小到大，平坦度越小越平坦）
    std::sort(sorted_bins.begin(), sorted_bins.end(),
              [](const auto& a, const auto& b) { return a.first < b.first; });
    
    int num_key_regions = std::min(5, static_cast<int>(sorted_bins.size()));
    desc.key_regions.reserve(num_key_regions);
    
    for (int i = 0; i < num_key_regions; ++i) {
        GroundDescriptor::KeyGroundRegion region;
        const auto& bin = sorted_bins[i].second;
        region.center = bin.bin_center;
        region.elevation = bin.elevation;
        region.flatness = bin.flatness;
        region.area = bin.area;
        region.confidence = bin.confidence;
        desc.key_regions.push_back(region);
    }
    
    return desc;
}

// ✅ 方案4新增：更新聚类位置历史
void DynamicPointRemoval::updateClusterPositionHistory(
    const pcl::PointCloud<pcl::PointXYZI>::Ptr& cluster,
    const Eigen::Affine3f& lidar_to_odom,
    const ros::Time& timestamp) {
    
    if (cluster->empty()) return;
    
    // 计算聚类中心（世界坐标系）
    pcl::PointXYZI center_lidar = calculateClusterCenter(cluster);
    Eigen::Vector3f center_lidar_vec(center_lidar.x, center_lidar.y, center_lidar.z);
    Eigen::Vector3f center_world = lidar_to_odom * center_lidar_vec;
    
    // 创建聚类key（用于匹配历史记录）
    ClusterKey key;
    key.center = center_world;
    key.size = cluster->size();
    
    // 简化匹配：查找最近的聚类历史（基于位置和大小）
    ClusterKey matchedKey = key;
    double minDistance = std::numeric_limits<double>::max();
    bool foundMatch = false;
    
    for (const auto& histPair : clusterPositionHistory_) {
        if (histPair.second.empty()) continue;
        
        const auto& lastRecord = histPair.second.back();
        Eigen::Vector3f lastPos = lastRecord.position;
        double dist = (center_world - lastPos).head<2>().norm();  // XY平面距离
        double sizeDiff = std::abs(static_cast<int>(key.size) - static_cast<int>(lastRecord.clusterSize));
        
        // 距离 < 1m 且大小相似（差异 < 30%）认为是同一聚类
        if (dist < 1.0 && sizeDiff < key.size * 0.3) {
            if (dist < minDistance) {
                minDistance = dist;
                matchedKey = histPair.first;
                foundMatch = true;
            }
        }
    }
    
    // 如果没找到匹配，创建新的历史记录（使用当前key）
    if (!foundMatch) {
        matchedKey = key;
    }
    
    // 添加位置记录
    ClusterPositionRecord record;
    record.position = center_world;
    record.timestamp = timestamp;
    record.clusterId = 0;  // 不需要具体ID
    record.clusterSize = cluster->size();
    
    clusterPositionHistory_[matchedKey].push_back(record);
    
    // 维护历史数量
    if (clusterPositionHistory_[matchedKey].size() > MAX_POSITION_HISTORY) {
        clusterPositionHistory_[matchedKey].pop_front();
    }
    
    // 清理过旧的历史（超过5秒没有更新）
    auto it = clusterPositionHistory_.begin();
    while (it != clusterPositionHistory_.end()) {
        if (it->second.empty()) {
            it = clusterPositionHistory_.erase(it);
        } else {
            double timeSinceLast = (timestamp - it->second.back().timestamp).toSec();
            if (timeSinceLast > 5.0) {  // 5秒没有更新，删除历史
                it = clusterPositionHistory_.erase(it);
            } else {
                ++it;
            }
        }
    }
}
