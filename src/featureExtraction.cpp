#include "utility.h"
#include "lio_sam/cloud_info.h"
#include "lio_sam/GroundDescriptor.h"
#include "dynamicPointRemoval.h"
#include "geometry_msgs/Vector3.h"
#include "geometry_msgs/Point.h"
#include <set>
#include <cmath>

struct smoothness_t{ 
    float value;
    size_t ind;
};

struct by_value{ 
    bool operator()(smoothness_t const &left, smoothness_t const &right) { 
        return left.value < right.value;
    }
};

class FeatureExtraction : public ParamServer
{

public:

    ros::Subscriber subLaserCloudInfo;

    ros::Publisher pubLaserCloudInfo;
    ros::Publisher pubCornerPoints;
    ros::Publisher pubSurfacePoints;
    ros::Publisher pubStaticCloud;
    ros::Publisher pubDynamicCloud;
    ros::Publisher pubGroundCloud;
    ros::Publisher pubNonGroundCloud;
    ros::Publisher pubGroundDescriptor;

    pcl::PointCloud<PointType>::Ptr extractedCloud;
    pcl::PointCloud<PointType>::Ptr cornerCloud;
    pcl::PointCloud<PointType>::Ptr surfaceCloud;

    // 动态点移除相关
    pcl::PointCloud<PointType>::Ptr staticCloud;
    pcl::PointCloud<PointType>::Ptr dynamicCloud;
    pcl::PointCloud<PointType>::Ptr groundCloud;
    pcl::PointCloud<PointType>::Ptr nonGroundCloud;
    
    pcl::VoxelGrid<PointType> downSizeFilter;

    lio_sam::cloud_info cloudInfo;
    std_msgs::Header cloudHeader;

    std::vector<smoothness_t> cloudSmoothness;
    float *cloudCurvature;
    int *cloudNeighborPicked;
    int *cloudLabel;

    // 动态点移除模块
    DynamicPointRemoval dynamicRemover;
    
    // ✅ 新增：动态点索引记录（用于标记动态点）
    std::set<size_t> dynamicPointIndices_;  // 存储动态点在 extractedCloud 中的索引
    static constexpr float DYNAMIC_POINT_INTENSITY = 999.0f;  // 动态点的intensity标记值

    FeatureExtraction() : dynamicRemover()
    {
        subLaserCloudInfo = nh.subscribe<lio_sam::cloud_info>("lio_sam/deskew/cloud_info", 1, &FeatureExtraction::laserCloudInfoHandler, this, ros::TransportHints().tcpNoDelay());

        pubLaserCloudInfo = nh.advertise<lio_sam::cloud_info> ("lio_sam/feature/cloud_info", 1);
        pubCornerPoints = nh.advertise<sensor_msgs::PointCloud2>("lio_sam/feature/cloud_corner", 1);
        pubSurfacePoints = nh.advertise<sensor_msgs::PointCloud2>("lio_sam/feature/cloud_surface", 1);
        pubStaticCloud = nh.advertise<sensor_msgs::PointCloud2>("lio_sam/feature/static_cloud", 1);
        pubDynamicCloud = nh.advertise<sensor_msgs::PointCloud2>("lio_sam/feature/dynamic_cloud", 1);
        pubGroundCloud = nh.advertise<sensor_msgs::PointCloud2>("lio_sam/feature/ground_cloud", 1);
        pubNonGroundCloud = nh.advertise<sensor_msgs::PointCloud2>("lio_sam/feature/non_ground_cloud", 1);
        pubGroundDescriptor = nh.advertise<lio_sam::GroundDescriptor>("lio_sam/feature/ground_descriptor", 1);
        
        initializationValue();
    }

    ~FeatureExtraction()
    {
        // 释放动态分配的内存
        if (cloudCurvature) {
            delete[] cloudCurvature;
            cloudCurvature = nullptr;
        }
        if (cloudNeighborPicked) {
            delete[] cloudNeighborPicked;
            cloudNeighborPicked = nullptr;
        }
        if (cloudLabel) {
            delete[] cloudLabel;
            cloudLabel = nullptr;
        }
    }

    void initializationValue()
    {
        cloudSmoothness.resize(N_SCAN*Horizon_SCAN);

        downSizeFilter.setLeafSize(odometrySurfLeafSize, odometrySurfLeafSize, odometrySurfLeafSize);

        extractedCloud.reset(new pcl::PointCloud<PointType>());
        cornerCloud.reset(new pcl::PointCloud<PointType>());
        surfaceCloud.reset(new pcl::PointCloud<PointType>());
        staticCloud.reset(new pcl::PointCloud<PointType>());
        dynamicCloud.reset(new pcl::PointCloud<PointType>());
        groundCloud.reset(new pcl::PointCloud<PointType>());
        nonGroundCloud.reset(new pcl::PointCloud<PointType>());

        // 初始化为最大可能大小，后续会动态调整
        cloudCurvature = new float[N_SCAN*Horizon_SCAN];
        cloudNeighborPicked = new int[N_SCAN*Horizon_SCAN];
        cloudLabel = new int[N_SCAN*Horizon_SCAN];
    }

    void laserCloudInfoHandler(const lio_sam::cloud_infoConstPtr& msgIn)
    {
        cloudInfo = *msgIn; // new cloud info
        cloudHeader = msgIn->header; // new cloud header
        pcl::fromROSMsg(msgIn->cloud_deskewed, *extractedCloud); // new cloud for extraction

        // 动态点移除流程
        removeDynamicPoints();

        calculateSmoothness();

        markOccludedPoints();

        extractFeatures();

        publishFeatureCloud();
    }

    void calculateSmoothness()
    {
        int cloudSize = extractedCloud->points.size();
        int cloudInfoSize = cloudInfo.pointRange.size();
        
        // 添加边界检查
        if (cloudSize != cloudInfoSize) {
            ROS_ERROR("Cloud size mismatch: extractedCloud=%d, cloudInfo=%d", cloudSize, cloudInfoSize);
            return;
        }
        
        for (int i = 5; i < cloudSize - 5; i++)
        {
            // 确保索引在有效范围内
            if (i-5 < 0 || i+5 >= cloudInfoSize) continue;
            
            float diffRange = cloudInfo.pointRange[i-5] + cloudInfo.pointRange[i-4]
                            + cloudInfo.pointRange[i-3] + cloudInfo.pointRange[i-2]
                            + cloudInfo.pointRange[i-1] - cloudInfo.pointRange[i] * 10
                            + cloudInfo.pointRange[i+1] + cloudInfo.pointRange[i+2]
                            + cloudInfo.pointRange[i+3] + cloudInfo.pointRange[i+4]
                            + cloudInfo.pointRange[i+5];            

            cloudCurvature[i] = diffRange*diffRange;//diffX * diffX + diffY * diffY + diffZ * diffZ;

            cloudNeighborPicked[i] = 0;
            cloudLabel[i] = 0;
            // cloudSmoothness for sorting
            cloudSmoothness[i].value = cloudCurvature[i];
            cloudSmoothness[i].ind = i;
        }
    }

    void markOccludedPoints()
    {
        int cloudSize = extractedCloud->points.size();
        int cloudInfoSize = cloudInfo.pointRange.size();
        
        // 添加边界检查
        if (cloudSize != cloudInfoSize) {
            ROS_ERROR("Cloud size mismatch in markOccludedPoints: extractedCloud=%d, cloudInfo=%d", cloudSize, cloudInfoSize);
            return;
        }
        
        // mark occluded points and parallel beam points
        for (int i = 5; i < cloudSize - 6; ++i)
        {
            // 确保索引在有效范围内
            if (i < 0 || i+1 >= cloudInfoSize) continue;
            
            // occluded points
            float depth1 = cloudInfo.pointRange[i];
            float depth2 = cloudInfo.pointRange[i+1];
            int columnDiff = std::abs(int(cloudInfo.pointColInd[i+1] - cloudInfo.pointColInd[i]));

            if (columnDiff < 10){
                // 10 pixel diff in range image
                if (depth1 - depth2 > 0.3){
                    // 确保索引不越界
                    for (int j = -5; j <= 0; ++j) {
                        if (i + j >= 0 && i + j < cloudSize) {
                            cloudNeighborPicked[i + j] = 1;
                        }
                    }
                }else if (depth2 - depth1 > 0.3){
                    // 确保索引不越界
                    for (int j = 1; j <= 6; ++j) {
                        if (i + j >= 0 && i + j < cloudSize) {
                            cloudNeighborPicked[i + j] = 1;
                        }
                    }
                }
            }
            // parallel beam
            if (i-1 >= 0 && i+1 < cloudInfoSize) {
                float diff1 = std::abs(float(cloudInfo.pointRange[i-1] - cloudInfo.pointRange[i]));
                float diff2 = std::abs(float(cloudInfo.pointRange[i+1] - cloudInfo.pointRange[i]));

                if (diff1 > 0.02 * cloudInfo.pointRange[i] && diff2 > 0.02 * cloudInfo.pointRange[i])
                    cloudNeighborPicked[i] = 1;
            }
        }
    }

    void extractFeatures()
    {
        // ✅ 验证：确保extractedCloud是静态点云（不应该包含动态点）
        static int verifyCount = 0;
        if (++verifyCount % 100 == 0) {
            ROS_INFO("Feature extraction (frame %d): extractedCloud size=%zu, staticCloud size=%zu, dynamicCloud size=%zu", 
                     verifyCount, extractedCloud->size(), staticCloud->size(), dynamicCloud->size());
            // ✅ extractedCloud应该等于staticCloud
            if (extractedCloud->size() != staticCloud->size()) {
                ROS_WARN("WARNING: extractedCloud size != staticCloud size! "
                         "extractedCloud=%zu, staticCloud=%zu. "
                         "This may cause ghosting in the map!", 
                         extractedCloud->size(), staticCloud->size());
            }
            // ✅ 确保extractedCloud不为空
            if (extractedCloud->empty()) {
                ROS_ERROR("ERROR: extractedCloud is empty! Cannot extract features.");
                return;
            }
        }
        
        cornerCloud->clear();
        surfaceCloud->clear();

        pcl::PointCloud<PointType>::Ptr surfaceCloudScan(new pcl::PointCloud<PointType>());
        pcl::PointCloud<PointType>::Ptr surfaceCloudScanDS(new pcl::PointCloud<PointType>());

        for (int i = 0; i < N_SCAN; i++)
        {
            surfaceCloudScan->clear();

            for (int j = 0; j < 6; j++)
            {

                int sp = (cloudInfo.startRingIndex[i] * (6 - j) + cloudInfo.endRingIndex[i] * j) / 6;
                int ep = (cloudInfo.startRingIndex[i] * (5 - j) + cloudInfo.endRingIndex[i] * (j + 1)) / 6 - 1;

                if (sp >= ep)
                    continue;

                std::sort(cloudSmoothness.begin()+sp, cloudSmoothness.begin()+ep, by_value());

                int largestPickedNum = 0;
                for (int k = ep; k >= sp; k--)
                {
                    int ind = cloudSmoothness[k].ind;
                    if (cloudNeighborPicked[ind] == 0 && cloudCurvature[ind] > edgeThreshold)
                    {
                        // ✅ 新增：如果是动态点，标记intensity为999.0
                        if (dynamicPointIndices_.find(ind) != dynamicPointIndices_.end()) {
                            extractedCloud->points[ind].intensity = DYNAMIC_POINT_INTENSITY;  // 标记为动态点
                        }
                        
                        largestPickedNum++;
                        if (largestPickedNum <= 20){
                            cloudLabel[ind] = 1;
                            cornerCloud->push_back(extractedCloud->points[ind]);
                        } else {
                            break;
                        }

                        cloudNeighborPicked[ind] = 1;
                        for (int l = 1; l <= 5; l++)
                        {
                            int columnDiff = std::abs(int(cloudInfo.pointColInd[ind + l] - cloudInfo.pointColInd[ind + l - 1]));
                            if (columnDiff > 10)
                                break;
                            cloudNeighborPicked[ind + l] = 1;
                        }
                        for (int l = -1; l >= -5; l--)
                        {
                            int columnDiff = std::abs(int(cloudInfo.pointColInd[ind + l] - cloudInfo.pointColInd[ind + l + 1]));
                            if (columnDiff > 10)
                                break;
                            cloudNeighborPicked[ind + l] = 1;
                        }
                    }
                }

                for (int k = sp; k <= ep; k++)
                {
                    int ind = cloudSmoothness[k].ind;
                    if (cloudNeighborPicked[ind] == 0 && cloudCurvature[ind] < surfThreshold)
                    {
                        // ✅ 新增：如果是动态点，标记intensity为999.0
                        if (dynamicPointIndices_.find(ind) != dynamicPointIndices_.end()) {
                            extractedCloud->points[ind].intensity = DYNAMIC_POINT_INTENSITY;  // 标记为动态点
                        }

                        cloudLabel[ind] = -1;
                        cloudNeighborPicked[ind] = 1;

                        for (int l = 1; l <= 5; l++) {

                            int columnDiff = std::abs(int(cloudInfo.pointColInd[ind + l] - cloudInfo.pointColInd[ind + l - 1]));
                            if (columnDiff > 10)
                                break;

                            cloudNeighborPicked[ind + l] = 1;
                        }
                        for (int l = -1; l >= -5; l--) {

                            int columnDiff = std::abs(int(cloudInfo.pointColInd[ind + l] - cloudInfo.pointColInd[ind + l + 1]));
                            if (columnDiff > 10)
                                break;

                            cloudNeighborPicked[ind + l] = 1;
                        }
                    }
                }

                for (int k = sp; k <= ep; k++)
                {
                    if (cloudLabel[k] <= 0){
                        surfaceCloudScan->push_back(extractedCloud->points[k]);
                    }
                }
            }

            surfaceCloudScanDS->clear();
            downSizeFilter.setInputCloud(surfaceCloudScan);
            downSizeFilter.filter(*surfaceCloudScanDS);

            *surfaceCloud += *surfaceCloudScanDS;
        }
    }

    void freeCloudInfoMemory()
    {
        cloudInfo.startRingIndex.clear();
        cloudInfo.endRingIndex.clear();
        cloudInfo.pointColInd.clear();
        cloudInfo.pointRange.clear();
    }

    void publishFeatureCloud()
    {
        // free cloud info memory
        freeCloudInfoMemory();
        // save newly extracted features
        cloudInfo.cloud_corner  = publishCloud(pubCornerPoints,  cornerCloud,  cloudHeader.stamp, lidarFrame);
        cloudInfo.cloud_surface = publishCloud(pubSurfacePoints, surfaceCloud, cloudHeader.stamp, lidarFrame);
        
        // ✅ 新增：提取并发布地面描述子
        GroundDescriptor groundDesc = dynamicRemover.extractGroundDescriptor();
        lio_sam::GroundDescriptor groundDescMsg;
        groundDescMsg.is_valid = groundDesc.is_valid;
        groundDescMsg.timestamp = groundDesc.timestamp;
        
        if (groundDesc.is_valid) {
            // 转换全局统计特征
            groundDescMsg.mean_normal.x = groundDesc.mean_normal.x();
            groundDescMsg.mean_normal.y = groundDesc.mean_normal.y();
            groundDescMsg.mean_normal.z = groundDesc.mean_normal.z();
            groundDescMsg.mean_elevation = groundDesc.mean_elevation;
            groundDescMsg.mean_flatness = groundDesc.mean_flatness;
            groundDescMsg.mean_roughness = groundDesc.mean_roughness;
            groundDescMsg.elevation_variance = groundDesc.elevation_variance;
            groundDescMsg.elevation_range = groundDesc.elevation_range;
            
            // 转换直方图
            for (size_t i = 0; i < groundDesc.elevation_histogram.size() && i < 10; ++i) {
                groundDescMsg.elevation_histogram[i] = groundDesc.elevation_histogram[i];
            }
            for (size_t i = 0; i < groundDesc.flatness_histogram.size() && i < 10; ++i) {
                groundDescMsg.flatness_histogram[i] = groundDesc.flatness_histogram[i];
            }
            for (size_t i = 0; i < groundDesc.normal_z_histogram.size() && i < 10; ++i) {
                groundDescMsg.normal_z_histogram[i] = groundDesc.normal_z_histogram[i];
            }
            
            // 转换关键地面区域
            for (const auto& region : groundDesc.key_regions) {
                geometry_msgs::Point center;
                center.x = region.center.x();
                center.y = region.center.y();
                center.z = region.center.z();
                groundDescMsg.key_region_centers.push_back(center);
                groundDescMsg.key_region_elevations.push_back(region.elevation);
                groundDescMsg.key_region_flatnesses.push_back(region.flatness);
                groundDescMsg.key_region_areas.push_back(region.area);
                groundDescMsg.key_region_confidences.push_back(region.confidence);
            }
        }
        
        pubGroundDescriptor.publish(groundDescMsg);
        
        // publish to mapOptimization
        pubLaserCloudInfo.publish(cloudInfo);
    }

    // 动态点移除主函数
    void removeDynamicPoints()
    {
        // 1. 点云去畸变 (已在imageProjection中完成)
        
        // ✅ 方案3新增：在动态移除之前，先保存原始点云历史（用于时序验证）
        // 必须在separateStaticDynamicPoints之前调用，确保历史中包含所有点（包括动态点）
        Eigen::Affine3f lidar_to_odom = Eigen::Affine3f::Identity();
        if (cloudInfo.odomAvailable) {
            // 使用initialGuess构建变换矩阵（LiDAR -> Odom）
            lidar_to_odom = pcl::getTransformation(
                cloudInfo.initialGuessX, cloudInfo.initialGuessY, cloudInfo.initialGuessZ,
                cloudInfo.initialGuessRoll, cloudInfo.initialGuessPitch, cloudInfo.initialGuessYaw
            );
        }
        // ✅ 保存原始点云历史（包含所有点，包括后续可能被判为动态的点）
        dynamicRemover.updateRawCloudHistory(extractedCloud, cloudHeader.stamp, lidar_to_odom);
        
        // 2. 使用Patchwork++进行地面分割
        segmentGroundAndNonGroundPatchwork();
        
        // 3. 非地面点自适应DBSCAN聚类
        std::vector<pcl::PointCloud<PointType>::Ptr> clusters = 
            dynamicRemover.adaptiveDBSCANClustering(nonGroundCloud);
        
        // 注意：lidar_to_odom 已在上面计算，这里可以重用
        
        // 4. 分离静态和动态聚类（传入位姿和当前时间戳，在世界坐标系中计算）
        separateStaticDynamicPoints(clusters, lidar_to_odom, cloudHeader.stamp);
        
        // 5. 检查静态点云是否为空
        if (staticCloud->empty()) {
            ROS_WARN("Static cloud is empty, using original extracted cloud");
            // 如果静态点云为空，使用原始点云
            return;
        }
        
        // 6. 重建cloudInfo以匹配静态点云
        rebuildCloudInfoForStaticCloud();
        
        // 7. ✅ 修复：在重建后，extractedCloud应该是排序后的staticCloud
        // rebuildCloudInfoForStaticCloud()内部已经重新排序了staticCloud（第592行）
        // 所以这里直接复制即可
        *extractedCloud = *staticCloud;
        
        // ✅ 验证：确保extractedCloud和staticCloud一致
        if (extractedCloud->size() != staticCloud->size()) {
            ROS_ERROR("extractedCloud size mismatch after rebuild: extractedCloud=%zu, staticCloud=%zu", 
                     extractedCloud->size(), staticCloud->size());
        }
        
        // 8. 同步 cloudInfo 中的去畸变点云，让下游模块使用已过滤的静态点
        pcl::toROSMsg(*staticCloud, cloudInfo.cloud_deskewed);
        cloudInfo.cloud_deskewed.header.stamp = cloudHeader.stamp;
        cloudInfo.cloud_deskewed.header.frame_id = lidarFrame;

        // 9. 发布结果
        publishDynamicRemovalResults();

        // 10. 更新历史帧信息用于时序一致性验证（仅使用静态点，传入位姿）
        updateCloudHistory(lidar_to_odom);
    }

    // 使用Patchwork++进行地面分割
    void segmentGroundAndNonGroundPatchwork()
    {
        groundCloud->clear();
        nonGroundCloud->clear();
        dynamicRemover.segmentGroundAndNonGroundPatchwork(extractedCloud, groundCloud, nonGroundCloud);
    }

    // 原RANSAC地面分割（保留作为备用）(未使用 - 已被Patchwork++替代)
    /*
    void segmentGroundAndNonGround()
    {
        groundCloud->clear();
        nonGroundCloud->clear();
        dynamicRemover.segmentGroundAndNonGround(extractedCloud, groundCloud, nonGroundCloud);
    }
    */

    // 更新历史帧信息
    void updateCloudHistory(const Eigen::Affine3f& lidar_to_odom)  // ✅ 新增参数
    {
        if (!staticCloud || staticCloud->empty()) {
            return;
        }
        // ✅ 传递时间戳和位姿用于世界坐标系计算
        dynamicRemover.updateCloudHistory(staticCloud, cloudHeader.stamp, lidar_to_odom);
    }


    // 动态簇识别 (未使用 - 已被removeDynamicClustersWithGroundNormal替代)
    /*
    std::vector<bool> identifyDynamicClusters(const std::vector<pcl::PointCloud<PointType>::Ptr>& clusters)
    {
        std::vector<bool> isDynamicCluster(clusters.size(), false);
        
        for (size_t i = 0; i < clusters.size(); ++i) {
            // 基于尺寸的识别
            if (isClusterSizeDynamic(clusters[i])) {
                isDynamicCluster[i] = true;
                continue;
            }
            
            // 基于运动的识别
            if (isClusterMotionDynamic(clusters[i])) {
                isDynamicCluster[i] = true;
            }
        }
        
        return isDynamicCluster;
    }
    */

    // 检查聚类尺寸是否动态 - 主要针对行人 (未使用)
    /*
    bool isClusterSizeDynamic(const pcl::PointCloud<PointType>::Ptr& cluster)
    {
        if (cluster->size() < 3) return true; // 太小的聚类
        
        // 计算聚类的边界框
        PointType minPt, maxPt;
        pcl::getMinMax3D(*cluster, minPt, maxPt);
        
        float width = maxPt.x - minPt.x;
        float height = maxPt.y - minPt.y;
        float depth = maxPt.z - minPt.z;
        
        // 行人特征：高度1.5-2.0m，宽度0.3-0.8m，深度0.3-0.8m
        bool isPersonSize = (height >= 1.2 && height <= 2.2) && 
                           (width >= 0.2 && width <= 1.0) && 
                           (depth >= 0.2 && depth <= 1.0);
        
        // 如果尺寸过大，可能是车辆或建筑物
        if (width > 3.0 || height > 3.0 || depth > 3.0) return true;
        
        // 如果符合行人尺寸，标记为动态
        if (isPersonSize) return true;
        
        return false;
    }
    */

    // 分离静态和动态点（在世界坐标系中进行时序验证）
    void separateStaticDynamicPoints(std::vector<pcl::PointCloud<PointType>::Ptr>& clusters,
                                      const Eigen::Affine3f& lidar_to_odom,
                                      const ros::Time& currentTimestamp)  // ✅ 新增：当前帧时间戳
    {
        staticCloud->clear();
        dynamicCloud->clear();
        
        // ✅ 新增：清空动态点索引记录
        dynamicPointIndices_.clear();

        // 添加地面点到静态点云
        *staticCloud += *groundCloud;

        // ✅ 统计信息
        int dynamicCount = 0;
        int staticCount = 0;
        int vehicleCount = 0;
        int personCount = 0;
        int totalPointsDynamic = 0;
        int totalPointsStatic = 0;
        // ✅ 注意：小动态聚类（<10 points）现在也被计入dynamicCloud，不再单独过滤统计
        // int filteredSmallDynamic = 0;  // 已废弃：小动态聚类现在直接加入dynamicCloud
        
        // ✅ 新增：几何判定和时序判定统计
        int geometricCandidates = 0;      // 几何判定的疑似动态簇数量
        int temporalChecked = 0;          // 进行时序判定的簇数量
        int temporalDynamic = 0;          // 时序判定为动态的簇数量
        int temporalStatic = 0;           // 时序判定为静态的簇数量
        int insufficientHistory = 0;      // 历史不足无法判定的簇数量
        double sumMaxSpeed = 0.0;         // 速度统计
        double sumMinDistance = 0.0;      // 距离统计
        int speedCount = 0;               // 有效速度样本数
        int distanceCount = 0;            // 有效距离样本数

        // ✅ 第一步：先收集所有动态聚类（不立即添加到dynamicCloud）
        std::vector<pcl::PointCloud<PointType>::Ptr> dynamicClusters;

        // 遍历聚类，判断每个聚类是否为动态
        auto it = clusters.begin();
        while (it != clusters.end()) {
            const auto& cluster = *it;
            
            // 过滤太小的聚类（对静态和动态都适用）
            if (cluster->size() < 3) {
                it = clusters.erase(it);
                continue;
            }
            
            // ✅ 修改：判断是否为动态聚类（传入位姿和当前时间戳，在世界坐标系中计算）
            // ✅ 新增：获取详细的判定信息
            bool isGeometricCandidate = false;
            bool isTemporalDynamic = false;
            double maxSpeed = 0.0;
            double minDistance = std::numeric_limits<double>::max();
            bool isDynamic = dynamicRemover.isClusterDynamic(cluster, lidar_to_odom, currentTimestamp,
                                                             &isGeometricCandidate, 
                                                             &isTemporalDynamic,
                                                             &maxSpeed,
                                                             &minDistance);
            
            // ✅ 方案4新增：更新聚类位置历史（无论最终判定结果如何，都记录位置）
            // 这样可以追踪所有疑似动态聚类的运动轨迹
            if (isGeometricCandidate) {  // 只对几何疑似动态聚类记录历史
                dynamicRemover.updateClusterPositionHistory(cluster, lidar_to_odom, currentTimestamp);
            }
            
            // ✅ 统计几何判定和时序判定
            // ✅ 修复：只有几何疑似动态簇才会进行时序判定，因此统计应该基于几何判定结果
            if (isGeometricCandidate) {
                geometricCandidates++;
                // ✅ 只有几何疑似动态簇才进行时序判定
                // ⚠️ minDistance = -1.0 表示历史不足，-2.0 表示时序验证已停用
                if (minDistance >= 0) {  // 历史充足，进行了时序判定
                    temporalChecked++;
                    if (isTemporalDynamic) {
                        temporalDynamic++;
                    } else {
                        temporalStatic++;
                    }
                    if (maxSpeed > 0) {
                        sumMaxSpeed += maxSpeed;
                        speedCount++;
                    }
                    if (minDistance < std::numeric_limits<double>::max() && minDistance >= 0) {
                        sumMinDistance += minDistance;
                        distanceCount++;
                    }
                } else if (minDistance == -1.0) {
                    // ✅ 几何疑似动态簇，但历史不足无法进行时序判定
                    insufficientHistory++;
                } else if (minDistance == -2.0) {
                    // ⚠️ 时序验证已停用，只使用几何判断
                    // 这种情况不计入 insufficientHistory，因为是有意停用的
                }
            }
            
            if (isDynamic) {
                // ✅ 修改：小于10个点的动态聚类也加入dynamicCloud（不再删除）
                // 即使点数较少，只要是动态目标就应该被移除，避免在地图中留下痕迹
                // filteredSmallDynamic++;  // 不再单独统计，统一计入动态点
                
                // 收集动态聚类（包括小动态聚类，稍后处理）
                dynamicClusters.push_back(cluster);
                it = clusters.erase(it);
            } else {
                // 添加到静态点云
                *staticCloud += *cluster;
                staticCount++;
                totalPointsStatic += cluster->size();
                ++it;
            }
        }
        
        // ✅ 第二步：合并距离较近的动态聚类
        if (!dynamicClusters.empty()) {
            std::vector<pcl::PointCloud<PointType>::Ptr> mergedClusters;
            std::vector<bool> merged(dynamicClusters.size(), false);
            const float mergeDistanceThreshold = 1.5f;  // 合并距离阈值：1.5米（更精确合并）
            
            for (size_t i = 0; i < dynamicClusters.size(); ++i) {
                if (merged[i]) continue;
                
                // 计算当前聚类中心
                PointType center;
                center.x = center.y = center.z = 0.0;
                for (const auto& point : dynamicClusters[i]->points) {
                    center.x += point.x;
                    center.y += point.y;
                    center.z += point.z;
                }
                center.x /= dynamicClusters[i]->size();
                center.y /= dynamicClusters[i]->size();
                center.z /= dynamicClusters[i]->size();
                
                // 创建合并后的聚类（从当前聚类开始）
                pcl::PointCloud<PointType>::Ptr mergedCluster(new pcl::PointCloud<PointType>);
                *mergedCluster = *dynamicClusters[i];
                
                // 查找距离较近的聚类并合并
                for (size_t j = i + 1; j < dynamicClusters.size(); ++j) {
                    if (merged[j]) continue;
                    
                    // 计算另一个聚类中心
                    PointType otherCenter;
                    otherCenter.x = otherCenter.y = otherCenter.z = 0.0;
                    for (const auto& point : dynamicClusters[j]->points) {
                        otherCenter.x += point.x;
                        otherCenter.y += point.y;
                        otherCenter.z += point.z;
                    }
                    otherCenter.x /= dynamicClusters[j]->size();
                    otherCenter.y /= dynamicClusters[j]->size();
                    otherCenter.z /= dynamicClusters[j]->size();
                    
                    // 计算XY平面距离（忽略Z方向）
                    float dx = center.x - otherCenter.x;
                    float dy = center.y - otherCenter.y;
                    float distance = sqrt(dx * dx + dy * dy);
                    
                    // 如果距离小于阈值，合并这两个聚类
                    if (distance < mergeDistanceThreshold) {
                        *mergedCluster += *dynamicClusters[j];
                        merged[j] = true;
                    }
                }
                
                mergedClusters.push_back(mergedCluster);
                merged[i] = true;
            }
            
            // ✅ 第三步：将处理后的动态聚类添加到动态点云并统计
            for (const auto& cluster : mergedClusters) {
                // 添加到动态点云
                *dynamicCloud += *cluster;
                dynamicCount++;
                totalPointsDynamic += cluster->size();
                
                // ✅ 新增：记录动态聚类中的点在 extractedCloud 中的索引
                // 通过坐标匹配找到 extractedCloud 中对应的点（1cm误差范围内）
                for (const auto& dynamicPoint : cluster->points) {
                    for (size_t idx = 0; idx < extractedCloud->size(); ++idx) {
                        const auto& point = extractedCloud->points[idx];
                        float dx = point.x - dynamicPoint.x;
                        float dy = point.y - dynamicPoint.y;
                        float dz = point.z - dynamicPoint.z;
                        float dist = sqrt(dx*dx + dy*dy + dz*dz);
                        if (dist < 0.01) {  // 1cm误差范围内认为是同一个点
                            dynamicPointIndices_.insert(idx);
                            break;  // 找到一个匹配就够了，跳出内层循环
                        }
                    }
                }
                
                // ✅ 检查是否为车辆或行人
                PointType minPt, maxPt;
                pcl::getMinMax3D(*cluster, minPt, maxPt);
                float height = maxPt.y - minPt.y;
                float width = maxPt.x - minPt.x;
                float depth = maxPt.z - minPt.z;
                
                // 车辆特征：高度1.2-2.5m，宽度或深度2.0-5.5m（长方向）
                bool isVehicleSize = (height >= 1.2 && height <= 2.5) && 
                                    ((width >= 1.0 && width <= 2.5 && depth >= 2.0 && depth <= 5.5) || 
                                     (depth >= 1.0 && depth <= 2.5 && width >= 2.0 && width <= 5.5));
                
                // 行人特征：高度1.2-2.2m，宽度和深度0.2-1.0m
                bool isPersonSize = (height >= 1.2 && height <= 2.2) && 
                                   (width >= 0.2 && width <= 1.0) && 
                                   (depth >= 0.2 && depth <= 1.0);
                
                if (isVehicleSize) vehicleCount++;
                if (isPersonSize) personCount++;
            }
        }
        
        // ✅ 定期输出统计信息
        static int frameCount = 0;
        if (++frameCount % 50 == 0) {
            ROS_INFO("=== Dynamic Removal Stats (frame %d) ===", frameCount);
            ROS_INFO("  Dynamic clusters: %d (vehicles: %d, persons: %d, points: %d)", 
                     dynamicCount, vehicleCount, personCount, totalPointsDynamic);
            ROS_INFO("  Static clusters: %d (points: %d)", 
                     staticCount, totalPointsStatic);
            ROS_INFO("  Ground points: %zu", groundCloud->size());
            ROS_INFO("  Total static cloud size: %zu (ground + static clusters)", staticCloud->size());
            ROS_INFO("  Dynamic cloud size: %zu (including small clusters <10 points)", dynamicCloud->size());
            // ✅ 注意：小动态聚类（<10 points）现在也被计入dynamicCloud，不再单独过滤
            
            // ✅ 新增：几何判定和时序判定统计
            ROS_INFO("  === Geometric & Temporal Check Stats ===");
            ROS_INFO("    Geometric candidates (suspicious): %d", geometricCandidates);
            ROS_INFO("    Temporal checked: %d", temporalChecked);
            ROS_INFO("    Temporal -> Dynamic: %d", temporalDynamic);
            ROS_INFO("    Temporal -> Static: %d", temporalStatic);
            ROS_INFO("    Insufficient history (skipped): %d", insufficientHistory);
            if (speedCount > 0) {
                ROS_INFO("    Avg max speed: %.3f m/s (samples: %d)", sumMaxSpeed / speedCount, speedCount);
            }
            if (distanceCount > 0) {
                ROS_INFO("    Avg min distance: %.3f m (samples: %d)", sumMinDistance / distanceCount, distanceCount);
            }
        }
    }

    // 发布动态移除结果
    void publishDynamicRemovalResults()
    {
        publishCloud(pubStaticCloud, staticCloud, cloudHeader.stamp, lidarFrame);
        publishCloud(pubDynamicCloud, dynamicCloud, cloudHeader.stamp, lidarFrame);
        publishCloud(pubGroundCloud, groundCloud, cloudHeader.stamp, lidarFrame);
        publishCloud(pubNonGroundCloud, nonGroundCloud, cloudHeader.stamp, lidarFrame);
    }

    // 重建cloudInfo以匹配静态点云（方案三：简化索引重建）
    void rebuildCloudInfoForStaticCloud()
    {
        // 1. 清空原始索引信息
        cloudInfo.pointRange.clear();
        cloudInfo.pointColInd.clear();
        cloudInfo.startRingIndex.clear();
        cloudInfo.endRingIndex.clear();
        
        // 2. 检查静态点云是否有效
        if (!staticCloud) {
            ROS_ERROR("Static cloud is null pointer");
            return;
        }
        
        int staticCloudSize = staticCloud->size();
        if (staticCloudSize == 0) {
            ROS_WARN("Static cloud is empty, skipping cloudInfo rebuild");
            return;
        }
        
        // 3. 重新分配数组大小以匹配静态点云
        if (cloudCurvature) delete[] cloudCurvature;
        if (cloudNeighborPicked) delete[] cloudNeighborPicked;
        if (cloudLabel) delete[] cloudLabel;
        
        cloudCurvature = new float[staticCloudSize];
        cloudNeighborPicked = new int[staticCloudSize];
        cloudLabel = new int[staticCloudSize];
        
        // 检查内存分配是否成功
        if (!cloudCurvature || !cloudNeighborPicked || !cloudLabel) {
            ROS_ERROR("Failed to allocate memory for cloud arrays");
            return;
        }
        std::fill(cloudCurvature, cloudCurvature + staticCloudSize, 0.0f);
        std::fill(cloudNeighborPicked, cloudNeighborPicked + staticCloudSize, 0);
        std::fill(cloudLabel, cloudLabel + staticCloudSize, 0);
        
        // 4. 重新分配cloudSmoothness数组
        cloudSmoothness.resize(staticCloudSize);
        
        // 5. 重新分配cloudInfo数组
        cloudInfo.pointRange.assign(staticCloudSize, 0.0f);
        cloudInfo.pointColInd.assign(staticCloudSize, 0);
        
        struct PointMeta {
            PointType point;
            int ring;
            int column;
            float range;
            bool valid;
        };
        std::vector<PointMeta> ordered;
        ordered.reserve(staticCloudSize);
        std::vector<PointMeta> invalid;
        invalid.reserve(staticCloudSize / 10);

        static float ang_res_x = 360.0f / float(Horizon_SCAN);

        // 6. 为每个静态点计算索引信息并缓存，后续排序
        for (int i = 0; i < staticCloudSize; ++i) {
            const PointType& point = staticCloud->points[i];
            float range = sqrt(point.x * point.x + point.y * point.y + point.z * point.z);
            float horizonAngle = atan2(point.x, point.y) * 180 / M_PI;
            int columnIdn = -round((horizonAngle - 90.0f) / ang_res_x) + Horizon_SCAN / 2;
            columnIdn = (columnIdn % Horizon_SCAN + Horizon_SCAN) % Horizon_SCAN;

            float verticalAngle = atan2(point.z, sqrt(point.x * point.x + point.y * point.y)) * 180 / M_PI;
            int rowIdn = static_cast<int>((verticalAngle + ang_bottom) / ang_res_y);

            PointMeta meta{point, rowIdn, columnIdn, range, (rowIdn >= 0 && rowIdn < N_SCAN)};
            if (meta.valid) {
                ordered.push_back(meta);
            } else {
                invalid.push_back(meta);
            }
        }

        auto cmpMeta = [](const PointMeta& a, const PointMeta& b) {
            if (a.ring == b.ring) {
                return a.column < b.column;
            }
            return a.ring < b.ring;
        };
        std::sort(ordered.begin(), ordered.end(), cmpMeta);
        size_t validCount = ordered.size();
        ordered.insert(ordered.end(), invalid.begin(), invalid.end());

        pcl::PointCloud<PointType>::Ptr reorderedCloud(new pcl::PointCloud<PointType>());
        reorderedCloud->points.reserve(staticCloudSize);
        std::vector<int> ringIndices;
        ringIndices.reserve(staticCloudSize);

        for (size_t i = 0; i < ordered.size(); ++i) {
            reorderedCloud->points.push_back(ordered[i].point);
            cloudInfo.pointRange[i] = ordered[i].range;
            cloudInfo.pointColInd[i] = ordered[i].column;
            ringIndices.push_back(ordered[i].valid ? ordered[i].ring : -1);
            cloudSmoothness[i].ind = static_cast<int>(i);
            cloudSmoothness[i].value = 0.0f;
        }
        reorderedCloud->width = reorderedCloud->points.size();
        reorderedCloud->height = 1;
        reorderedCloud->is_dense = false;
        staticCloud = reorderedCloud;

        // 7. 重新计算扫描线索引
        rebuildScanLineIndices(ringIndices);
        
        ROS_INFO("Rebuilt cloudInfo for static cloud: %d points (valid rings: %zu)", staticCloudSize, validCount);
    }

    // 重建扫描线索引
    void rebuildScanLineIndices(const std::vector<int>& ringIndices)
    {
        cloudInfo.startRingIndex.assign(N_SCAN, -1);
        cloudInfo.endRingIndex.assign(N_SCAN, -1);
        
        for (size_t i = 0; i < ringIndices.size(); ++i) {
            int ring = ringIndices[i];
            if (ring < 0 || ring >= N_SCAN) {
                continue;
            }
            if (cloudInfo.startRingIndex[ring] == -1) {
                cloudInfo.startRingIndex[ring] = static_cast<int>(i);
            }
            cloudInfo.endRingIndex[ring] = static_cast<int>(i);
        }
    }
};


int main(int argc, char** argv)
{
    ros::init(argc, argv, "lio_sam");

    FeatureExtraction FE;

    ROS_INFO("\033[1;32m----> Feature Extraction Started.\033[0m");
   
    ros::spin();

    return 0;
}