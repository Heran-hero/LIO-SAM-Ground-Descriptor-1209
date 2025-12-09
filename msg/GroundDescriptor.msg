# 地面描述子消息（用于回环检测）

bool is_valid
time timestamp

# 全局统计特征
geometry_msgs/Vector3 mean_normal
float64 mean_elevation
float64 mean_flatness
float64 mean_roughness
float64 elevation_variance
float64 elevation_range

# 直方图特征（每个10个bin）
float64[10] elevation_histogram
float64[10] flatness_histogram
float64[10] normal_z_histogram

# 关键地面区域（最多5个）
geometry_msgs/Point[] key_region_centers
float64[] key_region_elevations
float64[] key_region_flatnesses
float64[] key_region_areas
float64[] key_region_confidences

