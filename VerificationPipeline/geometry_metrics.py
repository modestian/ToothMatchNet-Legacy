"""
几何一致性度量模块

计算对齐后的牙齿投影与无牙颌投影图像之间的几何一致性指标，用于模型验证。

投影线约定：
- 红线：牙齿投影 → 牙弓曲线；无牙颌投影 → 牙槽嵴顶曲线
- 蓝线：中线
- 绿线：牙齿投影 → 切牙边缘线；无牙颌投影 → 顶点处垂线

所有投影在对齐后处于同一坐标系下，且保留绝对尺寸（坐标单位为 mm）。
"""

import numpy as np
from scipy.spatial.distance import directed_hausdorff, cdist


def compute_curve_similarity(curve1: np.ndarray, curve2: np.ndarray) -> dict:
    """计算两条曲线之间的相似度指标。

    使用 Hausdorff 距离、平均距离和离散 Fréchet 距离衡量两条
    弓形曲线（红线）的形状与位置一致性。

    Parameters
    ----------
    curve1 : np.ndarray
        第一条曲线的点集，形状 (N, 2)，坐标单位 mm。
    curve2 : np.ndarray
        第二条曲线的点集，形状 (M, 2)，坐标单位 mm。

    Returns
    -------
    dict
        hausdorff_dist : float
            双向 Hausdorff 距离 (mm)。
        mean_dist : float
            曲线间所有点对最小距离的均值 (mm)。
        frechet_dist : float
            离散 Fréchet 距离的近似值 (mm)。
    """
    curve1 = np.asarray(curve1, dtype=np.float64)
    curve2 = np.asarray(curve2, dtype=np.float64)

    # Hausdorff 距离（取双向最大值）
    d1 = directed_hausdorff(curve1, curve2)[0]
    d2 = directed_hausdorff(curve2, curve1)[0]
    hausdorff_dist = max(d1, d2)

    # 平均距离：对每条曲线的每个点找到到另一条曲线的最短距离，再取整体均值
    dist_matrix = cdist(curve1, curve2)
    mean_dist = 0.5 * (dist_matrix.min(axis=1).mean() + dist_matrix.min(axis=0).mean())

    # 离散 Fréchet 距离（动态规划）
    frechet_dist = _discrete_frechet(curve1, curve2)

    return {
        "hausdorff_dist": float(hausdorff_dist),
        "mean_dist": float(mean_dist),
        "frechet_dist": float(frechet_dist),
    }


def _discrete_frechet(p: np.ndarray, q: np.ndarray) -> float:
    """计算两条折线的离散 Fréchet 距离（动态规划实现）。

    Parameters
    ----------
    p : np.ndarray
        折线点集，形状 (N, 2)。
    q : np.ndarray
        折线点集，形状 (M, 2)。

    Returns
    -------
    float
        离散 Fréchet 距离。
    """
    n, m = len(p), len(q)
    # 预计算距离矩阵
    dist_mat = cdist(p, q)

    # 使用一维滚动数组以节省内存
    dp = np.full(m, np.inf)
    dp[0] = dist_mat[0, 0]
    for j in range(1, m):
        dp[j] = max(dp[j - 1], dist_mat[0, j])

    for i in range(1, n):
        new_dp = np.full(m, np.inf)
        new_dp[0] = max(dp[0], dist_mat[i, 0])
        for j in range(1, m):
            new_dp[j] = max(
                dist_mat[i, j],
                min(dp[j], new_dp[j - 1], dp[j - 1]),
            )
        dp = new_dp

    return float(dp[m - 1])


def compute_midline_angle(blue_line1: np.ndarray, blue_line2: np.ndarray) -> float:
    """计算两条中线之间的夹角。

    Parameters
    ----------
    blue_line1 : np.ndarray
        第一条中线的两个端点，形状 (2, 2)。
    blue_line2 : np.ndarray
        第二条中线的两个端点，形状 (2, 2)。

    Returns
    -------
    float
        两条中线的夹角，单位为度，范围 [0, 90]。
    """
    blue_line1 = np.asarray(blue_line1, dtype=np.float64)
    blue_line2 = np.asarray(blue_line2, dtype=np.float64)

    v1 = blue_line1[1] - blue_line1[0]
    v2 = blue_line2[1] - blue_line2[0]

    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2) + 1e-12)
    cos_angle = np.clip(cos_angle, -1.0, 1.0)
    angle = np.degrees(np.arccos(cos_angle))

    # 归约到 [0, 90]：中线方向不区分正反
    if angle > 90.0:
        angle = 180.0 - angle

    return float(angle)


def compute_green_line_distance(
    green_line1: np.ndarray,
    green_line2: np.ndarray,
    midline: np.ndarray,
) -> float:
    """计算两条绿线在中线上的交点之间的距离。

    分别求 green_line1、green_line2 与 midline 的交点，
    然后计算两交点之间的欧氏距离（mm）。

    Parameters
    ----------
    green_line1 : np.ndarray
        第一条绿线的两个端点，形状 (2, 2)。
    green_line2 : np.ndarray
        第二条绿线的两个端点，形状 (2, 2)。
    midline : np.ndarray
        中线的两个端点，形状 (2, 2)。

    Returns
    -------
    float
        两条绿线与中线交点之间的距离 (mm)。
    """
    green_line1 = np.asarray(green_line1, dtype=np.float64)
    green_line2 = np.asarray(green_line2, dtype=np.float64)
    midline = np.asarray(midline, dtype=np.float64)

    pt1 = _line_intersection(green_line1, midline)
    pt2 = _line_intersection(green_line2, midline)

    return float(np.linalg.norm(pt1 - pt2))


def _line_intersection(line1: np.ndarray, line2: np.ndarray) -> np.ndarray:
    """计算两条直线的交点。

    每条直线由两个端点定义。若两线平行则返回两线中点的中点作为近似。

    Parameters
    ----------
    line1 : np.ndarray
        形状 (2, 2)，两个端点。
    line2 : np.ndarray
        形状 (2, 2)，两个端点。

    Returns
    -------
    np.ndarray
        交点坐标，形状 (2,)。
    """
    p1, p2 = line1[0], line1[1]
    p3, p4 = line2[0], line2[1]

    denom = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0])

    if abs(denom) < 1e-12:
        # 近似平行，取两线段中点的中点
        mid1 = 0.5 * (p1 + p2)
        mid2 = 0.5 * (p3 + p4)
        return 0.5 * (mid1 + mid2)

    t = ((p1[0] - p3[0]) * (p3[1] - p4[1]) - (p1[1] - p3[1]) * (p3[0] - p4[0])) / denom

    x = p1[0] + t * (p2[0] - p1[0])
    y = p1[1] + t * (p2[1] - p1[1])
    return np.array([x, y])


def compute_arch_metrics(curve: np.ndarray) -> dict:
    """计算单条弓形曲线的几何度量。

    Parameters
    ----------
    curve : np.ndarray
        弓形曲线点集，形状 (N, 2)，坐标单位 mm。

    Returns
    -------
    dict
        width : float
            最大水平跨度 (mm)。
        depth : float
            顶点到宽度线的距离 (mm)。
        area : float
            封闭面积，使用 Shoelace 公式 (mm²)。
        apex_point : np.ndarray
            顶点（最上方点）坐标，形状 (2,)。
    """
    curve = np.asarray(curve, dtype=np.float64)

    # 宽度：最大水平跨度
    width = float(curve[:, 0].max() - curve[:, 0].min())

    # 顶点：y 值最小的点（投影坐标系中 y 轴向上为正时取最大，
    # 此处假设 y 轴向下为正的图像坐标系，取 y 最小为顶点；
    # 若 y 轴向上为正则取 y 最大。这里统一取 y 最小作为"最上方"）
    apex_idx = int(np.argmin(curve[:, 1]))
    apex_point = curve[apex_idx].copy()

    # 深度：顶点到宽度线（连接曲线左右最远点的直线）的距离
    leftmost_idx = int(np.argmin(curve[:, 0]))
    rightmost_idx = int(np.argmax(curve[:, 0]))
    p_left = curve[leftmost_idx]
    p_right = curve[rightmost_idx]

    line_vec = p_right - p_left
    line_len = np.linalg.norm(line_vec)
    if line_len < 1e-12:
        depth = 0.0
    else:
        depth = float(np.abs(np.cross(line_vec, apex_point - p_left)) / line_len)

    # 面积：Shoelace 公式
    x = curve[:, 0]
    y = curve[:, 1]
    area = 0.5 * float(np.abs(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))

    return {
        "width": width,
        "depth": depth,
        "area": area,
        "apex_point": apex_point,
    }


def compute_arch_ratio_metrics(
    tooth_curve: np.ndarray,
    eden_curve: np.ndarray,
) -> dict:
    """计算牙齿弓形与无牙颌弓形之间的比率度量。

    Parameters
    ----------
    tooth_curve : np.ndarray
        牙齿弓形曲线点集，形状 (N, 2)。
    eden_curve : np.ndarray
        无牙颌弓形曲线点集，形状 (M, 2)。

    Returns
    -------
    dict
        width_ratio : float
            牙齿宽度 / 无牙颌宽度。
        depth_ratio : float
            牙齿深度 / 无牙颌深度。
        area_ratio : float
            牙齿面积 / 无牙颌面积。
    """
    tooth_m = compute_arch_metrics(tooth_curve)
    eden_m = compute_arch_metrics(eden_curve)

    def _safe_ratio(a: float, b: float) -> float:
        return a / b if abs(b) > 1e-12 else 0.0

    return {
        "width_ratio": _safe_ratio(tooth_m["width"], eden_m["width"]),
        "depth_ratio": _safe_ratio(tooth_m["depth"], eden_m["depth"]),
        "area_ratio": _safe_ratio(tooth_m["area"], eden_m["area"]),
    }


def compute_overlap_ratio(mask1: np.ndarray, mask2: np.ndarray) -> float:
    """计算两个二值前景掩码的交并比 (IoU)。

    Parameters
    ----------
    mask1 : np.ndarray
        二值掩码，非零视为前景。
    mask2 : np.ndarray
        二值掩码，与 mask1 同形状。

    Returns
    -------
    float
        IoU 值，范围 [0, 1]。
    """
    mask1 = np.asarray(mask1, dtype=np.bool_)
    mask2 = np.asarray(mask2, dtype=np.bool_)

    intersection = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()

    if union == 0:
        return 0.0

    return float(intersection / union)


def compute_cross_correlation(
    img1: np.ndarray,
    img2: np.ndarray,
    mask: np.ndarray,
) -> float:
    """在重叠前景区域内计算归一化互相关 (NCC)。

    Parameters
    ----------
    img1 : np.ndarray
        第一幅图像，形状 (H, W) 或 (H, W, C)。
        若为多通道，先转为灰度。
    img2 : np.ndarray
        第二幅图像，与 img1 同形状。
    mask : np.ndarray
        前景掩码，形状 (H, W)，非零区域参与计算。

    Returns
    -------
    float
        归一化互相关值，范围 [-1, 1]。若掩码内像素不足则返回 0.0。
    """
    img1 = _to_gray(np.asarray(img1, dtype=np.float64))
    img2 = _to_gray(np.asarray(img2, dtype=np.float64))
    mask = np.asarray(mask, dtype=np.bool_)

    pixels1 = img1[mask]
    pixels2 = img2[mask]

    if len(pixels1) < 2:
        return 0.0

    pixels1 = pixels1 - pixels1.mean()
    pixels2 = pixels2 - pixels2.mean()

    std1 = np.linalg.norm(pixels1)
    std2 = np.linalg.norm(pixels2)

    if std1 < 1e-12 or std2 < 1e-12:
        return 0.0

    return float(np.dot(pixels1, pixels2) / (std1 * std2))


def _to_gray(img: np.ndarray) -> np.ndarray:
    """将图像转为二维灰度浮点数组。"""
    if img.ndim == 2:
        return img
    # 简单平均
    return img.mean(axis=-1)


def compute_all_metrics(
    tooth_lines: dict,
    eden_lines: dict,
    tooth_mask: np.ndarray,
    eden_mask: np.ndarray,
) -> dict:
    """主函数：计算所有几何一致性指标。

    Parameters
    ----------
    tooth_lines : dict
        牙齿投影线，包含键：
        - "red" : 牙弓曲线点集 (N, 2)
        - "blue" : 中线端点 (2, 2)
        - "green" : 切牙边缘线端点 (2, 2)
    eden_lines : dict
        无牙颌投影线，包含键：
        - "red" : 牙槽嵴顶曲线点集 (M, 2)
        - "blue" : 中线端点 (2, 2)
        - "green" : 顶点处垂线端点 (2, 2)
    tooth_mask : np.ndarray
        牙齿投影前景掩码。
    eden_mask : np.ndarray
        无牙颌投影前景掩码。

    Returns
    -------
    dict
        包含以下指标：
        - curve_hausdorff, curve_mean_dist, curve_frechet
        - midline_angle
        - green_line_distance
        - tooth_width, tooth_depth, tooth_area
        - eden_width, eden_depth, eden_area
        - width_ratio, depth_ratio, area_ratio
        - overlap_iou
        - cross_correlation
    """
    # 曲线相似度（红线）
    curve_sim = compute_curve_similarity(tooth_lines["red"], eden_lines["red"])

    # 中线夹角（蓝线）
    midline_angle = compute_midline_angle(tooth_lines["blue"], eden_lines["blue"])

    # 绿线交点距离
    green_dist = compute_green_line_distance(
        tooth_lines["green"], eden_lines["green"], tooth_lines["blue"]
    )

    # 弓形度量
    tooth_arch = compute_arch_metrics(tooth_lines["red"])
    eden_arch = compute_arch_metrics(eden_lines["red"])

    # 弓形比率
    ratio_metrics = compute_arch_ratio_metrics(tooth_lines["red"], eden_lines["red"])

    # 重叠 IoU
    overlap_iou = compute_overlap_ratio(tooth_mask, eden_mask)

    # 互相关
    combined_mask = np.logical_or(
        np.asarray(tooth_mask, dtype=np.bool_),
        np.asarray(eden_mask, dtype=np.bool_),
    )
    cross_corr = compute_cross_correlation(tooth_mask.astype(np.float64), eden_mask.astype(np.float64), combined_mask)

    return {
        "curve_hausdorff": curve_sim["hausdorff_dist"],
        "curve_mean_dist": curve_sim["mean_dist"],
        "curve_frechet": curve_sim["frechet_dist"],
        "midline_angle": midline_angle,
        "green_line_distance": green_dist,
        "tooth_width": tooth_arch["width"],
        "tooth_depth": tooth_arch["depth"],
        "tooth_area": tooth_arch["area"],
        "eden_width": eden_arch["width"],
        "eden_depth": eden_arch["depth"],
        "eden_area": eden_arch["area"],
        "width_ratio": ratio_metrics["width_ratio"],
        "depth_ratio": ratio_metrics["depth_ratio"],
        "area_ratio": ratio_metrics["area_ratio"],
        "overlap_iou": overlap_iou,
        "cross_correlation": cross_corr,
    }


def compute_geometry_score(metrics: dict) -> float:
    """将所有几何指标加权组合为 [0, 1] 的综合评分。

    1.0 表示完美匹配，0.0 表示完全不匹配。

    权重分配：
    - 曲线相似度 (curve similarity): 0.30
    - 中线夹角 (midline angle): 0.15
    - 绿线距离 (green line distance): 0.15
    - 弓形比率 (arch ratios): 0.25
    - 重叠/相关 (overlap/correlation): 0.15

    Parameters
    ----------
    metrics : dict
        :func:`compute_all_metrics` 返回的指标字典。

    Returns
    -------
    float
        综合评分，范围 [0, 1]。
    """
    # ---- 曲线相似度子评分 ----
    # Hausdorff 距离和平均距离越小越好，使用指数衰减映射到 [0, 1]
    # 典型值范围：Hausdorff ~ 0-10 mm，mean ~ 0-5 mm，Fréchet ~ 0-10 mm
    hausdorff_score = np.exp(-0.3 * metrics["curve_hausdorff"])
    mean_dist_score = np.exp(-0.5 * metrics["curve_mean_dist"])
    frechet_score = np.exp(-0.3 * metrics["curve_frechet"])
    curve_score = (hausdorff_score + mean_dist_score + frechet_score) / 3.0

    # ---- 中线夹角子评分 ----
    # 角度越小越好，0° = 完美对齐
    midline_score = np.exp(-0.1 * metrics["midline_angle"])

    # ---- 绿线距离子评分 ----
    # 距离越小越好，典型值 0-10 mm
    green_score = np.exp(-0.3 * metrics["green_line_distance"])

    # ---- 弓形比率子评分 ----
    # 比率越接近 1.0 越好
    def _ratio_score(ratio: float) -> float:
        return np.exp(-2.0 * abs(ratio - 1.0))

    width_score = _ratio_score(metrics["width_ratio"])
    depth_score = _ratio_score(metrics["depth_ratio"])
    area_score = _ratio_score(metrics["area_ratio"])
    arch_score = (width_score + depth_score + area_score) / 3.0

    # ---- 重叠/相关子评分 ----
    overlap_score = metrics["overlap_iou"]
    corr_score = max(0.0, metrics["cross_correlation"])  # NCC 可能为负，截断到 0
    overlap_corr_score = 0.5 * overlap_score + 0.5 * corr_score

    # ---- 加权求和 ----
    weights = {
        "curve": 0.30,
        "midline": 0.15,
        "green": 0.15,
        "arch": 0.25,
        "overlap_corr": 0.15,
    }

    total_score = (
        weights["curve"] * curve_score
        + weights["midline"] * midline_score
        + weights["green"] * green_score
        + weights["arch"] * arch_score
        + weights["overlap_corr"] * overlap_corr_score
    )

    return float(np.clip(total_score, 0.0, 1.0))
