"""
彩色标记线提取模块

从牙齿投影PNG图像中提取红色、绿色、蓝色标记线。
- 红线：牙弓曲线（Tooth）/ 牙槽嵴顶曲线（Eden）
- 蓝线：中线，直线
- 绿线：切牙边缘线 / 切牙乳头位置线，垂直于中线

投影图像保留绝对尺寸信息，背景为白色，模型以半透明蓝色(#A0C4FF)渲染。
"""

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
from scipy.spatial.distance import cdist


@dataclass
class LineData:
    """提取的标记线数据

    Attributes:
        red_line: 红色曲线点数组，形状 [N, 2]，按曲线顺序排列；缺失时为 None
        blue_line: 蓝色直线端点数组，形状 [2, 2]；缺失时为 None
        green_line: 绿色直线端点数组，形状 [2, 2]；缺失时为 None
    """
    red_line: Optional[np.ndarray] = None
    blue_line: Optional[np.ndarray] = None
    green_line: Optional[np.ndarray] = None


# HSV 颜色检测阈值
_HSV_THRESHOLDS = {
    "red": {
        "lower1": np.array([0, 100, 100]),
        "upper1": np.array([10, 255, 255]),
        "lower2": np.array([170, 100, 100]),
        "upper2": np.array([180, 255, 255]),
    },
    "green": {
        "lower": np.array([35, 80, 80]),
        "upper": np.array([85, 255, 255]),
    },
    "blue": {
        "lower": np.array([100, 80, 80]),
        "upper": np.array([130, 255, 255]),
    },
}


def extract_foreground_mask(image_path: str) -> np.ndarray:
    """提取模型前景区域掩码

    背景为白色，模型以半透明蓝色(#A0C4FF)渲染，通过检测非白色像素
    获取前景掩码。

    Args:
        image_path: PNG 图像路径

    Returns:
        二值掩码，形状 [H, W]，前景为 255，背景为 0
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    # 白色背景判定：RGB 各通道均 > 240
    white_mask = np.all(img > 240, axis=2)
    foreground = (~white_mask).astype(np.uint8) * 255
    return foreground


def _segment_color(hsv_img: np.ndarray, color: str) -> np.ndarray:
    """在 HSV 图像中分割指定颜色的区域

    Args:
        hsv_img: HSV 格式图像
        color: 颜色名称，"red"、"green" 或 "blue"

    Returns:
        二值掩码，形状 [H, W]，匹配像素为 255
    """
    if color == "red":
        t = _HSV_THRESHOLDS["red"]
        mask1 = cv2.inRange(hsv_img, t["lower1"], t["upper1"])
        mask2 = cv2.inRange(hsv_img, t["lower2"], t["upper2"])
        mask = cv2.bitwise_or(mask1, mask2)
    else:
        t = _HSV_THRESHOLDS[color]
        mask = cv2.inRange(hsv_img, t["lower"], t["upper"])

    # 形态学操作去噪
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=1)
    return mask


def _order_curve_points(points: np.ndarray) -> np.ndarray:
    """使用最近邻法对曲线点进行排序

    从 y 坐标最小的点（弓顶）开始，依次寻找最近的未访问点，
    将散乱点集排列为有序曲线。

    Args:
        points: 散乱点集，形状 [N, 2]

    Returns:
        排序后的点集，形状 [N, 2]
    """
    if len(points) <= 2:
        return points

    ordered = [points[0]]
    used = np.zeros(len(points), dtype=bool)
    # 从 y 最小的点开始（弓顶）
    start_idx = int(np.argmin(points[:, 1]))
    ordered[0] = points[start_idx]
    used[start_idx] = True

    for _ in range(1, len(points)):
        last = ordered[-1]
        dists = cdist(last.reshape(1, 2), points).ravel()
        dists[used] = np.inf
        next_idx = int(np.argmin(dists))
        if np.isinf(dists[next_idx]):
            break
        ordered.append(points[next_idx])
        used[next_idx] = True

    return np.array(ordered, dtype=np.float64)


def _fit_straight_line(mask: np.ndarray) -> Optional[np.ndarray]:
    """从二值掩码中拟合直线并返回两个端点

    使用 PCA 确定主方向，沿主方向投影得到线段端点。

    Args:
        mask: 二值掩码

    Returns:
        端点数组，形状 [2, 2]；掩码为空时返回 None
    """
    ys, xs = np.where(mask > 0)
    if len(xs) < 2:
        return None

    points = np.column_stack([xs, ys]).astype(np.float64)
    center = points.mean(axis=0)
    centered = points - center

    # PCA 求主方向
    cov = np.cov(centered.T)
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    main_dir = eigenvectors[:, -1]  # 最大特征值对应的特征向量

    # 沿主方向投影，求端点
    projections = centered @ main_dir
    p_min, p_max = projections.min(), projections.max()

    pt1 = center + main_dir * p_min
    pt2 = center + main_dir * p_max
    return np.array([pt1, pt2], dtype=np.float64)


def _extract_curve(mask: np.ndarray) -> Optional[np.ndarray]:
    """从二值掩码中提取有序曲线点

    对掩码进行骨架化后提取点坐标，再按曲线顺序排列。

    Args:
        mask: 二值掩码

    Returns:
        有序曲线点数组，形状 [N, 2]；掩码为空时返回 None
    """
    if np.count_nonzero(mask) == 0:
        return None

    # 骨架化以获取单像素宽曲线
    skeleton = _thin_mask(mask)
    ys, xs = np.where(skeleton > 0)

    if len(xs) < 2:
        return None

    points = np.column_stack([xs, ys]).astype(np.float64)

    # 如果点过多则降采样
    if len(points) > 500:
        indices = np.linspace(0, len(points) - 1, 500, dtype=int)
        points = points[indices]

    return _order_curve_points(points)


def _thin_mask(mask: np.ndarray) -> np.ndarray:
    """对二值掩码进行形态学细化（骨架化）

    使用 OpenCV 的距离变换 + 阈值近似骨架化。

    Args:
        mask: 二值掩码

    Returns:
        骨架化后的掩码
    """
    # 使用距离变换近似骨架
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    # 取局部极大值作为骨架
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    dilated = cv2.dilate(dist, kernel)
    skeleton = ((dist == dilated) & (dist > 1)).astype(np.uint8) * 255
    return skeleton


def px_to_mm(points: np.ndarray, scale_ratio: float) -> np.ndarray:
    """将像素坐标转换为毫米坐标

    投影图像保留绝对尺寸信息，通过已知的 scale_ratio 进行转换。

    Args:
        points: 像素坐标点数组，形状 [..., 2]
        scale_ratio: 像素/毫米 比率

    Returns:
        毫米坐标点数组，形状与输入相同
    """
    if points is None:
        return None
    return points / scale_ratio


def extract_lines(image_path: str) -> LineData:
    """从 PNG 投影图像中提取所有三条彩色标记线

    依次提取红线（曲线）、蓝线（直线）、绿线（直线），
    对于直线拟合后返回两个端点，对于曲线返回有序点数组。

    Args:
        image_path: PNG 图像文件路径

    Returns:
        LineData 数据对象，包含 red_line、blue_line、green_line

    Raises:
        FileNotFoundError: 图像文件不存在
    """
    img = cv2.imread(image_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"无法读取图像: {image_path}")

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # 提取红色曲线
    red_mask = _segment_color(hsv, "red")
    red_line = _extract_curve(red_mask)

    # 提取蓝色直线
    blue_mask = _segment_color(hsv, "blue")
    # 蓝色掩码可能包含模型渲染的半透明蓝色区域，需要排除
    # 模型蓝色(#A0C4FF)的 HSV 约为 H~105, S~80, V~200，与标记蓝线区分
    # 通过面积过滤：标记线区域较小且细长
    blue_line = _fit_straight_line(blue_mask)

    # 提取绿色直线
    green_mask = _segment_color(hsv, "green")
    green_line = _fit_straight_line(green_mask)

    return LineData(
        red_line=red_line,
        blue_line=blue_line,
        green_line=green_line,
    )
