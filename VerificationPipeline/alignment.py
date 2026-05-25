"""
alignment.py — 牙齿投影与无牙颌投影图像的对齐模块。

利用中线（蓝线）和绿线进行几何对齐，将无牙颌投影图像变换到
牙齿投影图像的坐标系中，使几何比较有意义。

核心假设：
    - 两种投影保持绝对尺寸（无需缩放）
    - 蓝线 = 中线（对称轴）
    - 绿线 = 垂直参考线（与中线垂直）

对齐流程：
    1. 旋转：使无牙颌中线与牙齿中线平行
    2. 平移：使两条中线重合
    3. 沿中线平移：使绿线与中线的交点对齐

Dependencies:
    - numpy
    - opencv-python (cv2)
"""

import numpy as np
import cv2
from typing import Dict, Optional, Tuple


def _line_angle(line: np.ndarray) -> float:
    """计算直线的主方向角（弧度）。

    对线段点集做线性拟合，返回与 x 轴正方向的夹角，范围 [-pi/2, pi/2]。

    Args:
        line: 形状为 (N, 2) 的点集，每行为 (x, y)。

    Returns:
        方向角（弧度）。
    """
    if line is None or len(line) < 2:
        return 0.0
    # 用首尾两点确定方向角，简单且稳定
    p1 = line[0].astype(float)
    p2 = line[-1].astype(float)
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    return np.arctan2(dy, dx)


def _line_midpoint(line: np.ndarray) -> np.ndarray:
    """计算线段点集的中点。

    Args:
        line: 形状为 (N, 2) 的点集。

    Returns:
        中点坐标 (x, y)。
    """
    if line is None or len(line) == 0:
        return np.array([0.0, 0.0])
    return np.mean(line.astype(float), axis=0)


def _line_intersection_with_midline(line: np.ndarray, midline: np.ndarray) -> Optional[np.ndarray]:
    """计算一条线与中线的交点。

    用线段首尾两点定义直线方程，求两条直线的交点。

    Args:
        line: 形状为 (N, 2) 的点集。
        midline: 形状为 (N, 2) 的中线点集。

    Returns:
        交点坐标 (x, y)，若平行或数据不足则返回 None。
    """
    if line is None or midline is None or len(line) < 2 or len(midline) < 2:
        return None

    p1 = line[0].astype(float)
    p2 = line[-1].astype(float)
    p3 = midline[0].astype(float)
    p4 = midline[-1].astype(float)

    denom = (p1[0] - p2[0]) * (p3[1] - p4[1]) - (p1[1] - p2[1]) * (p3[0] - p4[0])
    if abs(denom) < 1e-10:
        return None  # 平行，无交点

    t = ((p1[0] - p3[0]) * (p3[1] - p4[1]) - (p1[1] - p3[1]) * (p3[0] - p4[0])) / denom

    x = p1[0] + t * (p2[0] - p1[0])
    y = p1[1] + t * (p2[1] - p1[1])
    return np.array([x, y])


def apply_transform(points: np.ndarray, angle: float, tx: float, ty: float,
                    center: np.ndarray) -> np.ndarray:
    """对点集施加旋转 + 平移变换。

    先绕 center 旋转 angle 弧度，再平移 (tx, ty)。

    Args:
        points: 形状为 (N, 2) 的点集，每行为 (x, y)。
        angle: 旋转角度（弧度），正值为逆时针。
        tx: x 方向平移量（像素）。
        ty: y 方向平移量（像素）。
        center: 旋转中心 (x, y)。

    Returns:
        变换后的点集，形状与输入相同。
    """
    if points is None or len(points) == 0:
        return points

    points = points.astype(float)
    center = np.array(center, dtype=float)

    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    # 平移到原点
    shifted = points - center

    # 旋转
    rotated = np.column_stack([
        shifted[:, 0] * cos_a - shifted[:, 1] * sin_a,
        shifted[:, 0] * sin_a + shifted[:, 1] * cos_a
    ])

    # 平移回去并施加额外平移
    result = rotated + center + np.array([tx, ty])
    return result


def align_by_midline(tooth_lines: Dict[str, Optional[np.ndarray]],
                     eden_lines: Dict[str, Optional[np.ndarray]]) -> Tuple[Dict[str, Optional[np.ndarray]], Dict]:
    """利用中线对齐无牙颌投影线到牙齿投影坐标系。

    对齐流程：
        1. 旋转 eden 使其中线与 tooth 中线平行
        2. 平移使两条中线重合
        3. 沿中线方向平移使绿线与中线交点对齐

    Args:
        tooth_lines: 牙齿投影线字典，包含键 'red_line', 'blue_line', 'green_line'，
                     值为 np.ndarray (N,2) 或 None。
        eden_lines: 无牙颌投影线字典，格式同上。

    Returns:
        (aligned_eden_lines, transform_params):
            aligned_eden_lines: 变换后的无牙颌线字典，格式与输入相同。
            transform_params: 包含 'angle', 'tx', 'ty', 'center' 的字典。

    Raises:
        ValueError: 当缺少必要的中线数据时。
    """
    tooth_blue = tooth_lines.get('blue_line')
    eden_blue = eden_lines.get('blue_line')

    if tooth_blue is None or eden_blue is None:
        raise ValueError("中线（蓝线）数据缺失，无法进行对齐。tooth_blue 和 eden_blue 均不能为 None。")

    # ---- Step 1: 旋转使中线平行 ----
    tooth_angle = _line_angle(tooth_blue)
    eden_angle = _line_angle(eden_blue)
    angle = tooth_angle - eden_angle  # eden 需要旋转的角度

    # 旋转中心：eden 中线的中点
    eden_center = _line_midpoint(eden_blue)

    # 对 eden 所有线施加旋转
    rotated_eden = {}
    for key in ('red_line', 'blue_line', 'green_line'):
        line = eden_lines.get(key)
        if line is not None:
            rotated_eden[key] = apply_transform(line, angle, 0.0, 0.0, eden_center)
        else:
            rotated_eden[key] = None

    # ---- Step 2: 平移使中线重合 ----
    tooth_mid = _line_midpoint(tooth_blue)
    rotated_eden_mid = _line_midpoint(rotated_eden['blue_line'])

    tx = tooth_mid[0] - rotated_eden_mid[0]
    ty = tooth_mid[1] - rotated_eden_mid[1]

    translated_eden = {}
    for key in ('red_line', 'blue_line', 'green_line'):
        line = rotated_eden.get(key)
        if line is not None:
            translated_eden[key] = line + np.array([tx, ty])
        else:
            translated_eden[key] = None

    # ---- Step 3: 沿中线平移使绿线交点对齐 ----
    tooth_green = tooth_lines.get('green_line')
    eden_green = translated_eden.get('green_line')

    if tooth_green is not None and eden_green is not None:
        tooth_green_pt = _line_intersection_with_midline(tooth_green, tooth_blue)
        eden_green_pt = _line_intersection_with_midline(eden_green, translated_eden['blue_line'])

        if tooth_green_pt is not None and eden_green_pt is not None:
            # 计算沿中线方向的偏移
            tooth_dir = tooth_blue[-1].astype(float) - tooth_blue[0].astype(float)
            tooth_dir_norm = np.linalg.norm(tooth_dir)
            if tooth_dir_norm > 1e-10:
                tooth_dir_unit = tooth_dir / tooth_dir_norm
                # 投影到中线方向上的偏移量
                offset = eden_green_pt - tooth_green_pt
                proj = np.dot(offset, tooth_dir_unit)
                shift = proj * tooth_dir_unit

                for key in ('red_line', 'blue_line', 'green_line'):
                    line = translated_eden.get(key)
                    if line is not None:
                        translated_eden[key] = line - shift

    # 计算等效变换参数：绕 eden_center 旋转 angle 后，再平移 (total_tx, total_ty)
    # 由于绕 eden_center 旋转，旋转后 eden_center 位置不变，
    # 因此 total_tx/ty = 最终中线中点 - 旋转中心
    final_eden_mid = _line_midpoint(translated_eden['blue_line'])
    total_tx = final_eden_mid[0] - eden_center[0]
    total_ty = final_eden_mid[1] - eden_center[1]

    transform_params = {
        'angle': angle,
        'tx': total_tx,
        'ty': total_ty,
        'center': eden_center.tolist()
    }

    return translated_eden, transform_params


def align_images(tooth_img: np.ndarray, eden_img: np.ndarray,
                 tooth_lines: Dict[str, Optional[np.ndarray]],
                 eden_lines: Dict[str, Optional[np.ndarray]]) -> np.ndarray:
    """将无牙颌图像对齐到牙齿图像坐标系。

    对无牙颌图像施加与 align_by_midline 相同的旋转和平移变换，
    输出与 tooth_img 相同尺寸的图像，越界区域填充黑色。

    Args:
        tooth_img: 牙齿投影图像 (H, W) 或 (H, W, C)。
        eden_img: 无牙颌投影图像，格式同上。
        tooth_lines: 牙齿投影线字典。
        eden_lines: 无牙颌投影线字典。

    Returns:
        对齐后的无牙颌图像，尺寸与 tooth_img 相同，越界区域为黑色。

    Raises:
        ValueError: 当缺少中线数据无法计算变换时。
    """
    _, transform_params = align_by_midline(tooth_lines, eden_lines)

    angle = transform_params['angle']
    tx = transform_params['tx']
    ty = transform_params['ty']
    center = np.array(transform_params['center'])

    h, w = tooth_img.shape[:2]

    # 构建仿射变换矩阵：先绕 center 旋转，再平移 (tx, ty)
    cos_a = np.cos(angle)
    sin_a = np.sin(angle)

    # 旋转矩阵（绕原点）
    R = np.array([
        [cos_a, -sin_a],
        [sin_a, cos_a]
    ])

    # 仿射变换：M @ [x, y, 1]^T
    # 先平移到原点，旋转，再平移回去，再施加 (tx, ty)
    M = np.array([
        [cos_a, -sin_a, (1 - cos_a) * center[0] + sin_a * center[1] + tx],
        [sin_a, cos_a, -sin_a * center[0] + (1 - cos_a) * center[1] + ty]
    ], dtype=np.float64)

    # 使用 cv2.warpAffine，输出尺寸与 tooth_img 相同
    aligned = cv2.warpAffine(eden_img, M, (w, h), flags=cv2.INTER_LINEAR,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)

    return aligned


def create_overlay(tooth_img: np.ndarray, eden_img: np.ndarray,
                   tooth_lines: Dict[str, Optional[np.ndarray]],
                   eden_lines: Dict[str, Optional[np.ndarray]],
                   alpha: float = 0.5) -> np.ndarray:
    """创建牙齿与无牙颌投影的对齐叠加可视化。

    牙齿图像放入蓝色通道，无牙颌图像放入红色通道，
    并绘制对齐后的标记线。

    Args:
        tooth_img: 牙齿投影图像 (H, W) 或 (H, W, C)。
        eden_img: 无牙颌投影图像。
        tooth_lines: 牙齿投影线字典。
        eden_lines: 无牙颌投影线字典。
        alpha: 叠加透明度，范围 [0, 1]，0 为全牙齿，1 为全无牙颌。

    Returns:
        RGB 叠加图像 (H, W, 3)，uint8 类型。
    """
    # 对齐无牙颌图像
    aligned_eden = align_images(tooth_img, eden_img, tooth_lines, eden_lines)

    # 对齐线
    aligned_eden_lines, _ = align_by_midline(tooth_lines, eden_lines)

    # 转为灰度
    if tooth_img.ndim == 3:
        tooth_gray = cv2.cvtColor(tooth_img, cv2.COLOR_BGR2GRAY)
    else:
        tooth_gray = tooth_img.copy()

    if aligned_eden.ndim == 3:
        eden_gray = cv2.cvtColor(aligned_eden, cv2.COLOR_BGR2GRAY)
    else:
        eden_gray = aligned_eden.copy()

    h, w = tooth_gray.shape[:2]
    overlay = np.zeros((h, w, 3), dtype=np.uint8)

    # 牙齿 → 蓝色通道，无牙颌 → 红色通道
    tooth_weight = 1.0 - alpha
    eden_weight = alpha

    overlay[:, :, 0] = np.clip(eden_gray * eden_weight, 0, 255).astype(np.uint8)   # B 通道放 eden
    overlay[:, :, 1] = np.zeros_like(tooth_gray)                                      # G 通道留空
    overlay[:, :, 2] = np.clip(tooth_gray * tooth_weight, 0, 255).astype(np.uint8)   # R 通道放 tooth

    # 绘制标记线
    # 牙齿中线（蓝线）→ 蓝色
    tooth_blue = tooth_lines.get('blue_line')
    if tooth_blue is not None and len(tooth_blue) >= 2:
        pts = tooth_blue.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], False, (255, 200, 0), 2, cv2.LINE_AA)  # BGR: 蓝色

    # 对齐后的无牙颌中线 → 青色
    eden_blue_aligned = aligned_eden_lines.get('blue_line')
    if eden_blue_aligned is not None and len(eden_blue_aligned) >= 2:
        pts = eden_blue_aligned.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], False, (255, 255, 0), 2, cv2.LINE_AA)  # BGR: 青色

    # 牙齿绿线 → 绿色
    tooth_green = tooth_lines.get('green_line')
    if tooth_green is not None and len(tooth_green) >= 2:
        pts = tooth_green.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], False, (0, 255, 0), 2, cv2.LINE_AA)  # BGR: 绿色

    # 对齐后的无牙颌绿线 → 黄色
    eden_green_aligned = aligned_eden_lines.get('green_line')
    if eden_green_aligned is not None and len(eden_green_aligned) >= 2:
        pts = eden_green_aligned.astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(overlay, [pts], False, (0, 255, 255), 2, cv2.LINE_AA)  # BGR: 黄色

    return overlay


def compute_alignment_confidence(tooth_lines: Dict[str, Optional[np.ndarray]],
                                 eden_lines: Dict[str, Optional[np.ndarray]],
                                 transform_params: Dict) -> float:
    """计算对齐的置信度分数。

    评估指标：
        1. 中线平行度误差：对齐后两条中线应平行，角度差应接近 0
        2. 绿线交点距离：对齐后绿线与中线交点应重合

    Args:
        tooth_lines: 牙齿投影线字典。
        eden_lines: 原始无牙颌投影线字典（变换前）。
        transform_params: align_by_midline 返回的变换参数字典。

    Returns:
        置信度分数 [0, 1]，1 表示完美对齐。
    """
    tooth_blue = tooth_lines.get('blue_line')
    eden_blue = eden_lines.get('blue_line')

    if tooth_blue is None or eden_blue is None:
        return 0.0

    # 对 eden 线施加变换
    angle = transform_params['angle']
    tx = transform_params['tx']
    ty = transform_params['ty']
    center = np.array(transform_params['center'])

    aligned_eden_blue = apply_transform(eden_blue, angle, tx, ty, center)

    # ---- 指标 1: 中线平行度误差 ----
    tooth_angle = _line_angle(tooth_blue)
    aligned_eden_angle = _line_angle(aligned_eden_blue)
    angle_diff = abs(tooth_angle - aligned_eden_angle)
    # 归一化到 [0, pi/2]
    angle_diff = min(angle_diff, np.pi - angle_diff)
    # 角度误差转换为 [0, 1] 的分数，5° 以内视为优秀
    angle_threshold = np.radians(5.0)
    angle_score = max(0.0, 1.0 - angle_diff / angle_threshold)

    # ---- 指标 2: 绿线交点距离 ----
    tooth_green = tooth_lines.get('green_line')
    eden_green = eden_lines.get('green_line')

    green_score = 1.0  # 默认满分（无绿线时不惩罚）
    if tooth_green is not None and eden_green is not None:
        aligned_eden_green = apply_transform(eden_green, angle, tx, ty, center)

        tooth_green_pt = _line_intersection_with_midline(tooth_green, tooth_blue)
        eden_green_pt = _line_intersection_with_midline(aligned_eden_green, aligned_eden_blue)

        if tooth_green_pt is not None and eden_green_pt is not None:
            dist = np.linalg.norm(tooth_green_pt - eden_green_pt)
            # 10 像素以内视为优秀
            dist_threshold = 10.0
            green_score = max(0.0, 1.0 - dist / dist_threshold)

    # ---- 指标 3: 中线重合度（中点距离） ----
    tooth_mid = _line_midpoint(tooth_blue)
    eden_mid = _line_midpoint(aligned_eden_blue)
    mid_dist = np.linalg.norm(tooth_mid - eden_mid)
    # 5 像素以内视为优秀
    mid_threshold = 5.0
    mid_score = max(0.0, 1.0 - mid_dist / mid_threshold)

    # 综合置信度：加权平均
    # 中线平行度最重要，中线重合次之，绿线交点辅助
    confidence = 0.4 * angle_score + 0.3 * mid_score + 0.3 * green_score

    return float(np.clip(confidence, 0.0, 1.0))
