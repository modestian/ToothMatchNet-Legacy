"""
牙列-无牙颌曲线相似度计算
===========================
输入: 牙列标线投影图 (arch) 和 无牙颌标线投影图 (ridge)
输出: 闭合区域面积 (越小越相似) + 可视化

标线颜色约定:
- 红色: 曲线 (牙弓线 / 牙槽嵴线)
- 蓝色: 中线
- 绿色: 垂线 (切牙前端线 / 切牙乳突垂线)

坐标系（归一化后）:
- 原点  = 中线与垂线交点（锚点）
- Y 轴  = 中线方向，正方向指向曲线开口（离顶点远的方向）
- X 轴  = 垂线方向，与 Y 轴正交
- 曲线关于 x=0 近似对称，断裂就在 x≈0（蓝色中线遮挡红色）
"""

import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree
from scipy.ndimage import label as nd_label, uniform_filter1d
from dataclasses import dataclass
from typing import Dict, Tuple, Optional, List
from shapely.geometry import Polygon
import os
import sys


# ──────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────

@dataclass
class CurveData:
    curve:      np.ndarray   # 原始像素坐标（红线点集）
    midline:    np.ndarray
    perp:       np.ndarray
    anchor:     np.ndarray   # 锚点（像素坐标）
    mid_dir:    np.ndarray   # 中线单位方向
    perp_dir:   np.ndarray   # 垂线单位方向
    curve_norm: np.ndarray   # 归一化后曲线点集（无序）


# ──────────────────────────────────────────────
# 图像提取（原版逻辑，不改动）
# ──────────────────────────────────────────────

def extract_color_masks(img_bgr: np.ndarray) -> Dict:
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, np.array([0,  80, 50]), np.array([15,  255, 255])),
        cv2.inRange(hsv, np.array([165,80, 50]), np.array([180, 255, 255]))
    )
    blue  = cv2.inRange(hsv, np.array([100,150,50]), np.array([130,255,255]))
    green = cv2.inRange(hsv, np.array([35,  80,50]), np.array([75, 255,255]))
    return {'red': red, 'blue': blue, 'green': green}


def get_connected_components(mask: np.ndarray, min_pixels: int = 30) -> List[np.ndarray]:
    lbl, n = nd_label(mask > 0)
    comps = []
    for i in range(1, n + 1):
        coords = np.stack(np.where(lbl == i)[::-1], axis=1).astype(np.float32)
        if len(coords) >= min_pixels:
            comps.append(coords)
    return comps


def is_straight_line(pts: np.ndarray, aspect: float = 2.0) -> bool:
    if len(pts) < 10:
        return False
    rect = cv2.minAreaRect(pts)
    w, h = rect[1]
    if min(w, h) < 1:
        return False
    return max(w, h) / (min(w, h) + 1e-6) > aspect


def get_line_direction(pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    c = pts.mean(axis=0)
    _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
    return vt[0], c


def merge_curve_components(comps: List[np.ndarray]) -> Optional[np.ndarray]:
    """将断开的红色连通区域合并成一条曲线"""
    if not comps:
        return None
    if len(comps) == 1:
        return comps[0]

    def endpoints(pts):
        c = pts.mean(axis=0)
        _, _, vt = np.linalg.svd(pts - c, full_matrices=False)
        proj = (pts - c) @ vt[0]
        return pts[np.argmin(proj)], pts[np.argmax(proj)]

    merged, used = comps[0].copy(), {0}
    while len(used) < len(comps):
        e1, e2 = endpoints(merged)
        best = (float('inf'), -1, False, False)
        for i, c in enumerate(comps):
            if i in used:
                continue
            ce1, ce2 = endpoints(c)
            for d, rev, first in [
                (np.linalg.norm(e1-ce1), False, True),
                (np.linalg.norm(e1-ce2), True,  True),
                (np.linalg.norm(e2-ce1), False, False),
                (np.linalg.norm(e2-ce2), True,  False),
            ]:
                if d < best[0]:
                    best = (d, i, rev, first)
        _, bi, rev, first = best
        c = comps[bi][::-1] if rev else comps[bi]
        merged = np.vstack([c, merged]) if first else np.vstack([merged, c])
        used.add(bi)
    return merged


def extract_lines_from_image(img_bgr: np.ndarray, name: str = "image") -> Dict:
    masks = extract_color_masks(img_bgr)
    red_comps   = get_connected_components(masks['red'],   50)
    blue_comps  = get_connected_components(masks['blue'],  100)
    green_comps = get_connected_components(masks['green'], 20)

    blue_lines  = [c for c in blue_comps  if is_straight_line(c, 2.0)]
    green_lines = [c for c in green_comps if is_straight_line(c, 1.5)]

    curve   = merge_curve_components(red_comps)
    midline = (max(blue_lines, key=len) if blue_lines
               else (max(blue_comps, key=len) if blue_comps else None))
    perp    = (min(green_lines, key=len) if len(green_lines) > 1
               else (green_lines[0] if green_lines
               else (max(green_comps, key=len) if green_comps else None)))

    if curve is None or midline is None or perp is None:
        raise ValueError(f"[{name}] 无法提取完整标线")

    print(f"[{name}] 红线:{len(curve)}点  蓝线:{len(midline)}点  绿线:{len(perp)}点")
    return {'curve': curve, 'midline': midline, 'perp': perp}


# ──────────────────────────────────────────────
# 归一化（原版逻辑，不改动）
# ──────────────────────────────────────────────

def compute_anchor_and_directions(midline_pts: np.ndarray,
                                  perp_pts: np.ndarray) -> Tuple:
    """计算中线与垂线交点（锚点）及各自方向"""
    mid_dir, mid_c   = get_line_direction(midline_pts)
    perp_dir, perp_c = get_line_direction(perp_pts)
    mid_dir  /= np.linalg.norm(mid_dir)
    perp_dir /= np.linalg.norm(perp_dir)

    A = np.column_stack([mid_dir, -perp_dir])
    b = perp_c - mid_c
    try:
        ts = np.linalg.lstsq(A, b, rcond=None)[0]
        anchor = mid_c + ts[0] * mid_dir
    except Exception:
        anchor = (mid_c + perp_c) / 2
    return anchor, mid_dir, perp_dir


def normalize_curve(curve_pts: np.ndarray, anchor: np.ndarray,
                    mid_dir: np.ndarray, perp_dir: np.ndarray) -> Tuple:
    """
    平移 + 旋转归一化：
    - 平移：锚点 → 原点
    - 旋转：使 Y 轴 = 中线方向（正向朝曲线开口），X 轴 = 垂线方向
    
    关键约束（防止镜像）：
    1. 旋转矩阵行列式必须为 +1（纯旋转，无反射）
    2. X轴必须指向图像右侧（x_dir[0] > 0）
    3. Y轴必须指向曲线开口方向
    """
    centered  = curve_pts - anchor
    
    # 确定 Y 轴方向：指向曲线开口（远离顶点的方向）
    far_point = centered[np.argmax(np.linalg.norm(centered, axis=1))]
    y_dir = mid_dir if np.dot(mid_dir, far_point) > 0 else -mid_dir

    # x_dir = y_dir 顺时针转90°，保证 det(R)=+1（纯旋转，无镜像）
    x_dir = np.array([y_dir[1], -y_dir[0]])

    # 双重约束：保证坐标系一致性，防止镜像
    # 约束1：X轴必须指向右侧
    if x_dir[0] < 0:
        x_dir = -x_dir
        y_dir = -y_dir
    
    # 约束2：确保旋转矩阵行列式为 +1（纯旋转）
    R = np.array([x_dir, y_dir])
    det = np.linalg.det(R)
    if det < 0:
        R = -R
        x_dir = -x_dir
        y_dir = -y_dir

    curve_norm = centered @ R.T
    return curve_norm, {'R': R, 'y_dir': y_dir, 'x_dir': x_dir, 'anchor': anchor}


# ──────────────────────────────────────────────
# 连续化：排序 → 桥接 → 平滑
# （利用归一化坐标已知几何：中线=Y轴，断裂在x≈0）
# ──────────────────────────────────────────────

def sort_normalized_curve(curve_norm: np.ndarray) -> np.ndarray:
    """
    在归一化坐标中对无序点集排序，输出从左末端→顶点→右末端的连续序列。

    归一化坐标保证：
    - 曲线关于 x=0 近似对称，断裂在 x≈0（中线遮挡）
    - Y 轴方向由 normalize_curve 决定，顶点可能在 y_min 或 y_max

    关键判断：
    - 末端（大|x|）和顶点（|x|≈0）在 y 方向哪侧？
    - 计算 |x| 与 y 的 Pearson 相关：
        corr > 0 → 大|x|对应大y → 末端在y_max，顶点在y_min（正常U形）
        corr < 0 → 大|x|对应小y → 末端在y_min，顶点在y_max（倒U形）

    排序策略（目标：左末端 → 顶点 → 右末端）：
    - 正常U：左侧y降序（末端→顶点），右侧y升序（顶点→末端）
    - 倒U  ：左侧y升序（末端→顶点），右侧y降序（顶点→末端）
    """
    left  = curve_norm[curve_norm[:, 0] <  0]
    right = curve_norm[curve_norm[:, 0] >= 0]

    if len(left) == 0 or len(right) == 0:
        return curve_norm[np.argsort(curve_norm[:, 0])]

    # 末端在 y_max 还是 y_min？
    x_abs = np.abs(curve_norm[:, 0])
    corr  = np.corrcoef(x_abs, curve_norm[:, 1])[0, 1]
    ends_at_ymax = corr > 0   # True → 正常U，False → 倒U

    if ends_at_ymax:
        left_sorted  = left [np.argsort(-left [:, 1])]  # y 降序：末端→顶点
        right_sorted = right[np.argsort( right[:, 1])]  # y 升序：顶点→末端
    else:
        left_sorted  = left [np.argsort( left [:, 1])]  # y 升序：末端→顶点
        right_sorted = right[np.argsort(-right[:, 1])]  # y 降序：顶点→末端

    print(f"    [排序] corr={corr:.3f}, 末端在{'y_max(正U)' if ends_at_ymax else 'y_min(倒U)'}")
    return np.vstack([left_sorted, right_sorted])


def bridge_curve_gaps(pts: np.ndarray, gap_factor: float = 3.5) -> np.ndarray:
    """
    检测并线性插值填充曲线中的大间隙（由中线遮挡产生）。
    pts 已按顺序排好。
    """
    if len(pts) < 4:
        return pts
    dists  = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    median = np.median(dists)
    if median < 1e-6:
        return pts

    gap_idx = np.where(dists > median * gap_factor)[0]
    if len(gap_idx) == 0:
        return pts

    print(f"    [桥接] {len(gap_idx)} 处断裂，正在填充...")
    result, prev = [], 0
    for gi in gap_idx:
        result.append(pts[prev:gi + 1])
        p1, p2  = pts[gi], pts[gi + 1]
        n_fill  = max(3, int(dists[gi] / median))
        ts      = np.linspace(0, 1, n_fill + 2)[1:-1]
        result.append(np.outer(1 - ts, p1) + np.outer(ts, p2))
        prev = gi + 1
    result.append(pts[prev:])
    return np.vstack(result)


def smooth_curve_points(pts: np.ndarray, window: int = 31) -> np.ndarray:
    """逐维度移动平均平滑，mode='nearest' 保护端点"""
    n = len(pts)
    if n < 5:
        return pts
    w = min(window, max(3, (n // 3) * 2 - 1))
    w = w if w % 2 == 1 else w - 1
    w = max(3, w)
    out = np.zeros_like(pts, dtype=float)
    for d in range(pts.shape[1]):
        out[:, d] = uniform_filter1d(pts[:, d].astype(float), size=w, mode='nearest')
    return out


def prepare_continuous_curve(curve_norm: np.ndarray, smooth_window: int = 31) -> np.ndarray:
    """
    将归一化后的无序/断裂点集转为连续平滑曲线。
    步骤：sort_normalized_curve → bridge_curve_gaps → smooth_curve_points
    返回数组：[0] = 左末端，[-1] = 右末端。
    """
    sorted_pts = sort_normalized_curve(curve_norm)
    bridged    = bridge_curve_gaps(sorted_pts)
    smoothed   = smooth_curve_points(bridged, window=smooth_window)
    return smoothed


# ──────────────────────────────────────────────
# 重采样 & 评分区域
# ──────────────────────────────────────────────

def resample_equidistant(pts: np.ndarray, n: int = 1000) -> np.ndarray:
    """等弧长重采样为 n 个点"""
    if len(pts) < 2:
        return pts
    segs   = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    cumlen = np.concatenate([[0], np.cumsum(segs)])
    total  = cumlen[-1]
    if total < 1e-6:
        return pts
    tgt    = np.linspace(0, total, n)
    out    = np.zeros((n, pts.shape[1]))
    for d in range(pts.shape[1]):
        out[:, d] = np.interp(tgt, cumlen, pts[:, d])
    return out


def extract_scoring_region(curve_cont: np.ndarray, ratio: float = 0.33) -> np.ndarray:
    """
    截取评分区域：从顶端 1/3 处向开口方向延伸。
    curve_cont 已连续化，y 值最小处 = 顶点，y 值最大处 = 末端。
    截取 y >= y_min + ratio*(y_max-y_min) 的部分（开口侧 2/3）。
    """
    y = curve_cont[:, 1]
    cutoff = y.min() + ratio * (y.max() - y.min())
    region = curve_cont[y >= cutoff]
    if len(region) < 10:
        region = curve_cont   # 防止截取失败
    return region


# ──────────────────────────────────────────────
# 闭合面积计算
# ──────────────────────────────────────────────

def compute_closed_area(arch_cont: np.ndarray, ridge_cont: np.ndarray) -> Dict:
    """
    计算两条连续曲线围成的闭合区域面积。

    arch_cont / ridge_cont 已经是 prepare_continuous_curve 的输出：
    - [0]  = 左末端，[-1] = 右末端
    - 顺序：左末端 → 顶点 → 右末端

    端点配对原则（参考用户举例 y1=2x²，y2=x²+1）：
    - 同侧相连：arch 左末端 ↔ ridge 左末端，arch 右末端 ↔ ridge 右末端
    - 不同侧（arch左↔ridge右）在几何上连线更长，选距离之和最短的方案
    """
    N       = 1000
    arch_rs = resample_equidistant(arch_cont, N)
    ridge_rs= resample_equidistant(ridge_cont, N)

    # 方案 A：同侧（arch左↔ridge左，arch右↔ridge右）
    dA = (np.linalg.norm(arch_rs[0] - ridge_rs[0]) +
          np.linalg.norm(arch_rs[-1]- ridge_rs[-1]))
    # 方案 B：异侧（arch左↔ridge右，arch右↔ridge左）
    dB = (np.linalg.norm(arch_rs[0] - ridge_rs[-1]) +
          np.linalg.norm(arch_rs[-1]- ridge_rs[0]))

    if dA <= dB:
        polygon  = np.vstack([arch_rs, ridge_rs[::-1]])
        conn     = "同侧 (左-左, 右-右)"
        arch_e   = np.array([arch_rs[0],  arch_rs[-1]])
        ridge_e  = np.array([ridge_rs[0], ridge_rs[-1]])
        ridge_draw = ridge_rs
    else:
        ridge_rs  = ridge_rs[::-1]
        polygon   = np.vstack([arch_rs, ridge_rs[::-1]])
        conn      = "异侧 (左-右, 右-左)"
        arch_e    = np.array([arch_rs[0],  arch_rs[-1]])
        ridge_e   = np.array([ridge_rs[0], ridge_rs[-1]])
        ridge_draw = ridge_rs

    # 面积（Shapely；失败则 Shoelace）
    try:
        poly = Polygon(polygon)
        if not poly.is_valid:
            poly = poly.buffer(0)
        area = float(poly.area)
    except Exception:
        x, y = polygon[:, 0], polygon[:, 1]
        area = 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(y[:-1], x[1:]))

    # 归一化面积
    all_pts  = np.vstack([arch_cont, ridge_cont])
    bbox     = ((all_pts[:, 0].max() - all_pts[:, 0].min()) *
                (all_pts[:, 1].max() - all_pts[:, 1].min()))
    norm_area= area / bbox if bbox > 0 else 0

    # 平均距离（辅助信息）
    ta = cKDTree(arch_cont)
    tr = cKDTree(ridge_cont)
    avg_dist = (ta.query(ridge_cont)[0].mean() + tr.query(arch_cont)[0].mean()) / 2

    return {
        'area':           area,
        'normalized_area':norm_area,
        'bbox_area':      float(bbox),
        'avg_distance':   float(avg_dist),
        'connection_type':conn,
        'arch_endpoints': arch_e,
        'ridge_endpoints':ridge_e,
        'polygon':        polygon,
        'arch_draw':      arch_rs,
        'ridge_draw':     ridge_draw,
    }


# ──────────────────────────────────────────────
# 可视化
# ──────────────────────────────────────────────

def visualize_result(arch_data: CurveData, ridge_data: CurveData,
                     arch_cont: np.ndarray, ridge_cont: np.ndarray,
                     arch_score_pts: np.ndarray, ridge_score_pts: np.ndarray,
                     score: Dict, output_path: str = None):
    """
    四格图：
    左上：归一化后的完整曲线（连续化后）
    右上：闭合区域 + 端点连接
    左下：距离分布直方图
    右下：指标柱状图
    """
    fig, axes = plt.subplots(2, 2, figsize=(16, 14))

    # ── 左上：归一化完整连续曲线 ──
    ax = axes[0, 0]
    # 原始散点（灰色，展示归一化前的提取效果）
    ax.scatter(arch_data.curve_norm[:, 0], arch_data.curve_norm[:, 1],
               c='lightgray', s=1, alpha=0.4, label='Raw pixels')
    # 连续化后的曲线
    ax.plot(arch_cont[:, 0], arch_cont[:, 1],
            '-', c='darkorange', linewidth=2, alpha=0.9, label='Arch (continuous)')
    ax.plot(ridge_cont[:, 0], ridge_cont[:, 1],
            '-', c='steelblue', linewidth=2, alpha=0.9, label='Ridge (continuous)')
    ax.scatter([0], [0], c='red', s=120, marker='^', zorder=6, label='Anchor')
    ax.set_title('Normalized Curves — Gap Bridged & Smoothed')
    ax.legend(fontsize=8)
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # 翻转Y轴以匹配图像坐标系

    # ── 右上：闭合区域 ──
    ax   = axes[0, 1]
    poly = score['polygon']
    arch_draw  = score['arch_draw']
    ridge_draw = score['ridge_draw']
    arch_e     = score['arch_endpoints']
    ridge_e    = score['ridge_endpoints']

    if len(poly) > 2:
        ax.add_patch(plt.Polygon(poly, alpha=0.22, facecolor='mediumpurple',
                                 edgecolor='indigo', linewidth=1.5))

    ax.plot(arch_draw[:, 0],  arch_draw[:, 1],  '-', c='darkorange',
            linewidth=2.5, alpha=0.9, label='Arch')
    ax.plot(ridge_draw[:, 0], ridge_draw[:, 1], '-', c='limegreen',
            linewidth=2.5, alpha=0.9, label='Ridge')

    # 评分区域散点（橙/绿）
    ax.scatter(arch_score_pts[:, 0],  arch_score_pts[:, 1],
               c='darkorange', s=3, alpha=0.5, label='Arch scoring')
    ax.scatter(ridge_score_pts[:, 0], ridge_score_pts[:, 1],
               c='limegreen',  s=3, alpha=0.5, label='Ridge scoring')

    # 端点标记
    ax.scatter(arch_e[:, 0],  arch_e[:, 1],  c='darkorange', s=180,
               marker='D', zorder=7, edgecolors='black', linewidth=1.5)
    ax.scatter(ridge_e[:, 0], ridge_e[:, 1], c='limegreen',  s=180,
               marker='s', zorder=7, edgecolors='black', linewidth=1.5)

    # 端点连接线
    if '同侧' in score['connection_type']:
        ax.plot([arch_e[0,0], ridge_e[0,0]], [arch_e[0,1], ridge_e[0,1]],
                'r--', linewidth=2, alpha=0.8, label='Connect L')
        ax.plot([arch_e[1,0], ridge_e[1,0]], [arch_e[1,1], ridge_e[1,1]],
                'b--', linewidth=2, alpha=0.8, label='Connect R')
    else:
        ax.plot([arch_e[0,0], ridge_e[1,0]], [arch_e[0,1], ridge_e[1,1]],
                'r--', linewidth=2, alpha=0.8, label='Connect 1')
        ax.plot([arch_e[1,0], ridge_e[0,0]], [arch_e[1,1], ridge_e[0,1]],
                'b--', linewidth=2, alpha=0.8, label='Connect 2')

    ax.scatter([0], [0], c='red', s=120, marker='^', zorder=6)
    ax.set_title(f"Closed Area: {score['area']:.1f} px²  |  Normalized: {score['normalized_area']:.4f}\n"
                 f"{score['connection_type']}")
    ax.legend(fontsize=7, loc='best')
    ax.axis('equal')
    ax.grid(True, alpha=0.3)
    ax.invert_yaxis()  # 翻转Y轴以匹配图像坐标系

    # ── 左下：距离分布 ──
    ax = axes[1, 0]
    ta = cKDTree(arch_score_pts)
    tr = cKDTree(ridge_score_pts)
    d_ar = ta.query(ridge_score_pts)[0]
    d_ra = tr.query(arch_score_pts)[0]
    ax.hist(d_ar, bins=50, alpha=0.55, color='orange', label='Arch→Ridge')
    ax.hist(d_ra, bins=50, alpha=0.55, color='lime',   label='Ridge→Arch')
    ax.axvline(score['avg_distance'], color='red', linestyle='--',
               label=f"Mean={score['avg_distance']:.1f}px")
    ax.set_title('Distance Distribution (scoring region)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # ── 右下：指标柱图 ──
    ax = axes[1, 1]
    keys = ['area', 'bbox_area', 'avg_distance']
    vals = [score[k] for k in keys]
    labels = ['Closed Area (px²)', 'Bounding Box (px²)', 'Avg Distance (px)']
    colors = ['#9b59b6', '#e74c3c', '#3498db']
    bars = ax.bar(range(3), vals, color=colors, alpha=0.8)
    ax.set_xticks(range(3))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel('Value (pixels)')
    ax.set_title(f"Metrics  |  Normalized Area: {score['normalized_area']:.4f}\n"
                 f"(smaller = more similar)")
    ax.grid(True, alpha=0.3, axis='y')
    for bar, v in zip(bars, vals):
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + max(vals)*0.01,
                f'{v:.1f}', ha='center', va='bottom', fontsize=9)

    plt.tight_layout()
    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f"已保存: {output_path}")
    plt.show()
    return fig


# ──────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────

def run_similarity_analysis(arch_path: str, ridge_path: str,
                            output_dir: str = None) -> Dict:
    if output_dir is None:
        output_dir = os.path.dirname(os.path.abspath(arch_path)) or '.'
    os.makedirs(output_dir, exist_ok=True)

    img_arch  = cv2.imread(arch_path)
    img_ridge = cv2.imread(ridge_path)
    if img_arch is None or img_ridge is None:
        raise ValueError("无法加载图像，请检查路径")
    print(f"图像尺寸: Arch {img_arch.shape}  Ridge {img_ridge.shape}")

    # 1. 提取标线
    arch_raw  = extract_lines_from_image(img_arch,  "Arch")
    ridge_raw = extract_lines_from_image(img_ridge, "Ridge")

    # 2. 锚点 & 方向
    anchor_a, mid_a, perp_a = compute_anchor_and_directions(
        arch_raw['midline'], arch_raw['perp'])
    anchor_r, mid_r, perp_r = compute_anchor_and_directions(
        ridge_raw['midline'], ridge_raw['perp'])

    # 3. 归一化（平移 + 旋转）——原版正确逻辑
    arch_norm,  _ = normalize_curve(arch_raw['curve'],  anchor_a, mid_a, perp_a)
    ridge_norm, _ = normalize_curve(ridge_raw['curve'], anchor_r, mid_r, perp_r)

    # 4. 连续化（排序 + 桥接断裂 + 平滑）
    print("\n处理 Arch 曲线...")
    arch_cont  = prepare_continuous_curve(arch_norm,  smooth_window=31)
    print("处理 Ridge 曲线...")
    ridge_cont = prepare_continuous_curve(ridge_norm, smooth_window=31)

    # 5. 截取评分区域（顶端 1/3 → 开口方向）
    arch_score  = extract_scoring_region(arch_cont,  ratio=0.33)
    ridge_score = extract_scoring_region(ridge_cont, ratio=0.33)
    print(f"\n评分区域: Arch {len(arch_score)}点  Ridge {len(ridge_score)}点")

    # 6. 计算闭合面积
    score = compute_closed_area(arch_cont, ridge_cont)

    # 7. 构建数据结构
    arch_data = CurveData(
        curve=arch_raw['curve'], midline=arch_raw['midline'],
        perp=arch_raw['perp'],   anchor=anchor_a,
        mid_dir=mid_a, perp_dir=perp_a, curve_norm=arch_norm)
    ridge_data = CurveData(
        curve=ridge_raw['curve'], midline=ridge_raw['midline'],
        perp=ridge_raw['perp'],   anchor=anchor_r,
        mid_dir=mid_r, perp_dir=perp_r, curve_norm=ridge_norm)

    # 8. 可视化
    vis_path = os.path.join(output_dir, "similarity_result.png")
    visualize_result(arch_data, ridge_data,
                     arch_cont, ridge_cont,
                     arch_score, ridge_score,
                     score, vis_path)

    print(f"\n{'='*50}")
    print(f"闭合区域面积  : {score['area']:.2f} px^2")
    print(f"归一化面积    : {score['normalized_area']:.4f}  (越小越相似)")
    print(f"平均点距离    : {score['avg_distance']:.2f} px")
    print(f"端点连接方式  : {score['connection_type']}")
    print(f"{'='*50}")
    return score


if __name__ == "__main__":
    import argparse
    p = argparse.ArgumentParser(description='牙列-无牙颌曲线相似度')
    p.add_argument('arch_image',  help='牙列标线投影图')
    p.add_argument('ridge_image', help='无牙颌标线投影图')
    p.add_argument('--output', '-o', dest='output_dir', default=None,
                   help='输出目录（默认: 图像同目录）')
    args = p.parse_args()
    result = run_similarity_analysis(args.arch_image, args.ridge_image, args.output_dir)
    print("\n结果详情:")
    for k, v in result.items():
        if isinstance(v, float):
            print(f"  {k}: {v:.4f}")
        elif isinstance(v, np.ndarray):
            print(f"  {k}: array{v.shape}")
        else:
            print(f"  {k}: {v}")