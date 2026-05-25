"""
验证管线可视化报告生成模块

生成几何一致性验证的各类可视化图表与 HTML 报告，包括：
- 几何评分 vs 模型概率散点图
- 指标分布直方图
- 叠加对比图
- 混淆分析柱状图
- ROC 曲线
- 自包含 HTML 报告
"""

import os
import base64
from io import BytesIO
from typing import Dict, List, Optional, Any

import matplotlib
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
matplotlib.rcParams['axes.unicode_minus'] = False

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import roc_curve, auc


# ---------------------------------------------------------------------------
# 类别定义与颜色映射
# ---------------------------------------------------------------------------
CATEGORY_COLORS = {
    "agree_match": "green",
    "agree_reject": "blue",
    "model_miss": "orange",
    "model_false": "red",
}

CATEGORY_LABELS = {
    "agree_match": "一致匹配",
    "agree_reject": "一致拒绝",
    "model_miss": "模型漏检",
    "model_false": "模型误判",
}

METRIC_KEYS = [
    "curve_hausdorff", "midline_angle", "green_line_distance",
    "width_ratio", "depth_ratio", "area_ratio",
    "overlap_iou", "cross_correlation",
    "geometry_score", "model_prob",
]

METRIC_TITLES = {
    "curve_hausdorff": "曲线 Hausdorff 距离",
    "midline_angle": "中线夹角",
    "green_line_distance": "绿线距离",
    "width_ratio": "宽度比",
    "depth_ratio": "深度比",
    "area_ratio": "面积比",
    "overlap_iou": "重叠 IoU",
    "cross_correlation": "互相关",
    "geometry_score": "几何评分",
    "model_prob": "模型概率",
}


def _extract_arrays(results: List[Dict], key: str) -> np.ndarray:
    """从结果列表中提取指定键的值数组，缺失值用 NaN 填充。"""
    values = []
    for r in results:
        v = r.get(key)
        values.append(float(v) if v is not None else np.nan)
    return np.array(values)


def _categorize(results: List[Dict],
                geometry_threshold: float = 0.5,
                model_threshold: float = 0.5) -> Dict[str, List[Dict]]:
    """将结果按四分类划分。

    Parameters
    ----------
    results : list[dict]
        每个元素需包含 geometry_score、model_prob、is_match 键。
    geometry_threshold : float
        几何评分阈值，高于此值视为几何匹配。
    model_threshold : float
        模型概率阈值，高于此值视为模型匹配。

    Returns
    -------
    dict
        四分类字典：agree_match, agree_reject, model_miss, model_false。
    """
    cats: Dict[str, List[Dict]] = {k: [] for k in CATEGORY_COLORS}
    for r in results:
        geo = r.get("geometry_score", 0.0)
        mdl = r.get("model_prob", 0.0)
        truth = r.get("is_match", False)

        geo_match = geo >= geometry_threshold
        mdl_match = mdl >= model_threshold

        if truth and mdl_match:
            cats["agree_match"].append(r)
        elif not truth and not mdl_match:
            cats["agree_reject"].append(r)
        elif truth and not mdl_match:
            cats["model_miss"].append(r)
        else:
            cats["model_false"].append(r)

    return cats


# ---------------------------------------------------------------------------
# 1. 散点图：geometry_score vs model_probability
# ---------------------------------------------------------------------------
def plot_geometry_vs_model(results: List[Dict],
                           output_path: str,
                           geometry_threshold: float = 0.5,
                           model_threshold: float = 0.5) -> None:
    """绘制几何评分 vs 模型概率散点图。

    按四分类着色，添加阈值线和象限标签。

    Parameters
    ----------
    results : list[dict]
        每个元素需包含 geometry_score、model_prob、is_match 键。
    output_path : str
        输出图片路径。
    geometry_threshold : float
        几何评分阈值线位置。
    model_threshold : float
        模型概率阈值线位置。
    """
    cats = _categorize(results, geometry_threshold, model_threshold)

    fig, ax = plt.subplots(figsize=(10, 8))

    for cat_key, color in CATEGORY_COLORS.items():
        data = cats[cat_key]
        if not data:
            continue
        x = _extract_arrays(data, "geometry_score")
        y = _extract_arrays(data, "model_prob")
        ax.scatter(x, y, c=color, label=CATEGORY_LABELS[cat_key],
                   alpha=0.7, edgecolors="white", linewidth=0.5, s=40)

    # 阈值线
    ax.axvline(x=geometry_threshold, color="gray", linestyle="--", linewidth=1)
    ax.axhline(y=model_threshold, color="gray", linestyle="--", linewidth=1)

    # 象限标签
    ax.text(geometry_threshold / 2, (1 + model_threshold) / 2,
            "几何匹配\n模型匹配", ha="center", va="center",
            fontsize=9, color="green", alpha=0.6)
    ax.text((1 + geometry_threshold) / 2, (1 + model_threshold) / 2,
            "几何拒绝\n模型匹配", ha="center", va="center",
            fontsize=9, color="red", alpha=0.6)
    ax.text(geometry_threshold / 2, model_threshold / 2,
            "几何匹配\n模型拒绝", ha="center", va="center",
            fontsize=9, color="orange", alpha=0.6)
    ax.text((1 + geometry_threshold) / 2, model_threshold / 2,
            "几何拒绝\n模型拒绝", ha="center", va="center",
            fontsize=9, color="blue", alpha=0.6)

    ax.set_xlabel("几何评分 (geometry_score)", fontsize=12)
    ax.set_ylabel("模型概率 (model_prob)", fontsize=12)
    ax.set_title("几何评分 vs 模型概率", fontsize=14)
    ax.set_xlim(-0.05, 1.05)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(loc="upper left", fontsize=10)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 2. 指标分布直方图
# ---------------------------------------------------------------------------
def plot_metric_distributions(results: List[Dict], output_path: str) -> None:
    """绘制各指标的正负样本分布直方图。

    4x4 子图网格，每个子图展示匹配对（蓝色）与非匹配对（红色）的
    指标值直方图叠加。

    Parameters
    ----------
    results : list[dict]
        每个元素需包含 is_match 键及各指标键。
    output_path : str
        输出图片路径。
    """
    match_results = [r for r in results if r.get("is_match", False)]
    non_match_results = [r for r in results if not r.get("is_match", False)]

    # 4x4 = 16 格，10 个指标 + 6 个空格
    n_metrics = len(METRIC_KEYS)
    n_rows, n_cols = 4, 4

    fig, axes = plt.subplots(n_rows, n_cols, figsize=(20, 16))
    axes_flat = axes.flatten()

    for idx, key in enumerate(METRIC_KEYS):
        ax = axes_flat[idx]
        match_vals = _extract_arrays(match_results, key)
        non_match_vals = _extract_arrays(non_match_results, key)

        # 移除 NaN
        match_vals = match_vals[~np.isnan(match_vals)]
        non_match_vals = non_match_vals[~np.isnan(non_match_vals)]

        bins = 30
        if len(match_vals) > 0:
            ax.hist(match_vals, bins=bins, alpha=0.6, color="blue",
                    label="匹配", density=True)
        if len(non_match_vals) > 0:
            ax.hist(non_match_vals, bins=bins, alpha=0.6, color="red",
                    label="非匹配", density=True)

        ax.set_title(METRIC_TITLES.get(key, key), fontsize=10)
        ax.legend(fontsize=7)

    # 隐藏多余子图
    for idx in range(n_metrics, n_rows * n_cols):
        axes_flat[idx].set_visible(False)

    fig.suptitle("指标分布：匹配 vs 非匹配", fontsize=16, y=1.01)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 3. 叠加对比图
# ---------------------------------------------------------------------------
def plot_overlay_comparison(tooth_img: np.ndarray,
                            eden_img: np.ndarray,
                            aligned_eden: np.ndarray,
                            overlay: np.ndarray,
                            output_path: str) -> None:
    """绘制 2x2 叠加对比图。

    Parameters
    ----------
    tooth_img : np.ndarray
        牙齿投影图像。
    eden_img : np.ndarray
        无牙颌投影图像。
    aligned_eden : np.ndarray
        对齐后的无牙颌投影图像。
    overlay : np.ndarray
        叠加可视化图像。
    output_path : str
        输出图片路径。
    """
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))

    images = [
        (tooth_img, "牙齿投影"),
        (eden_img, "无牙颌投影"),
        (aligned_eden, "对齐后无牙颌"),
        (overlay, "叠加对比"),
    ]

    for ax, (img, title) in zip(axes.flatten(), images):
        if img is None:
            ax.text(0.5, 0.5, "无数据", ha="center", va="center",
                    fontsize=14, transform=ax.transAxes)
            ax.set_title(title, fontsize=12)
            ax.axis("off")
            continue

        # 统一转为 RGB 显示
        if img.ndim == 2:
            ax.imshow(img, cmap="gray")
        else:
            # OpenCV BGR -> RGB
            ax.imshow(img[..., ::-1])
        ax.set_title(title, fontsize=12)
        ax.axis("off")

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 4. 混淆分析柱状图
# ---------------------------------------------------------------------------
def plot_confusion_analysis(results: List[Dict],
                            output_path: str,
                            geometry_threshold: float = 0.5,
                            model_threshold: float = 0.5) -> None:
    """绘制四分类柱状图。

    Parameters
    ----------
    results : list[dict]
        每个元素需包含 geometry_score、model_prob、is_match 键。
    output_path : str
        输出图片路径。
    geometry_threshold : float
        几何评分阈值。
    model_threshold : float
        模型概率阈值。
    """
    cats = _categorize(results, geometry_threshold, model_threshold)

    cat_keys = list(CATEGORY_COLORS.keys())
    counts = [len(cats[k]) for k in cat_keys]
    colors = [CATEGORY_COLORS[k] for k in cat_keys]
    labels = [CATEGORY_LABELS[k] for k in cat_keys]

    fig, ax = plt.subplots(figsize=(8, 6))
    bars = ax.bar(labels, counts, color=colors, edgecolor="white", linewidth=0.8)

    # 在柱子上方标注数量
    for bar, count in zip(bars, counts):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.3,
                str(count), ha="center", va="bottom", fontsize=12, fontweight="bold")

    ax.set_ylabel("样本数", fontsize=12)
    ax.set_title("混淆分析", fontsize=14)
    ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# 5. HTML 报告
# ---------------------------------------------------------------------------
def generate_html_report(results: List[Dict],
                         summary: Dict[str, Any],
                         output_dir: str,
                         geometry_threshold: float = 0.5,
                         model_threshold: float = 0.5) -> str:
    """生成自包含 HTML 可视化报告。

    报告包含：汇总统计表、散点图、分布图、混淆分析图、逐样本详情。

    Parameters
    ----------
    results : list[dict]
        验证结果列表，每个元素需包含 geometry_score、model_prob、is_match 键，
        以及可选的 overlay_path 键指向叠加图像路径。
    summary : dict
        汇总统计信息，可包含 total、agree_match、agree_reject、
        model_miss、model_false 等键。
    output_dir : str
        输出目录，报告及图片均写入此目录。
    geometry_threshold : float
        几何评分阈值。
    model_threshold : float
        模型概率阈值。

    Returns
    -------
    str
        生成的 HTML 报告文件路径。
    """
    os.makedirs(output_dir, exist_ok=True)

    # 生成各图表
    scatter_path = os.path.join(output_dir, "scatter.png")
    dist_path = os.path.join(output_dir, "distributions.png")
    confusion_path = os.path.join(output_dir, "confusion.png")

    plot_geometry_vs_model(results, scatter_path, geometry_threshold, model_threshold)
    plot_metric_distributions(results, dist_path)
    plot_confusion_analysis(results, confusion_path, geometry_threshold, model_threshold)

    # 将图片编码为 base64 嵌入 HTML
    def _img_to_base64(path: str) -> str:
        if not os.path.exists(path):
            return ""
        with open(path, "rb") as f:
            data = base64.b64encode(f.read()).decode("utf-8")
        return f"data:image/png;base64,{data}"

    scatter_b64 = _img_to_base64(scatter_path)
    dist_b64 = _img_to_base64(dist_path)
    confusion_b64 = _img_to_base64(confusion_path)

    # 汇总统计表
    summary_rows = ""
    for key, value in summary.items():
        summary_rows += f"<tr><td>{key}</td><td>{value}</td></tr>\n"

    # 逐样本详情
    detail_rows = ""
    for i, r in enumerate(results):
        geo = r.get("geometry_score", "N/A")
        mdl = r.get("model_prob", "N/A")
        truth = r.get("is_match", False)
        cat_key = _get_category(r, geometry_threshold, model_threshold)
        color = CATEGORY_COLORS.get(cat_key, "gray")
        label = CATEGORY_LABELS.get(cat_key, cat_key)

        overlay_b64 = ""
        overlay_path = r.get("overlay_path")
        if overlay_path and os.path.exists(overlay_path):
            overlay_b64 = _img_to_base64(overlay_path)

        overlay_cell = ""
        if overlay_b64:
            overlay_cell = f'<img src="{overlay_b64}" style="max-width:200px;max-height:150px;">'
        else:
            overlay_cell = "—"

        detail_rows += (
            f"<tr>"
            f'<td style="color:{color};font-weight:bold">{label}</td>'
            f"<td>{i}</td>"
            f"<td>{geo:.4f}</td>"
            f"<td>{mdl:.4f}</td>"
            f"<td>{'是' if truth else '否'}</td>"
            f"<td>{overlay_cell}</td>"
            f"</tr>\n"
        )

    html = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<title>验证管线报告</title>
<style>
body {{ font-family: "Microsoft YaHei", "SimHei", sans-serif; margin: 20px; background: #f5f5f5; }}
h1 {{ color: #333; border-bottom: 2px solid #4a90d9; padding-bottom: 8px; }}
h2 {{ color: #555; margin-top: 30px; }}
table {{ border-collapse: collapse; width: 100%; margin: 10px 0; background: #fff; }}
th, td {{ border: 1px solid #ddd; padding: 8px 12px; text-align: center; }}
th {{ background: #4a90d9; color: #fff; }}
tr:nth-child(even) {{ background: #f9f9f9; }}
img.chart {{ max-width: 100%; height: auto; margin: 10px 0; }}
.section {{ background: #fff; padding: 15px; margin: 15px 0; border-radius: 8px; box-shadow: 0 1px 3px rgba(0,0,0,0.1); }}
</style>
</head>
<body>
<h1>验证管线可视化报告</h1>

<div class="section">
<h2>汇总统计</h2>
<table>
<tr><th>指标</th><th>值</th></tr>
{summary_rows}
</table>
</div>

<div class="section">
<h2>几何评分 vs 模型概率</h2>
<img class="chart" src="{scatter_b64}" alt="散点图">
</div>

<div class="section">
<h2>指标分布</h2>
<img class="chart" src="{dist_b64}" alt="分布图">
</div>

<div class="section">
<h2>混淆分析</h2>
<img class="chart" src="{confusion_b64}" alt="混淆分析">
</div>

<div class="section">
<h2>逐样本详情</h2>
<table>
<tr><th>分类</th><th>序号</th><th>几何评分</th><th>模型概率</th><th>真实匹配</th><th>叠加图</th></tr>
{detail_rows}
</table>
</div>

</body>
</html>"""

    report_path = os.path.join(output_dir, "report.html")
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)

    return report_path


def _get_category(r: Dict, geometry_threshold: float, model_threshold: float) -> str:
    """获取单条结果的分类标签。"""
    geo = r.get("geometry_score", 0.0)
    mdl = r.get("model_prob", 0.0)
    truth = r.get("is_match", False)
    mdl_match = mdl >= model_threshold

    if truth and mdl_match:
        return "agree_match"
    elif not truth and not mdl_match:
        return "agree_reject"
    elif truth and not mdl_match:
        return "model_miss"
    else:
        return "model_false"


# ---------------------------------------------------------------------------
# 6. ROC 曲线
# ---------------------------------------------------------------------------
def plot_roc_curve(results: List[Dict], output_path: str) -> None:
    """绘制 ROC 曲线，比较几何评分与模型概率的分类性能。

    Parameters
    ----------
    results : list[dict]
        每个元素需包含 is_match、geometry_score、model_prob 键。
    output_path : str
        输出图片路径。
    """
    y_true = _extract_arrays(results, "is_match").astype(int)
    geo_scores = _extract_arrays(results, "geometry_score")
    mdl_scores = _extract_arrays(results, "model_prob")

    # 移除含 NaN 的行
    valid = ~(np.isnan(geo_scores) | np.isnan(mdl_scores))
    y_true = y_true[valid]
    geo_scores = geo_scores[valid]
    mdl_scores = mdl_scores[valid]

    fig, ax = plt.subplots(figsize=(8, 8))

    # 几何评分 ROC
    if len(np.unique(y_true)) >= 2:
        fpr_geo, tpr_geo, _ = roc_curve(y_true, geo_scores)
        auc_geo = auc(fpr_geo, tpr_geo)
        ax.plot(fpr_geo, tpr_geo, color="blue", linewidth=2,
                label=f"几何评分 (AUC = {auc_geo:.3f})")

        # 模型概率 ROC
        fpr_mdl, tpr_mdl, _ = roc_curve(y_true, mdl_scores)
        auc_mdl = auc(fpr_mdl, tpr_mdl)
        ax.plot(fpr_mdl, tpr_mdl, color="red", linewidth=2,
                label=f"模型概率 (AUC = {auc_mdl:.3f})")
    else:
        ax.text(0.5, 0.5, "数据不足，无法绘制 ROC 曲线\n（需要正负样本均存在）",
                ha="center", va="center", fontsize=14, transform=ax.transAxes)

    # 对角线（随机分类器）
    ax.plot([0, 1], [0, 1], color="gray", linestyle="--", linewidth=1,
            label="随机分类器")

    ax.set_xlabel("假阳性率 (FPR)", fontsize=12)
    ax.set_ylabel("真阳性率 (TPR)", fontsize=12)
    ax.set_title("ROC 曲线对比", fontsize=14)
    ax.legend(loc="lower right", fontsize=11)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
