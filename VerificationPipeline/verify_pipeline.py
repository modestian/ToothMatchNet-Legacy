"""
verify_pipeline.py — 验证管线主模块

将投影线提取、对齐、几何度量与模型预测交叉验证整合在一起，
验证 ToothMatchNet Siamese 匹配模型的可靠性。

核心思路：
    手动标注的投影线（红/绿/蓝）→ 几何一致性评分
    深度图 → SiameseMatchNet 模型 → 匹配概率
    比较两者是否一致，分类为4种情况：
        agree_match   — 几何高 & 模型高（一致认可匹配）
        agree_reject  — 几何低 & 模型低（一致拒绝匹配）
        model_miss    — 几何高 & 模型低（模型漏检）
        model_false   — 几何低 & 模型高（模型误判）
"""

import os
import sys
import json
import argparse
import logging
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any

import numpy as np

# ---------------------------------------------------------------------------
# 确保 VerificationPipeline 目录下的兄弟模块可导入
# ---------------------------------------------------------------------------
_PIPELINE_DIR = Path(__file__).resolve().parent
_PROJECT_ROOT = _PIPELINE_DIR.parent
if str(_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_PIPELINE_DIR))
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from line_extractor import extract_lines, extract_foreground_mask, LineData, px_to_mm
from alignment import align_by_midline, create_overlay, compute_alignment_confidence
from geometry_metrics import compute_all_metrics, compute_geometry_score

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# 模型加载与预测辅助函数
# ---------------------------------------------------------------------------

def load_siamese_model(model_dir: str, device: str = 'cuda') -> Dict[str, Any]:
    """
    从 KFold 检查点目录加载 SiameseMatchNet 模型。

    支持两种模式：
        1. 最佳折模式：选择 summary.json 中 F1 最高的折
        2. 集成模式：加载所有折的模型，预测时取平均

    参数:
        model_dir: KFold 检查点目录路径（包含 fold_1/, fold_2/, ... 子目录）
        device: 推理设备 ('cuda' 或 'cpu')

    返回:
        字典，包含:
            - 'models': 模型列表（可能包含多个折的模型）
            - 'mode': 'best_fold' 或 'ensemble'
            - 'device': torch.device
            - 'best_fold': 最佳折编号（仅 best_fold 模式）
    """
    import torch
    from MatchingModel.kfold_train_only_depth import SiameseMatchNet

    model_dir = Path(model_dir)
    device_obj = torch.device(device if torch.cuda.is_available() else 'cpu')

    # 查找所有折目录
    fold_dirs = sorted(model_dir.glob("fold_*"))
    if not fold_dirs:
        raise FileNotFoundError(f"未找到折目录（fold_*）: {model_dir}")

    # 读取 summary.json 获取各折 F1
    summary_path = model_dir / "summary.json"
    fold_f1 = {}
    if summary_path.exists():
        with open(summary_path, 'r', encoding='utf-8') as f:
            summary = json.load(f)
        for r in summary.get("fold_results", []):
            fold_f1[r["fold"]] = r["best_f1"]
    else:
        # 无 summary.json 时，尝试加载所有折
        for fd in fold_dirs:
            fold_num = int(fd.name.split("_")[-1])
            fold_f1[fold_num] = 0.0

    if not fold_f1:
        raise RuntimeError(f"无法从 {model_dir} 获取折信息")

    # 选择最佳折
    best_fold = max(fold_f1, key=fold_f1.get)
    best_ckpt = model_dir / f"fold_{best_fold}" / "best_model.pth"

    if not best_ckpt.exists():
        raise FileNotFoundError(f"最佳折检查点不存在: {best_ckpt}")

    # 加载检查点获取模型配置
    ckpt = torch.load(str(best_ckpt), map_location=device_obj, weights_only=False)
    model_config = {
        'backbone_name': ckpt.get('backbone', 'resnet50'),
        'shared': ckpt.get('shared', False),
        'head_hidden': ckpt.get('head_hidden', (512, 128)),
        'head_dropout': ckpt.get('head_dropout', 0.1),
        'scale_dim': ckpt.get('scale_dim', 6),
    }

    # 如果只有一个折，或最佳折 F1 远超其他折，使用单模型
    use_ensemble = len(fold_f1) > 1 and _should_ensemble(fold_f1)

    models = []
    if use_ensemble:
        # 集成模式：加载所有折
        for fold_num in fold_f1:
            ckpt_path = model_dir / f"fold_{fold_num}" / "best_model.pth"
            if ckpt_path.exists():
                m = SiameseMatchNet(
                    backbone_name=model_config['backbone_name'],
                    pretrained=False,
                    shared=model_config['shared'],
                    head_hidden=model_config['head_hidden'],
                    head_dropout=model_config['head_dropout'],
                    scale_dim=model_config['scale_dim'],
                )
                state = torch.load(str(ckpt_path), map_location=device_obj,
                                   weights_only=False)
                m.load_state_dict(state['model_state_dict'])
                m.to(device_obj).eval()
                models.append(m)
        mode = 'ensemble'
    else:
        # 最佳折模式
        m = SiameseMatchNet(
            backbone_name=model_config['backbone_name'],
            pretrained=False,
            shared=model_config['shared'],
            head_hidden=model_config['head_hidden'],
            head_dropout=model_config['head_dropout'],
            scale_dim=model_config['scale_dim'],
        )
        m.load_state_dict(ckpt['model_state_dict'])
        m.to(device_obj).eval()
        models.append(m)
        mode = 'best_fold'

    logger.info(f"模型加载完成: mode={mode}, 折数={len(models)}, "
                f"best_fold={best_fold}, device={device_obj}")

    return {
        'models': models,
        'mode': mode,
        'device': device_obj,
        'best_fold': best_fold,
        'config': model_config,
    }


def _should_ensemble(fold_f1: Dict[int, float]) -> bool:
    """判断是否应使用集成模式（各折 F1 差异较小时集成更稳定）。"""
    f1_values = list(fold_f1.values())
    if len(f1_values) < 2:
        return False
    f1_std = float(np.std(f1_values))
    f1_mean = float(np.mean(f1_values))
    # F1 标准差小于均值的 10% 时，各折性能接近，集成有意义
    return f1_std < f1_mean * 0.10


def predict_single(model_info: Dict[str, Any],
                   tooth_depth: np.ndarray,
                   eden_depth: np.ndarray) -> float:
    """
    对单对深度图运行模型预测。

    参数:
        model_info: load_siamese_model 返回的字典
        tooth_depth: 牙齿深度图 (H, W) numpy 数组，值域 [0, 255]
        eden_depth: 牙颌深度图 (H, W) numpy 数组，值域 [0, 255]

    返回:
        匹配概率 (float, 0~1)
    """
    import torch
    import torch.nn.functional as F
    import torchvision.transforms.functional as TF
    from PIL import Image

    models = model_info['models']
    device = model_info['device']
    scale_dim = model_info['config']['scale_dim']
    image_size = (224, 224)

    def _prepare_depth(depth_arr: np.ndarray) -> torch.Tensor:
        """将 numpy 深度图转为模型输入张量。"""
        img = Image.fromarray(depth_arr.astype(np.uint8), mode='L')
        orig_w, orig_h = img.size
        target_h, target_w = image_size
        scale = min(target_w / orig_w, target_h / orig_h)
        new_w = int(round(orig_w * scale))
        new_h = int(round(orig_h * scale))
        img = img.resize((new_w, new_h), Image.BILINEAR)
        pad_t = (target_h - new_h) // 2
        pad_l = (target_w - new_w) // 2
        t = TF.to_tensor(img)
        t = F.pad(t, [pad_l, target_w - new_w - pad_l,
                       pad_t, target_h - new_h - pad_t])
        # 归一化到 [-1, 1]
        t = (t - 0.5) / 0.5
        fg_ratio = float((t > -1.0).sum().item()) / (target_h * target_w)
        return t, scale, fg_ratio

    tooth_t, ts, tfg = _prepare_depth(tooth_depth)
    eden_t, es, efg = _prepare_depth(eden_depth)

    eps = 1e-6
    sf = torch.tensor([
        float(np.log(max(ts, eps))),
        float(np.log(max(es, eps))),
        float(np.log(ts / max(es, eps))),
        float(np.log(max(tfg, eps))),
        float(np.log(max(efg, eps))),
        float(np.log(max(tfg, eps) / max(efg, eps))),
    ], dtype=torch.float32).unsqueeze(0)

    tooth_t = tooth_t.unsqueeze(0).to(device)
    eden_t = eden_t.unsqueeze(0).to(device)
    sf = sf.to(device)

    probs = []
    with torch.no_grad():
        for m in models:
            logit = m(tooth_t, eden_t, sf)
            prob = torch.sigmoid(logit).item()
            probs.append(prob)

    # 集成时取平均
    return float(np.mean(probs))


# ---------------------------------------------------------------------------
# 主验证管线类
# ---------------------------------------------------------------------------

class VerificationPipeline:
    """
    验证管线：将几何一致性与模型预测进行交叉验证。

    工作流程：
        1. 加载样本对（投影图 + 深度图）
        2. 从投影图提取线条 → 对齐 → 计算几何度量
        3. 从深度图运行模型预测
        4. 比较几何评分与模型预测，分类为4种情况
    """

    def __init__(self, model_dir: Optional[str] = None,
                 device: str = 'cuda',
                 scale_ratio: float = 20.0,
                 geometry_threshold: float = 0.5,
                 model_threshold: float = 0.5):
        """
        参数:
            model_dir: 训练好的 SiameseMatchNet 检查点目录。
                       若为 None，则仅运行几何验证，不运行模型预测。
            device: 推理设备 ('cuda' 或 'cpu')
            scale_ratio: 像素/毫米 换算比例（默认 20.0 px/mm）
            geometry_threshold: 几何评分阈值（高于此值认为几何一致）
            model_threshold: 模型预测阈值（高于此值认为模型判定匹配）
        """
        self.scale_ratio = scale_ratio
        self.geometry_threshold = geometry_threshold
        self.model_threshold = model_threshold
        self.device = device

        # 模型相关
        self.model_info = None
        if model_dir is not None:
            self.model_info = load_siamese_model(model_dir, device)

        # 当前样本数据
        self.tooth_proj = None
        self.eden_proj = None
        self.tooth_depth = None
        self.eden_depth = None
        self.tooth_proj_path = None
        self.eden_proj_path = None

        # 缓存的中间结果
        self._tooth_lines = None
        self._eden_lines = None
        self._tooth_mask = None
        self._eden_mask = None
        self._alignment_result = None

    def load_sample(self, tooth_proj_path: str, eden_proj_path: str,
                    tooth_depth_path: Optional[str] = None,
                    eden_depth_path: Optional[str] = None):
        """
        加载一个样本对。

        参数:
            tooth_proj_path: 牙齿投影 PNG 图像路径（含红/绿/蓝标注线）
            eden_proj_path: 牙颌投影 PNG 图像路径（含红/绿/蓝标注线）
            tooth_depth_path: 牙齿深度图路径（可选，模型预测需要）
            eden_depth_path: 牙颌深度图路径（可选，模型预测需要）
        """
        from PIL import Image

        self.tooth_proj_path = tooth_proj_path
        self.eden_proj_path = eden_proj_path

        self.tooth_proj = np.array(Image.open(tooth_proj_path).convert('RGB'))
        self.eden_proj = np.array(Image.open(eden_proj_path).convert('RGB'))

        self.tooth_depth = None
        self.eden_depth = None
        if tooth_depth_path is not None:
            self.tooth_depth = np.array(
                Image.open(tooth_depth_path).convert('L'))
        if eden_depth_path is not None:
            self.eden_depth = np.array(
                Image.open(eden_depth_path).convert('L'))

        # 清除缓存
        self._tooth_lines = None
        self._eden_lines = None
        self._tooth_mask = None
        self._eden_mask = None
        self._alignment_result = None

    def run_geometry_verification(self) -> Dict[str, Any]:
        """
        运行几何验证：提取线条 → 对齐 → 计算所有几何度量。

        返回:
            包含所有几何度量指标的字典，包括:
            - 'tooth_lines': 牙齿线条数据
            - 'eden_lines': 牙颌线条数据
            - 'alignment': 对齐结果
            - 'alignment_confidence': 对齐置信度
            - 'metrics': 所有几何度量
            - 'geometry_score': 综合几何评分
        """
        if self.tooth_proj is None or self.eden_proj is None:
            raise RuntimeError("请先调用 load_sample() 加载样本")

        # 1. 提取前景掩膜
        self._tooth_mask = extract_foreground_mask(self.tooth_proj)
        self._eden_mask = extract_foreground_mask(self.eden_proj)

        # 2. 提取线条
        self._tooth_lines = extract_lines(self.tooth_proj, self._tooth_mask)
        self._eden_lines = extract_lines(self.eden_proj, self._eden_mask)

        # 3. 对齐
        self._alignment_result = align_by_midline(
            self._tooth_lines, self._eden_lines,
            self._tooth_mask, self._eden_mask
        )

        # 4. 对齐置信度
        align_conf = compute_alignment_confidence(self._alignment_result)

        # 5. 像素→毫米转换
        tooth_lines_mm = px_to_mm(self._tooth_lines, self.scale_ratio)
        eden_lines_mm = px_to_mm(self._eden_lines, self.scale_ratio)

        # 6. 计算所有几何度量
        metrics = compute_all_metrics(
            tooth_lines_mm, eden_lines_mm,
            self._alignment_result, self.scale_ratio
        )

        # 7. 综合几何评分
        geo_score = compute_geometry_score(metrics)

        result = {
            'tooth_lines': self._tooth_lines,
            'eden_lines': self._eden_lines,
            'alignment': self._alignment_result,
            'alignment_confidence': align_conf,
            'metrics': metrics,
            'geometry_score': geo_score,
        }

        logger.info(f"几何验证完成: geometry_score={geo_score:.4f}, "
                    f"alignment_confidence={align_conf:.4f}")

        return result

    def run_model_prediction(self) -> Optional[float]:
        """
        运行模型预测。

        返回:
            匹配概率 (0~1)，若模型未加载或深度图缺失则返回 None
        """
        if self.model_info is None:
            logger.warning("模型未加载，无法运行预测")
            return None

        if self.tooth_depth is None or self.eden_depth is None:
            logger.warning("深度图缺失，无法运行模型预测")
            return None

        prob = predict_single(
            self.model_info, self.tooth_depth, self.eden_depth
        )
        logger.info(f"模型预测: probability={prob:.4f}")
        return prob

    def run_cross_validation(self) -> Dict[str, Any]:
        """
        运行交叉验证：比较几何评分与模型预测。

        返回:
            包含以下字段的字典:
            - 'geometry_score': 几何评分
            - 'model_probability': 模型预测概率
            - 'category': 分类结果
                * 'agree_match'  — 几何高 & 模型高
                * 'agree_reject' — 几何低 & 模型低
                * 'model_miss'   — 几何高 & 模型低
                * 'model_false'  — 几何低 & 模型高
            - 'geometry_high': 几何评分是否高于阈值
            - 'model_high': 模型预测是否高于阈值
            - 'geometry_metrics': 详细几何度量
        """
        # 运行几何验证
        geo_result = self.run_geometry_verification()
        geo_score = geo_result['geometry_score']

        # 运行模型预测
        model_prob = self.run_model_prediction()

        # 分类
        geo_high = geo_score >= self.geometry_threshold
        model_high = (model_prob is not None) and (model_prob >= self.model_threshold)

        if model_prob is None:
            # 无模型预测时，仅基于几何评分
            category = 'geo_only_match' if geo_high else 'geo_only_reject'
        elif geo_high and model_high:
            category = 'agree_match'
        elif not geo_high and not model_high:
            category = 'agree_reject'
        elif geo_high and not model_high:
            category = 'model_miss'
        else:
            category = 'model_false'

        result = {
            'geometry_score': geo_score,
            'model_probability': model_prob,
            'category': category,
            'geometry_high': geo_high,
            'model_high': model_high,
            'geometry_threshold': self.geometry_threshold,
            'model_threshold': self.model_threshold,
            'geometry_metrics': geo_result['metrics'],
            'alignment_confidence': geo_result['alignment_confidence'],
        }

        logger.info(f"交叉验证结果: category={category}, "
                    f"geo_score={geo_score:.4f}, model_prob={model_prob}")

        return result

    def run_batch(self, sample_pairs: List[Dict[str, str]],
                  output_dir: str) -> List[Dict[str, Any]]:
        """
        批量运行验证。

        参数:
            sample_pairs: 样本对列表，每个元素为字典，包含:
                - 'sample_id': 样本ID
                - 'tooth_proj': 牙齿投影图路径
                - 'eden_proj': 牙颌投影图路径
                - 'tooth_depth': 牙齿深度图路径（可选）
                - 'eden_depth': 牙颌深度图路径（可选）
                - 'label': 真实标签（可选，0或1）
            output_dir: 输出目录

        返回:
            所有样本的验证结果列表
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        overlay_dir = output_dir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)

        results = []
        for i, pair in enumerate(sample_pairs):
            sample_id = pair.get('sample_id', f'sample_{i:04d}')
            logger.info(f"处理样本 {i+1}/{len(sample_pairs)}: {sample_id}")

            try:
                self.load_sample(
                    tooth_proj_path=pair['tooth_proj'],
                    eden_proj_path=pair['eden_proj'],
                    tooth_depth_path=pair.get('tooth_depth'),
                    eden_depth_path=pair.get('eden_depth'),
                )

                cv_result = self.run_cross_validation()

                # 保存叠加图
                overlay_path = str(overlay_dir / f"{sample_id}_overlay.png")
                self._save_overlay(overlay_path)

                result = {
                    'sample_id': sample_id,
                    **cv_result,
                    'overlay_path': overlay_path,
                    'label': pair.get('label'),
                }
                results.append(result)

            except Exception as e:
                logger.error(f"样本 {sample_id} 处理失败: {e}")
                results.append({
                    'sample_id': sample_id,
                    'error': str(e),
                    'label': pair.get('label'),
                })

        # 保存完整结果
        self._save_results(results, output_dir)

        # 生成汇总报告
        self.generate_report(results, output_dir)

        return results

    def generate_report(self, results: List[Dict[str, Any]],
                        output_dir: str):
        """
        生成汇总报告。

        参数:
            results: run_batch 返回的结果列表
            output_dir: 输出目录
        """
        output_dir = Path(output_dir)

        # 统计各类别数量
        categories = {'agree_match': 0, 'agree_reject': 0,
                      'model_miss': 0, 'model_false': 0,
                      'geo_only_match': 0, 'geo_only_reject': 0}
        error_count = 0
        geo_scores = []
        model_probs = []

        for r in results:
            if 'error' in r:
                error_count += 1
                continue
            cat = r.get('category', '')
            categories[cat] = categories.get(cat, 0) + 1
            geo_scores.append(r.get('geometry_score', 0))
            if r.get('model_probability') is not None:
                model_probs.append(r['model_probability'])

        total = len(results) - error_count
        if total == 0:
            logger.warning("无有效结果，无法生成报告")
            return

        # 一致率计算
        agree_count = categories['agree_match'] + categories['agree_reject']
        agreement_rate = agree_count / total if total > 0 else 0.0

        # 模型问题率
        model_issue_count = categories['model_miss'] + categories['model_false']
        model_issue_rate = model_issue_count / total if total > 0 else 0.0

        summary = {
            'total_samples': len(results),
            'valid_samples': total,
            'error_samples': error_count,
            'categories': categories,
            'agreement_rate': float(agreement_rate),
            'model_issue_rate': float(model_issue_rate),
            'geometry_score_mean': float(np.mean(geo_scores)) if geo_scores else None,
            'geometry_score_std': float(np.std(geo_scores)) if geo_scores else None,
            'model_prob_mean': float(np.mean(model_probs)) if model_probs else None,
            'model_prob_std': float(np.std(model_probs)) if model_probs else None,
            'geometry_threshold': self.geometry_threshold,
            'model_threshold': self.model_threshold,
        }

        # 如果有真实标签，计算模型和几何各自的准确率
        labeled = [r for r in results if 'error' not in r and r.get('label') is not None]
        if labeled:
            model_correct = 0
            geo_correct = 0
            for r in labeled:
                label = int(r['label'])
                if r.get('model_probability') is not None:
                    model_pred = 1 if r['model_probability'] >= self.model_threshold else 0
                    if model_pred == label:
                        model_correct += 1
                geo_pred = 1 if r['geometry_score'] >= self.geometry_threshold else 0
                if geo_pred == label:
                    geo_correct += 1

            n_labeled = len(labeled)
            has_model = [r for r in labeled if r.get('model_probability') is not None]
            summary['labeled_samples'] = n_labeled
            summary['geometry_accuracy'] = geo_correct / n_labeled if n_labeled > 0 else None
            if has_model:
                summary['model_accuracy'] = model_correct / len(has_model)

        # 保存汇总
        summary_path = output_dir / "summary.json"
        with open(summary_path, 'w', encoding='utf-8') as f:
            json.dump(summary, f, indent=2, ensure_ascii=False)
        logger.info(f"汇总报告已保存: {summary_path}")

        # 打印摘要
        logger.info("=" * 60)
        logger.info("验证管线汇总报告")
        logger.info("=" * 60)
        logger.info(f"总样本数: {len(results)}  有效: {total}  错误: {error_count}")
        logger.info(f"一致率: {agreement_rate:.2%}")
        logger.info(f"  agree_match (几何高&模型高): {categories['agree_match']}")
        logger.info(f"  agree_reject (几何低&模型低): {categories['agree_reject']}")
        logger.info(f"  model_miss (几何高&模型低):   {categories['model_miss']}")
        logger.info(f"  model_false (几何低&模型高):  {categories['model_false']}")
        logger.info(f"模型问题率: {model_issue_rate:.2%}")
        if geo_scores:
            logger.info(f"几何评分: mean={np.mean(geo_scores):.4f} "
                        f"std={np.std(geo_scores):.4f}")
        if model_probs:
            logger.info(f"模型概率: mean={np.mean(model_probs):.4f} "
                        f"std={np.std(model_probs):.4f}")
        logger.info("=" * 60)

    # -----------------------------------------------------------------------
    # 内部辅助方法
    # -----------------------------------------------------------------------

    def _save_overlay(self, overlay_path: str):
        """保存对齐叠加图。"""
        if self._alignment_result is None:
            return
        try:
            overlay = create_overlay(
                self._alignment_result,
                self.tooth_proj, self.eden_proj,
            )
            from PIL import Image as PILImage
            PILImage.fromarray(overlay).save(overlay_path)
        except Exception as e:
            logger.warning(f"叠加图保存失败: {e}")

    def _save_results(self, results: List[Dict[str, Any]],
                      output_dir: Path):
        """保存完整验证结果为 JSON。"""
        # 将不可序列化的对象转换为可序列化格式
        serializable = []
        for r in results:
            item = {}
            for k, v in r.items():
                if isinstance(v, np.ndarray):
                    item[k] = v.tolist()
                elif isinstance(v, (np.floating, np.integer)):
                    item[k] = float(v)
                elif isinstance(v, dict):
                    item[k] = _make_serializable(v)
                else:
                    try:
                        json.dumps(v)
                        item[k] = v
                    except (TypeError, ValueError):
                        item[k] = str(v)
            serializable.append(item)

        results_path = output_dir / "verification_results.json"
        with open(results_path, 'w', encoding='utf-8') as f:
            json.dump(serializable, f, indent=2, ensure_ascii=False)
        logger.info(f"验证结果已保存: {results_path}")


def _make_serializable(d: dict) -> dict:
    """递归将字典中的 numpy 类型转为 Python 原生类型。"""
    out = {}
    for k, v in d.items():
        if isinstance(v, np.ndarray):
            out[k] = v.tolist()
        elif isinstance(v, (np.floating, np.integer)):
            out[k] = float(v)
        elif isinstance(v, dict):
            out[k] = _make_serializable(v)
        elif isinstance(v, (list, tuple)):
            out[k] = [float(x) if isinstance(x, (np.floating, np.integer)) else x
                      for x in v]
        else:
            try:
                json.dumps(v)
                out[k] = v
            except (TypeError, ValueError):
                out[k] = str(v)
    return out


# ---------------------------------------------------------------------------
# 批量 CSV 加载
# ---------------------------------------------------------------------------

def load_batch_csv(csv_path: str) -> List[Dict[str, str]]:
    """
    从 CSV 文件加载批量样本对。

    CSV 格式:
        sample_id, tooth_proj, eden_proj, tooth_depth, eden_depth, label

    参数:
        csv_path: CSV 文件路径

    返回:
        样本对字典列表
    """
    import csv

    pairs = []
    with open(csv_path, newline='', encoding='utf-8-sig') as f:
        reader = csv.DictReader(f)
        for row in reader:
            # 跳过空行
            if all(v is None or str(v).strip() == '' for v in row.values()):
                continue
            # 清理键名
            clean = {k.strip().lstrip('\ufeff'): v.strip() if v else ''
                     for k, v in row.items()}
            pair = {
                'sample_id': clean.get('sample_id', ''),
                'tooth_proj': clean.get('tooth_proj', ''),
                'eden_proj': clean.get('eden_proj', ''),
            }
            # 可选字段
            if clean.get('tooth_depth'):
                pair['tooth_depth'] = clean['tooth_depth']
            if clean.get('eden_depth'):
                pair['eden_depth'] = clean['eden_depth']
            if clean.get('label') is not None and clean['label'] != '':
                pair['label'] = int(clean['label'])
            pairs.append(pair)

    logger.info(f"从 CSV 加载了 {len(pairs)} 个样本对")
    return pairs


# ---------------------------------------------------------------------------
# CLI 入口
# ---------------------------------------------------------------------------

def main():
    """命令行入口。"""
    parser = argparse.ArgumentParser(
        description='ToothMatchNet 验证管线 — 几何一致性与模型预测交叉验证'
    )

    # 单样本模式参数
    parser.add_argument('--tooth-proj', type=str, default=None,
                        help='牙齿投影 PNG 图像路径')
    parser.add_argument('--eden-proj', type=str, default=None,
                        help='牙颌投影 PNG 图像路径')
    parser.add_argument('--tooth-depth', type=str, default=None,
                        help='牙齿深度图路径（模型预测需要）')
    parser.add_argument('--eden-depth', type=str, default=None,
                        help='牙颌深度图路径（模型预测需要）')

    # 批量模式参数
    parser.add_argument('--batch-csv', type=str, default=None,
                        help='CSV 文件路径，列: sample_id, tooth_proj, '
                             'eden_proj, tooth_depth, eden_depth, label')

    # 通用参数
    parser.add_argument('--model-dir', type=str, default=None,
                        help='训练好的 SiameseMatchNet 检查点目录')
    parser.add_argument('--output-dir', type=str, default='VerificationOutput',
                        help='输出目录')
    parser.add_argument('--scale-ratio', type=float, default=20.0,
                        help='像素/毫米 换算比例（默认 20.0 px/mm）')
    parser.add_argument('--geometry-threshold', type=float, default=0.5,
                        help='几何评分阈值（默认 0.5）')
    parser.add_argument('--model-threshold', type=float, default=0.5,
                        help='模型预测阈值（默认 0.5）')
    parser.add_argument('--device', type=str, default='cuda',
                        help='推理设备 (cuda/cpu)')

    args = parser.parse_args()

    # 配置日志
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s [%(levelname)s] %(name)s: %(message)s',
        handlers=[
            logging.StreamHandler(),
        ]
    )

    # 创建管线
    pipeline = VerificationPipeline(
        model_dir=args.model_dir,
        device=args.device,
        scale_ratio=args.scale_ratio,
        geometry_threshold=args.geometry_threshold,
        model_threshold=args.model_threshold,
    )

    if args.batch_csv:
        # 批量模式
        sample_pairs = load_batch_csv(args.batch_csv)
        results = pipeline.run_batch(sample_pairs, args.output_dir)
        print(f"\n批量验证完成: {len(results)} 个样本")
        print(f"结果保存在: {args.output_dir}")

    elif args.tooth_proj and args.eden_proj:
        # 单样本模式
        pipeline.load_sample(
            tooth_proj_path=args.tooth_proj,
            eden_proj_path=args.eden_proj,
            tooth_depth_path=args.tooth_depth,
            eden_depth_path=args.eden_depth,
        )

        result = pipeline.run_cross_validation()

        # 输出结果
        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # 保存叠加图
        overlay_dir = output_dir / "overlays"
        overlay_dir.mkdir(parents=True, exist_ok=True)
        sample_name = Path(args.tooth_proj).stem
        overlay_path = str(overlay_dir / f"{sample_name}_overlay.png")
        pipeline._save_overlay(overlay_path)

        # 保存结果
        result['overlay_path'] = overlay_path
        serializable_result = _make_serializable(result)
        with open(output_dir / "verification_results.json", 'w',
                  encoding='utf-8') as f:
            json.dump([serializable_result], f, indent=2, ensure_ascii=False)

        print(f"\n验证结果:")
        print(f"  几何评分: {result['geometry_score']:.4f}")
        print(f"  模型概率: {result['model_probability']}")
        print(f"  分类:     {result['category']}")
        print(f"结果保存在: {args.output_dir}")

    else:
        parser.error('请提供 --tooth-proj 和 --eden-proj（单样本模式）'
                     '或 --batch-csv（批量模式）')


if __name__ == '__main__':
    main()
