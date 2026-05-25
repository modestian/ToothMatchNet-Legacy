"""投影生成代码实现（重构版 - 分离标记线收集、渲染和导出）

架构说明:
    MarkerLine          - 标记线数据结构
    SceneParams         - 渲染场景参数，将渲染与数据来源解耦
    MarkerLineCollector - 从 viewer 收集标记线数据，纯数据提取
    ProjectionRenderer  - 投影渲染器，只依赖 SceneParams，不依赖 viewer
    ProjectionDepthGenerator - 主编排器，组合以上组件，对外保持向后兼容 API
"""

import numpy as np
import os
import traceback
import datetime
import time

import pyvista as pv
import open3d as o3d
from PyQt5.QtWidgets import QMessageBox

from core.config import ProjectionConfig
from core.dependency_checker import check_dependencies_on_import
from core.utils import compute_rotation_matrix

__version__ = "3.0.0"

check_dependencies_on_import()


LINE_COLOR_MAP = {
    "maxilla": "red",
    "mandible": "blue",
    "alveolar": "red",
    "red_perpendicular": "green",
    "other": "orange",
}

DEFAULT_IMG_SIZE = (800, 800)
DEFAULT_SCALE = 100
MIN_SAMPLE_COUNT = 5000
MAX_SAMPLE_COUNT = 50000
SAMPLE_RATIO = 0.1
DEFAULT_MARK_PATH = "marked_points.json"


# ─── 数据结构 ────────────────────────────────────────────────────────


class MarkerLine:
    """标记线数据，携带几何点和类型信息"""

    __slots__ = ("points", "line_type", "is_projection")

    def __init__(self, points, line_type, is_projection=False):
        self.points = np.asarray(points)
        self.line_type = line_type
        self.is_projection = is_projection


class SceneParams:
    """渲染场景参数

    将渲染所需的全部数据打包，使 ProjectionRenderer 完全不依赖 viewer。
    由调用方（ProjectionDepthGenerator）负责从 viewer 提取数据并填入。
    """

    def __init__(self, mesh, plane_params, **kwargs):
        self.mesh = mesh
        self.plane_params = plane_params
        self.center = kwargs.get("center", None)
        self.normal = kwargs.get("normal", None)
        self.rotation_matrix = kwargs.get("rotation_matrix", None)
        self.marker_lines = kwargs.get("marker_lines", [])
        self.image_size = kwargs.get("image_size", (1920, 1920))
        self.physical_size_mm = kwargs.get("physical_size_mm", None)
        self.fixed_scale_ratio = kwargs.get("fixed_scale_ratio", 40.0)
        self.margin = kwargs.get("margin", 0.1)
        self.opacity = kwargs.get("opacity", 0.6)
        self.line_width = kwargs.get("line_width", 12.0)
        self.extend_lines = kwargs.get("extend_lines", False)
        self.max_span = kwargs.get("max_span", None)
        self.filter_line_types = kwargs.get("filter_line_types", None)
        self.perpendicular_line_points = kwargs.get("perpendicular_line_points", None)
        self.perpendicular_line_color = kwargs.get("perpendicular_line_color", "red")
        self.show_plane_intersection = kwargs.get("show_plane_intersection", True)
        self.vertical_plane_params = kwargs.get("vertical_plane_params", None)
        self.render_lines_as_tubes = kwargs.get("render_lines_as_tubes", False)


# ─── 工具函数 ────────────────────────────────────────────────────────


def compute_plane_intersection_line(plane1, plane2, bounds):
    """计算两个平面的交线

    Returns:
        tuple: (point1, point2) 交线两端点，或 None（平面平行时）
    """
    a1, b1, c1, d1 = plane1
    a2, b2, c2, d2 = plane2

    direction = np.cross([a1, b1, c1], [a2, b2, c2])
    if np.linalg.norm(direction) < 1e-6:
        return None

    direction = direction / np.linalg.norm(direction)

    if abs(a1 * b2 - a2 * b1) > 1e-6:
        det = a1 * b2 - a2 * b1
        x = (-d1 * b2 + d2 * b1) / det
        y = (-a1 * d2 + a2 * d1) / det
        z = 0
    elif abs(a1 * c2 - a2 * c1) > 1e-6:
        det = a1 * c2 - a2 * c1
        x = (-d1 * c2 + d2 * c1) / det
        y = 0
        z = (-a1 * d2 + a2 * d1) / det
    else:
        det = b1 * c2 - b2 * c1
        x = 0
        y = (-d1 * c2 + d2 * c1) / det
        z = (-b1 * d2 + b2 * d1) / det

    point = np.array([x, y, z])
    x_span = bounds[1] - bounds[0]
    y_span = bounds[3] - bounds[2]
    z_span = bounds[5] - bounds[4]
    line_length = np.sqrt(x_span**2 + y_span**2 + z_span**2) * 2

    return point + direction * line_length, point - direction * line_length


def compute_rotation_from_marking_points(first_point, second_point, plane_normal):
    """根据标记点顺序和颌平面法向量计算旋转矩阵

    坐标系定义:
        X轴: 后标记点→先标记点投影到颌平面，指向图片下方
        Y轴: Z×X，指向图片右方
        Z轴: 颌平面法向量，观察方向
    """
    line_vector = first_point - second_point
    line_vector_normalized = line_vector / (np.linalg.norm(line_vector) + 1e-8)

    projection_length = np.dot(line_vector_normalized, plane_normal)
    x_axis = line_vector_normalized - projection_length * plane_normal
    x_axis_norm = np.linalg.norm(x_axis)
    if x_axis_norm > 1e-6:
        x_axis = x_axis / x_axis_norm
    else:
        x_axis = np.array([1, 0, 0])

    z_axis = plane_normal
    y_axis = np.cross(z_axis, x_axis)
    y_axis_norm = np.linalg.norm(y_axis)
    if y_axis_norm > 1e-6:
        y_axis = y_axis / y_axis_norm
    else:
        y_axis = np.array([0, 1, 0])

    target_x = np.array([0, -1, 0])
    target_y = np.array([1, 0, 0])
    target_z = np.array([0, 0, 1])

    source_to_target = np.array(
        [
            [
                np.dot(x_axis, target_x),
                np.dot(x_axis, target_y),
                np.dot(x_axis, target_z),
            ],
            [
                np.dot(y_axis, target_x),
                np.dot(y_axis, target_y),
                np.dot(y_axis, target_z),
            ],
            [
                np.dot(z_axis, target_x),
                np.dot(z_axis, target_y),
                np.dot(z_axis, target_z),
            ],
        ]
    )

    return source_to_target.T


def apply_rotation_to_points(points, rotation_matrix, center):
    """对点集应用旋转变换"""
    return (points - center) @ rotation_matrix.T + center


def rotate_plane_params(plane_params, rotation_matrix):
    """旋转平面参数 (a, b, c, d)"""
    a, b, c, d = plane_params
    normal = np.array([a, b, c])
    normal_rotated = rotation_matrix @ normal

    if abs(c) > 1e-6:
        point = np.array([0, 0, -d / c])
    elif abs(b) > 1e-6:
        point = np.array([0, -d / b, 0])
    else:
        point = np.array([-d / a, 0, 0])

    point_rotated = rotation_matrix @ point
    d_rotated = -(
        normal_rotated[0] * point_rotated[0]
        + normal_rotated[1] * point_rotated[1]
        + normal_rotated[2] * point_rotated[2]
    )

    return [normal_rotated[0], normal_rotated[1], normal_rotated[2], d_rotated]


# ─── 标记线收集器 ────────────────────────────────────────────────────


class MarkerLineCollector:
    """从 viewer 中收集标记线数据，纯数据提取，不涉及渲染"""

    def collect(self, viewer, projection_type=None):
        """收集标记线数据

        Args:
            viewer: 模型查看器对象
            projection_type: 投影类型，优先于 viewer._marking_mode 决定收集逻辑

        Returns:
            list[MarkerLine]: 标记线列表（可能为空列表）
        """
        print("[标记线收集] 开始获取标记线数据...")
        try:
            marker_lines = []
            marking_mode = getattr(viewer, "_marking_mode", "maxilla")
            print(f"[标记线收集] 标记模式: {marking_mode}, 投影类型: {projection_type}")

            self._collect_mode_lines(viewer, marking_mode, projection_type, marker_lines)
            self._collect_projected_lines(viewer, marker_lines)
            self._collect_perpendicular_line(viewer, marker_lines)
            marker_lines = self._deduplicate(marker_lines)

            if marker_lines:
                print(f"[标记线收集] 成功获取 {len(marker_lines)} 条标记线")
                for i, ml in enumerate(marker_lines):
                    print(
                        f"[标记线收集] 线{i + 1}: 类型={ml.line_type}, "
                        f"点数={len(ml.points)}, 投影线={ml.is_projection}"
                    )
            else:
                print("[标记线收集] 未找到有效标记线")

            return marker_lines
        except Exception as e:
            print(f"[标记线收集] 出错: {e}")
            traceback.print_exc()
            return []

    @staticmethod
    def detect_marking_points_order(viewer, effective_mode=None):
        """检测标记点顺序

        Args:
            viewer: 模型查看器对象
            effective_mode: 优先使用的标记模式，为 None 时取 viewer._marking_mode

        Returns:
            tuple: (first_point, second_point, direction_vector) 或 None
        """
        try:
            marking_mode = effective_mode or getattr(viewer, "_marking_mode", "maxilla")
            points = None

            if marking_mode == "divide_maxilla":
                if hasattr(viewer, "divide_maxilla_points"):
                    dp = viewer.divide_maxilla_points
                    if dp is not None and isinstance(dp, (list, np.ndarray)) and len(dp) > 0:
                        points = dp
                        print(f"[标记点检测] 检测到上颌划分标记点: {len(points)}个")
            elif marking_mode == "divide_mandible":
                if hasattr(viewer, "divide_mandible_points"):
                    dp = viewer.divide_mandible_points
                    if dp is not None and isinstance(dp, (list, np.ndarray)) and len(dp) > 0:
                        points = dp
                        print(f"[标记点检测] 检测到下颌划分标记点: {len(points)}个")

            if points is None and hasattr(viewer, "marked_points"):
                mp = viewer.marked_points
                if mp is not None and isinstance(mp, (list, np.ndarray)) and len(mp) > 0:
                    if hasattr(viewer, "marked_points_modes"):
                        modes = viewer.marked_points_modes
                        if modes is not None and isinstance(modes, (list, np.ndarray)) and len(modes) > 0:
                            mode_pts = [p for p, m in zip(mp, modes) if m == marking_mode]
                            if len(mode_pts) >= 2:
                                points = mode_pts
                                print(f"[标记点检测] 从通用标记点中提取到 {len(points)} 个 {marking_mode} 模式点")
                    else:
                        if len(mp) >= 2:
                            points = mp[:2]
                            print("[标记点检测] 使用通用标记点前2个点")

            if points is None or len(points) < 2:
                print("[标记点检测] 未找到足够的标记点（需要至少2个）")
                return None

            points = np.array(points)
            first_point = points[0]
            second_point = points[1]
            direction_vector = second_point - first_point
            direction_vector = direction_vector / (np.linalg.norm(direction_vector) + 1e-8)

            print(f"[标记点检测] 先标记点: {first_point}")
            print(f"[标记点检测] 后标记点: {second_point}")
            return first_point, second_point, direction_vector
        except Exception as e:
            print(f"[标记点检测] 出错: {e}")
            traceback.print_exc()
            return None

    def _collect_mode_lines(self, viewer, marking_mode, projection_type, marker_lines):
        if projection_type == "mandible" or marking_mode in [
            "divide_mandible",
            "mandible_crest",
        ]:
            if (
                hasattr(viewer, "divide_mandible_points")
                and isinstance(viewer.divide_mandible_points, list)
                and len(viewer.divide_mandible_points) >= 2
            ):
                marker_lines.append(
                    MarkerLine(
                        points=np.array(viewer.divide_mandible_points),
                        line_type="mandible",
                    )
                )
                print(
                    f"[标记线收集] 使用下颌标记线，共 {len(viewer.divide_mandible_points)} 个点"
                )
        elif projection_type in ["maxilla", "alveolar"] or marking_mode in [
            "divide_maxilla",
            "alveolar_ridge",
        ]:
            if projection_type == "alveolar" or marking_mode == "alveolar_ridge":
                if (
                    hasattr(viewer, "alveolar_ridge_curve")
                    and isinstance(viewer.alveolar_ridge_curve, list)
                    and len(viewer.alveolar_ridge_curve) >= 2
                ):
                    marker_lines.append(
                        MarkerLine(
                            points=np.array(viewer.alveolar_ridge_curve),
                            line_type="alveolar",
                        )
                    )
                    print(
                        f"[标记线收集] 牙槽嵴曲线，共 {len(viewer.alveolar_ridge_curve)} 个点"
                    )

    def _collect_projected_lines(self, viewer, marker_lines):
        if not hasattr(viewer, "projected_marker_lines") or not isinstance(
            viewer.projected_marker_lines, list
        ):
            return

        type_map = {
            "alveolar_ridge_projection": "maxilla",
            "mandible_crest_projection": "mandible",
            "divide_maxilla_projection": "maxilla",
            "divide_mandible_projection": "mandible",
        }

        for ld in viewer.projected_marker_lines:
            if "type" not in ld or "points" not in ld:
                continue
            pts = ld["points"]
            if not isinstance(pts, list) or len(pts) < 2:
                continue
            mapped_type = type_map.get(ld["type"], "other")
            marker_lines.append(
                MarkerLine(points=np.array(pts), line_type=mapped_type, is_projection=True)
            )
            print(f"[标记线收集] 添加投影曲线({ld['type']})，共 {len(pts)} 个点")

    def _collect_perpendicular_line(self, viewer, marker_lines):
        if not hasattr(viewer, "red_perpendicular_line_points") or not viewer.red_perpendicular_line_points:
            return
        red_line = np.array(viewer.red_perpendicular_line_points)
        for ml in marker_lines:
            if ml.points.shape == (2, 3):
                if np.allclose(ml.points, red_line, rtol=1e-6, atol=1e-3) or np.allclose(
                    ml.points, np.flipud(red_line), rtol=1e-6, atol=1e-3
                ):
                    return
        marker_lines.append(MarkerLine(points=red_line, line_type="red_perpendicular"))
        print("[标记线收集] 添加红色垂线")

    def _deduplicate(self, marker_lines):
        projection = [ml for ml in marker_lines if ml.is_projection]
        original = [ml for ml in marker_lines if not ml.is_projection]

        unique_original = []
        for ml in original:
            is_dup = any(
                np.array_equal(ml.points, u.points)
                or np.array_equal(ml.points, np.flipud(u.points))
                for u in unique_original
            )
            if not is_dup:
                unique_original.append(ml)

        result = projection + unique_original
        removed = len(marker_lines) - len(result)
        if removed > 0:
            print(f"[标记线收集] 去重移除 {removed} 条重复线")

        return result


# ─── 投影渲染器 ──────────────────────────────────────────────────────


class ProjectionRenderer:
    """投影渲染器，只依赖 SceneParams，完全不依赖 viewer

    职责:
        - 构建 PyVista 场景（网格、标记线、垂线、交线）
        - 设置相机
        - 输出为 numpy 数组或 PNG 文件
    """

    def __init__(self, config=None):
        self.config = config or ProjectionConfig()

    def render_to_image(self, params):
        """渲染到 numpy 数组"""
        plotter = self._build_scene(params)
        if plotter is None:
            return None
        try:
            img = plotter.screenshot(return_img=True)
            plotter.close()
            print(f"[渲染] 图像尺寸: {img.shape}")
            return img
        except Exception as e:
            print(f"[渲染] 截图失败: {e}")
            traceback.print_exc()
            try:
                plotter.close()
            except Exception:
                pass
            return None

    def render_to_file(self, params, output_path):
        """渲染到 PNG 文件"""
        plotter = self._build_scene(params)
        if plotter is None:
            return False
        try:
            plotter.screenshot(output_path)
            plotter.close()
            print(f"[渲染] 已导出: {output_path}")
            return True
        except Exception as e:
            print(f"[渲染] 导出失败: {e}")
            traceback.print_exc()
            try:
                plotter.close()
            except Exception:
                pass
            return False

    def _build_scene(self, params):
        """构建完整的渲染场景，返回 plotter（调用方负责关闭）"""
        try:
            plotter = pv.Plotter(off_screen=True)
            if params.image_size:
                plotter.window_size = params.image_size

            self._add_mesh(plotter, params)
            self._add_plane_intersection(plotter, params)
            self._add_perpendicular_line(plotter, params)
            self._add_marker_lines(plotter, params)
            self._setup_camera(plotter, params)

            plotter.set_background("white")
            plotter.show(auto_close=False)
            return plotter
        except Exception as e:
            print(f"[渲染] 构建场景失败: {e}")
            traceback.print_exc()
            return None

    def _add_mesh(self, plotter, params):
        plotter.add_mesh(params.mesh, color="#A0C4FF", show_edges=False, opacity=params.opacity)

    def _add_plane_intersection(self, plotter, params):
        if not params.show_plane_intersection:
            return
        if params.vertical_plane_params is None:
            return

        plane1 = list(params.plane_params)
        plane2 = list(params.vertical_plane_params)

        if params.rotation_matrix is not None:
            plane1 = rotate_plane_params(plane1, params.rotation_matrix)
            plane2 = rotate_plane_params(plane2, params.rotation_matrix)

        bounds = params.mesh.bounds
        result = compute_plane_intersection_line(plane1, plane2, bounds)
        if result is None:
            print("[渲染] 两个平面平行，无交线")
            return

        p1, p2 = result
        line_points = np.array([p1, p2])
        line_mesh = pv.PolyData(line_points)
        line_mesh.lines = np.array([2, 0, 1])
        plotter.add_mesh(
            line_mesh, color="red", line_width=7.0, opacity=1.0, name="plane_intersection_line"
        )

    def _add_perpendicular_line(self, plotter, params):
        if params.perpendicular_line_points is None:
            return

        line_points = np.array(params.perpendicular_line_points)
        line_mesh = pv.PolyData(line_points)
        line_mesh.lines = np.array([2, 0, 1])
        plotter.add_mesh(
            line_mesh,
            color=params.perpendicular_line_color,
            line_width=9.0,
            opacity=1.0,
            name="perpendicular_line",
        )

    def _add_marker_lines(self, plotter, params):
        if not params.marker_lines:
            return

        for i, ml in enumerate(params.marker_lines):
            if params.filter_line_types and ml.line_type not in params.filter_line_types:
                continue

            line = ml.points.copy()

            if len(line) == 2 and params.extend_lines and params.max_span:
                p1, p2 = line[0], line[1]
                direction = p2 - p1
                direction = direction / (np.linalg.norm(direction) + 1e-8)
                line_length = params.max_span * 2.0
                line = np.array([p1 - direction * line_length, p2 + direction * line_length])

            line_mesh = pv.PolyData(line)
            if len(line) == 2:
                lines_arr = np.array([2, 0, 1])
            else:
                n = len(line)
                segments = []
                for j in range(n - 1):
                    segments.extend([2, j, j + 1])
                lines_arr = np.array(segments)
            line_mesh.lines = lines_arr

            # 根据几何类型覆盖颜色：直线(2点) → 蓝色，曲线 → 原颜色
            if len(line) == 2:
                color = "blue"
                print(f"[渲染] 标记线{i}为直线，颜色设置为蓝色")
            else:
                color = LINE_COLOR_MAP.get(ml.line_type, LINE_COLOR_MAP["other"])
                print(f"[渲染] 标记线{i}为曲线({ml.line_type})，颜色设置为{color}")

            plotter.add_mesh(
                line_mesh,
                color=color,
                line_width=params.line_width,
                opacity=1.0,
                render_points_as_spheres=False,
                render_lines_as_tubes=params.render_lines_as_tubes,
                name=f"marker_line_{i}",
            )

    def _setup_camera(self, plotter, params):
        """设置相机参数"""
        try:
            mesh = params.mesh
            center = params.center
            if center is None:
                center = mesh.center

            normal = params.normal
            if normal is None:
                a, b, c, _d = params.plane_params
                normal = np.array([a, b, c])
                if params.rotation_matrix is not None:
                    normal = params.rotation_matrix @ normal

            normal_norm = np.linalg.norm(normal)
            if normal_norm < 1e-6:
                normal = np.array([0, 0, 1])
            else:
                normal = normal / normal_norm

            physical_size_mm = params.physical_size_mm
            if physical_size_mm is None:
                physical_size_mm = params.image_size[0] / params.fixed_scale_ratio

            camera_pos = center + normal * physical_size_mm

            plotter.camera.position = camera_pos
            plotter.camera.focal_point = center
            plotter.camera.parallel_projection = True
            plotter.camera.parallel_scale = physical_size_mm / 2

            if params.rotation_matrix is not None:
                view_up = np.cross(normal, [1, 0, 0])
                if np.linalg.norm(view_up) < 1e-6:
                    view_up = np.cross(normal, [0, 1, 0])
                if np.linalg.norm(view_up) < 1e-6:
                    view_up = np.array([0, 1, 0])
                view_up = view_up / np.linalg.norm(view_up)
                view_up = params.rotation_matrix @ view_up
                view_up = view_up / np.linalg.norm(view_up)
                plotter.camera.view_up = view_up
            else:
                world_z = np.array([0, 0, 1])
                right = np.cross(normal, world_z)
                if np.linalg.norm(right) < 1e-6:
                    right = np.array([1, 0, 0])
                else:
                    right = right / np.linalg.norm(right)
                view_up = np.cross(right, normal)
                view_up = view_up / np.linalg.norm(view_up)
                plotter.camera.view_up = view_up

            try:
                plotter.render()
            except Exception:
                plotter.camera.parallel_scale = physical_size_mm / 2
                plotter.camera.position = center + normal * physical_size_mm

            return True
        except Exception as e:
            print(f"[渲染] 相机设置失败: {e}")
            return self._set_default_camera(plotter)

    @staticmethod
    def _set_default_camera(plotter):
        try:
            plotter.camera.parallel_projection = True
            plotter.camera.position = [0, 0, 10]
            plotter.camera.focal_point = [0, 0, 0]
            plotter.camera.view_up = [0, 1, 0]
            plotter.camera.parallel_scale = 5
            return True
        except Exception:
            return False


# ─── 投影深度生成器（主编排器） ──────────────────────────────────────


class ProjectionDepthGenerator:
    """投影生成核心类（重构版）

    职责:
        - 编排标记线收集 → 数据准备 → 渲染/导出的完整流程
        - 管理投影数据和缓存
        - 对外保持与旧版相同的 API
    """

    def __init__(self, viewer, config=None):
        self.viewer = viewer
        self.config = config if config else ProjectionConfig()
        self.line_collector = MarkerLineCollector()
        self.renderer = ProjectionRenderer(self.config)

        self.projection_data = {
            "points_2d": None,
            "projected_points_3d": None,
            "depth_values": None,
            "interpolation_coords": None,
            "depth_image": None,
            "depth_ax": None,
            "depth_min": None,
            "depth_max": None,
            "extent": None,
            "marker_lines_3d": None,
            "marker_lines_2d": None,
        }
        self.marker_lines_3d = None
        self.marker_lines_2d = None
        self.marker_lines_info = None
        self.projection_type = None

        self.cache = {"projections": {}, "model_conversions": {}}
        self.cache_enabled = self.config.get("ENABLE_CACHING", True)

    # ─── 主入口 ──────────────────────────────────────────────────────

    def generate_projection(self, grid_resolution, enable_optimization=True, optimization_level="自动", projection_type="orthographic"):
        """生成投影图像的主入口函数"""
        print("[投影生成] 开始生成投影图像...")
        start_time = time.time()

        try:
            required_model = "maxilla"
            if hasattr(self.viewer, "_marking_mode"):
                mm = self.viewer._marking_mode
                if mm in ["divide_mandible", "mandible_crest"]:
                    required_model = "mandible"

            if required_model not in self.viewer.get_models():
                QMessageBox.warning(None, "警告", f"请先加载{required_model}模型")
                return

            if not self.viewer.plane_params:
                QMessageBox.warning(None, "警告", "请先拟合平面")
                return

            has_valid_points = self._check_valid_points()
            if not has_valid_points:
                if self.viewer.plane_params:
                    has_valid_points = True
                else:
                    QMessageBox.warning(None, "警告", "根据当前标记模式，需要足够的标记点来生成投影")
                    return

            self._collect_and_store_marker_lines(projection_type)

            model_type = "maxilla"
            marking_mode = getattr(self.viewer, "_marking_mode", "maxilla")
            if marking_mode in ["divide_mandible", "mandible_crest"]:
                model_type = "mandible"

            model_mesh = self.viewer.get_original_model(model_type)
            if model_mesh is None:
                QMessageBox.warning(None, "警告", f"无法获取{model_type}原始模型")
                return
            print(f"[投影生成] 成功获取{model_type}原始模型")

            if model_type == "maxilla":
                projection_result = self.viewer.project_maxilla_to_plane(model_mesh, grid_resolution=grid_resolution)
            else:
                if hasattr(self.viewer, "project_mandible_to_plane"):
                    projection_result = self.viewer.project_mandible_to_plane(model_mesh, grid_resolution=grid_resolution)
                else:
                    projection_result = self.viewer.project_maxilla_to_plane(model_mesh, grid_resolution=grid_resolution)

            if projection_result is None:
                QMessageBox.warning(None, "警告", "无法投影到平面")
                return

            projected_points_3d, triangles, depth_values = projection_result
            print(f"[投影生成] 成功投影到平面，投影点数量: {len(projected_points_3d)}")

            if len(projected_points_3d) != len(depth_values):
                min_len = min(len(projected_points_3d), len(depth_values))
                projected_points_3d = projected_points_3d[:min_len]
                depth_values = depth_values[:min_len]

            projected_points_3d, depth_values = self.preprocess_point_cloud(projected_points_3d, depth_values)
            print(f"[投影生成] 预处理后点数量: {len(projected_points_3d)}")

            points_2d = self.viewer.convert_3d_to_2d(projected_points_3d)
            if points_2d is None:
                QMessageBox.warning(None, "警告", "无法转换为2D坐标")
                return

            optimal_resolution = self.calculate_optimal_resolution(points_2d)
            grid_resolution = optimal_resolution

            self.projection_data["points_2d"] = points_2d
            self.projection_data["projected_points_3d"] = projected_points_3d
            self.projection_data["depth_values"] = depth_values
            self.projection_data["projection_type"] = "orthographic"

            if self.marker_lines_3d is not None:
                self._project_marker_lines()
                if self.marker_lines_2d is not None:
                    self.projection_data["marker_lines_3d"] = self.marker_lines_3d
                    self.projection_data["marker_lines_2d"] = self.marker_lines_2d
                    print(f"[投影生成] 成功投影{len(self.marker_lines_2d)}条标记线")

            print("[投影生成] 开始生成正交投影视图...")
            self.generate_orthographic_view(model_mesh)

            elapsed_time = time.time() - start_time
            print(f"[投影生成] 投影过程完成，总耗时: {elapsed_time:.2f}秒")

        except Exception as e:
            print(f"[投影生成] 生成投影时发生错误: {e}")
            traceback.print_exc()
            QMessageBox.critical(None, "投影失败", f"生成投影图像时发生错误：{str(e)}\n\n请检查模型和标记点是否正确，然后重试。")

    def generate_orthographic_view(self, mesh):
        """生成正交投影视图"""
        try:
            print("[正交投影] 开始生成正交投影视图...")

            if not self.viewer.plane_params:
                print("[正交投影] 请先拟合平面")
                return

            marking_result = MarkerLineCollector.detect_marking_points_order(self.viewer)
            if marking_result:
                print("[正交投影] 已检测到标记点，将按标记方向投影")
            else:
                print("[正交投影] 未检测到标记点，将使用默认方向")

            output_dir = "output"
            if not os.path.exists(output_dir):
                os.makedirs(output_dir)

            timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]

            marking_mode = getattr(self.viewer, "_marking_mode", "maxilla")
            self.projection_type = "maxilla"
            if marking_mode in ["divide_mandible", "mandible_crest"]:
                self.projection_type = "mandible"
            elif marking_mode == "alveolar_ridge":
                self.projection_type = "alveolar"

            projection_type = self.projection_type

            output_path = self._determine_output_path(output_dir, timestamp, projection_type)

            success = self.export_orthographic_projection_png(
                mesh=mesh,
                plane_params=self.viewer.plane_params,
                output_path=output_path,
                projection_type=projection_type,
                image_size=(1920, 1920),
                margin=0.1,
                physical_size_mm=None,
                fixed_scale_ratio=20.0,
            )

            if success:
                self._show_image(output_path)

        except Exception as e:
            print(f"[正交投影] 生成正交投影视图时发生错误: {e}")
            traceback.print_exc()
        finally:
            import gc

            gc.collect()
            print("[正交投影] 资源已释放")

    def render_orthographic_projection_image(self, mesh, plane_params, image_size=None, margin=0.1, rotation_matrix=None, center=None, physical_size_mm=None, fixed_scale_ratio=40.0):
        """将正交投影渲染为内存中的 numpy 数组（预览用，不做旋转）"""
        print("[正交投影] 开始渲染正交投影视图...")
        try:
            if image_size is None:
                image_size = (1920, 1920)
            if center is None:
                center = mesh.center

            marker_lines = self._get_marker_lines_as_objects()

            current_marking_mode = getattr(self.viewer, "_marking_mode", "maxilla")

            perpendicular_points = None
            perpendicular_color = LINE_COLOR_MAP["red_perpendicular"]
            if (
                hasattr(self.viewer, "red_perpendicular_line_points")
                and self.viewer.red_perpendicular_line_points
                and current_marking_mode == "divide_maxilla"
            ):
                perpendicular_points = np.array(self.viewer.red_perpendicular_line_points)

            vertical_plane = None
            if (
                hasattr(self.viewer, "maxilla_vertical_plane_params")
                and self.viewer.maxilla_vertical_plane_params
                and current_marking_mode == "divide_maxilla"
            ):
                vertical_plane = self.viewer.maxilla_vertical_plane_params

            params = SceneParams(
                mesh=mesh,
                plane_params=plane_params,
                center=center,
                rotation_matrix=rotation_matrix,
                marker_lines=marker_lines,
                image_size=image_size,
                physical_size_mm=physical_size_mm,
                fixed_scale_ratio=fixed_scale_ratio,
                margin=margin,
                opacity=0.7,
                line_width=self.config.get("LINE_WIDTH", 12.0),
                perpendicular_line_points=perpendicular_points,
                perpendicular_line_color=perpendicular_color,
                show_plane_intersection=True,
                vertical_plane_params=vertical_plane,
            )

            return self.renderer.render_to_image(params)
        except Exception as e:
            print(f"[正交投影] 渲染正交投影视图时发生错误: {e}")
            traceback.print_exc()
            return None

    def export_orthographic_projection_png(self, mesh, plane_params, output_path, projection_type="maxilla", image_size=None, margin=0.1, physical_size_mm=None, fixed_scale_ratio=20.0):
        """将正交投影导出为 PNG 文件（完整导出，含旋转和线延伸）"""
        print(f"[正交投影] 开始导出正交投影PNG: {output_path}...")
        try:
            if image_size is None:
                image_size = (1920, 1920)

            marker_lines = self.line_collector.collect(self.viewer, projection_type)

            effective_mode = self._compute_effective_mode(projection_type)
            marking_result = MarkerLineCollector.detect_marking_points_order(self.viewer, effective_mode)

            center = mesh.center
            rotation_matrix = None

            bounds = mesh.bounds
            x_span = bounds[1] - bounds[0]
            y_span = bounds[3] - bounds[2]
            z_span = bounds[5] - bounds[4]
            max_span = max(x_span, y_span)

            if physical_size_mm is None:
                physical_size_mm = image_size[0] / fixed_scale_ratio

            resolution_per_mm = image_size[0] / physical_size_mm
            print(f"[正交投影] 图像尺寸: {image_size[0]}x{image_size[1]} 像素")
            print(f"[正交投影] 分辨率: {resolution_per_mm:.2f} 像素/毫米")
            print(f"[正交投影] 物理尺寸: {physical_size_mm:.2f}mm x {physical_size_mm:.2f}mm")

            original_mesh_points = None

            if marking_result is not None:
                first_point, second_point, _ = marking_result

                a, b, c, _d = plane_params
                plane_normal = np.array([a, b, c])
                plane_normal = plane_normal / np.linalg.norm(plane_normal)

                rotation_matrix = compute_rotation_from_marking_points(first_point, second_point, plane_normal)
                print(f"[正交投影] 旋转矩阵:\n{rotation_matrix}")

                original_mesh_points = np.array(mesh.points)
                mesh.points = apply_rotation_to_points(np.asarray(mesh.points), rotation_matrix, center)

                marker_lines = self._rotate_marker_lines(marker_lines, rotation_matrix, center)
                marker_lines = self._validate_marker_line_directions(marker_lines)

                bounds = mesh.bounds
                x_span = bounds[1] - bounds[0]
                y_span = bounds[3] - bounds[2]
                max_span = max(x_span, y_span)
                print(f"[正交投影] 旋转后模型边界: x={x_span:.2f}, y={y_span:.2f}")
            else:
                print("[正交投影] 未检测到标记点方向，使用默认方向")

            perpendicular_points = None
            perpendicular_color = LINE_COLOR_MAP["red_perpendicular"]
            if hasattr(self.viewer, "red_perpendicular_line_points") and self.viewer.red_perpendicular_line_points:
                if projection_type != "mandible":
                    perpendicular_points = np.array(self.viewer.red_perpendicular_line_points)
                    if rotation_matrix is not None:
                        rotated = []
                        for pt in perpendicular_points:
                            rotated.append(apply_rotation_to_points(pt.reshape(1, 3), rotation_matrix, center)[0])
                        perpendicular_points = np.array(rotated)

            filter_types = self._get_filter_line_types(projection_type)

            params = SceneParams(
                mesh=mesh,
                plane_params=plane_params,
                center=center,
                rotation_matrix=rotation_matrix,
                marker_lines=marker_lines,
                image_size=image_size,
                physical_size_mm=physical_size_mm,
                fixed_scale_ratio=fixed_scale_ratio,
                margin=margin,
                opacity=self.config.get("DEFAULT_OPACITY", 0.6),
                line_width=self.config.get("LINE_WIDTH", 12.0),
                extend_lines=True,
                max_span=max_span,
                filter_line_types=filter_types,
                perpendicular_line_points=perpendicular_points,
                perpendicular_line_color=perpendicular_color,
                show_plane_intersection=False,
                render_lines_as_tubes=True,
            )

            result = self.renderer.render_to_file(params, output_path)

            if original_mesh_points is not None:
                mesh.points = original_mesh_points

            if result:
                print(f"[正交投影] 正交投影PNG已导出: {output_path}")
            return result
        except Exception as e:
            if original_mesh_points is not None:
                try:
                    mesh.points = original_mesh_points
                except Exception:
                    pass
            print(f"[正交投影] 导出正交投影PNG时发生错误: {e}")
            traceback.print_exc()
            return False

    # ─── 内部辅助 ────────────────────────────────────────────────────

    def _check_valid_points(self):
        marking_mode = getattr(self.viewer, "_marking_mode", "maxilla")
        if marking_mode == "mandible_crest":
            return hasattr(self.viewer, "mandible_crest_points") and len(self.viewer.mandible_crest_points) >= 2
        elif marking_mode == "alveolar_ridge":
            return hasattr(self.viewer, "alveolar_ridge_points") and len(self.viewer.alveolar_ridge_points) >= 2
        elif marking_mode == "incisive_papilla":
            return len(self.viewer.marked_points) >= 1
        return True

    def _collect_and_store_marker_lines(self, projection_type):
        marker_lines = self.line_collector.collect(self.viewer, projection_type)
        if marker_lines:
            self.marker_lines_3d = [ml.points for ml in marker_lines]
            self.marker_lines_info = [ml.line_type for ml in marker_lines]
        else:
            self.marker_lines_3d = None
            self.marker_lines_info = None

    def _get_marker_lines_as_objects(self):
        if self.marker_lines_3d is None:
            return []
        result = []
        for i, line in enumerate(self.marker_lines_3d):
            lt = self.marker_lines_info[i] if self.marker_lines_info and i < len(self.marker_lines_info) else "other"
            result.append(MarkerLine(points=line, line_type=lt))
        return result

    @staticmethod
    def _rotate_marker_lines(marker_lines, rotation_matrix, center):
        rotated = []
        for ml in marker_lines:
            new_points = apply_rotation_to_points(ml.points.copy(), rotation_matrix, center)
            rotated.append(MarkerLine(points=new_points, line_type=ml.line_type, is_projection=ml.is_projection))
        return rotated

    @staticmethod
    def _validate_marker_line_directions(marker_lines):
        for ml in marker_lines:
            if len(ml.points) >= 2:
                p1, p2 = np.array(ml.points[0]), np.array(ml.points[1])
                direction = p2 - p1
                dn = np.linalg.norm(direction)
                if dn > 1e-6:
                    direction = direction / dn
                    expected = np.array([0, -1, 0])
                    dot = np.dot(direction, expected)
                    if abs(dot + 1.0) < 0.1:
                        ml.points = np.flip(ml.points, axis=0)
        return marker_lines

    @staticmethod
    def _get_filter_line_types(projection_type):
        if projection_type == "maxilla":
            return ["maxilla", "alveolar"]
        elif projection_type == "mandible":
            return ["mandible", "alveolar"]
        elif projection_type == "alveolar":
            return ["alveolar", "maxilla", "mandible"]
        return None

    @staticmethod
    def _compute_effective_mode(projection_type):
        if projection_type == "mandible":
            return "mandible_crest"
        elif projection_type == "maxilla":
            return "divide_maxilla"
        elif projection_type == "alveolar":
            return "alveolar_ridge"
        return None

    def _determine_output_path(self, output_dir, timestamp, projection_type):
        model_name = None
        if hasattr(self.viewer, "models") and self.viewer.models:
            if projection_type == "maxilla":
                model_key = list(self.viewer.models.keys())[0] if self.viewer.models else None
                model_name = self.viewer.get_model_name(model_key) if model_key and hasattr(self.viewer, "get_model_name") else model_key
            elif projection_type == "mandible":
                for mk in self.viewer.models.keys():
                    if "mandible" in mk.lower():
                        model_name = self.viewer.get_model_name(mk) if hasattr(self.viewer, "get_model_name") else mk
                        break
                if not model_name and self.viewer.models:
                    mk = list(self.viewer.models.keys())[0]
                    model_name = self.viewer.get_model_name(mk) if hasattr(self.viewer, "get_model_name") else mk

        if model_name:
            base_name = os.path.splitext(model_name)[0]
            return os.path.join(output_dir, f"{base_name}.png")
        return os.path.join(output_dir, f"orthographic_projection_{projection_type}_{timestamp}.png")

    def _show_image(self, image_path):
        try:
            import cv2

            img = cv2.imread(image_path)
            cv2.imshow("Orthographic Projection", img)
            cv2.waitKey(500)
            cv2.destroyAllWindows()
        except Exception as e:
            print(f"[正交投影] 显示图像失败: {e}")

    # ─── 标记线投影 ──────────────────────────────────────────────────

    def _project_marker_lines(self):
        """将3D标记线投影到2D平面"""
        print("[投影生成] 开始投影标记线...")
        try:
            if self.marker_lines_3d is None:
                print("[投影生成] 没有3D标记线数据，跳过投影")
                self.marker_lines_2d = None
                return

            self.marker_lines_2d = []
            valid_count = 0

            for line_idx, line in enumerate(self.marker_lines_3d):
                try:
                    line_3d = np.array(line)
                    if line_3d.ndim != 2 or line_3d.shape[1] != 3:
                        continue

                    line_2d = []
                    all_valid = True

                    for point_3d in line_3d:
                        try:
                            result = self.viewer.convert_3d_to_2d([point_3d])
                            if result is not None and len(result) > 0:
                                p2d = result[0]
                                if isinstance(p2d, (list, np.ndarray)) and len(p2d) >= 2:
                                    line_2d.append(p2d)
                                else:
                                    all_valid = False
                                    break
                            else:
                                all_valid = False
                                break
                        except Exception:
                            all_valid = False
                            break

                    if all_valid and len(line_2d) >= 2:
                        self.marker_lines_2d.append(np.array(line_2d))
                        valid_count += 1
                except Exception:
                    continue

            if self.marker_lines_2d:
                self.marker_lines_2d = np.array(self.marker_lines_2d)
                print(f"[投影生成] 成功将{valid_count}条3D标记线投影到2D")
            else:
                print("[投影生成] 没有成功投影的标记线")
                self.marker_lines_2d = None
        except Exception as e:
            print(f"[投影生成] 投影标记线时出错: {e}")
            self.marker_lines_2d = None

    # ─── 点云处理 ────────────────────────────────────────────────────

    def preprocess_point_cloud(self, points_3d, depth_values):
        """点云预处理：离群点过滤 + 体素下采样"""
        original_points = points_3d
        original_depth = depth_values

        try:
            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(points_3d)

            cl, ind = pcd.remove_statistical_outlier(nb_neighbors=20, std_ratio=2.0)
            filtered_pcd = pcd.select_by_index(ind)
            filtered_points = np.asarray(filtered_pcd.points)

            if len(filtered_points) == 0:
                print("[警告] 离群点过滤后点云为空，返回原始数据")
                return original_points, original_depth

            downsampled_pcd = filtered_pcd.voxel_down_sample(voxel_size=0.1)
            downsampled_points = np.asarray(downsampled_pcd.points)

            if len(downsampled_points) == 0:
                print("[警告] 体素下采样后点云为空，返回过滤后数据")
                return filtered_points, depth_values[ind]

            from scipy.spatial import KDTree

            tree = KDTree(filtered_points)
            _, indices = tree.query(downsampled_points, k=1)

            filtered_depth = depth_values[ind]
            downsampled_depth = filtered_depth[indices]

            return downsampled_points, downsampled_depth

        except ImportError:
            print("[警告] Open3D不可用，使用简单过滤")
            from scipy import stats

            z_scores = np.abs(stats.zscore(depth_values))
            valid_mask = z_scores < 3

            filtered_points = points_3d[valid_mask]
            filtered_depth = depth_values[valid_mask]

            if len(filtered_points) == 0:
                print("[警告] 统计过滤后点云为空，返回原始数据")
                return original_points, original_depth

            return filtered_points, filtered_depth

    def calculate_optimal_resolution(self, points_2d):
        """根据点云密度自动计算最优网格分辨率"""
        if points_2d is None or len(points_2d) == 0:
            return 0.2

        x_range = np.max(points_2d[:, 0]) - np.min(points_2d[:, 0])
        y_range = np.max(points_2d[:, 1]) - np.min(points_2d[:, 1])

        if x_range < 1e-6 or y_range < 1e-6:
            return 0.2

        area = x_range * y_range
        density = len(points_2d) / area if area > 0 else 1

        if density > 100:
            resolution = 0.1
        elif density > 50:
            resolution = 0.2
        else:
            resolution = 0.3

        print(f"[优化] 点云密度: {density:.2f} points/mm², 推荐分辨率: {resolution:.2f}mm")
        return resolution

    # ─── 数据访问 ────────────────────────────────────────────────────

    def get_projection_data(self):
        return self.projection_data

    def clear_projection_data(self):
        self.projection_data = {
            "points_2d": None,
            "projected_points_3d": None,
            "depth_values": None,
            "interpolation_coords": None,
            "depth_image": None,
            "depth_ax": None,
            "depth_min": None,
            "depth_max": None,
            "extent": None,
            "marker_lines_3d": None,
            "marker_lines_2d": None,
        }
        self.marker_lines_3d = None
        self.marker_lines_2d = None
        self.marker_lines_info = None

    def get_marker_lines_2d(self):
        return self.marker_lines_2d

    def get_marker_lines_3d(self):
        return self.marker_lines_3d

    def set_marker_lines_3d(self, marker_lines_3d):
        self.marker_lines_3d = marker_lines_3d

    def update_projection_data(self, new_data):
        self.projection_data.update(new_data)

    def get_extent(self):
        return self.projection_data["extent"]

    def get_points_2d(self):
        return self.projection_data["points_2d"]

    # ─── 清理 ────────────────────────────────────────────────────────

    def clear_markers(self):
        """清理标记点、标记之间的连线和形成的面，只保留导入的模型"""
        print("[清理功能] 开始清理标记内容...")
        try:
            self.clear_projection_data()

            if hasattr(self.viewer, "marked_points") and isinstance(self.viewer.marked_points, list):
                self.viewer.marked_points = []
            if hasattr(self.viewer, "marker_lines") and isinstance(self.viewer.marker_lines, list):
                self.viewer.marker_lines = []
            if hasattr(self.viewer, "plane_params"):
                self.viewer.plane_params = None
            if hasattr(self.viewer, "second_plane_params"):
                self.viewer.second_plane_params = None
            if hasattr(self.viewer, "_marking_mode"):
                self.viewer._marking_mode = "maxilla"
            if hasattr(self.viewer, "update_display"):
                self.viewer.update_display()

            print("[清理功能] 标记清理完成，只保留导入的模型")
            return True
        except Exception as e:
            print(f"[清理功能] 清理标记时出错: {e}")
            traceback.print_exc()
            return False

    def clear_all(self):
        """清理所有内容，返回到初始状态"""
        print("[清理功能] 开始清理所有内容...")
        try:
            self.clear_markers()

            if hasattr(self.viewer, "clear_models"):
                self.viewer.clear_models()
            elif hasattr(self.viewer, "models") and isinstance(self.viewer.models, dict):
                self.viewer.models.clear()

            if hasattr(self.viewer, "original_models") and isinstance(self.viewer.original_models, dict):
                self.viewer.original_models.clear()

            for attr in ["maxilla_mesh", "mandible_mesh", "alveolar_mesh"]:
                if hasattr(self.viewer, attr):
                    setattr(self.viewer, attr, None)

            if hasattr(self.viewer, "update_display"):
                self.viewer.update_display()

            print("[清理功能] 清理完成，已返回到初始状态")
            return True
        except Exception as e:
            print(f"[清理功能] 清理所有内容时出错: {e}")
            traceback.print_exc()
            return False

    # ─── 向后兼容 ────────────────────────────────────────────────────

    def detect_marking_points_order(self):
        """向后兼容: 检测标记点顺序"""
        return MarkerLineCollector.detect_marking_points_order(self.viewer)

    def _get_marker_lines_from_viewer(self, projection_type=None):
        """向后兼容: 从viewer获取标记线数据"""
        marker_lines = self.line_collector.collect(self.viewer, projection_type)
        if marker_lines:
            self.marker_lines_3d = [ml.points for ml in marker_lines]
            self.marker_lines_info = [ml.line_type for ml in marker_lines]
        else:
            self.marker_lines_3d = None
            self.marker_lines_info = None


# ─── 向后兼容的模块级导出 ────────────────────────────────────────────


def get_adaptive_sample_count(mesh):
    from core.utils import get_adaptive_sample_count as _impl

    return _impl(mesh)


def check_environment():
    from core.utils import check_environment as _impl

    _impl()


class DependencyChecker:
    @classmethod
    def check_dependencies(cls):
        from core.dependency_checker import DependencyChecker as _DC

        return _DC.check_dependencies()

    @classmethod
    def print_dependency_status(cls):
        from core.dependency_checker import DependencyChecker as _DC

        return _DC.print_dependency_status()


if __name__ == "__main__":
    print("投影生成模块（重构版 - 分离标记线收集、渲染和导出）")
    print(f"版本: {__version__}")
