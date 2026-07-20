# -*- coding: utf-8 -*-
"""
ROS Bag文件数据处理与可视化系统 - 主程序
功能：提供图形用户界面，整合所有功能模块
版本：5.0-alpha legacy UI - CSV磁盘缓存 + 点云坐标转换
"""

import sys
import os
import io
import argparse
import shutil
import numpy as np
from pathlib import Path
from typing import Optional
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout,
                             QHBoxLayout, QTabWidget, QPushButton, QLabel,
                             QListWidget, QTextEdit, QFileDialog, QComboBox,
                             QSpinBox, QDoubleSpinBox, QGroupBox, QFormLayout,
                             QMessageBox, QSplitter, QProgressBar, QStatusBar,
                             QAction, QMenu, QMenuBar, QDialog, QLineEdit,
                             QScrollArea, QCheckBox, QSlider, QTableWidget,
                             QTableWidgetItem, QTableView, QHeaderView, QAbstractItemView,
                             QToolBar, QStyle)
from PyQt5.QtCore import (Qt, QAbstractTableModel, QModelIndex, QThread,
                          pyqtSignal, QObject, QSettings, QTimer, QUrl)
from PyQt5.QtGui import QIcon, QFont, QTextCursor
from PyQt5.QtGui import QDesktopServices

from bag_parser import AVAILABLE_BACKENDS, BagParser, TopicInfo, PoseData
from data_visualizer import DataVisualizer
from filter_processor import FilterProcessor, FilterConfig
from octree_map import OctreeMap, OctreeConfig
from octree_visualizer import OctreeVisualizer
from occupancy_grid import OccupancyGridMap, OccupancyGridConfig, CoordinateTransformer, TrajectoryOverlay
from coordinate_transform import (ManualTransformRule, PointCloudTransformer,
                                  TransformGraph)
from trajectory_io import (
    TrajectoryXmlError, adjust_pose_timestamps, interpolate_pose_position,
    load_reference_trajectory_xml,
)
from version import __version__

import matplotlib
matplotlib.use('Qt5Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_qt5agg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.backends.backend_qt5agg import NavigationToolbar2QT as NavigationToolbar
from matplotlib.figure import Figure

_font_candidates = ['SimHei', 'Microsoft YaHei', 'WenQuanYi Micro Hei',
                    'Noto Sans CJK SC', 'PingFang SC', 'Heiti SC',
                    'STHeiti', 'Arial Unicode MS', 'DejaVu Sans']
plt.rcParams['font.sans-serif'] = _font_candidates
plt.rcParams['axes.unicode_minus'] = False

POSE_MSG_TYPES = {
    'nav_msgs/Odometry', 'geometry_msgs/PoseStamped',
    'geometry_msgs/PoseWithCovarianceStamped', 'nav_msgs/Path',
    'geometry_msgs/Twist', 'geometry_msgs/TwistStamped',
    'geometry_msgs/Vector3Stamped', 'sensor_msgs/Imu',
}
MAPPING_MSG_TYPES = {'sensor_msgs/PointCloud2'}
APP_LOGO_PATH = Path(__file__).resolve().parent / "assets" / "app_logo.png"


class ConsoleSignaler(QObject):
    text_written = pyqtSignal(str)


class ConsoleStream(io.TextIOBase):
    def __init__(self, signaler: ConsoleSignaler, tag: str = ''):
        super().__init__()
        self.signaler = signaler
        self.tag = tag
        self._original = None

    def write(self, text: str):
        if text and text.strip():
            self.signaler.text_written.emit(text)
        return len(text) if text else 0

    def flush(self):
        pass


class BagLoadingThread(QThread):
    loading_finished = pyqtSignal(object)
    error_occurred = pyqtSignal(str)
    progress_update = pyqtSignal(str, int, int)

    def __init__(self, bag_path: str, cache_dir: Optional[str] = None,
                 force_rebuild: bool = False):
        super().__init__()
        self.bag_path = bag_path
        self.cache_dir = cache_dir
        self.force_rebuild = force_rebuild

    def run(self):
        try:
            self.progress_update.emit("正在初始化解析器...", 0, 0)
            parser = BagParser(self.bag_path, cache_dir=self.cache_dir)
            parser.parse_bag(
                force_rebuild=self.force_rebuild,
                progress=lambda stage, current, total: self.progress_update.emit(
                    "正在复用CSV缓存..." if stage == "cache" else "正在导入并写入CSV...",
                    current, total),
                cancelled=self.isInterruptionRequested,
            )
            self.loading_finished.emit(parser)
        except Exception as e:
            self.error_occurred.emit(f"加载失败: {str(e)}")


class PointCloudTransformThread(QThread):
    transform_finished = pyqtSignal(list)
    error_occurred = pyqtSignal(str)
    progress_update = pyqtSignal(str, int, int)

    def __init__(self, parser, topics, target_frame, rules):
        super().__init__()
        self.parser = parser
        self.topics = topics
        self.target_frame = target_frame
        self.rules = {rule.topic: rule for rule in rules if rule.enabled}

    def run(self):
        try:
            graph = TransformGraph.from_store(self.parser.store)
            transformer = PointCloudTransformer(self.parser.store, graph)
            for topic in self.topics:
                rule = self.rules.get(topic)
                for chunk in self.parser.iter_topic_chunks(
                    topic, chunk_size=50000, usecols=["header_timestamp", "frame_id"]):
                    for timestamp, source in chunk.drop_duplicates().itertuples(index=False):
                        if rule and rule.mode == "override":
                            if str(source) != rule.source_frame or self.target_frame != rule.target_frame:
                                raise ValueError(f"{topic}: 手动覆盖规则与点云坐标系不匹配")
                        else:
                            graph.resolve(str(source), self.target_frame, float(timestamp))
            outputs = []
            for index, topic in enumerate(self.topics, start=1):
                self.progress_update.emit(f"正在转换 {topic}", index - 1, len(self.topics))
                path = transformer.transform_topic(
                    topic, self.target_frame, self.rules.get(topic),
                    progress=lambda count, name=topic: self.progress_update.emit(
                        f"{name}: 已处理 {count} 点", index - 1, len(self.topics)),
                    cancelled=self.isInterruptionRequested,
                )
                outputs.append(str(path))
            self.progress_update.emit("坐标转换完成", len(self.topics), len(self.topics))
            self.transform_finished.emit(outputs)
        except Exception as exc:
            self.error_occurred.emit(str(exc))


class ReferenceTimeTableModel(QAbstractTableModel):
    """Memory-efficient editable model for per-point reference timing."""

    adjustments_changed = pyqtSignal()
    validation_error = pyqtSignal(str)
    HEADERS = ("点", "原始t(s)", "微调(s)", "对齐t(s)", "X", "Y", "Z")

    def __init__(self, parent=None):
        super().__init__(parent)
        self.pose_data = None
        self.offsets = np.array([], dtype=float)
        self.bag_start = 0.0
        self.relative_to_bag = False
        self.global_offset = 0.0

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() or self.pose_data is None else len(self.pose_data.x)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.HEADERS)

    def headerData(self, section, orientation, role=Qt.DisplayRole):
        if role == Qt.DisplayRole and orientation == Qt.Horizontal:
            return self.HEADERS[section]
        return super().headerData(section, orientation, role)

    def _base_relative_times(self):
        if self.pose_data is None:
            return np.array([], dtype=float)
        values = np.asarray(self.pose_data.timestamp, dtype=float)
        return values if self.relative_to_bag else values - self.bag_start

    def data(self, index, role=Qt.DisplayRole):
        if not index.isValid() or self.pose_data is None:
            return None
        row, column = index.row(), index.column()
        base = self._base_relative_times()[row]
        values = (
            row, base, self.offsets[row],
            base + self.offsets[row] - self.global_offset,
            self.pose_data.x[row], self.pose_data.y[row], self.pose_data.z[row],
        )
        if role == Qt.EditRole and column == 2:
            return float(values[column])
        if role == Qt.DisplayRole:
            return str(values[column]) if column == 0 else f"{float(values[column]):.6f}"
        if role == Qt.TextAlignmentRole:
            return int(Qt.AlignRight | Qt.AlignVCenter)
        return None

    def flags(self, index):
        flags = super().flags(index)
        return flags | Qt.ItemIsEditable if index.isValid() and index.column() == 2 else flags

    def setData(self, index, value, role=Qt.EditRole):
        if role != Qt.EditRole or not index.isValid() or index.column() != 2:
            return False
        try:
            adjustment = float(value)
        except (TypeError, ValueError):
            self.validation_error.emit("时间微调必须是有效数字")
            return False
        if not np.isfinite(adjustment):
            self.validation_error.emit("时间微调必须为有限数值")
            return False
        candidate = self.offsets.copy()
        candidate[index.row()] = adjustment
        adjusted = self._base_relative_times() + candidate
        if len(adjusted) > 1 and np.any(np.diff(adjusted) < 0):
            self.validation_error.emit("微调后各点时间必须保持非递减")
            return False
        self.offsets = candidate
        self.dataChanged.emit(index, index, [Qt.DisplayRole, Qt.EditRole])
        aligned = self.index(index.row(), 3)
        self.dataChanged.emit(aligned, aligned, [Qt.DisplayRole])
        self.adjustments_changed.emit()
        return True

    def set_reference(self, pose_data, bag_start, relative_to_bag, offsets=None):
        self.beginResetModel()
        self.pose_data = pose_data
        self.bag_start = float(bag_start)
        self.relative_to_bag = bool(relative_to_bag)
        count = len(pose_data.x) if pose_data is not None else 0
        if offsets is not None and len(offsets) == count:
            self.offsets = np.asarray(offsets, dtype=float).copy()
        else:
            self.offsets = np.zeros(count, dtype=float)
        self.endResetModel()

    def set_global_offset(self, offset):
        self.global_offset = float(offset)
        if self.rowCount() > 0:
            self.dataChanged.emit(self.index(0, 3), self.index(self.rowCount() - 1, 3),
                                  [Qt.DisplayRole])

    def reset_rows(self, rows):
        valid_rows = sorted({row for row in rows if 0 <= row < self.rowCount()})
        if not valid_rows:
            return
        self.offsets[valid_rows] = 0.0
        for row in valid_rows:
            self.dataChanged.emit(self.index(row, 2), self.index(row, 3),
                                  [Qt.DisplayRole, Qt.EditRole])
        self.adjustments_changed.emit()

    def reset_all(self):
        if self.rowCount() == 0:
            return
        self.offsets.fill(0.0)
        self.dataChanged.emit(self.index(0, 2), self.index(self.rowCount() - 1, 3),
                              [Qt.DisplayRole, Qt.EditRole])
        self.adjustments_changed.emit()

    def adjusted_pose_data(self):
        if self.pose_data is None:
            return None
        return adjust_pose_timestamps(
            self.pose_data, self.offsets, self.bag_start, self.relative_to_bag)


class MainWindow(QMainWindow):

    def __init__(self):
        super().__init__()
        if APP_LOGO_PATH.is_file():
            self.setWindowIcon(QIcon(str(APP_LOGO_PATH)))
        self.parser = None
        self.visualizer = DataVisualizer()
        self.filter_processor = FilterProcessor()
        self.current_pose_data = {}
        self.filtered_pose_data = {}
        self.octree_map = None
        self.octree_visualizer = None
        self.global_ogm = None
        self.local_ogm = None
        self._drone_altitude = None
        self.coord_transformer = CoordinateTransformer(flip_x=True, flip_y=True)
        self._actual_traj_xy = None
        self._expected_traj_xy = None
        self._actual_traj_xyz = None
        self._reference_traj_xyz = None
        self._reference_current_xyz = None
        self._reference_xml_data = None
        self._reference_model_identity = None
        self.reference_xml_path = ""
        self._gt_time_range = (0.0, 0.0)
        self._gt_timestamps = None
        self._pipe_upper_data = None
        self._pipe_lower_data = None
        self.settings = QSettings("ROSDataTools", "ROSDataTools")
        self.custom_cache_dir = self.settings.value("cache_dir", "", type=str)
        self.force_rebuild_cache = False
        self._thread = None
        self._transform_thread = None
        self._last_pose_plot_kind = None
        self._time_refresh_timer = QTimer(self)
        self._time_refresh_timer.setSingleShot(True)
        self._time_refresh_timer.setInterval(80)
        self._time_refresh_timer.timeout.connect(self._refresh_time_dependent_views)

        self.plot_canvas = None
        self._plot_toolbar = None
        self.canvas_3d = None
        self._toolbar_3d = None
        self.canvas_octree = None
        self._toolbar_octree = None
        self.canvas_ogm = None
        self._toolbar_ogm = None
        self.filter_canvas = None
        self._filter_tb = None

        self._topic_buttons_pose = []
        self._topic_buttons_map = []

        self.setWindowTitle(f"ROS Data Tools {__version__}")
        self.setGeometry(100, 100, 1500, 900)
        self.setMinimumSize(1200, 700)
        self._setup_ui()
        self._create_app_toolbar()
        self._create_menu_bar()
        self._create_status_bar()
        self._setup_console_redirect()

    def _setup_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        layout = QHBoxLayout(central)
        splitter = QSplitter(Qt.Horizontal)
        left_panel = self._create_left_panel()
        left_panel.setMinimumWidth(440)
        splitter.addWidget(left_panel)
        splitter.addWidget(self._create_right_panel())
        splitter.setSizes([480, 1020])
        layout.addWidget(splitter)

    # ==================== Left Panel ====================

    def _create_left_panel(self) -> QWidget:
        panel = QWidget()
        layout = QHBoxLayout(panel)
        layout.setContentsMargins(0, 0, 0, 0)
        self.left_tabs = QTabWidget()
        self.left_tabs.setTabPosition(QTabWidget.West)

        self.left_tabs.addTab(self._create_load_tab(), "加载数据")
        self.left_tabs.addTab(self._create_pose_tab(), "位姿数据处理")
        self.left_tabs.addTab(self._create_mapping_tab(), "建图处理")

        layout.addWidget(self.left_tabs)
        return panel

    def _create_load_tab(self) -> QWidget:
        tab = QWidget()
        lay = QVBoxLayout(tab)
        lay.setSpacing(6)

        fg = QGroupBox("📁 文件操作")
        fl = QVBoxLayout(fg)
        btn = QPushButton("📂 打开Bag文件")
        btn.setMinimumHeight(35)
        btn.clicked.connect(self.open_bag_file)
        self.lbl_file = QLabel("未选择文件")
        self.lbl_file.setWordWrap(True)
        fl.addWidget(btn)
        fl.addWidget(self.lbl_file)
        lay.addWidget(fg)

        tg = QGroupBox("话题数据")
        tl = QVBoxLayout(tg)
        self.topic_filter = QLineEdit()
        self.topic_filter.setPlaceholderText("按名称、类型或坐标系筛选")
        self.topic_filter.textChanged.connect(self._filter_topic_table)
        tl.addWidget(self.topic_filter)
        self.topic_table = QTableWidget(0, 6)
        self.topic_table.setHorizontalHeaderLabels(
            ["话题", "消息类型", "消息数", "参考坐标", "CSV", "转换"])
        self.topic_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.Stretch)
        self.topic_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeToContents)
        self.topic_table.horizontalHeader().setSectionResizeMode(2, QHeaderView.ResizeToContents)
        self.topic_table.horizontalHeader().setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.topic_table.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeToContents)
        self.topic_table.horizontalHeader().setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.topic_table.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.topic_table.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.topic_table.setEditTriggers(QAbstractItemView.NoEditTriggers)
        self.topic_table.doubleClicked.connect(self._activate_topic_row)
        self.topic_table.itemSelectionChanged.connect(self._refresh_transform_selection)
        tl.addWidget(self.topic_table)
        lay.addWidget(tg)

        ig = QGroupBox("ℹ️ INFO日志")
        il = QVBoxLayout(ig)
        self.text_console = QTextEdit()
        self.text_console.setReadOnly(True)
        self.text_console.setFont(QFont("Consolas", 8))
        self.text_console.setStyleSheet("background-color: #1e1e1e; color: #d4d4d4;")
        il.addWidget(self.text_console)
        lay.addWidget(ig)
        return tab

    def _create_pose_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setSpacing(6)

        tg = QGroupBox("📋 位姿话题提取")
        tl = QVBoxLayout(tg)
        self.pose_btn_container = QWidget()
        self.pose_btn_layout = QVBoxLayout(self.pose_btn_container)
        self.pose_btn_layout.setContentsMargins(0, 0, 0, 0)
        self.pose_btn_layout.setSpacing(3)
        lbl = QLabel("请先加载bag文件")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #999; font-style: italic;")
        self.pose_btn_layout.addWidget(lbl)
        tl.addWidget(self.pose_btn_container)
        lay.addWidget(tg)

        rg = QGroupBox("参考轨迹读取与逐点时间对齐")
        rl = QFormLayout(rg)
        self.combo_pose_reference_source = QComboBox()
        self.combo_pose_reference_source.addItem("指定话题", "topic")
        self.combo_pose_reference_source.addItem("XML文件", "xml")
        self.combo_pose_reference_source.currentIndexChanged.connect(
            self._on_pose_reference_source_changed)
        rl.addRow("参考轨迹来源:", self.combo_pose_reference_source)
        self.combo_pose_reference_topic = QComboBox()
        self.combo_pose_reference_topic.currentIndexChanged.connect(
            self._on_pose_reference_topic_changed)
        rl.addRow("参考轨迹话题:", self.combo_pose_reference_topic)
        pose_xml_line = QHBoxLayout()
        self.edit_pose_reference_xml = QLineEdit()
        self.edit_pose_reference_xml.setReadOnly(True)
        self.edit_pose_reference_xml.setPlaceholderText("未选择XML文件")
        pose_xml_line.addWidget(self.edit_pose_reference_xml)
        self.btn_pose_reference_xml = QPushButton("选择...")
        self.btn_pose_reference_xml.clicked.connect(self._choose_pose_reference_xml)
        pose_xml_line.addWidget(self.btn_pose_reference_xml)
        rl.addRow("参考轨迹XML:", pose_xml_line)
        self.dspin_pose_reference_time_offset = QDoubleSpinBox()
        self.dspin_pose_reference_time_offset.setRange(-1000000.0, 1000000.0)
        self.dspin_pose_reference_time_offset.setDecimals(3)
        self.dspin_pose_reference_time_offset.setSingleStep(0.1)
        self.dspin_pose_reference_time_offset.setSuffix(" s")
        self.dspin_pose_reference_time_offset.valueChanged.connect(
            self._on_pose_reference_offset_changed)
        rl.addRow("全局时间偏移:", self.dspin_pose_reference_time_offset)
        self.chk_pose_show_reference_curve = QCheckBox("在位姿数据曲线中显示参考轨迹")
        self.chk_pose_show_reference_curve.setChecked(True)
        self.chk_pose_show_reference_curve.toggled.connect(
            self._on_pose_reference_curve_toggle)
        rl.addRow(self.chk_pose_show_reference_curve)
        self.lbl_pose_reference_status = QLabel("尚未读取参考轨迹")
        self.lbl_pose_reference_status.setWordWrap(True)
        self.lbl_pose_reference_status.setStyleSheet("color:#666;font-size:9px;")
        rl.addRow("状态:", self.lbl_pose_reference_status)
        self.reference_time_model = ReferenceTimeTableModel(self)
        self.reference_time_model.adjustments_changed.connect(
            self._on_reference_point_times_changed)
        self.reference_time_model.validation_error.connect(
            self._on_reference_time_validation_error)
        self.table_reference_times = QTableView()
        self.table_reference_times.setModel(self.reference_time_model)
        self.table_reference_times.setSelectionBehavior(QAbstractItemView.SelectRows)
        self.table_reference_times.setSelectionMode(QAbstractItemView.ExtendedSelection)
        self.table_reference_times.setAlternatingRowColors(True)
        self.table_reference_times.setMinimumHeight(220)
        self.table_reference_times.horizontalHeader().setSectionResizeMode(
            QHeaderView.ResizeToContents)
        self.table_reference_times.horizontalHeader().setSectionResizeMode(
            3, QHeaderView.Stretch)
        rl.addRow(self.table_reference_times)
        reset_line = QHBoxLayout()
        btn_reset_selected = QPushButton("重置选中点")
        btn_reset_selected.clicked.connect(self._reset_selected_reference_times)
        reset_line.addWidget(btn_reset_selected)
        btn_reset_all = QPushButton("重置全部微调")
        btn_reset_all.clicked.connect(self._reset_all_reference_times)
        reset_line.addWidget(btn_reset_all)
        rl.addRow(reset_line)
        lay.addWidget(rg)

        pipe_g = QGroupBox("📏 管道范围设置")
        pipe_l = QFormLayout(pipe_g)
        self.combo_pipe_upper = QComboBox()
        self.combo_pipe_upper.addItem("未选择", None)
        self.combo_pipe_upper.currentIndexChanged.connect(self._on_pipe_topic_changed)
        pipe_l.addRow("管道上界话题:", self.combo_pipe_upper)
        self.combo_pipe_lower = QComboBox()
        self.combo_pipe_lower.addItem("未选择", None)
        self.combo_pipe_lower.currentIndexChanged.connect(self._on_pipe_topic_changed)
        pipe_l.addRow("管道下界话题:", self.combo_pipe_lower)
        self.lbl_pipe_status = QLabel("未选择管道话题")
        self.lbl_pipe_status.setStyleSheet("color: #999; font-size: 9px;")
        pipe_l.addRow(self.lbl_pipe_status)
        self.dspin_pipe_alpha = QDoubleSpinBox(); self.dspin_pipe_alpha.setRange(0.05, 1.0)
        self.dspin_pipe_alpha.setValue(0.3); self.dspin_pipe_alpha.setSingleStep(0.05)
        self.dspin_pipe_alpha.valueChanged.connect(self._on_pipe_param_changed)
        pipe_l.addRow("管道透明度:", self.dspin_pipe_alpha)
        self.spin_pipe_lw = QDoubleSpinBox(); self.spin_pipe_lw.setRange(0.5, 5.0)
        self.spin_pipe_lw.setValue(1.0); self.spin_pipe_lw.setSingleStep(0.5)
        self.spin_pipe_lw.valueChanged.connect(self._on_pipe_param_changed)
        pipe_l.addRow("管道线宽:", self.spin_pipe_lw)
        self.chk_pipe_show = QCheckBox("3D轨迹中显示管道范围")
        self.chk_pipe_show.setChecked(True)
        pipe_l.addRow(self.chk_pipe_show)
        lay.addWidget(pipe_g)

        fg = QGroupBox("🔧 滤波设置")
        fl = QFormLayout(fg)
        self.combo_filter = QComboBox()
        self.combo_filter.addItems([
            '滑动平均', '加权滑动平均', '指数平滑',
            '中值滤波', '卡尔曼滤波', '巴特沃斯低通', 'Savitzky-Golay'
        ])
        fl.addRow("滤波类型:", self.combo_filter)
        self.spin_win = QSpinBox(); self.spin_win.setRange(1, 51); self.spin_win.setValue(7)
        fl.addRow("窗口大小:", self.spin_win)
        self.dspin_alpha = QDoubleSpinBox(); self.dspin_alpha.setRange(0.01, 1.0)
        self.dspin_alpha.setValue(0.3); self.dspin_alpha.setSingleStep(0.05)
        fl.addRow("平滑系数 α:", self.dspin_alpha)
        self.dspin_cutoff = QDoubleSpinBox(); self.dspin_cutoff.setRange(0.1, 50.0)
        self.dspin_cutoff.setValue(5.0)
        fl.addRow("截止频率(Hz):", self.dspin_cutoff)
        self.dspin_q = QDoubleSpinBox(); self.dspin_q.setRange(0.001, 1.0)
        self.dspin_q.setValue(0.01); self.dspin_q.setDecimals(4); self.dspin_q.setSingleStep(0.005)
        fl.addRow("过程噪声 Q:", self.dspin_q)
        self.dspin_r = QDoubleSpinBox(); self.dspin_r.setRange(0.001, 10.0)
        self.dspin_r.setValue(0.1); self.dspin_r.setDecimals(3)
        fl.addRow("测量噪声 R:", self.dspin_r)
        btn_f = QPushButton("✨ 应用滤波"); btn_f.setMinimumHeight(35)
        btn_f.clicked.connect(self.apply_filter)
        fl.addRow(btn_f)
        lay.addWidget(fg)

        pg = QGroupBox("📊 绘图功能")
        pl = QVBoxLayout(pg)
        dm_l = QHBoxLayout()
        dm_l.addWidget(QLabel("数据显示:"))
        self.combo_display_mode = QComboBox()
        self.combo_display_mode.addItems(['显示滤波数据', '显示原始数据', '同时显示两者'])
        self.combo_display_mode.setCurrentIndex(2)
        dm_l.addWidget(self.combo_display_mode)
        pl.addLayout(dm_l)
        for text, slot in [
            ("📈 绘制位置曲线", self.plot_position),
            ("📊 绘制姿态曲线", self.plot_orientation),
            ("🗺️ 绘制2D轨迹", self.plot_2d),
            ("🌐 绘制3D轨迹", self.plot_3d),
            ("🎛️ 综合仪表板", self.plot_dashboard),
        ]:
            b = QPushButton(text); b.clicked.connect(slot); pl.addWidget(b)
        btn_clr = QPushButton("🗑️ 清除曲线")
        btn_clr.setStyleSheet(
            "QPushButton{background:#e74c3c;color:white;border-radius:4px;font-weight:bold}"
            "QPushButton:hover{background:#c0392b}")
        btn_clr.clicked.connect(self.clear_all_curves)
        pl.addWidget(btn_clr)
        lay.addWidget(pg)

        eg = QGroupBox("💾 数据导出")
        el = QVBoxLayout(eg)
        b1 = QPushButton("💾 导出数据(CSV)"); b1.clicked.connect(self.export_data); el.addWidget(b1)
        b2 = QPushButton("🖼️ 保存所有图表"); b2.clicked.connect(self.save_plots); el.addWidget(b2)
        lay.addWidget(eg)

        lay.addStretch()
        scroll.setWidget(content)
        return scroll

    def _create_mapping_tab(self) -> QWidget:
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        content = QWidget()
        lay = QVBoxLayout(content)
        lay.setSpacing(6)

        tg = QGroupBox("📡 点云话题选择")
        tl = QVBoxLayout(tg)
        source_line = QHBoxLayout()
        source_line.addWidget(QLabel("建图数据源:"))
        self.combo_map_variant = QComboBox()
        self.combo_map_variant.addItem("优先使用已转换数据", "auto")
        self.combo_map_variant.addItem("原始CSV", "raw")
        self.combo_map_variant.addItem("转换CSV", "transformed")
        source_line.addWidget(self.combo_map_variant)
        tl.addLayout(source_line)
        self.map_btn_container = QWidget()
        self.map_btn_layout = QVBoxLayout(self.map_btn_container)
        self.map_btn_layout.setContentsMargins(0, 0, 0, 0)
        self.map_btn_layout.setSpacing(3)
        lbl = QLabel("请先加载bag文件")
        lbl.setAlignment(Qt.AlignCenter)
        lbl.setStyleSheet("color: #999; font-style: italic;")
        self.map_btn_layout.addWidget(lbl)
        tl.addWidget(self.map_btn_container)
        lay.addWidget(tg)

        og = QGroupBox("🗺️ 八叉树地图")
        ol = QFormLayout(og)
        self.spin_voxel = QDoubleSpinBox(); self.spin_voxel.setRange(0.01, 10.0)
        self.spin_voxel.setValue(0.1); self.spin_voxel.setSingleStep(0.05); self.spin_voxel.setDecimals(3)
        ol.addRow("体素大小(m):", self.spin_voxel)
        self.spin_maxd = QSpinBox(); self.spin_maxd.setRange(1, 16); self.spin_maxd.setValue(8)
        ol.addRow("最大深度:", self.spin_maxd)
        self.spin_mind = QSpinBox(); self.spin_mind.setRange(0, 16); self.spin_mind.setValue(0)
        ol.addRow("最小深度:", self.spin_mind)
        self.spin_dthresh = QSpinBox(); self.spin_dthresh.setRange(1, 1000); self.spin_dthresh.setValue(5)
        ol.addRow("密度阈值:", self.spin_dthresh)
        self.spin_hmin = QDoubleSpinBox(); self.spin_hmin.setRange(-1000, 1000)
        self.spin_hmin.setValue(-999); self.spin_hmin.setDecimals(2)
        ol.addRow("高度下限(m):", self.spin_hmin)
        self.spin_hmax = QDoubleSpinBox(); self.spin_hmax.setRange(-1000, 1000)
        self.spin_hmax.setValue(999); self.spin_hmax.setDecimals(2)
        ol.addRow("高度上限(m):", self.spin_hmax)
        self.combo_cscheme = QComboBox()
        self.combo_cscheme.addItems(['高度映射', '密度映射', '深度映射', '自定义'])
        ol.addRow("颜色方案:", self.combo_cscheme)
        self.dspin_transp = QDoubleSpinBox(); self.dspin_transp.setRange(0.0, 1.0)
        self.dspin_transp.setValue(0.8); self.dspin_transp.setSingleStep(0.05)
        ol.addRow("透明度:", self.dspin_transp)
        self.combo_rqual = QComboBox(); self.combo_rqual.addItems(['低', '中', '高'])
        self.combo_rqual.setCurrentIndex(1)
        ol.addRow("渲染质量:", self.combo_rqual)
        self.chk_borders = QCheckBox("显示边界线")
        ol.addRow(self.chk_borders)
        btn_oct = QPushButton("🏗️ 生成八叉树地图")
        btn_oct.setMinimumHeight(35)
        btn_oct.setStyleSheet(
            "QPushButton{background:#2196F3;color:white;border-radius:4px;font-weight:bold}"
            "QPushButton:hover{background:#1976D2}")
        btn_oct.clicked.connect(self.build_octree)
        ol.addRow(btn_oct)
        btn_oct2d = QPushButton("🗺️ 2D俯视投影"); btn_oct2d.clicked.connect(self.octree_2d); ol.addRow(btn_oct2d)
        btn_octst = QPushButton("📊 统计分析"); btn_octst.clicked.connect(self.octree_stats); ol.addRow(btn_octst)
        self.group_octree = og
        og.setVisible(False)
        lay.addWidget(og)

        gg = QGroupBox("🧱 占据网格图")
        gl = QFormLayout(gg)
        self.spin_ogm_res = QDoubleSpinBox(); self.spin_ogm_res.setRange(0.01, 5.0)
        self.spin_ogm_res.setValue(0.05); self.spin_ogm_res.setSingleStep(0.01); self.spin_ogm_res.setDecimals(3)
        gl.addRow("分辨率(m/格):", self.spin_ogm_res)
        self.spin_ogm_hmin = QDoubleSpinBox(); self.spin_ogm_hmin.setRange(-1000, 1000)
        self.spin_ogm_hmin.setValue(-999); self.spin_ogm_hmin.setDecimals(2)
        gl.addRow("高度下限(m):", self.spin_ogm_hmin)
        self.spin_ogm_hmax = QDoubleSpinBox(); self.spin_ogm_hmax.setRange(-1000, 1000)
        self.spin_ogm_hmax.setValue(999); self.spin_ogm_hmax.setDecimals(2)
        gl.addRow("高度上限(m):", self.spin_ogm_hmax)
        self.spin_ogm_occ = QSpinBox(); self.spin_ogm_occ.setRange(1, 1000); self.spin_ogm_occ.setValue(3)
        gl.addRow("占据阈值:", self.spin_ogm_occ)
        btn_global = QPushButton("🌍 生成全局占据网格图")
        btn_global.setMinimumHeight(32)
        btn_global.setStyleSheet(
            "QPushButton{background:#4CAF50;color:white;border-radius:4px;font-weight:bold}"
            "QPushButton:hover{background:#388E3C}")
        btn_global.clicked.connect(self.build_global_ogm)
        gl.addRow(btn_global)

        sep = QLabel("── 局部占据网格图参数 ──")
        sep.setAlignment(Qt.AlignCenter)
        sep.setStyleSheet("color: #888; font-size: 10px;")
        gl.addRow(sep)
        self.spin_local_range = QDoubleSpinBox(); self.spin_local_range.setRange(1.0, 1000.0)
        self.spin_local_range.setValue(10.0); self.spin_local_range.setSingleStep(1.0)
        gl.addRow("局部范围(m):", self.spin_local_range)

        align_g = QGroupBox("局部轨迹坐标对齐")
        align_l = QFormLayout(align_g)
        self.combo_local_traj_topic = QComboBox()
        self.combo_local_traj_topic.currentIndexChanged.connect(self._on_local_traj_topic_changed)
        align_l.addRow("轨迹话题:", self.combo_local_traj_topic)
        self.combo_local_pc_topic = QComboBox()
        self.combo_local_pc_topic.currentIndexChanged.connect(self._on_local_pc_topic_changed)
        align_l.addRow("点云话题:", self.combo_local_pc_topic)
        self.lbl_local_frame_alignment = QLabel("未加载话题坐标系")
        self.lbl_local_frame_alignment.setWordWrap(True)
        self.lbl_local_frame_alignment.setStyleSheet("color:#666;font-size:9px;")
        align_l.addRow("参考坐标系:", self.lbl_local_frame_alignment)
        self.chk_local_flip_x = QCheckBox("翻转X轴")
        self.chk_local_flip_x.setChecked(True)
        self.chk_local_flip_y = QCheckBox("翻转Y轴")
        self.chk_local_flip_y.setChecked(True)
        flip_l = QHBoxLayout()
        flip_l.addWidget(self.chk_local_flip_x)
        flip_l.addWidget(self.chk_local_flip_y)
        align_l.addRow("轴方向:", flip_l)
        self.dspin_local_offset_x = QDoubleSpinBox()
        self.dspin_local_offset_x.setRange(-100000.0, 100000.0)
        self.dspin_local_offset_x.setDecimals(4)
        self.dspin_local_offset_x.setSingleStep(0.1)
        self.dspin_local_offset_y = QDoubleSpinBox()
        self.dspin_local_offset_y.setRange(-100000.0, 100000.0)
        self.dspin_local_offset_y.setDecimals(4)
        self.dspin_local_offset_y.setSingleStep(0.1)
        offset_l = QHBoxLayout()
        offset_l.addWidget(QLabel("X")); offset_l.addWidget(self.dspin_local_offset_x)
        offset_l.addWidget(QLabel("Y")); offset_l.addWidget(self.dspin_local_offset_y)
        align_l.addRow("平移(m):", offset_l)
        self.dspin_local_yaw = QDoubleSpinBox()
        self.dspin_local_yaw.setRange(-180.0, 180.0)
        self.dspin_local_yaw.setDecimals(3)
        self.dspin_local_yaw.setSingleStep(1.0)
        align_l.addRow("Yaw旋转(度):", self.dspin_local_yaw)
        self.lbl_local_alignment_status = QLabel("修改参数后重新生成局部地图即可生效")
        self.lbl_local_alignment_status.setStyleSheet("color:#1565C0;font-size:9px;")
        align_l.addRow(self.lbl_local_alignment_status)
        for widget in (
            self.chk_local_flip_x, self.chk_local_flip_y,
            self.dspin_local_offset_x, self.dspin_local_offset_y, self.dspin_local_yaw,
        ):
            if hasattr(widget, 'valueChanged'):
                widget.valueChanged.connect(self._on_local_alignment_changed)
            else:
                widget.toggled.connect(self._on_local_alignment_changed)
        lay.addWidget(align_g)
        
        time_sep = QLabel("── 时间点选择 ──")
        time_sep.setAlignment(Qt.AlignCenter)
        time_sep.setStyleSheet("color: #888; font-size: 10px;")
        gl.addRow(time_sep)
        self.slider_time = QSlider(Qt.Horizontal)
        self.slider_time.setRange(0, 1000)
        self.slider_time.setValue(0)
        self.slider_time.setTickPosition(QSlider.TicksBelow)
        self.slider_time.setTickInterval(100)
        self.slider_time.valueChanged.connect(self._on_time_slider_changed)
        gl.addRow("时间滑块:", self.slider_time)
        self.spin_time_point = QDoubleSpinBox(); self.spin_time_point.setRange(0, 99999)
        self.spin_time_point.setValue(0); self.spin_time_point.setDecimals(2)
        self.spin_time_point.setSingleStep(0.1)
        self.spin_time_point.valueChanged.connect(self._on_time_spin_changed)
        gl.addRow("时间点(s):", self.spin_time_point)
        self.lbl_time_range = QLabel("未加载")
        self.lbl_time_range.setStyleSheet("color: #888; font-size: 9px;")
        gl.addRow("数据时间范围:", self.lbl_time_range)
        self.lbl_gt_pos = QLabel("未获取")
        self.lbl_gt_pos.setStyleSheet("color: #666;")
        gl.addRow("无人机位置:", self.lbl_gt_pos)
        self.lbl_gt_alt = QLabel("未获取")
        self.lbl_gt_alt.setStyleSheet("color: #1565C0; font-weight: bold;")
        gl.addRow("飞行高度(m):", self.lbl_gt_alt)
        btn_local = QPushButton("📍 生成局部占据网格图")
        btn_local.setMinimumHeight(32)
        btn_local.setStyleSheet(
            "QPushButton{background:#FF9800;color:white;border-radius:4px;font-weight:bold}"
            "QPushButton:hover{background:#F57C00}")
        btn_local.clicked.connect(self.build_local_ogm)
        gl.addRow(btn_local)
        lay.addWidget(gg)

        tg_ctrl = QGroupBox("✈️ 轨迹显示控制")
        tl_ctrl = QVBoxLayout(tg_ctrl)
        reference_form = QFormLayout()
        self.combo_reference_source = QComboBox()
        self.combo_reference_source.addItem("指定话题", "topic")
        self.combo_reference_source.addItem("XML文件", "xml")
        self.combo_reference_source.currentIndexChanged.connect(self._on_reference_source_changed)
        reference_form.addRow("参考轨迹来源:", self.combo_reference_source)
        self.combo_reference_topic = QComboBox()
        self.combo_reference_topic.currentIndexChanged.connect(self._on_reference_topic_changed)
        reference_form.addRow("参考轨迹话题:", self.combo_reference_topic)
        xml_line = QHBoxLayout()
        self.edit_reference_xml = QLineEdit()
        self.edit_reference_xml.setReadOnly(True)
        self.edit_reference_xml.setPlaceholderText("未选择XML文件")
        xml_line.addWidget(self.edit_reference_xml)
        self.btn_reference_xml = QPushButton("选择...")
        self.btn_reference_xml.clicked.connect(self._choose_reference_xml)
        xml_line.addWidget(self.btn_reference_xml)
        reference_form.addRow("参考轨迹XML:", xml_line)
        self.dspin_reference_time_offset = QDoubleSpinBox()
        self.dspin_reference_time_offset.setRange(-1000000.0, 1000000.0)
        self.dspin_reference_time_offset.setDecimals(3)
        self.dspin_reference_time_offset.setSingleStep(0.1)
        self.dspin_reference_time_offset.setSuffix(" s")
        self.dspin_reference_time_offset.valueChanged.connect(
            self._on_reference_time_offset_changed)
        reference_form.addRow("参考时间偏移:", self.dspin_reference_time_offset)
        self.lbl_reference_status = QLabel("参考轨迹尚未加载")
        self.lbl_reference_status.setWordWrap(True)
        self.lbl_reference_status.setStyleSheet("color:#666;font-size:9px;")
        reference_form.addRow("状态:", self.lbl_reference_status)
        self.lbl_reference_time_status = QLabel("参考时间位置尚未计算")
        self.lbl_reference_time_status.setWordWrap(True)
        self.lbl_reference_time_status.setStyleSheet("color:#666;font-size:9px;")
        reference_form.addRow("时间位置:", self.lbl_reference_time_status)
        tl_ctrl.addLayout(reference_form)
        self.chk_traj_all = QCheckBox("全局轨迹显示总开关")
        self.chk_traj_all.setChecked(True)
        self.chk_traj_all.setStyleSheet("font-weight: bold;")
        tl_ctrl.addWidget(self.chk_traj_all)
        self.chk_traj_actual = QCheckBox("实际飞行轨迹 (蓝色实线)")
        self.chk_traj_actual.setChecked(True)
        tl_ctrl.addWidget(self.chk_traj_actual)
        self.chk_traj_expected = QCheckBox("参考轨迹 (红色虚线)")
        self.chk_traj_expected.setChecked(True)
        tl_ctrl.addWidget(self.chk_traj_expected)
        self.chk_show_current_position = QCheckBox("显示无人机当前位置")
        self.chk_show_current_position.setChecked(True)
        tl_ctrl.addWidget(self.chk_show_current_position)
        self.chk_show_local_grid = QCheckBox("显示局部网格图")
        self.chk_show_local_grid.setChecked(True)
        tl_ctrl.addWidget(self.chk_show_local_grid)
        self.chk_traj_all.toggled.connect(self._on_traj_all_toggled)
        self.chk_traj_actual.toggled.connect(self._on_traj_toggle_changed)
        self.chk_traj_expected.toggled.connect(self._on_traj_toggle_changed)
        self.chk_show_current_position.toggled.connect(self._on_map_display_toggle)
        self.chk_show_local_grid.toggled.connect(self._on_map_display_toggle)
        self._load_traj_settings()
        lay.addWidget(tg_ctrl)

        btn_map_clr = QPushButton("🗑️ 清除建图数据")
        btn_map_clr.setMinimumHeight(35)
        btn_map_clr.setStyleSheet(
            "QPushButton{background:#e74c3c;color:white;border-radius:4px;font-weight:bold}"
            "QPushButton:hover{background:#c0392b}")
        btn_map_clr.clicked.connect(self.clear_mapping_data)
        lay.addWidget(btn_map_clr)

        lay.addStretch()
        scroll.setWidget(content)
        return scroll

    def _make_transform_spin(self, minimum=-100000.0, maximum=100000.0):
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(4)
        spin.setSingleStep(0.1)
        return spin

    def _create_coordinate_tab(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)

        controls = QGroupBox("坐标转换任务")
        form = QFormLayout(controls)
        self.combo_target_frame = QComboBox()
        self.combo_target_frame.setEditable(True)
        self.combo_target_frame.setToolTip("所有选中点云将转换到该坐标系")
        form.addRow("目标坐标系:", self.combo_target_frame)
        self.lbl_transform_selection = QLabel("请在左侧话题表中选择一个或多个PointCloud2话题")
        self.lbl_transform_selection.setWordWrap(True)
        form.addRow("点云话题:", self.lbl_transform_selection)
        button_line = QHBoxLayout()
        self.btn_validate_tf = QPushButton("验证关系")
        self.btn_validate_tf.setEnabled(False)
        self.btn_validate_tf.clicked.connect(self.validate_transform_setup)
        self.btn_run_transform = QPushButton("执行转换")
        self.btn_run_transform.setEnabled(False)
        self.btn_run_transform.clicked.connect(self.run_pointcloud_transform)
        self.btn_cancel_transform = QPushButton("取消")
        self.btn_cancel_transform.setEnabled(False)
        self.btn_cancel_transform.clicked.connect(self.cancel_pointcloud_transform)
        button_line.addWidget(self.btn_validate_tf)
        button_line.addWidget(self.btn_run_transform)
        button_line.addWidget(self.btn_cancel_transform)
        form.addRow(button_line)
        layout.addWidget(controls)

        split = QSplitter(Qt.Vertical)
        tf_box = QGroupBox("TF关系")
        tf_layout = QVBoxLayout(tf_box)
        self.table_tf = QTableWidget(0, 4)
        self.table_tf.setHorizontalHeaderLabels(["子坐标系", "父坐标系", "类型", "样本数"])
        self.table_tf.horizontalHeader().setSectionResizeMode(QHeaderView.Stretch)
        self.table_tf.setEditTriggers(QAbstractItemView.NoEditTriggers)
        tf_layout.addWidget(self.table_tf)
        split.addWidget(tf_box)

        rule_box = QGroupBox("手动转换规则（角度单位：度）")
        rule_layout = QVBoxLayout(rule_box)
        editor = QHBoxLayout()
        self.combo_rule_topic = QComboBox(); editor.addWidget(self.combo_rule_topic, 2)
        self.combo_rule_topic.currentIndexChanged.connect(self._sync_rule_source)
        self.combo_rule_source = QComboBox(); self.combo_rule_source.setEditable(True); editor.addWidget(self.combo_rule_source, 1)
        self.combo_rule_mode = QComboBox()
        self.combo_rule_mode.addItem("覆盖TF", "override")
        self.combo_rule_mode.addItem("TF后追加", "append")
        editor.addWidget(self.combo_rule_mode)
        self.rule_spins = [self._make_transform_spin() for _ in range(6)]
        for label, spin in zip(("X", "Y", "Z", "R", "P", "Y"), self.rule_spins):
            spin.setPrefix(label + ":")
            spin.setMaximumWidth(105)
            editor.addWidget(spin)
        add_rule = QPushButton("添加/更新")
        add_rule.clicked.connect(self.add_transform_rule)
        editor.addWidget(add_rule)
        rule_layout.addLayout(editor)
        self.table_rules = QTableWidget(0, 11)
        self.table_rules.setHorizontalHeaderLabels(
            ["启用", "话题", "源帧", "目标帧", "X", "Y", "Z", "Roll", "Pitch", "Yaw", "模式"])
        self.table_rules.horizontalHeader().setSectionResizeMode(1, QHeaderView.Stretch)
        self.table_rules.setSelectionBehavior(QAbstractItemView.SelectRows)
        rule_layout.addWidget(self.table_rules)
        remove_rule = QPushButton("删除选中规则")
        remove_rule.clicked.connect(self.remove_transform_rule)
        rule_layout.addWidget(remove_rule)
        split.addWidget(rule_box)
        layout.addWidget(split)

        self.transform_progress = QProgressBar()
        self.transform_progress.setVisible(False)
        layout.addWidget(self.transform_progress)
        self.text_transform_diag = QTextEdit()
        self.text_transform_diag.setReadOnly(True)
        self.text_transform_diag.setMaximumHeight(130)
        self.text_transform_diag.setPlaceholderText("验证和转换诊断信息")
        layout.addWidget(self.text_transform_diag)
        return page

    # ==================== Right Panel ====================

    def _create_right_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        self.tab_widget = QTabWidget()

        it = QWidget(); il = QVBoxLayout(it)
        self.text_info = QTextEdit(); self.text_info.setReadOnly(True)
        self.text_info.setFont(QFont("Consolas", 9))
        il.addWidget(self.text_info)
        self.tab_widget.addTab(it, "📝 信息")

        self.tab_coordinate = self._create_coordinate_tab()
        self.tab_widget.addTab(self.tab_coordinate, "坐标转换")

        self.plot_tab = QWidget()
        self.plot_tab_lay = QVBoxLayout(self.plot_tab)
        self.lbl_plot_ph = QLabel("请先加载数据并选择话题\n然后点击绘图按钮生成图表")
        self.lbl_plot_ph.setAlignment(Qt.AlignCenter)
        self.lbl_plot_ph.setStyleSheet("QLabel{font-size:14px;color:#666;padding:20px;background:#f5f5f5;border-radius:8px}")
        self.plot_tab_lay.addWidget(self.lbl_plot_ph)
        self.tab_widget.addTab(self.plot_tab, "📈 位姿数据")

        self.tab_3d = QWidget()
        self.tab_3d_lay = QVBoxLayout(self.tab_3d)
        self.lbl_3d_ph = QLabel("点击\"🌐 绘制3D轨迹\"按钮\n生成交互式3D轨迹图")
        self.lbl_3d_ph.setAlignment(Qt.AlignCenter)
        self.lbl_3d_ph.setStyleSheet("QLabel{font-size:14px;color:#666;padding:20px;background:#f5f5f5;border-radius:8px}")
        self.tab_3d_lay.addWidget(self.lbl_3d_ph)
        self.tab_widget.addTab(self.tab_3d, "🌐 3D轨迹")

        self.tab_oct = QWidget()
        self.tab_oct_lay = QVBoxLayout(self.tab_oct)
        self.lbl_oct_ph = QLabel("在\"建图处理\"中配置参数\n点击\"🏗️ 生成八叉树地图\"")
        self.lbl_oct_ph.setAlignment(Qt.AlignCenter)
        self.lbl_oct_ph.setStyleSheet("QLabel{font-size:14px;color:#666;padding:20px;background:#f5f5f5;border-radius:8px}")
        self.tab_oct_lay.addWidget(self.lbl_oct_ph)
        octree_tab_index = self.tab_widget.addTab(self.tab_oct, "🗺️ 八叉树")
        self.tab_widget.setTabVisible(octree_tab_index, False)

        self.tab_ogm = QWidget()
        self.tab_ogm_lay = QVBoxLayout(self.tab_ogm)
        self.lbl_ogm_ph = QLabel("在\"建图处理\"中配置参数\n点击\"🌍 生成全局/局部占据网格图\"")
        self.lbl_ogm_ph.setAlignment(Qt.AlignCenter)
        self.lbl_ogm_ph.setStyleSheet("QLabel{font-size:14px;color:#666;padding:20px;background:#f5f5f5;border-radius:8px}")
        self.tab_ogm_lay.addWidget(self.lbl_ogm_ph)
        self.tab_widget.addTab(self.tab_ogm, "🧱 占据网格图")

        self.tab_filter = QWidget()
        self.tab_filter_lay = QVBoxLayout(self.tab_filter)
        fsplit = QSplitter(Qt.Vertical)
        self.text_filter = QTextEdit(); self.text_filter.setReadOnly(True)
        self.text_filter.setFont(QFont("Consolas", 9)); self.text_filter.setMaximumHeight(250)
        fsplit.addWidget(self.text_filter)
        self.filter_chart_cont = QWidget()
        self.filter_chart_lay = QVBoxLayout(self.filter_chart_cont)
        self.filter_chart_lay.setContentsMargins(0, 0, 0, 0)
        self.lbl_filt_ph = QLabel("应用滤波后，对比图表将在此显示")
        self.lbl_filt_ph.setAlignment(Qt.AlignCenter)
        self.lbl_filt_ph.setStyleSheet("QLabel{font-size:13px;color:#666;padding:15px;background:#f5f5f5;border-radius:8px}")
        self.filter_chart_lay.addWidget(self.lbl_filt_ph)
        fsplit.addWidget(self.filter_chart_cont)
        self.tab_filter_lay.addWidget(fsplit)
        self.tab_widget.addTab(self.tab_filter, "🔍 滤波对比")

        layout.addWidget(self.tab_widget)
        return panel

    # ==================== Console ====================

    def _setup_console_redirect(self):
        self._signaler = ConsoleSignaler()
        self._signaler.text_written.connect(self._append_console)
        self._out_stream = ConsoleStream(self._signaler)
        self._err_stream = ConsoleStream(self._signaler)
        self._orig_out = sys.stdout
        self._orig_err = sys.stderr
        sys.stdout = self._out_stream
        sys.stderr = self._err_stream

    def _append_console(self, text):
        self.text_console.moveCursor(QTextCursor.End)
        self.text_console.insertPlainText(text)
        self.text_console.moveCursor(QTextCursor.End)

    def closeEvent(self, event):
        for worker in (self._thread, self._transform_thread):
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                worker.wait(3000)
        sys.stdout = self._orig_out
        sys.stderr = self._orig_err
        super().closeEvent(event)

    # ==================== Menu & Status ====================

    def _create_app_toolbar(self):
        toolbar = QToolBar("数据工具", self)
        toolbar.setMovable(False)
        toolbar.setToolButtonStyle(Qt.ToolButtonTextBesideIcon)
        self.addToolBar(Qt.TopToolBarArea, toolbar)
        actions = [
            ("打开Bag", QStyle.SP_DialogOpenButton, self.open_bag_file),
            ("缓存目录", QStyle.SP_DirIcon, self.choose_cache_directory),
            ("打开缓存", QStyle.SP_DirOpenIcon, self.open_cache_directory),
            ("清理缓存", QStyle.SP_TrashIcon, self.clear_current_cache),
            ("取消任务", QStyle.SP_BrowserStop, self.cancel_active_task),
        ]
        for label, icon_type, slot in actions:
            action = QAction(self.style().standardIcon(icon_type), label, self)
            action.triggered.connect(slot)
            toolbar.addAction(action)
        toolbar.addSeparator()
        self.action_force_cache = QAction("强制重建CSV", self)
        self.action_force_cache.setCheckable(True)
        self.action_force_cache.setToolTip("下次打开Bag时忽略已有指纹缓存")
        toolbar.addAction(self.action_force_cache)

    def choose_cache_directory(self):
        start = self.custom_cache_dir or str(Path.home())
        directory = QFileDialog.getExistingDirectory(self, "选择CSV缓存根目录", start)
        if directory:
            self.custom_cache_dir = directory
            self.settings.setValue("cache_dir", directory)
            self.statusBar().showMessage(f"缓存根目录: {directory}")

    def open_cache_directory(self):
        if not self.parser:
            QMessageBox.information(self, "缓存目录", "请先加载Bag文件。", QMessageBox.Ok)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(self.parser.cache_dir))

    def clear_current_cache(self):
        if not self.parser:
            QMessageBox.information(self, "缓存清理", "当前没有已加载的缓存。", QMessageBox.Ok)
            return
        answer = QMessageBox.question(
            self, "清理缓存", "删除当前Bag的原始和转换CSV缓存？\nBag文件不会被修改。",
            QMessageBox.Yes | QMessageBox.No, QMessageBox.No)
        if answer == QMessageBox.Yes:
            self.parser.store.clear()
            self.parser = None
            self.topic_table.setRowCount(0)
            self.text_info.clear()
            self.statusBar().showMessage("当前CSV缓存已清理")

    def cancel_active_task(self):
        cancelled = False
        for worker in (self._thread, self._transform_thread):
            if worker is not None and worker.isRunning():
                worker.requestInterruption()
                cancelled = True
        if cancelled:
            self.statusBar().showMessage("正在取消任务...")

    def _on_worker_progress(self, message, current, total):
        self.statusBar().showMessage(message)
        self.progress_bar.setVisible(True)
        if total > 0:
            self.progress_bar.setRange(0, total)
            self.progress_bar.setValue(current)
        else:
            self.progress_bar.setRange(0, 0)

    def _create_menu_bar(self):
        mb = self.menuBar()
        fm = mb.addMenu("文件(&F)")
        for label, short, slot in [
            ("打开Bag文件", "Ctrl+O", self.open_bag_file),
            ("导出数据", "Ctrl+E", self.export_data),
            ("保存图表", "Ctrl+S", self.save_plots),
        ]:
            a = QAction(label + "...", self); a.setShortcut(short); a.triggered.connect(slot); fm.addAction(a)
        fm.addSeparator()
        a = QAction("退出", self); a.setShortcut("Ctrl+Q"); a.triggered.connect(self.close); fm.addAction(a)

        vm = mb.addMenu("视图(&V)")
        for label, slot in [
            ("位置曲线", self.plot_position), ("姿态曲线", self.plot_orientation),
            ("2D轨迹", self.plot_2d), ("3D轨迹", self.plot_3d),
            ("仪表板", self.plot_dashboard), ("清除曲线", self.clear_all_curves),
        ]:
            a = QAction(label, self); a.triggered.connect(slot); vm.addAction(a)

        hm = mb.addMenu("帮助(&H)")
        a = QAction("关于", self); a.triggered.connect(self.show_about); hm.addAction(a)

    def _create_status_bar(self):
        self.statusBar().showMessage("就绪 - 请打开一个.bag文件开始分析")
        self.progress_bar = QProgressBar(); self.progress_bar.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress_bar)

    # ==================== Dynamic Topic Buttons ====================

    def _rebuild_topic_buttons(self):
        for btn in self._topic_buttons_pose:
            self.pose_btn_layout.removeWidget(btn); btn.deleteLater()
        self._topic_buttons_pose.clear()
        for btn in self._topic_buttons_map:
            self.map_btn_layout.removeWidget(btn); btn.deleteLater()
        self._topic_buttons_map.clear()

        if not self.parser:
            for layout, text in [
                (self.pose_btn_layout, "请先加载bag文件"),
                (self.map_btn_layout, "请先加载bag文件"),
            ]:
                lbl = QLabel(text); lbl.setAlignment(Qt.AlignCenter)
                lbl.setStyleSheet("color:#999;font-style:italic;")
                layout.addWidget(lbl)
            return

        for name, info in sorted(self.parser.topics_info.items()):
            is_pose = info.msg_type in POSE_MSG_TYPES
            is_map = info.msg_type in MAPPING_MSG_TYPES

            if is_pose:
                btn = QPushButton(f"{name}\n  ({info.msg_type})")
                btn.setStyleSheet(
                    "QPushButton{text-align:left;padding:4px 8px;border:1px solid #ccc;border-radius:3px}"
                    "QPushButton:hover{background:#e3f2fd;border-color:#2196F3}")
                btn.clicked.connect(lambda _, t=name: self.select_topic(t))
                self.pose_btn_layout.addWidget(btn)
                self._topic_buttons_pose.append(btn)

            if is_map:
                btn = QPushButton(f"{name}\n  ({info.msg_type})")
                btn.setStyleSheet(
                    "QPushButton{text-align:left;padding:4px 8px;border:1px solid #4CAF50;border-radius:3px;color:#2E7D32}"
                    "QPushButton:hover{background:#E8F5E9;border-color:#4CAF50}")
                btn.clicked.connect(lambda _, t=name: self.select_map_topic(t))
                self.map_btn_layout.addWidget(btn)
                self._topic_buttons_map.append(btn)

            if not is_pose and not is_map:
                btn = QPushButton(f"{name}\n  ({info.msg_type})")
                btn.setStyleSheet(
                    "QPushButton{text-align:left;padding:4px 8px;border:1px solid #ddd;border-radius:3px;color:#999;background:#fafafa}"
                    "QPushButton:hover{background:#fff3e0;border-color:#ff9800}")
                btn.clicked.connect(lambda _, t=name, mt=info.msg_type: self._unsupported(t, mt))
                self.pose_btn_layout.addWidget(btn)
                self._topic_buttons_pose.append(btn)

    def _unsupported(self, name, msg_type):
        supported = "\n".join(f"  - {t}" for t in sorted(POSE_MSG_TYPES | MAPPING_MSG_TYPES))
        QMessageBox.warning(self, "不支持的消息类型",
            f"话题 '{name}' 的消息类型为 '{msg_type}'，\n当前不支持提取。\n\n支持的消息类型：\n{supported}", QMessageBox.Ok)

    def _on_pipe_topic_changed(self):
        if not self.parser:
            return
        upper_topic = self.combo_pipe_upper.currentData()
        lower_topic = self.combo_pipe_lower.currentData()
        self._pipe_upper_data = None
        self._pipe_lower_data = None
        if upper_topic and upper_topic in self.parser.get_topic_names():
            try:
                pd = self.parser.extract_pose_data(upper_topic)
                if pd and len(pd.x) > 0:
                    self._pipe_upper_data = pd
            except Exception: pass
        if lower_topic and lower_topic in self.parser.get_topic_names():
            try:
                pd = self.parser.extract_pose_data(lower_topic)
                if pd and len(pd.x) > 0:
                    self._pipe_lower_data = pd
            except Exception: pass
        parts = []
        if self._pipe_upper_data is not None:
            parts.append(f"上界: {len(self._pipe_upper_data.x)}点")
        if self._pipe_lower_data is not None:
            parts.append(f"下界: {len(self._pipe_lower_data.x)}点")
        if parts:
            self.lbl_pipe_status.setText(" | ".join(parts))
            self.lbl_pipe_status.setStyleSheet("color: #2E7D32; font-size: 9px;")
        else:
            self.lbl_pipe_status.setText("未选择管道话题")
            self.lbl_pipe_status.setStyleSheet("color: #999; font-size: 9px;")

    def _populate_pipe_combos(self):
        if not self.parser:
            return
        for combo in [self.combo_pipe_upper, self.combo_pipe_lower]:
            combo.blockSignals(True)
            combo.clear()
            combo.addItem("未选择", None)
            for name in sorted(self.parser.get_topic_names()):
                info = self.parser.topics_info.get(name)
                if info and info.msg_type in POSE_MSG_TYPES:
                    combo.addItem(f"{name} ({info.msg_type})", name)
            combo.blockSignals(False)
        self._on_pipe_topic_changed()

    def _on_pipe_param_changed(self):
        """管道参数变更时实时刷新已显示的图表"""
        if self._pipe_upper_data is None and self._pipe_lower_data is None:
            return
        if self.plot_canvas is not None and self.tab_widget.currentIndex() == 2:
            self.plot_position()

    def select_map_topic(self, topic_name):
        if not self.parser:
            return
        info = self.parser.topics_info.get(topic_name)
        if info and 'PointCloud2' in info.msg_type:
            self._pc2_topic = topic_name
            if hasattr(self, 'combo_local_pc_topic'):
                self.combo_local_pc_topic.setCurrentText(topic_name)
            self.lbl_gt_pos.setText(f"点云CSV已选择: {info.csv_row_count} 点")
            self.statusBar().showMessage(
                f"已选择 '{topic_name}'，建图时将按需从CSV读取 {info.csv_row_count} 个点")

    # ==================== Coordinate Transform ====================

    def _selected_pointcloud_topics(self):
        if not self.parser:
            return []
        topics = []
        for index in self.topic_table.selectionModel().selectedRows(0):
            item = self.topic_table.item(index.row(), 0)
            topic = item.data(Qt.UserRole) if item else None
            info = self.parser.topics_info.get(topic) if topic else None
            if info and "PointCloud2" in info.msg_type:
                topics.append(topic)
        return sorted(set(topics))

    def _refresh_transform_selection(self):
        topics = self._selected_pointcloud_topics()
        self.lbl_transform_selection.setText(
            ", ".join(topics) if topics else "请在左侧话题表中选择一个或多个PointCloud2话题")

    def _refresh_coordinate_data(self):
        if not self.parser:
            return
        point_topics = [name for name, info in sorted(self.parser.topics_info.items())
                        if "PointCloud2" in info.msg_type]
        self.btn_validate_tf.setEnabled(bool(point_topics))
        self.btn_run_transform.setEnabled(bool(point_topics))
        self.combo_rule_topic.blockSignals(True)
        self.combo_rule_topic.clear()
        self.combo_rule_topic.addItems(point_topics)
        self.combo_rule_topic.blockSignals(False)
        frames = set()
        for info in self.parser.topics_info.values():
            frames.update(info.frame_ids)
        self.table_tf.setRowCount(0)
        try:
            graph = TransformGraph.from_store(self.parser.store)
            frames.update(graph.frames)
            for row, (child, parent, is_static, count) in enumerate(graph.relationships):
                self.table_tf.insertRow(row)
                for column, value in enumerate(
                    (child, parent, "静态" if is_static else "动态", str(count))):
                    self.table_tf.setItem(row, column, QTableWidgetItem(value))
            self.text_transform_diag.setPlainText(
                f"TF关系验证通过：{len(graph.relationships)} 条边，{len(graph.frames)} 个坐标系。")
        except Exception as exc:
            self.text_transform_diag.setPlainText(f"TF关系不可用：{exc}\n可使用手动覆盖规则。")
        current = self.combo_target_frame.currentText()
        self.combo_target_frame.clear()
        self.combo_target_frame.addItems(sorted(frame for frame in frames if frame))
        if current:
            self.combo_target_frame.setCurrentText(current)
        self.combo_rule_source.clear()
        self.combo_rule_source.addItems(sorted(frame for frame in frames if frame))
        self._sync_rule_source()
        self._refresh_transform_selection()

    def _refresh_local_map_topics(self):
        if not self.parser or not hasattr(self, 'combo_local_traj_topic'):
            return
        pose_topics = [
            name for name, info in sorted(self.parser.topics_info.items())
            if self.parser.store.manifest['topics'][name].get('schema') == 'pose'
        ]
        point_topics = [
            name for name, info in sorted(self.parser.topics_info.items())
            if 'PointCloud2' in info.msg_type
        ]
        previous_traj = self.combo_local_traj_topic.currentData()
        previous_pc = self.combo_local_pc_topic.currentData()
        self.combo_local_traj_topic.blockSignals(True)
        self.combo_local_pc_topic.blockSignals(True)
        self.combo_local_traj_topic.clear()
        self.combo_local_pc_topic.clear()
        for topic in pose_topics:
            self.combo_local_traj_topic.addItem(topic, topic)
        for topic in point_topics:
            self.combo_local_pc_topic.addItem(topic, topic)
        if previous_traj in pose_topics:
            self.combo_local_traj_topic.setCurrentIndex(pose_topics.index(previous_traj))
        elif '/robot1/robot/ground_truth' in pose_topics:
            self.combo_local_traj_topic.setCurrentIndex(
                pose_topics.index('/robot1/robot/ground_truth'))
        if previous_pc in point_topics:
            self.combo_local_pc_topic.setCurrentIndex(point_topics.index(previous_pc))
        elif getattr(self, '_pc2_topic', None) in point_topics:
            self.combo_local_pc_topic.setCurrentIndex(point_topics.index(self._pc2_topic))
        elif point_topics:
            self.combo_local_pc_topic.setCurrentIndex(0)
        self.combo_local_traj_topic.blockSignals(False)
        self.combo_local_pc_topic.blockSignals(False)
        if self.combo_local_pc_topic.currentData():
            self._pc2_topic = self.combo_local_pc_topic.currentData()
        # Reference trajectories use the same parseable pose topics as the
        # local trajectory selector, but are kept as an independent choice.
        saved_reference = self.settings.value("reference_topic", "", type=str)
        if not saved_reference:
            saved_reference = QSettings(
                "ROSBagAnalyzer", "TrajectorySettings").value(
                    "reference_topic", "", type=str)
        previous_reference = self.combo_reference_topic.currentData()
        self.combo_reference_topic.blockSignals(True)
        self.combo_reference_topic.clear()
        for topic in pose_topics:
            self.combo_reference_topic.addItem(topic, topic)
        preferred = saved_reference if saved_reference in pose_topics else previous_reference
        actual = self.combo_local_traj_topic.currentData()
        if preferred in pose_topics:
            self.combo_reference_topic.setCurrentIndex(pose_topics.index(preferred))
        else:
            candidates = [topic for topic in pose_topics
                          if topic == "/position_exp" or
                          "expected" in topic.lower() or "reference" in topic.lower()]
            candidates = candidates or [topic for topic in pose_topics if topic != actual]
            if candidates:
                self.combo_reference_topic.setCurrentIndex(pose_topics.index(candidates[0]))
        self.combo_reference_topic.blockSignals(False)
        self.combo_pose_reference_topic.blockSignals(True)
        self.combo_pose_reference_topic.clear()
        for topic in pose_topics:
            self.combo_pose_reference_topic.addItem(topic, topic)
        if self.combo_reference_topic.currentData() in pose_topics:
            self.combo_pose_reference_topic.setCurrentIndex(
                pose_topics.index(self.combo_reference_topic.currentData()))
        self.combo_pose_reference_topic.blockSignals(False)
        self._on_local_alignment_changed()
        self._update_time_range()
        self._on_reference_source_changed()

    def _on_reference_source_changed(self, *_args):
        """Switch between a pose topic and an XML reference trajectory."""
        source = self.combo_reference_source.currentData() or "topic"
        is_xml = source == "xml"
        self.combo_reference_topic.setEnabled(not is_xml)
        self.edit_reference_xml.setEnabled(is_xml)
        self.btn_reference_xml.setEnabled(is_xml)
        self.combo_pose_reference_source.blockSignals(True)
        self.combo_pose_reference_source.setCurrentIndex(
            max(0, self.combo_pose_reference_source.findData(source)))
        self.combo_pose_reference_source.blockSignals(False)
        self.combo_pose_reference_topic.setEnabled(not is_xml)
        self.edit_pose_reference_xml.setEnabled(is_xml)
        self.btn_pose_reference_xml.setEnabled(is_xml)
        self.settings.setValue("reference_source", source)
        self._load_reference_data(show_error=False)

    def _on_reference_topic_changed(self, *_args):
        topic = self.combo_reference_topic.currentData() or ""
        self.combo_pose_reference_topic.blockSignals(True)
        index = self.combo_pose_reference_topic.findData(topic)
        if index >= 0:
            self.combo_pose_reference_topic.setCurrentIndex(index)
        self.combo_pose_reference_topic.blockSignals(False)
        self.settings.setValue("reference_topic", topic)
        if self.combo_reference_source.currentData() == "topic":
            self._load_reference_data(show_error=False)

    def _choose_reference_xml(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考轨迹 XML", self.reference_xml_path or "",
            "XML文件 (*.xml);;所有文件 (*)")
        if not path:
            return
        self.reference_xml_path = path
        self.edit_reference_xml.setText(path)
        self.edit_pose_reference_xml.setText(path)
        self.settings.setValue("reference_xml_path", path)
        self._load_reference_data(show_error=True)

    def _on_pose_reference_source_changed(self, *_args):
        source = self.combo_pose_reference_source.currentData() or "topic"
        index = self.combo_reference_source.findData(source)
        if index >= 0 and self.combo_reference_source.currentIndex() != index:
            self.combo_reference_source.setCurrentIndex(index)
        else:
            self._on_reference_source_changed()

    def _on_pose_reference_topic_changed(self, *_args):
        topic = self.combo_pose_reference_topic.currentData()
        index = self.combo_reference_topic.findData(topic)
        if index >= 0 and self.combo_reference_topic.currentIndex() != index:
            self.combo_reference_topic.setCurrentIndex(index)

    def _choose_pose_reference_xml(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择参考轨迹 XML", self.reference_xml_path or "",
            "XML文件 (*.xml);;所有文件 (*)")
        if not path:
            return
        self.reference_xml_path = path
        self.edit_reference_xml.setText(path)
        self.edit_pose_reference_xml.setText(path)
        self.settings.setValue("reference_xml_path", path)
        source_index = self.combo_reference_source.findData("xml")
        if source_index >= 0:
            self.combo_reference_source.setCurrentIndex(source_index)
        self._load_reference_data(show_error=True)

    def _on_pose_reference_offset_changed(self, value):
        if abs(self.dspin_reference_time_offset.value() - value) > 1e-12:
            self.dspin_reference_time_offset.setValue(value)

    def _on_pose_reference_curve_toggle(self, *_args):
        self._save_traj_settings()
        if self.plot_canvas is not None and self._last_pose_plot_kind == "position":
            self.plot_position()

    def _on_reference_point_times_changed(self):
        self.lbl_pose_reference_status.setStyleSheet("color:#2e7d32;font-size:9px;")
        self.lbl_pose_reference_status.setText(
            f"已加载 {self.reference_time_model.rowCount()} 点；逐点时间微调已生效")
        self._schedule_time_refresh()
        if self.plot_canvas is not None and self._last_pose_plot_kind == "position":
            self.plot_position()

    def _on_reference_time_validation_error(self, message):
        self.lbl_pose_reference_status.setStyleSheet("color:#c62828;font-size:9px;")
        self.lbl_pose_reference_status.setText(message)

    def _reset_selected_reference_times(self):
        rows = [index.row() for index in self.table_reference_times.selectionModel().selectedRows()]
        self.reference_time_model.reset_rows(rows)

    def _reset_all_reference_times(self):
        self.reference_time_model.reset_all()

    def _on_reference_time_offset_changed(self, *_args):
        value = self.dspin_reference_time_offset.value()
        self.dspin_pose_reference_time_offset.blockSignals(True)
        self.dspin_pose_reference_time_offset.setValue(value)
        self.dspin_pose_reference_time_offset.blockSignals(False)
        self.reference_time_model.set_global_offset(value)
        self._save_traj_settings()
        self._schedule_time_refresh()
        if self.plot_canvas is not None and self._last_pose_plot_kind == "position":
            self.plot_position()

    def _schedule_time_refresh(self):
        if hasattr(self, '_time_refresh_timer'):
            self._time_refresh_timer.start()

    def _get_bag_start_time(self):
        if not self.parser:
            return 0.0
        starts = [info.start_time for info in self.parser.topics_info.values()
                  if info.message_count > 0 and np.isfinite(info.start_time)]
        return float(min(starts)) if starts else 0.0

    def _update_reference_time_model(self, pose_data=None, clear=False):
        data = None if clear else (
            pose_data if pose_data is not None else self._get_reference_pose_data())
        source = self.combo_reference_source.currentData() or "topic"
        identity = (source, self.reference_xml_path if source == "xml"
                    else self.combo_reference_topic.currentData())
        previous_offsets = None
        if identity == self._reference_model_identity:
            previous_offsets = self.reference_time_model.offsets
        self._reference_model_identity = identity if data is not None else None
        self.reference_time_model.set_reference(
            data, self._get_bag_start_time(), source == "xml", previous_offsets)
        self.reference_time_model.set_global_offset(
            self.dspin_reference_time_offset.value())
        if data is None:
            self.lbl_pose_reference_status.setText("尚未读取参考轨迹")
            self.lbl_pose_reference_status.setStyleSheet("color:#666;font-size:9px;")
        else:
            self.lbl_pose_reference_status.setText(
                f"已读取 {len(data.x)} 点；可编辑“微调(s)”列")
            self.lbl_pose_reference_status.setStyleSheet("color:#2e7d32;font-size:9px;")

    def _load_reference_data(self, show_error=False):
        """Load the selected reference source and clear stale data on error."""
        self._reference_xml_data = None
        source = self.combo_reference_source.currentData() or "topic"
        if source == "xml":
            path = self.reference_xml_path or self.edit_reference_xml.text().strip()
            if not path:
                self.lbl_reference_status.setText("未选择XML文件")
                self._expected_traj_xy = None
                self._update_reference_time_model(clear=True)
                self._schedule_time_refresh()
                return
            try:
                self._reference_xml_data = load_reference_trajectory_xml(path)
            except TrajectoryXmlError as exc:
                self.lbl_reference_status.setText(f"加载失败: {exc}")
                self.lbl_reference_status.setStyleSheet("color:#c62828;font-size:9px;")
                if show_error:
                    QMessageBox.critical(self, "参考轨迹XML无效", str(exc), QMessageBox.Ok)
                self._expected_traj_xy = None
                self._update_reference_time_model(clear=True)
                self._schedule_time_refresh()
                return
            self.lbl_reference_status.setStyleSheet("color:#2e7d32;font-size:9px;")
            self.lbl_reference_status.setText(
                f"已加载XML参考轨迹: {len(self._reference_xml_data.x)} 点（继承实际轨迹参考系）")
        else:
            topic = self.combo_reference_topic.currentData()
            if not topic or not self.parser:
                self.lbl_reference_status.setText("未选择参考轨迹话题")
                self._expected_traj_xy = None
                self._update_reference_time_model(clear=True)
                self._schedule_time_refresh()
                return
            try:
                data = self.current_pose_data.get(topic)
                if data is None:
                    data = self.parser.extract_pose_data(topic)
                    if data is not None:
                        self.current_pose_data[topic] = data
                if data is None or len(data.x) == 0:
                    raise ValueError("话题中没有可解析的位姿点")
                self.lbl_reference_status.setStyleSheet("color:#2e7d32;font-size:9px;")
                self.lbl_reference_status.setText(f"已加载话题参考轨迹: {len(data.x)} 点")
            except Exception as exc:
                self.lbl_reference_status.setStyleSheet("color:#c62828;font-size:9px;")
                self.lbl_reference_status.setText(f"加载失败: {exc}")
                self._expected_traj_xy = None
                self._update_reference_time_model(clear=True)
                self._schedule_time_refresh()
                return
        self._update_reference_time_model(
            self._reference_xml_data if source == "xml" else data)
        self._schedule_time_refresh()

    def _get_local_traj_topic(self):
        if hasattr(self, 'combo_local_traj_topic'):
            topic = self.combo_local_traj_topic.currentData()
            if topic:
                return topic
        if self.parser and '/robot1/robot/ground_truth' in self.parser.get_topic_names():
            return '/robot1/robot/ground_truth'
        if self.parser:
            return next((name for name, info in self.parser.topics_info.items()
                         if self.parser.store.manifest['topics'][name].get('schema') == 'pose'), None)
        return None

    def _get_local_pc_topic(self):
        if hasattr(self, 'combo_local_pc_topic'):
            topic = self.combo_local_pc_topic.currentData()
            if topic:
                return topic
        topic = getattr(self, '_pc2_topic', None)
        if self.parser and topic in self.parser.topics_info:
            return topic
        if self.parser:
            return next((name for name, info in self.parser.topics_info.items()
                         if 'PointCloud2' in info.msg_type), None)
        return None

    def _get_topic_frame(self, topic):
        if not self.parser or not topic:
            return ''
        info = self.parser.topics_info.get(topic)
        if not info:
            return ''
        entry = self.parser.store.manifest['topics'].get(topic, {})
        transform = entry.get('transform') or {}
        if transform.get('target_frame'):
            return str(transform['target_frame'])
        return info.frame_ids[0] if info.frame_ids else ''

    def _on_local_traj_topic_changed(self):
        self._update_time_range()
        self._on_local_alignment_changed()

    def _on_local_pc_topic_changed(self):
        topic = self.combo_local_pc_topic.currentData()
        if topic:
            self._pc2_topic = topic
        self._on_local_alignment_changed()

    def _on_local_alignment_changed(self, *_args):
        if not hasattr(self, 'chk_local_flip_x'):
            return
        self.coord_transformer = CoordinateTransformer(
            flip_x=self.chk_local_flip_x.isChecked(),
            flip_y=self.chk_local_flip_y.isChecked(),
            offset_x=self.dspin_local_offset_x.value(),
            offset_y=self.dspin_local_offset_y.value(),
            rotation_deg=self.dspin_local_yaw.value())
        if self.parser:
            traj_topic = self._get_local_traj_topic()
            pc_topic = self._get_local_pc_topic()
            source = self._get_topic_frame(traj_topic) or '(未知)'
            target = self._get_topic_frame(pc_topic) or '(未知)'
            self.lbl_local_frame_alignment.setText(
                f"轨迹 {source} → 点云 {target}\n"
                f"当前: {'翻X ' if self.chk_local_flip_x.isChecked() else ''}"
                f"{'翻Y ' if self.chk_local_flip_y.isChecked() else ''}"
                f"Yaw {self.dspin_local_yaw.value():.2f}° "
                f"Offset ({self.dspin_local_offset_x.value():.2f}, "
                f"{self.dspin_local_offset_y.value():.2f})")
            self.lbl_local_alignment_status.setText(
                "对齐参数已更新；重新生成局部地图或刷新轨迹显示即可生效")
        self._schedule_time_refresh()

    def _sync_rule_source(self):
        if not self.parser:
            return
        topic = self.combo_rule_topic.currentText()
        info = self.parser.topics_info.get(topic)
        if info and info.frame_ids:
            self.combo_rule_source.setCurrentText(info.frame_ids[0])

    def add_transform_rule(self):
        topic = self.combo_rule_topic.currentText().strip()
        source = self.combo_rule_source.currentText().strip()
        target = self.combo_target_frame.currentText().strip()
        if not topic or not source or not target:
            QMessageBox.warning(self, "规则不完整", "请选择话题并填写源、目标坐标系。", QMessageBox.Ok)
            return
        existing = None
        for row in range(self.table_rules.rowCount()):
            if self.table_rules.item(row, 1).text() == topic:
                existing = row
                break
        row = existing if existing is not None else self.table_rules.rowCount()
        if existing is None:
            self.table_rules.insertRow(row)
        enabled = QTableWidgetItem("是")
        enabled.setFlags(enabled.flags() | Qt.ItemIsUserCheckable)
        enabled.setCheckState(Qt.Checked)
        self.table_rules.setItem(row, 0, enabled)
        values = [topic, source, target] + [f"{spin.value():.6g}" for spin in self.rule_spins] + [
            self.combo_rule_mode.currentData()]
        for column, value in enumerate(values, start=1):
            self.table_rules.setItem(row, column, QTableWidgetItem(value))

    def remove_transform_rule(self):
        rows = sorted({index.row() for index in self.table_rules.selectedIndexes()}, reverse=True)
        for row in rows:
            self.table_rules.removeRow(row)

    def _manual_rules(self):
        rules = []
        for row in range(self.table_rules.rowCount()):
            try:
                values = [self.table_rules.item(row, column).text() for column in range(1, 11)]
                rules.append(ManualTransformRule(
                    topic=values[0], source_frame=values[1], target_frame=values[2],
                    tx=float(values[3]), ty=float(values[4]), tz=float(values[5]),
                    roll=float(values[6]), pitch=float(values[7]), yaw=float(values[8]),
                    mode=values[9],
                    enabled=self.table_rules.item(row, 0).checkState() == Qt.Checked,
                ))
            except (AttributeError, ValueError) as exc:
                raise ValueError(f"第 {row + 1} 条手动规则无效: {exc}")
        return rules

    def validate_transform_setup(self):
        if not self.parser:
            QMessageBox.warning(self, "无数据", "请先加载Bag文件。", QMessageBox.Ok)
            return
        topics = self._selected_pointcloud_topics()
        target = self.combo_target_frame.currentText().strip()
        if not topics or not target:
            QMessageBox.warning(self, "配置不完整", "请选择点云话题和目标坐标系。", QMessageBox.Ok)
            return
        try:
            graph = TransformGraph.from_store(self.parser.store)
            rules = {rule.topic: rule for rule in self._manual_rules() if rule.enabled}
            checked = 0
            for topic in topics:
                rule = rules.get(topic)
                for chunk in self.parser.iter_topic_chunks(
                    topic, chunk_size=50000, usecols=["header_timestamp", "frame_id"]):
                    for timestamp, source in chunk.drop_duplicates().itertuples(index=False):
                        if rule and rule.mode == "override":
                            if source != rule.source_frame or target != rule.target_frame:
                                raise ValueError(f"{topic}: 手动覆盖规则与CSV坐标系不匹配")
                        else:
                            graph.resolve(str(source), target, float(timestamp))
                        checked += 1
            self.text_transform_diag.setPlainText(
                f"验证通过：{len(topics)} 个话题，{checked} 个时间/坐标系组合均可转换到 {target}。")
        except Exception as exc:
            self.text_transform_diag.setPlainText(f"验证失败：{exc}")
            QMessageBox.critical(self, "坐标关系错误", str(exc), QMessageBox.Ok)

    def run_pointcloud_transform(self):
        if not self.parser:
            return
        topics = self._selected_pointcloud_topics()
        target = self.combo_target_frame.currentText().strip()
        if not topics or not target:
            QMessageBox.warning(self, "配置不完整", "请选择点云话题和目标坐标系。", QMessageBox.Ok)
            return
        try:
            rules = self._manual_rules()
        except ValueError as exc:
            QMessageBox.critical(self, "规则错误", str(exc), QMessageBox.Ok)
            return
        self._transform_thread = PointCloudTransformThread(self.parser, topics, target, rules)
        self._transform_thread.progress_update.connect(self._on_transform_progress)
        self._transform_thread.transform_finished.connect(self._on_transform_finished)
        self._transform_thread.error_occurred.connect(self._on_transform_error)
        self.btn_run_transform.setEnabled(False)
        self.btn_cancel_transform.setEnabled(True)
        self.transform_progress.setVisible(True)
        self.transform_progress.setRange(0, len(topics))
        self._transform_thread.start()

    def _on_transform_progress(self, message, current, total):
        self.transform_progress.setRange(0, max(1, total))
        self.transform_progress.setValue(current)
        self.text_transform_diag.setPlainText(message)
        self.statusBar().showMessage(message)

    def _on_transform_finished(self, outputs):
        self.btn_run_transform.setEnabled(True)
        self.btn_cancel_transform.setEnabled(False)
        self.transform_progress.setVisible(False)
        self.combo_map_variant.setCurrentIndex(0)
        self.text_transform_diag.setPlainText("转换完成：\n" + "\n".join(outputs))
        for row in range(self.topic_table.rowCount()):
            topic = self.topic_table.item(row, 0).data(Qt.UserRole)
            if self.parser.store.manifest["topics"][topic].get("transformed_csv"):
                self.topic_table.setItem(row, 5, QTableWidgetItem("就绪"))
        QMessageBox.information(self, "转换完成", f"已生成 {len(outputs)} 个转换CSV。", QMessageBox.Ok)

    def _on_transform_error(self, message):
        self.btn_run_transform.setEnabled(True)
        self.btn_cancel_transform.setEnabled(False)
        self.transform_progress.setVisible(False)
        self.text_transform_diag.setPlainText("转换失败：" + message)
        QMessageBox.critical(self, "转换失败", message, QMessageBox.Ok)

    def cancel_pointcloud_transform(self):
        if self._transform_thread and self._transform_thread.isRunning():
            self._transform_thread.requestInterruption()
            self.text_transform_diag.setPlainText("正在取消转换...")

    # ==================== Data Clearing ====================

    def _clear_canvas(self, tab_lay, canvas_attr, toolbar_attr, placeholder):
        canvas = getattr(self, canvas_attr, None)
        toolbar = getattr(self, toolbar_attr, None)
        if canvas is not None:
            tab_lay.removeWidget(canvas); canvas.deleteLater()
            setattr(self, canvas_attr, None)
        if toolbar is not None:
            tab_lay.removeWidget(toolbar); toolbar.deleteLater()
            setattr(self, toolbar_attr, None)
        if placeholder.parent() is None:
            tab_lay.addWidget(placeholder)
        placeholder.show()

    def clear_all_curves(self):
        self.visualizer.clear_all_data()
        self.current_pose_data.clear()
        self.filtered_pose_data.clear()
        self.filter_processor.filter_history.clear()
        self.filter_processor.last_config = None
        self._clear_canvas(self.plot_tab_lay, 'plot_canvas', '_plot_toolbar', self.lbl_plot_ph)
        self._clear_canvas(self.tab_3d_lay, 'canvas_3d', '_toolbar_3d', self.lbl_3d_ph)
        self._clear_canvas(self.tab_oct_lay, 'canvas_octree', '_toolbar_octree', self.lbl_oct_ph)
        self._clear_canvas(self.tab_ogm_lay, 'canvas_ogm', '_toolbar_ogm', self.lbl_ogm_ph)
        self.lbl_ogm_ph.setText("在\"建图处理\"中配置参数\n点击\"🌍 生成全局/局部占据网格图\"")
        self.text_filter.clear()
        self.statusBar().showMessage("所有曲线和数据已清除")
        QMessageBox.information(self, "清除完成", "所有位姿数据和图表已清除。", QMessageBox.Ok)

    def clear_mapping_data(self):
        self.octree_map = None
        self.octree_visualizer = None
        self.global_ogm = None
        self.local_ogm = None
        self._drone_altitude = None
        self._actual_traj_xy = None
        self._expected_traj_xy = None
        self._actual_traj_xyz = None
        self._reference_traj_xyz = None
        self._reference_current_xyz = None
        self._clear_canvas(self.tab_oct_lay, 'canvas_octree', '_toolbar_octree', self.lbl_oct_ph)
        self._clear_canvas(self.tab_ogm_lay, 'canvas_ogm', '_toolbar_ogm', self.lbl_ogm_ph)
        self.lbl_gt_pos.setText("未获取")
        self.lbl_gt_alt.setText("未获取")
        if hasattr(self, '_pc2_points'):
            del self._pc2_points
        if hasattr(self, '_pc2_topic'):
            del self._pc2_topic
        self.statusBar().showMessage("建图数据已清除")
        QMessageBox.information(self, "清除完成", "所有建图数据和可视化已清除。", QMessageBox.Ok)

    # ==================== File Operations ====================

    def open_bag_file(self):
        fp, _ = QFileDialog.getOpenFileName(self, "选择ROS Bag文件", "", "Bag文件 (*.bag);;所有文件 (*)")
        if fp:
            self.load_bag(fp)

    def load_bag(self, path):
        self.current_pose_data.clear()
        self.filtered_pose_data.clear()
        self.visualizer.clear_all_data()
        self._clear_canvas(self.plot_tab_lay, 'plot_canvas', '_plot_toolbar', self.lbl_plot_ph)
        self._clear_canvas(self.tab_3d_lay, 'canvas_3d', '_toolbar_3d', self.lbl_3d_ph)
        self._clear_canvas(self.tab_oct_lay, 'canvas_octree', '_toolbar_octree', self.lbl_oct_ph)
        self._clear_canvas(self.tab_ogm_lay, 'canvas_ogm', '_toolbar_ogm', self.lbl_ogm_ph)
        self.text_filter.clear()
        self.text_info.clear()
        self.octree_map = None; self.octree_visualizer = None
        self.global_ogm = None; self.local_ogm = None; self._drone_altitude = None
        self._actual_traj_xy = None; self._expected_traj_xy = None
        self._actual_traj_xyz = None; self._reference_traj_xyz = None
        self._reference_current_xyz = None
        self._reference_xml_data = None
        self._reference_model_identity = None
        self.reference_time_model.set_reference(None, 0.0, False)
        self.lbl_file.setText(f"正在加载:\n{path}")
        self.progress_bar.setVisible(True); self.progress_bar.setRange(0, 0)
        self._thread = BagLoadingThread(
            path, cache_dir=self.custom_cache_dir or None,
            force_rebuild=self.action_force_cache.isChecked())
        self._thread.loading_finished.connect(self._on_loaded)
        self._thread.error_occurred.connect(self._on_error)
        self._thread.progress_update.connect(self._on_worker_progress)
        self._thread.start()

    def _on_loaded(self, parser):
        self.parser = parser
        self.progress_bar.setVisible(False)
        self.lbl_file.setText(f"已加载:\n{parser.bag_file_path}")
        self.statusBar().showMessage(f"加载完成 - {len(parser.topics_info)} 个话题")
        self.topic_table.setRowCount(0)
        for row, (name, info) in enumerate(sorted(parser.topics_info.items())):
            self.topic_table.insertRow(row)
            transformed = bool(parser.store.manifest["topics"][name].get("transformed_csv"))
            values = [
                name, info.msg_type, str(info.message_count),
                ", ".join(info.frame_ids) or "-", info.cache_state,
                "就绪" if transformed else "-",
            ]
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                item.setData(Qt.UserRole, name)
                self.topic_table.setItem(row, column, item)
        self._set_topic_selection_hints()
        self._populate_pipe_combos()
        self.text_info.setText(parser.get_statistics_report())
        self._update_time_range()
        self._refresh_coordinate_data()
        self._refresh_local_map_topics()
        self.action_force_cache.setChecked(False)
        QMessageBox.information(self, "加载成功",
            f"发现 {len(parser.topics_info)} 个话题\n"
            f"CSV缓存: {'已复用' if parser.cache_reused else '已生成'}\n"
            f"{parser.cache_dir}", QMessageBox.Ok)

    def _on_error(self, msg):
        self.progress_bar.setVisible(False)
        self.lbl_file.setText("加载失败")
        QMessageBox.critical(self, "加载错误", msg, QMessageBox.Ok)

    def _set_topic_selection_hints(self):
        for layout, text in (
            (self.pose_btn_layout, "在“加载数据”话题表中双击位姿话题"),
            (self.map_btn_layout, "在“加载数据”话题表中双击点云话题"),
        ):
            while layout.count():
                item = layout.takeAt(0)
                if item.widget():
                    item.widget().deleteLater()
            label = QLabel(text)
            label.setWordWrap(True)
            label.setAlignment(Qt.AlignCenter)
            label.setStyleSheet("color:#666;padding:8px")
            layout.addWidget(label)

    def _filter_topic_table(self, text):
        query = text.strip().lower()
        for row in range(self.topic_table.rowCount()):
            values = [self.topic_table.item(row, col).text().lower()
                      for col in range(self.topic_table.columnCount())
                      if self.topic_table.item(row, col)]
            self.topic_table.setRowHidden(row, bool(query and not any(query in value for value in values)))

    def _activate_topic_row(self, index):
        item = self.topic_table.item(index.row(), 0)
        if not item or not self.parser:
            return
        topic = item.data(Qt.UserRole)
        info = self.parser.topics_info.get(topic)
        if not info:
            return
        if "PointCloud2" in info.msg_type:
            self.select_map_topic(topic)
            self.left_tabs.setCurrentIndex(2)
        elif self.parser.store.manifest["topics"][topic].get("schema") == "pose":
            self.select_topic(topic)
            self.left_tabs.setCurrentIndex(1)
        else:
            self.text_info.setText(
                f"话题: {topic}\n类型: {info.msg_type}\nCSV: {info.csv_path}\n"
                f"消息数: {info.message_count}\nCSV行数: {info.csv_row_count}")
            self.tab_widget.setCurrentIndex(0)

    # ==================== Topic Selection ====================

    def select_topic(self, name):
        if not self.parser:
            return
        try:
            pd = self.parser.extract_pose_data(name)
            if pd and len(pd.timestamp) > 0:
                self.current_pose_data[name] = pd
                self.visualizer.add_pose_data(name, pd, 'raw')
                if name in self.filtered_pose_data:
                    del self.filtered_pose_data[name]
                info = self.parser.topics_info[name]
                is_twist = 'Twist' in info.msg_type
                if is_twist:
                    txt = (f"话题: {name}\n{'='*40}\n\n消息类型: {info.msg_type} (速度数据)\n"
                           f"数据点数: {len(pd.timestamp)}\n"
                           f"线速度 Vx: [{pd.x.min():.4f}, {pd.x.max():.4f}] m/s\n"
                           f"角速度 Wz: [{pd.yaw.min():.4f}, {pd.yaw.max():.4f}] rad/s")
                else:
                    txt = (f"话题: {name}\n{'='*40}\n\n数据点数: {len(pd.timestamp)}\n"
                           f"X: [{pd.x.min():.4f}, {pd.x.max():.4f}] m\n"
                           f"Yaw: [{np.degrees(pd.yaw).min():.2f}, {np.degrees(pd.yaw).max():.2f}] deg")
                self.text_info.setText(txt)
                self.statusBar().showMessage(f"已提取 '{name}' ({len(pd.timestamp)} 点)")
                QMessageBox.information(self, "提取成功",
                    f"从 '{name}' 提取了 {len(pd.timestamp)} 个数据点。", QMessageBox.Ok)
            else:
                QMessageBox.warning(self, "提取失败", f"无法从 '{name}' 提取数据。", QMessageBox.Ok)
        except Exception as e:
            QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    # ==================== Filter ====================

    def _get_filter_config(self) -> FilterConfig:
        tmap = {0:'moving_average',1:'weighted_moving_average',2:'exponential_moving_average',
                3:'median',4:'kalman',5:'lowpass_butterworth',6:'savitzky_golay'}
        return FilterConfig(
            filter_type=tmap[self.combo_filter.currentIndex()],
            window_size=self.spin_win.value(), alpha=self.dspin_alpha.value(),
            cutoff_freq=self.dspin_cutoff.value(),
            process_noise=self.dspin_q.value(), measurement_noise=self.dspin_r.value())

    def apply_filter(self):
        if not self.current_pose_data:
            QMessageBox.warning(self, "提示", "请先提取位姿数据！", QMessageBox.Ok); return
        config = self._get_filter_config()
        name = self.combo_filter.currentText()
        try:
            for tn, pd in self.current_pose_data.items():
                fp = self.filter_processor.apply_filter_to_pose_data(pd, config)
                self.filtered_pose_data[tn] = fp
                self.visualizer.add_pose_data(tn, fp, 'filtered')
            self.text_filter.setText(f"滤波器: {name}\n已应用到所有话题。")
            self._show_filter_chart()
            self.tab_widget.setCurrentIndex(6)
            QMessageBox.information(self, "滤波完成", f"已应用 {name} 滤波器。", QMessageBox.Ok)
        except Exception as e:
            QMessageBox.critical(self, "滤波错误", str(e), QMessageBox.Ok)

    def _show_filter_chart(self):
        if not self.current_pose_data or not self.filtered_pose_data:
            return
        if self.filter_canvas is not None:
            self.filter_chart_lay.removeWidget(self.filter_canvas); self.filter_canvas.deleteLater()
        if hasattr(self, '_filter_tb') and self._filter_tb is not None:
            self.filter_chart_lay.removeWidget(self._filter_tb); self._filter_tb.deleteLater()
        self.lbl_filt_ph.hide()
        topics = list(self.filtered_pose_data.keys())
        n = len(topics)
        fig = Figure(figsize=(12, 4*n), dpi=100)
        for ti, tn in enumerate(topics):
            r = self.current_pose_data.get(tn); f = self.filtered_pose_data.get(tn)
            if r is None or f is None: continue
            for fi, fld in enumerate(['x','y','z']):
                ax = fig.add_subplot(n, 3, ti*3+fi+1)
                rv = getattr(r, fld, np.array([])); fv = getattr(f, fld, np.array([]))
                if len(rv) > 0 and len(fv) > 0:
                    t = r.timestamp - r.timestamp[0]
                    ml = min(len(rv), len(fv), len(t))
                    ax.plot(t[:ml], rv[:ml], 'b-', label='原始', lw=1, alpha=0.7)
                    ax.plot(t[:ml], fv[:ml], 'r--', label='滤波', lw=1, alpha=0.7)
                    ax.set_title(f'{tn} - {fld.upper()}', fontsize=9)
                    ax.grid(True, ls='--', alpha=0.5); ax.legend(fontsize=7)
        fig.tight_layout()
        self.filter_canvas = FigureCanvas(fig); self.filter_canvas.setMinimumHeight(300)
        self._filter_tb = NavigationToolbar(self.filter_canvas, self); self._filter_tb.setMaximumHeight(35)
        self.filter_chart_lay.addWidget(self._filter_tb); self.filter_chart_lay.addWidget(self.filter_canvas)

    # ==================== Plot Operations ====================

    def _no_data(self):
        QMessageBox.warning(self, "无数据", "请先加载bag文件并提取数据！", QMessageBox.Ok)

    def _show_fig(self, fig, title):
        self._clear_canvas(self.plot_tab_lay, 'plot_canvas', '_plot_toolbar', self.lbl_plot_ph)
        self.lbl_plot_ph.hide()
        c = FigureCanvas(fig); c.setMinimumHeight(400)
        tb = NavigationToolbar(c, self); tb.setMaximumHeight(35)
        self.plot_tab_lay.insertWidget(0, tb); self.plot_tab_lay.insertWidget(1, c)
        self.plot_canvas = c; self._plot_toolbar = tb
        self.tab_widget.setCurrentIndex(2)
        self.statusBar().showMessage(f"图表已生成: {title}")

    def _get_display_mode(self):
        idx = self.combo_display_mode.currentIndex()
        return {0: 'filtered', 1: 'raw', 2: 'both'}.get(idx, 'both')

    def plot_position(self):
        if not self.current_pose_data: self._no_data(); return
        self._last_pose_plot_kind = "position"
        mode = self._get_display_mode()
        try:
            show_f = mode in ('filtered', 'both')
            show_r = mode in ('raw', 'both')
            fig = self.visualizer.plot_position_time(show_filtered=show_f)
            if not show_r and mode == 'filtered':
                for ax in fig.get_axes():
                    lines = [l for l in ax.get_lines() if l.get_linestyle() == '-']
                    for l in lines:
                        l.set_visible(False)
            self._draw_pipe_on_position(fig)
            self._draw_reference_on_position(fig)
            self._show_fig(fig, "位置曲线")
        except Exception as e: QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    def _draw_reference_on_position(self, fig):
        if not self.chk_pose_show_reference_curve.isChecked():
            return
        reference = self._get_adjusted_reference_pose_data()
        if reference is None or len(reference.x) == 0:
            return
        actual_topic = self._get_local_traj_topic()
        actual = self.current_pose_data.get(actual_topic)
        if actual is None or len(actual.timestamp) == 0:
            actual = next((data for data in self.current_pose_data.values()
                           if len(data.timestamp) > 0), None)
        if actual is None:
            return
        axes = fig.get_axes()
        if len(axes) < 3:
            return
        global_offset = self.dspin_reference_time_offset.value()
        display_time = (np.asarray(reference.timestamp, dtype=float) -
                        float(actual.timestamp[0]) - global_offset)
        source_label = ("XML参考轨迹" if
                        (self.combo_reference_source.currentData() or "topic") == "xml"
                        else "话题参考轨迹")
        values = (reference.x, reference.y, reference.z)
        xml_source = (self.combo_reference_source.currentData() or "topic") == "xml"
        for index, (ax, coordinates) in enumerate(zip(axes[:3], values)):
            ax.plot(display_time, coordinates, color='red', linestyle='--',
                    linewidth=1.8, alpha=0.9,
                    label=source_label if index == 0 else '参考轨迹')
            if xml_source:
                ax.scatter(display_time, coordinates, color='red', marker='o', s=18,
                           alpha=0.85, zorder=15,
                           label='XML指定点' if index == 0 else None)
        query_time = self.spin_time_point.value() + global_offset
        current = interpolate_pose_position(reference, query_time)
        if current is not None:
            marker_time = self.spin_time_point.value() - float(actual.timestamp[0])
            for index, (ax, coordinate) in enumerate(zip(axes[:3], current)):
                ax.scatter(marker_time, coordinate, color='red', marker='D', s=45,
                           edgecolors='black', linewidths=0.8, zorder=20,
                           label='参考当前位置' if index == 0 else None)
        for ax in axes[:3]:
            handles, _ = ax.get_legend_handles_labels()
            if handles:
                ax.legend(loc='upper right', fontsize=8)
        fig.tight_layout()

    def _draw_pipe_on_position(self, fig):
        """在位置曲线图中叠加管道范围
        
        在X/Y/Z三个子图上分别绘制管道上界和下界之间的填充区域，
        使用与3D管道相同的颜色、透明度和线宽参数。
        """
        if self._pipe_upper_data is None and self._pipe_lower_data is None:
            return
        
        alpha = self.dspin_pipe_alpha.value()
        lw = self.spin_pipe_lw.value()
        axes = fig.get_axes()
        if len(axes) < 3:
            return
        
        upper = self._pipe_upper_data
        lower = self._pipe_lower_data
        
        if upper is not None and lower is not None:
            n = min(len(upper.x), len(lower.x))
            if n < 2:
                return
            ut = upper.timestamp[:n] - upper.timestamp[0]
            lt = lower.timestamp[:n] - lower.timestamp[0]
            
            for ax_idx, (u_attr, l_attr) in enumerate([
                (upper.x, lower.x), (upper.y, lower.y), (upper.z, lower.z)
            ]):
                u_data = u_attr[:n]
                l_data = l_attr[:n]
                ax = axes[ax_idx]
                
                ax.fill_between(ut, l_data, u_data, alpha=alpha * 0.3,
                               color='cyan', label='管道范围' if ax_idx == 0 else '',
                               zorder=5)
                ax.plot(ut, u_data, color='teal', ls='-.', lw=lw, alpha=alpha,
                       label='管道上界' if ax_idx == 0 else '', zorder=10)
                ax.plot(lt, l_data, color='purple', ls='-.', lw=lw, alpha=alpha,
                       label='管道下界' if ax_idx == 0 else '', zorder=10)
                ax.legend(loc='upper right', fontsize=8)
        
        elif upper is not None and len(upper.x) > 1:
            ut = upper.timestamp - upper.timestamp[0]
            for ax_idx, u_data in enumerate([upper.x, upper.y, upper.z]):
                ax = axes[ax_idx]
                ax.plot(ut, u_data, color='teal', ls='-.', lw=lw, alpha=alpha,
                       label='管道上界' if ax_idx == 0 else '', zorder=10)
                ax.legend(loc='upper right', fontsize=8)
        
        elif lower is not None and len(lower.x) > 1:
            lt = lower.timestamp - lower.timestamp[0]
            for ax_idx, l_data in enumerate([lower.x, lower.y, lower.z]):
                ax = axes[ax_idx]
                ax.plot(lt, l_data, color='purple', ls='-.', lw=lw, alpha=alpha,
                       label='管道下界' if ax_idx == 0 else '', zorder=10)
                ax.legend(loc='upper right', fontsize=8)

    def plot_orientation(self):
        if not self.current_pose_data: self._no_data(); return
        self._last_pose_plot_kind = "orientation"
        mode = self._get_display_mode()
        try:
            show_f = mode in ('filtered', 'both')
            fig = self.visualizer.plot_orientation_time(show_filtered=show_f)
            if mode == 'filtered':
                for ax in fig.get_axes():
                    for l in ax.get_lines():
                        if l.get_linestyle() == '-':
                            l.set_visible(False)
            self._show_fig(fig, "姿态曲线")
        except Exception as e: QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    def _comparison_excluded_topics(self):
        excluded = {self._get_local_traj_topic()}
        if (self.combo_reference_source.currentData() or "topic") == "topic":
            excluded.add(self.combo_reference_topic.currentData())
        return excluded

    def _comparison_base_topics(self):
        excluded = self._comparison_excluded_topics()
        return [topic for topic in self.visualizer.pose_data_dict
                if topic not in excluded]

    def _filtered_actual_xyz(self):
        topic = self._get_local_traj_topic()
        data = self.filtered_pose_data.get(topic)
        if data is None or len(data.x) == 0:
            return None
        mask = np.asarray(data.timestamp) <= self.spin_time_point.value()
        if not np.any(mask):
            return None
        raw = np.column_stack([data.x[mask], data.y[mask], data.z[mask]])
        return self.coord_transformer.transform_trajectory(raw)

    def _draw_trajectory_comparison_2d(self, fig, mode):
        self._extract_trajectory_data()
        axes = fig.get_axes()
        if not axes:
            return
        ax = axes[0]
        show_all = self.chk_traj_all.isChecked()
        if (show_all and self.chk_traj_actual.isChecked() and
                self._actual_traj_xyz is not None):
            if mode in ('raw', 'both'):
                ax.plot(self._actual_traj_xyz[:, 0], self._actual_traj_xyz[:, 1],
                        'b-', linewidth=2.0, label='实际轨迹', zorder=20)
            if mode in ('filtered', 'both'):
                filtered = self._filtered_actual_xyz()
                if filtered is not None:
                    ax.plot(filtered[:, 0], filtered[:, 1], color='#1976D2',
                            linestyle=':', linewidth=1.5,
                            label='实际轨迹（滤波）', zorder=19)
        if (self.chk_show_current_position.isChecked() and
                self._actual_traj_xyz is not None):
            point = self._actual_traj_xyz[-1]
            ax.scatter(point[0], point[1], marker='^', s=85, color='blue',
                       edgecolors='black', linewidths=1.2,
                       label='无人机当前位置', zorder=24)
        if (show_all and self.chk_traj_expected.isChecked() and
                self._reference_traj_xyz is not None):
            ax.plot(self._reference_traj_xyz[:, 0], self._reference_traj_xyz[:, 1],
                    'r--', linewidth=2.0, label='参考轨迹', zorder=20)
            if self._reference_current_xyz is not None:
                point = self._reference_current_xyz
                ax.scatter(point[0], point[1], marker='D', s=75, color='red',
                           edgecolors='black', linewidths=1.2,
                           label='参考当前位置', zorder=25)
        ax.relim()
        ax.autoscale_view()
        ax.set_aspect('equal', adjustable='box')
        handles, _ = ax.get_legend_handles_labels()
        if handles:
            ax.legend(loc='best', fontsize=9)
        fig.tight_layout()

    def _draw_trajectory_comparison_3d(self, ax, mode):
        self._extract_trajectory_data()
        show_all = self.chk_traj_all.isChecked()
        if (show_all and self.chk_traj_actual.isChecked() and
                self._actual_traj_xyz is not None):
            if mode in ('raw', 'both'):
                ax.plot(*self._actual_traj_xyz.T, color='blue', linestyle='-',
                        linewidth=2.0, label='实际轨迹', zorder=20)
            if mode in ('filtered', 'both'):
                filtered = self._filtered_actual_xyz()
                if filtered is not None:
                    ax.plot(*filtered.T, color='#1976D2', linestyle=':',
                            linewidth=1.5, label='实际轨迹（滤波）', zorder=19)
        if (self.chk_show_current_position.isChecked() and
                self._actual_traj_xyz is not None):
            point = self._actual_traj_xyz[-1]
            ax.scatter([point[0]], [point[1]], [point[2]], marker='^', s=85,
                       color='blue', edgecolors='black', linewidths=1.2,
                       label='无人机当前位置', zorder=24)
        if (show_all and self.chk_traj_expected.isChecked() and
                self._reference_traj_xyz is not None):
            ax.plot(*self._reference_traj_xyz.T, color='red', linestyle='--',
                    linewidth=2.0, label='参考轨迹', zorder=20)
            if self._reference_current_xyz is not None:
                point = self._reference_current_xyz
                ax.scatter([point[0]], [point[1]], [point[2]], marker='D', s=75,
                           color='red', edgecolors='black', linewidths=1.2,
                           label='参考当前位置', zorder=25)

    def plot_2d(self):
        if not self.current_pose_data and not self._ensure_gt_data():
            self._no_data(); return
        mode = self._get_display_mode()
        try:
            show_f = mode in ('filtered', 'both')
            fig = self.visualizer.plot_2d_trajectory(
                topics=self._comparison_base_topics(), show_filtered=show_f)
            self._draw_trajectory_comparison_2d(fig, mode)
            self._last_pose_plot_kind = "2d"
            self._show_fig(fig, "2D轨迹")
        except Exception as e: QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    def plot_3d(self):
        if not self.current_pose_data and not self._ensure_gt_data():
            self._no_data(); return
        try:
            from mpl_toolkits.mplot3d import Axes3D
            from mpl_toolkits.mplot3d.art3d import Poly3DCollection
            self._clear_canvas(self.tab_3d_lay, 'canvas_3d', '_toolbar_3d', self.lbl_3d_ph)
            self.lbl_3d_ph.hide()
            fig = Figure(figsize=(10,8), dpi=100)
            ax = fig.add_subplot(111, projection='3d')
            colors = ['b','g','r','c','m','y','k','orange','purple']
            mode = self._get_display_mode()
            excluded = self._comparison_excluded_topics()
            for i, (tn, pd) in enumerate(self.current_pose_data.items()):
                if tn in excluded:
                    continue
                c = colors[i%len(colors)]
                if len(pd.x) > 0:
                    if mode in ('raw', 'both'):
                        ax.plot(pd.x, pd.y, pd.z, color=c, ls='-', label=f'{tn}', lw=1.5, alpha=0.8)
                    if mode in ('filtered', 'both') and tn in self.filtered_pose_data:
                        fp = self.filtered_pose_data[tn]
                        if len(fp.x) > 0:
                            ax.plot(fp.x, fp.y, fp.z, color=c, ls='--', label=f'{tn}(滤波)', lw=1.5, alpha=0.8)
                    ax.scatter([pd.x[0]],[pd.y[0]],[pd.z[0]],color=c,marker='o',s=100,zorder=5,edgecolors='k')
                    ax.scatter([pd.x[-1]],[pd.y[-1]],[pd.z[-1]],color=c,marker='s',s=100,zorder=5,edgecolors='k')

            self._draw_trajectory_comparison_3d(ax, mode)
            
            if self.chk_pipe_show.isChecked() and (self._pipe_upper_data is not None or self._pipe_lower_data is not None):
                self._draw_3d_pipe(ax)
            
            ax.set_xlabel('X(m)'); ax.set_ylabel('Y(m)'); ax.set_zlabel('Z(m)')
            ax.legend(fontsize=9); ax.view_init(elev=20, azim=45); fig.tight_layout()
            cv = FigureCanvas(fig); cv.setMinimumHeight(400)
            tb = NavigationToolbar(cv, self); tb.setMaximumHeight(35)
            self.tab_3d_lay.insertWidget(0, tb); self.tab_3d_lay.insertWidget(1, cv)
            self.canvas_3d = cv; self._toolbar_3d = tb
            self.tab_widget.setCurrentIndex(3)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    def _draw_3d_pipe(self, ax):
        """在3D轨迹视图中绘制管道范围"""
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        alpha = self.dspin_pipe_alpha.value()
        lw = self.spin_pipe_lw.value()
        
        upper = self._pipe_upper_data
        lower = self._pipe_lower_data
        
        if upper is not None and lower is not None and len(upper.x) > 1 and len(lower.x) > 1:
            n = min(len(upper.x), len(lower.x))
            ux, uy, uz = upper.x[:n], upper.y[:n], upper.z[:n]
            lx, ly, lz = lower.x[:n], lower.y[:n], lower.z[:n]
            
            step = max(1, n // 100)
            for i in range(0, n - step, step):
                j = min(i + step, n - 1)
                verts = [
                    [ux[i], uy[i], uz[i]],
                    [ux[j], uy[j], uz[j]],
                    [lx[j], ly[j], lz[j]],
                    [lx[i], ly[i], lz[i]],
                ]
                poly = Poly3DCollection([verts], alpha=alpha * 0.3,
                                        facecolor='cyan', edgecolor='teal',
                                        linewidth=lw * 0.5)
                ax.add_collection3d(poly)
            
            ax.plot(ux, uy, uz, color='teal', ls='-.', lw=lw, alpha=alpha, label='管道上界')
            ax.plot(lx, ly, lz, color='purple', ls='-.', lw=lw, alpha=alpha, label='管道下界')
            
        elif upper is not None and len(upper.x) > 1:
            ax.plot(upper.x, upper.y, upper.z, color='teal', ls='-.', lw=lw,
                   alpha=alpha, label='管道上界')
        elif lower is not None and len(lower.x) > 1:
            ax.plot(lower.x, lower.y, lower.z, color='purple', ls='-.', lw=lw,
                   alpha=alpha, label='管道下界')

    def plot_dashboard(self):
        if not self.current_pose_data: self._no_data(); return
        self._last_pose_plot_kind = "dashboard"
        try: self._show_fig(self.visualizer.create_dashboard(), "仪表板")
        except Exception as e: QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    # ==================== Octree ====================

    def _get_octree_config(self):
        sm = {0:'height',1:'density',2:'depth',3:'custom'}
        qm = {0:'low',1:'medium',2:'high'}
        hmin = self.spin_hmin.value(); hmax = self.spin_hmax.value()
        if hmin <= -998: hmin = float('-inf')
        if hmax >= 998: hmax = float('inf')
        return OctreeConfig(
            voxel_size=self.spin_voxel.value(), max_depth=self.spin_maxd.value(),
            min_depth=self.spin_mind.value(), density_threshold=self.spin_dthresh.value(),
            height_min=hmin, height_max=hmax,
            color_scheme=sm.get(self.combo_cscheme.currentIndex(),'height'),
            transparency=self.dspin_transp.value(),
            show_borders=self.chk_borders.isChecked(),
            render_quality=qm.get(self.combo_rqual.currentIndex(),'medium'))

    def _get_point_cloud(self) -> Optional[np.ndarray]:
        if self.parser is not None:
            ordered = list(self.parser.topics_info.items())
            selected = self._get_local_pc_topic()
            if selected in self.parser.topics_info:
                ordered.sort(key=lambda item: item[0] != selected)
            for tn, info in ordered:
                if 'PointCloud2' in info.msg_type:
                    try:
                        variant = self._pointcloud_variant(tn)
                        pc2 = self.parser.extract_pointcloud2_data(tn, variant)
                        if pc2 is not None and len(pc2) > 0:
                            self._pc2_topic = tn
                            return pc2
                    except Exception as exc:
                        print(f"[WARN] 无法读取点云 {tn}: {exc}")
        if not self.current_pose_data: return None
        pts = []
        for tn, pd in self.current_pose_data.items():
            if len(pd.x) > 0: pts.append(np.column_stack([pd.x, pd.y, pd.z]))
        return np.concatenate(pts, axis=0) if pts else None

    def _pointcloud_variant(self, topic_name):
        mode = self.combo_map_variant.currentData()
        transformed = self.parser.store.manifest["topics"][topic_name].get("transformed_csv")
        if mode == "transformed":
            if not transformed:
                raise FileNotFoundError(f"话题 '{topic_name}' 尚未生成转换CSV")
            return "transformed"
        if mode == "auto" and transformed:
            return "transformed"
        return "raw"

    def _pointcloud_chunk_factory(self):
        if not self.parser:
            return None
        topic = self._get_local_pc_topic()
        if topic not in self.parser.topics_info or 'PointCloud2' not in self.parser.topics_info[topic].msg_type:
            topic = next((name for name, info in self.parser.topics_info.items()
                          if 'PointCloud2' in info.msg_type), None)
        if topic is None:
            return None
        variant = self._pointcloud_variant(topic)
        self._pc2_topic = topic
        return lambda: self.parser.iter_pointcloud_arrays(topic, variant, chunk_size=50000)

    def build_octree(self):
        chunk_factory = self._pointcloud_chunk_factory()
        pts = None if chunk_factory else self._get_point_cloud()
        if chunk_factory is None and (pts is None or len(pts) == 0):
            QMessageBox.warning(self, "无数据",
                "请先加载bag文件并提取数据！\n\n支持: PointCloud2话题 / 位姿话题", QMessageBox.Ok); return
        config = self._get_octree_config()
        try:
            self.octree_map = OctreeMap(config)
            if chunk_factory:
                self.octree_map.build_from_chunks(chunk_factory)
            else:
                self.octree_map.build(pts)
            self.octree_visualizer = OctreeVisualizer(self.octree_map)
            self._clear_canvas(self.tab_oct_lay, 'canvas_octree', '_toolbar_octree', self.lbl_oct_ph)
            self.lbl_oct_ph.hide()
            fig = self.octree_visualizer.visualize()
            cv = FigureCanvas(fig); cv.setMinimumHeight(400)
            tb = NavigationToolbar(cv, self); tb.setMaximumHeight(35)
            self.tab_oct_lay.insertWidget(0, tb); self.tab_oct_lay.insertWidget(1, cv)
            self.canvas_octree = cv; self._toolbar_octree = tb
            self.tab_widget.setCurrentIndex(4)
            stats = self.octree_map.get_statistics()
            QMessageBox.information(self, "构建完成",
                f"叶节点: {stats.get('total_leaves',0)}\n耗时: {stats.get('build_time',0):.3f}s", QMessageBox.Ok)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "构建错误", str(e), QMessageBox.Ok)

    def octree_2d(self):
        if not self.octree_visualizer: QMessageBox.warning(self, "提示", "请先生成八叉树地图！", QMessageBox.Ok); return
        try: self._show_fig(self.octree_visualizer.visualize_2d_projection(), "八叉树2D投影")
        except Exception as e: QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    def octree_stats(self):
        if not self.octree_visualizer: QMessageBox.warning(self, "提示", "请先生成八叉树地图！", QMessageBox.Ok); return
        try: self._show_fig(self.octree_visualizer.visualize_statistics(), "八叉树统计")
        except Exception as e: QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    # ==================== Occupancy Grid ====================

    def _get_ogm_config(self):
        hmin = self.spin_ogm_hmin.value(); hmax = self.spin_ogm_hmax.value()
        if hmin <= -998: hmin = float('-inf')
        if hmax >= 998: hmax = float('inf')
        return OccupancyGridConfig(
            resolution=self.spin_ogm_res.value(),
            height_min=hmin, height_max=hmax,
            occupancy_threshold=self.spin_ogm_occ.value(),
            local_range=self.spin_local_range.value())

    def _ensure_gt_data(self) -> bool:
        """确保ground_truth数据已加载"""
        gt_topic = self._get_local_traj_topic()
        if not gt_topic:
            return False
        if gt_topic in self.current_pose_data:
            return True
        if self.parser and gt_topic in self.parser.get_topic_names():
            try:
                pd = self.parser.extract_pose_data(gt_topic)
                if pd and len(pd.x) > 0:
                    self.current_pose_data[gt_topic] = pd
                    return True
            except Exception: pass
        return False

    def _get_gt_position(self) -> Optional[np.ndarray]:
        """获取当前时间点对应的无人机位置（地图坐标系）"""
        gt_topic = self._get_local_traj_topic()
        if not self._ensure_gt_data():
            return None
        pd = self.current_pose_data.get(gt_topic)
        if pd is None or len(pd.x) == 0:
            return None
        t_point = self.spin_time_point.value()
        idx = np.searchsorted(pd.timestamp, t_point, side='right') - 1
        idx = max(0, min(idx, len(pd.x) - 1))
        self._drone_altitude = pd.z[idx]
        self.lbl_gt_alt.setText(f"{self._drone_altitude:.2f}")
        raw = np.array([pd.x[idx], pd.y[idx]])
        return self.coord_transformer.transform_point(raw)

    def _update_time_range(self):
        """更新时间范围和滑块"""
        gt_topic = self._get_local_traj_topic()
        if not self._ensure_gt_data():
            self.lbl_time_range.setText("未加载")
            return
        pd = self.current_pose_data.get(gt_topic)
        if pd is None or len(pd.timestamp) == 0:
            self.lbl_time_range.setText("无时间数据")
            return
        t_min = float(pd.timestamp[0])
        t_max = float(pd.timestamp[-1])
        self._gt_time_range = (t_min, t_max)
        self._gt_timestamps = pd.timestamp
        duration = t_max - t_min
        self.lbl_time_range.setText(f"{t_min:.2f}s ~ {t_max:.2f}s (共{duration:.2f}s)")
        self.spin_time_point.setRange(t_min, t_max)
        self.spin_time_point.setValue(t_min)
        self.slider_time.blockSignals(True)
        self.slider_time.setRange(0, 1000)
        self.slider_time.setValue(0)
        self.slider_time.blockSignals(False)

    def _on_time_slider_changed(self, value):
        if self._gt_time_range[1] <= self._gt_time_range[0]:
            return
        t_min, t_max = self._gt_time_range
        t_point = t_min + (t_max - t_min) * (value / 1000.0)
        self.spin_time_point.blockSignals(True)
        self.spin_time_point.setValue(t_point)
        self.spin_time_point.blockSignals(False)
        self._update_position_display(t_point)
        self._schedule_time_refresh()

    def _on_time_spin_changed(self, value):
        if self._gt_time_range[1] <= self._gt_time_range[0]:
            return
        t_min, t_max = self._gt_time_range
        ratio = (value - t_min) / max(t_max - t_min, 1e-6)
        self.slider_time.blockSignals(True)
        self.slider_time.setValue(int(np.clip(ratio * 1000, 0, 1000)))
        self.slider_time.blockSignals(False)
        self._update_position_display(value)
        self._schedule_time_refresh()

    def _update_position_display(self, t_point):
        """根据时间点更新无人机位置和高度显示"""
        gt_topic = self._get_local_traj_topic()
        pd = self.current_pose_data.get(gt_topic)
        if pd is None or len(pd.x) == 0:
            return
        idx = np.searchsorted(pd.timestamp, t_point, side='right') - 1
        idx = max(0, min(idx, len(pd.x) - 1))
        self._drone_altitude = pd.z[idx]
        self.lbl_gt_alt.setText(f"{self._drone_altitude:.2f}")
        raw = np.array([pd.x[idx], pd.y[idx]])
        pos = self.coord_transformer.transform_point(raw)
        self.lbl_gt_pos.setText(f"({pos[0]:.2f}, {pos[1]:.2f})")

    def _refresh_time_dependent_views(self):
        """Refresh cached trajectory canvases after a debounced time change."""
        if not hasattr(self, 'tab_widget'):
            return
        current_tab = self.tab_widget.currentIndex()
        has_map = ((self.global_ogm is not None and self.global_ogm.grid is not None) or
                   (self.local_ogm is not None and self.local_ogm.grid is not None))
        if has_map:
            self._refresh_ogm_display()
        else:
            self._extract_trajectory_data()
        if self.plot_canvas is not None:
            if self._last_pose_plot_kind == "2d":
                self.plot_2d()
            elif self._last_pose_plot_kind == "position":
                self.plot_position()
        if self.canvas_3d is not None:
            self.plot_3d()
        self.tab_widget.setCurrentIndex(current_tab)

    def _get_reference_pose_data(self):
        if (self.combo_reference_source.currentData() or "topic") == "xml":
            return self._reference_xml_data
        topic = self.combo_reference_topic.currentData()
        if not topic:
            return None
        data = self.current_pose_data.get(topic)
        if data is None and self.parser:
            try:
                data = self.parser.extract_pose_data(topic)
                if data is not None:
                    self.current_pose_data[topic] = data
            except Exception as exc:
                print(f"[WARN] 提取参考轨迹失败: {exc}")
        return data

    def _get_adjusted_reference_pose_data(self):
        data = self._get_reference_pose_data()
        if data is None:
            return None
        identity = (
            self.combo_reference_source.currentData() or "topic",
            self.reference_xml_path if self.combo_reference_source.currentData() == "xml"
            else self.combo_reference_topic.currentData(),
        )
        if identity != self._reference_model_identity:
            self._update_reference_time_model(data)
        return self.reference_time_model.adjusted_pose_data()

    def _reference_query_time(self, actual_time, actual_data):
        return actual_time + self.dspin_reference_time_offset.value()

    def _update_reference_time_status(self, query_time, reference_data, position):
        if query_time is None or reference_data is None or len(reference_data.timestamp) == 0:
            self.lbl_reference_time_status.setText("缺少实际轨迹或参考轨迹时间数据")
            self.lbl_reference_time_status.setStyleSheet("color:#c62828;font-size:9px;")
            return
        bag_start = self._get_bag_start_time()
        timestamps = np.asarray(reference_data.timestamp, dtype=float) - bag_start
        timestamps = timestamps[np.isfinite(timestamps)]
        if len(timestamps) == 0:
            self.lbl_reference_time_status.setText("参考轨迹没有有效时间戳")
            self.lbl_reference_time_status.setStyleSheet("color:#c62828;font-size:9px;")
            return
        display_query = query_time - bag_start
        if position is None:
            self.lbl_reference_time_status.setText(
                f"参考相对时刻 {display_query:.3f}s 超出范围 "
                f"[{timestamps.min():.3f}, {timestamps.max():.3f}]s，位置标记已隐藏")
            self.lbl_reference_time_status.setStyleSheet("color:#ef6c00;font-size:9px;")
            return
        self.lbl_reference_time_status.setText(
            f"参考相对时刻 {display_query:.3f}s | 位置 "
            f"({position[0]:.3f}, {position[1]:.3f}, {position[2]:.3f})")
        self.lbl_reference_time_status.setStyleSheet("color:#2e7d32;font-size:9px;")

    def _extract_trajectory_data(self):
        """提取实际和参考轨迹数据并应用坐标转换
        
        实际轨迹：根据当前时间点截取（从起始到当前时间）
        参考轨迹：完整显示所有数据，不受时间滑块截断
        """
        gt_topic = self._get_local_traj_topic()
        t_point = self.spin_time_point.value()
        self._actual_traj_xy = None
        self._actual_traj_xyz = None
        self._expected_traj_xy = None
        self._reference_traj_xyz = None
        self._reference_current_xyz = None

        self._ensure_gt_data()
        actual_data = self.current_pose_data.get(gt_topic)
        if actual_data is not None and len(actual_data.x) > 0:
            mask = np.asarray(actual_data.timestamp) <= t_point
            if np.any(mask):
                raw = np.column_stack([
                    actual_data.x[mask], actual_data.y[mask], actual_data.z[mask]])
                self._actual_traj_xyz = self.coord_transformer.transform_trajectory(raw)
                self._actual_traj_xy = self._actual_traj_xyz[:, :2]
                print(f"[OK] 实际轨迹: {np.sum(mask)}/{len(actual_data.x)} 点 "
                      f"(t<={t_point:.2f}s)")
            else:
                print(f"[WARN] 时间点 {t_point:.2f}s 之前无实际轨迹数据")

        reference_data = self._get_reference_pose_data()
        adjusted_reference = self._get_adjusted_reference_pose_data()
        if reference_data is not None and adjusted_reference is not None and len(reference_data.x) > 0:
            raw = np.column_stack([reference_data.x, reference_data.y, reference_data.z])
            self._reference_traj_xyz = self.coord_transformer.transform_trajectory(raw)
            self._expected_traj_xy = self._reference_traj_xyz[:, :2]
            query_time = self._reference_query_time(t_point, actual_data)
            current = (interpolate_pose_position(adjusted_reference, query_time)
                       if query_time is not None else None)
            if current is not None:
                self._reference_current_xyz = self.coord_transformer.transform_point(current)
            self._update_reference_time_status(
                query_time, adjusted_reference, self._reference_current_xyz)
            print(f"[OK] 参考轨迹已转换: {len(raw)} 点")
        else:
            self._update_reference_time_status(None, reference_data, None)
    
    def _build_trajectory_overlay(self) -> TrajectoryOverlay:
        """构建轨迹叠加配置"""
        self._extract_trajectory_data()
        return TrajectoryOverlay(
            actual_xy=self._actual_traj_xy,
            expected_xy=self._expected_traj_xy,
            show_actual=self.chk_traj_actual.isChecked() and self.chk_traj_all.isChecked(),
            show_expected=self.chk_traj_expected.isChecked() and self.chk_traj_all.isChecked(),
            show_all=self.chk_traj_all.isChecked(),
            show_current_position=self.chk_show_current_position.isChecked(),
            expected_current_xy=(self._reference_current_xyz[:2]
                                 if self._reference_current_xyz is not None else None),
            actual_color=(0, 0, 1.0),
            expected_color=(1.0, 0, 0),
            actual_linewidth=2.0,
            expected_linewidth=2.0,
            arrow_interval=5.0,
            arrow_length=6.0,
        )
    
    def _on_traj_all_toggled(self, checked):
        self.chk_traj_actual.setEnabled(checked)
        self.chk_traj_expected.setEnabled(checked)
        self._on_traj_toggle_changed()
    
    def _on_traj_toggle_changed(self):
        self._save_traj_settings()
        self._schedule_time_refresh()

    def _on_map_display_toggle(self, *_args):
        self._save_traj_settings()
        self._schedule_time_refresh()
    
    def _refresh_ogm_display(self):
        """刷新占据网格图显示（应用轨迹设置变更）"""
        overlay = self._build_trajectory_overlay()
        show_local = self.chk_show_local_grid.isChecked()
        if show_local and self.global_ogm is not None and self.global_ogm.grid is not None and \
           self.local_ogm is not None and self.local_ogm.grid is not None:
            self._show_ogm_dual(overlay)
        elif self.global_ogm is not None and self.global_ogm.grid is not None:
            center = self._get_gt_position()
            self._show_ogm_single(self.global_ogm, "全局占据网格图",
                                  center=center, overlay=overlay)
        elif self.local_ogm is not None and self.local_ogm.grid is not None and show_local:
            center = self._local_center if hasattr(self, '_local_center') and self._local_center is not None else None
            self._show_ogm_single(self.local_ogm, "局部占据网格图",
                                  center=center, overlay=overlay, is_local=True)
        elif self.local_ogm is not None and self.local_ogm.grid is not None:
            self._clear_canvas(self.tab_ogm_lay, 'canvas_ogm', '_toolbar_ogm', self.lbl_ogm_ph)
            self.lbl_ogm_ph.setText("局部地图已生成但显示已关闭")
    
    def _save_traj_settings(self):
        legacy = QSettings("ROSBagAnalyzer", "TrajectorySettings")
        values = {
            "show_all": self.chk_traj_all.isChecked(),
            "show_actual": self.chk_traj_actual.isChecked(),
            "show_expected": self.chk_traj_expected.isChecked(),
            "show_current_position": self.chk_show_current_position.isChecked(),
            "show_local_grid": self.chk_show_local_grid.isChecked(),
            "reference_source": self.combo_reference_source.currentData() or "topic",
            "reference_topic": self.combo_reference_topic.currentData() or "",
            "reference_xml_path": self.reference_xml_path,
            "reference_time_offset": self.dspin_reference_time_offset.value(),
            "pose_show_reference_curve": self.chk_pose_show_reference_curve.isChecked(),
        }
        for key, value in values.items():
            legacy.setValue(key, value)
            self.settings.setValue(key, value)

    def _load_traj_settings(self):
        legacy = QSettings("ROSBagAnalyzer", "TrajectorySettings")

        def value(key, default, value_type):
            if self.settings.contains(key):
                return self.settings.value(key, default, type=value_type)
            return legacy.value(key, default, type=value_type)

        widgets = (
            self.chk_traj_all, self.chk_traj_actual, self.chk_traj_expected,
            self.chk_show_current_position, self.chk_show_local_grid,
            self.combo_reference_source, self.edit_reference_xml,
            self.dspin_reference_time_offset, self.chk_pose_show_reference_curve,
        )
        for widget in widgets:
            widget.blockSignals(True)
        self.chk_traj_all.setChecked(value("show_all", True, bool))
        self.chk_traj_actual.setChecked(value("show_actual", True, bool))
        self.chk_traj_expected.setChecked(value("show_expected", True, bool))
        self.chk_show_current_position.setChecked(value("show_current_position", True, bool))
        self.chk_show_local_grid.setChecked(value("show_local_grid", True, bool))
        source = value("reference_source", "topic", str)
        self.combo_reference_source.setCurrentIndex(
            max(0, self.combo_reference_source.findData(source)))
        self.reference_xml_path = value("reference_xml_path", "", str)
        self.edit_reference_xml.setText(self.reference_xml_path)
        self.edit_pose_reference_xml.setText(self.reference_xml_path)
        self.dspin_reference_time_offset.setValue(
            value("reference_time_offset", 0.0, float))
        self.dspin_pose_reference_time_offset.blockSignals(True)
        self.dspin_pose_reference_time_offset.setValue(
            self.dspin_reference_time_offset.value())
        self.dspin_pose_reference_time_offset.blockSignals(False)
        self.chk_pose_show_reference_curve.setChecked(
            value("pose_show_reference_curve", True, bool))
        for widget in widgets:
            widget.blockSignals(False)
        self.chk_traj_actual.setEnabled(self.chk_traj_all.isChecked())
        self.chk_traj_expected.setEnabled(self.chk_traj_all.isChecked())
        self._on_reference_source_changed()

    def build_global_ogm(self):
        chunk_factory = self._pointcloud_chunk_factory()
        pts = None if chunk_factory else self._get_point_cloud()
        if chunk_factory is None and (pts is None or len(pts) == 0):
            QMessageBox.warning(self, "无数据", "请先提取点云数据！", QMessageBox.Ok); return
        config = self._get_ogm_config()
        sensor_pos = None
        center = self._get_gt_position()
        if center is not None:
            sensor_pos = center.reshape(1, -1)
        try:
            self.global_ogm = OccupancyGridMap(config)
            if chunk_factory:
                self.global_ogm.build_from_chunks(chunk_factory, sensor_positions=sensor_pos)
            else:
                self.global_ogm.build(pts, sensor_positions=sensor_pos)
            overlay = self._build_trajectory_overlay()
            if self.chk_show_local_grid.isChecked() and self.local_ogm is not None and self.local_ogm.grid is not None:
                self._show_ogm_dual(overlay)
            else:
                self._show_ogm_single(self.global_ogm, "全局占据网格图",
                                      center=center, overlay=overlay)
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    def build_local_ogm(self):
        center = self._get_gt_position()
        if center is None:
            QMessageBox.warning(self, "无位置数据",
                "无法获取轨迹位置！\n请先在“局部轨迹坐标对齐”中选择有效轨迹话题。",
                QMessageBox.Ok); return
        self.lbl_gt_pos.setText(f"({center[0]:.2f}, {center[1]:.2f})")
        config = self._get_ogm_config()
        try:
            self.local_ogm = OccupancyGridMap(config)
            if self.global_ogm is not None and self.global_ogm.grid is not None:
                self.local_ogm.extract_local_from_global(
                    self.global_ogm, center, local_range=config.local_range)
            else:
                chunk_factory = self._pointcloud_chunk_factory()
                pts = None if chunk_factory else self._get_point_cloud()
                if chunk_factory is None and (pts is None or len(pts) == 0):
                    QMessageBox.warning(self, "无数据",
                        "请先生成全局占据网格图，或提取点云数据！", QMessageBox.Ok); return
                if chunk_factory:
                    self.local_ogm.build_local_from_chunks(
                        chunk_factory, center, sensor_position=center)
                else:
                    self.local_ogm.build_local(pts, center, sensor_position=center)
            self._refresh_ogm_display()
        except Exception as e:
            import traceback; traceback.print_exc()
            QMessageBox.critical(self, "错误", str(e), QMessageBox.Ok)

    def _show_ogm_single(self, ogm, title, center=None, overlay=None, is_local=False):
        if ogm is None or ogm.grid is None:
            return
        self._clear_canvas(self.tab_ogm_lay, 'canvas_ogm', '_toolbar_ogm', self.lbl_ogm_ph)
        self.lbl_ogm_ph.setText("在\"建图处理\"中配置参数\n点击\"🌍 生成全局/局部占据网格图\"")
        self.lbl_ogm_ph.hide()
        local_bounds = None
        if (self.chk_show_local_grid.isChecked() and ogm is self.global_ogm and
                self.local_ogm is not None):
            local_bounds = self.local_ogm.local_bounds
        fig = ogm.visualize(title=title, local_bounds=local_bounds, center=center,
                           trajectory_overlay=overlay, is_local=is_local)
        cv = FigureCanvas(fig); cv.setMinimumHeight(400)
        tb = NavigationToolbar(cv, self); tb.setMaximumHeight(35)
        self.tab_ogm_lay.insertWidget(0, tb); self.tab_ogm_lay.insertWidget(1, cv)
        self.canvas_ogm = cv; self._toolbar_ogm = tb
        self.tab_widget.setCurrentIndex(5)
        stats = ogm.get_statistics()
        self.statusBar().showMessage(
            f"占据网格图已生成 | 占据: {stats.get('occupancy_rate',0):.1f}% | 空闲: {stats.get('free_rate',0):.1f}%")

    def _show_ogm_dual(self, overlay=None):
        if self.global_ogm is None or self.local_ogm is None:
            return
        if self.global_ogm.grid is None or self.local_ogm.grid is None:
            return
        self._clear_canvas(self.tab_ogm_lay, 'canvas_ogm', '_toolbar_ogm', self.lbl_ogm_ph)
        self.lbl_ogm_ph.hide()
        fig = self.local_ogm.visualize_dual(self.global_ogm, trajectory_overlay=overlay)
        cv = FigureCanvas(fig); cv.setMinimumHeight(400)
        tb = NavigationToolbar(cv, self); tb.setMaximumHeight(35)
        self.tab_ogm_lay.insertWidget(0, tb); self.tab_ogm_lay.insertWidget(1, cv)
        self.canvas_ogm = cv; self._toolbar_ogm = tb
        self.tab_widget.setCurrentIndex(5)
        g_stats = self.global_ogm.get_statistics()
        l_stats = self.local_ogm.get_statistics()
        self.statusBar().showMessage(
            f"全局+局部占据网格图 | 全局占据: {g_stats.get('occupancy_rate',0):.1f}% | 局部占据: {l_stats.get('occupancy_rate',0):.1f}%")

    # ==================== Export ====================

    def export_data(self):
        if not self.parser: QMessageBox.warning(self, "提示", "请先加载bag文件！", QMessageBox.Ok); return
        d = QFileDialog.getExistingDirectory(self, "选择导出目录", "./exported_data")
        if d:
            if self.parser.export_topics_to_csv(d):
                QMessageBox.information(self, "导出成功", f"数据已导出至:\n{d}", QMessageBox.Ok)

    def save_plots(self):
        if not self.visualizer.figures:
            QMessageBox.information(self, "提示", "暂无图表可保存。", QMessageBox.Ok); return
        d = QFileDialog.getExistingDirectory(self, "选择保存目录", "./plots")
        if d:
            n = self.visualizer.save_all_plots(d)
            QMessageBox.information(self, "保存成功", f"已保存 {n} 个图表", QMessageBox.Ok)

    def show_about(self):
        logo_html = (f'<p><img src="{APP_LOGO_PATH.as_posix()}" width="88" height="88"></p>'
                     if APP_LOGO_PATH.is_file() else "")
        QMessageBox.about(self, "关于",
            logo_html + "<h2>ROS Data Tools</h2>"
            f"<p>版本: {__version__}</p>"
            "<ul>"
            "<li>单次流式解析与按话题CSV缓存</li>"
            "<li>TF/TF Static与手动三维点云坐标转换</li>"
            "<li>位姿数据可视化（位置/姿态/2D/3D轨迹）</li>"
            "<li>磁盘分块八叉树与占据栅格建图</li>"
            "<li>全局/局部占据网格图</li>"
            "<li>PointCloud2点云数据支持</li>"
            "<li>7种滤波算法</li>"
            "</ul>"
            "<p>Python + PyQt5 + Matplotlib</p>")


def main():
    cli = argparse.ArgumentParser(description=f"ROS Data Tools {__version__}")
    cli.add_argument("-f", "--file", help="启动后加载指定的ROS1 bag文件")
    cli.add_argument("--smoke-test", action="store_true", help=argparse.SUPPRESS)
    args, qt_args = cli.parse_known_args()
    QApplication.setAttribute(Qt.AA_EnableHighDpiScaling, True)
    QApplication.setAttribute(Qt.AA_UseHighDpiPixmaps, True)
    app = QApplication([sys.argv[0], *qt_args])
    app.setStyle('Fusion')
    app.setOrganizationName("ROSDataTools")
    app.setApplicationName("ROSDataTools")
    app.setApplicationVersion(__version__)
    if APP_LOGO_PATH.is_file():
        app.setWindowIcon(QIcon(str(APP_LOGO_PATH)))
    if args.smoke_test:
        if "rosbags" not in AVAILABLE_BACKENDS:
            raise RuntimeError("Packaged rosbags backend is unavailable")
        if not APP_LOGO_PATH.is_file():
            raise RuntimeError("Packaged application logo is unavailable")
    window = MainWindow()
    window.show()
    if args.file:
        window.load_bag(args.file)
    if args.smoke_test:
        QTimer.singleShot(250, app.quit)
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
