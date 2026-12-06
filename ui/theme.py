"""主控中心公共视觉样式、应用图标加载与指标卡片组件。"""
import os

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QFont, QIcon, QLinearGradient, QPainter, QPainterPath, QPixmap
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout

import config as cfgmod

APP_STYLESHEET = """
QMainWindow, QWidget { background:#0f131b; color:#e6ecf5; font-family:"Segoe UI","Microsoft YaHei UI"; font-size:13px; }
QLabel { background:transparent; }
QTabWidget::pane { border:1px solid #232c3d; border-radius:8px; background:#131823; top:-1px; }
QTabBar::tab { background:#151b26; color:#93a1b8; padding:9px 18px; margin-right:4px;
               border-top-left-radius:7px; border-top-right-radius:7px; border:1px solid #212a3b; }
QTabBar::tab:selected { background:#1d2638; color:#ffffff; border-bottom-color:#1d2638; font-weight:600; }
QTabBar::tab:hover:!selected { color:#dbe4f3; background:#192131; }
QFrame#MetricCard { background:#181f2e; border:1px solid #273247; border-radius:10px; }
QGroupBox { border:1px solid #263145; border-radius:8px; margin-top:12px; padding:12px 12px 10px 12px;
            font-weight:600; color:#9ec0f5; }
QGroupBox::title { subcontrol-origin:margin; left:12px; padding:0 6px; }
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox, QPlainTextEdit {
    background:#181f2d; color:#eef3fb; border:1px solid #2d3950; border-radius:6px; padding:5px 9px;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus, QPlainTextEdit:focus {
    border-color:#5d8de0;
}
QComboBox QAbstractItemView { background:#181f2d; color:#eef3fb; selection-background-color:#2a3a56; }
QPushButton { background:#20293b; color:#e4ebf7; border:1px solid #33425c; border-radius:6px;
              padding:6px 14px; font-weight:500; }
QPushButton:hover { background:#2a364d; border-color:#495f85; }
QPushButton:disabled { color:#5d687d; background:#161b26; border-color:#222a38; }
QPushButton#PrimaryBtn { background:#2b59a8; color:#ffffff; border:1px solid #4478d1; font-weight:600; }
QPushButton#PrimaryBtn:hover { background:#3569c4; }
QPushButton#DangerBtn { background:#3d2026; color:#ff9ea8; border:1px solid #6b323d; }
QPushButton#DangerBtn:hover { background:#542932; }
QTableWidget { background:#141a26; alternate-background-color:#181f2e; color:#e6ecf5;
               gridline-color:#222b3d; border:1px solid #253044; border-radius:6px; }
QTableWidget::item { padding:4px 8px; }
QTableWidget::item:selected { background:#273b5e; color:#ffffff; }
QHeaderView::section { background:#1a2233; color:#97a7c2; padding:6px 8px; border:none;
                       border-right:1px solid #253044; border-bottom:1px solid #253044; font-weight:600; }
QProgressBar { background:#181f2d; border:1px solid #2d3950; border-radius:6px; text-align:center; color:#dbe6f7; }
QProgressBar::chunk { background:#3b75d9; border-radius:5px; }
QScrollArea { border:none; background:transparent; }
"""


def make_app_icon():
    """优先加载专属多尺寸应用图标，缺失时回退到纯代码矢量绘制。"""
    for rel in ("assets/lexwave.ico", "assets/lexwave.png"):
        p_icon = os.path.join(cfgmod.APP_DIR, rel)
        if os.path.isfile(p_icon):
            icon = QIcon(p_icon)
            if not icon.isNull():
                return icon

    pm = QPixmap(64, 64)
    pm.fill(Qt.transparent)
    p = QPainter(pm)
    p.setRenderHint(QPainter.Antialiasing, True)

    grad = QLinearGradient(0, 0, 64, 64)
    grad.setColorAt(0.0, QColor("#1b2540"))
    grad.setColorAt(1.0, QColor("#0d1322"))
    path = QPainterPath()
    path.addRoundedRect(2, 2, 60, 60, 14, 14)
    p.fillPath(path, grad)
    p.setPen(QColor("#3a5078"))
    p.drawPath(path)

    font = QFont("Segoe UI", 22, QFont.Weight.Bold)
    p.setFont(font)
    p.setPen(QColor("#ffffff"))
    p.drawText(0, 6, 64, 38, Qt.AlignCenter, "EN")

    p.setPen(Qt.NoPen)
    p.setBrush(QColor("#7fb2ff"))
    p.drawRoundedRect(12, 46, 26, 5, 2.5, 2.5)
    p.setBrush(QColor("#ffd479"))
    p.drawRoundedRect(41, 46, 11, 5, 2.5, 2.5)
    p.end()
    return QIcon(pm)


class MetricCard(QFrame):
    def __init__(self, title, value="—", sub=""):
        super().__init__()
        self.setObjectName("MetricCard")
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 11, 14, 11)
        lay.setSpacing(4)
        self.lbl_title = QLabel(title)
        self.lbl_title.setStyleSheet("font-size:11px; color:#8694ab; font-weight:600;")
        self.lbl_val = QLabel(value)
        self.lbl_val.setStyleSheet("font-size:17px; color:#f0f4fc; font-weight:700;")
        self.lbl_sub = QLabel(sub)
        self.lbl_sub.setStyleSheet("font-size:11px; color:#6d7b92;")
        self.lbl_sub.setWordWrap(True)
        lay.addWidget(self.lbl_title)
        lay.addWidget(self.lbl_val)
        lay.addWidget(self.lbl_sub)

    def set_data(self, value, sub=None, accent=None):
        self.lbl_val.setText(str(value))
        if accent:
            self.lbl_val.setStyleSheet(f"font-size:17px; color:{accent}; font-weight:700;")
        if sub is not None:
            self.lbl_sub.setText(str(sub))


def select_combo_data(cmb, value):
    for i in range(cmb.count()):
        if cmb.itemData(i) == value:
            cmb.setCurrentIndex(i)
            return


def populate_model_combo(cmb, current_model):
    models = cfgmod.list_local_models()
    if not any("small" in name.lower() for name, _ in models):
        models.append(("small (缓存)", "small"))
    cur_key = cfgmod.normalize_model_key(current_model)
    cmb.clear()
    sel_idx = 0
    for idx, (label, val) in enumerate(models):
        cmb.addItem(label, val)
        if cfgmod.normalize_model_key(val) == cur_key:
            sel_idx = idx
    cmb.setCurrentIndex(sel_idx)
