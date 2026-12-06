"""听澜拾词 (LexWave) 五标签主控中心窗口壳。"""
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QMainWindow, QTabWidget, QVBoxLayout, QWidget

from ui.dashboard_tab import DashboardTab
from ui.file_tab import FileTab
from ui.history_tab import HistoryTab
from ui.settings_tab import SettingsTab
from ui.theme import APP_STYLESHEET, make_app_icon
from ui.vocab_tab import VocabTab


class ControlPanel(QMainWindow):
    """组装 5 个功能标签页并统一转发事件至主程序。"""

    toggle_overlay_requested = Signal()
    toggle_click_through_requested = Signal()
    toggle_mic_requested = Signal()
    switch_model_requested = Signal(str)
    highlight_level_changed = Signal(str)
    import_wordlist_requested = Signal()
    settings_applied = Signal(dict)
    vocab_changed = Signal()

    def __init__(self, cfg, dict_db, store):
        super().__init__()
        self.cfg = cfg
        self.dict_db = dict_db
        self.store = store

        self.setWindowTitle("听澜拾词 · LexWave v2.0 — 实时英文字幕与精听控制台")
        self.setWindowIcon(make_app_icon())
        self.resize(980, 660)
        self.setMinimumSize(820, 560)
        self.setStyleSheet(APP_STYLESHEET)

        central = QWidget(self)
        self.setCentralWidget(central)
        root = QVBoxLayout(central)
        root.setContentsMargins(14, 12, 14, 10)
        root.setSpacing(10)

        self.tabs = QTabWidget()
        root.addWidget(self.tabs)

        self.tab_dashboard = DashboardTab(cfg, dict_db, store)
        self.tab_history = HistoryTab(store)
        self.tab_vocab = VocabTab(store)
        self.tab_file = FileTab(cfg)
        self.tab_settings = SettingsTab(cfg)

        self.tabs.addTab(self.tab_dashboard, "实时监控")
        self.tabs.addTab(self.tab_history, "字幕历史")
        self.tabs.addTab(self.tab_vocab, "生词本")
        self.tabs.addTab(self.tab_file, "视频转 SRT")
        self.tabs.addTab(self.tab_settings, "参数设置")

        self._wire_signals()

        self.statusBar().setStyleSheet("color:#7f8ea6; font-size:12px;")
        self.statusBar().showMessage("提示：关闭本窗口将最小化至系统托盘，悬浮字幕继续运行；按 Ctrl+Alt+Q 彻底退出。")

        self.sync_from_config(cfg)
        self.refresh_history()
        self.refresh_vocab()

    def _wire_signals(self):
        self.tab_dashboard.toggle_overlay_requested.connect(self.toggle_overlay_requested.emit)
        self.tab_dashboard.toggle_click_through_requested.connect(self.toggle_click_through_requested.emit)
        self.tab_dashboard.toggle_mic_requested.connect(self.toggle_mic_requested.emit)
        self.tab_dashboard.switch_model_requested.connect(self.switch_model_requested.emit)
        self.tab_dashboard.highlight_level_changed.connect(self.highlight_level_changed.emit)

        self.tab_history.status_hint.connect(lambda m: self.statusBar().showMessage(m, 4000))
        self.tab_vocab.vocab_changed.connect(self._on_vocab_changed)
        self.tab_vocab.import_wordlist_requested.connect(self.import_wordlist_requested.emit)
        self.tab_vocab.status_hint.connect(lambda m: self.statusBar().showMessage(m, 4000))
        self.tab_file.status_hint.connect(lambda m: self.statusBar().showMessage(m, 6000))
        self.tab_settings.settings_applied.connect(self.settings_applied.emit)
        self.tab_settings.status_hint.connect(lambda m: self.statusBar().showMessage(m, 4000))

    def _on_vocab_changed(self):
        self.tab_dashboard.refresh_study_card()
        self.vocab_changed.emit()

    def sync_from_config(self, cfg):
        self.cfg = cfg
        self.tab_dashboard.sync_from_config(cfg)
        self.tab_file.sync_from_config(cfg)
        self.tab_settings.sync_from_config(cfg)

    def set_hotkey_warnings(self, failed):
        self.tab_dashboard.set_hotkey_warnings(failed)
        if failed:
            labels = "、".join(lbl for _n, lbl in failed)
            self.statusBar().showMessage(f"快捷键冲突：{labels} 已被其他软件占用，可用托盘图标或右键菜单操作。")

    def refresh_history(self):
        self.tab_history.refresh()

    def refresh_vocab(self):
        self.tab_vocab.refresh()
        self.tab_dashboard.refresh_study_card()

    def on_message(self, msg):
        self.tab_dashboard.on_message(msg)
        if msg.get("type") == "state" and msg.get("state") == "ready":
            if "bgm_ready" in msg or "diar_ready" in msg:
                self.tab_settings.refresh_aux_status(msg.get("bgm_ready"), msg.get("diar_ready"))
                if (msg.get("bgm_ready") is False and self.cfg.get("bgm_detection", True)) or (
                    msg.get("diar_ready") is False and self.cfg.get("diarization", True)
                ):
                    self.statusBar().showMessage("提示：BGM / 说话人分离模型未安装（models\\aux_models\\ 缺失），对应功能暂不可用。")
        if (msg.get("type") == "final" and self.isVisible()
                and self.tabs.currentIndex() == 1
                and not self.tab_history.ed_search.text().strip()):
            self.tab_history.refresh()

    def open_tab(self, idx=0):
        self.tabs.setCurrentIndex(idx)
        if idx == 1:
            self.refresh_history()
        elif idx == 2:
            self.refresh_vocab()
        self.show()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, e):
        e.ignore()
        self.hide()
