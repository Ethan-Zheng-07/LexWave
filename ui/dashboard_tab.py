"""Tab 1：实时监控、热键冲突提示与快捷控制面板。"""
import os
import time

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QPlainTextEdit, QPushButton, QVBoxLayout, QWidget,
)

from ui.theme import MetricCard, populate_model_combo, select_combo_data
from vocab import HIGHLIGHT_LEVELS


class DashboardTab(QWidget):
    toggle_overlay_requested = Signal()
    toggle_click_through_requested = Signal()
    toggle_mic_requested = Signal()
    switch_model_requested = Signal(str)
    highlight_level_changed = Signal(str)

    def __init__(self, cfg, dict_db, store):
        super().__init__()
        self.cfg = cfg
        self.dict_db = dict_db
        self.store = store
        self._session_finals = 0
        self._syncing = False
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(12)

        # 热键冲突告警条（仅检测到被其他程序占用时显示）
        self.lbl_hk_warn = QLabel("")
        self.lbl_hk_warn.setWordWrap(True)
        self.lbl_hk_warn.setStyleSheet(
            "background:#332614; color:#ffd479; border:1px solid #6b4e20;"
            " border-radius:7px; padding:7px 12px; font-size:12px;"
        )
        self.lbl_hk_warn.hide()
        lay.addWidget(self.lbl_hk_warn)

        # 辅助模型（BGM / 说话人分离）缺失告警条（绝不静默失效）
        self.lbl_aux_warn = QLabel("")
        self.lbl_aux_warn.setWordWrap(True)
        self.lbl_aux_warn.setStyleSheet(
            "background:#332614; color:#ffd479; border:1px solid #6b4e20;"
            " border-radius:7px; padding:7px 12px; font-size:12px;"
        )
        self.lbl_aux_warn.hide()
        lay.addWidget(self.lbl_aux_warn)

        cards = QGridLayout()
        cards.setSpacing(10)
        self.card_model = MetricCard("推理模型与设备", "加载中…", "等待就绪")
        self.card_algo = MetricCard("算法管线", "Silero v6", "LocalAgreement-2")
        self.card_perf = MetricCard("实时推理性能", "—", "等待语音输入")
        self.card_study = MetricCard("精听学习统计", "0 句 / 0 词", "")
        cards.addWidget(self.card_model, 0, 0)
        cards.addWidget(self.card_algo, 0, 1)
        cards.addWidget(self.card_perf, 0, 2)
        cards.addWidget(self.card_study, 0, 3)
        lay.addLayout(cards)

        ctrl = QGroupBox("快捷控制")
        cl = QHBoxLayout(ctrl)
        cl.setSpacing(8)
        self.btn_toggle_ov = QPushButton("显示 / 隐藏字幕")
        self.btn_toggle_ov.clicked.connect(self.toggle_overlay_requested.emit)
        self.btn_click_th = QPushButton("点击穿透：关")
        self.btn_click_th.clicked.connect(self.toggle_click_through_requested.emit)
        self.btn_source = QPushButton("音源：系统声")
        self.btn_source.clicked.connect(self.toggle_mic_requested.emit)
        cl.addWidget(self.btn_toggle_ov)
        cl.addWidget(self.btn_click_th)
        cl.addWidget(self.btn_source)
        cl.addSpacing(10)
        cl.addWidget(QLabel("模型:"))
        self.cmb_quick_model = QComboBox()
        self.cmb_quick_model.setMinimumWidth(175)
        self.cmb_quick_model.currentIndexChanged.connect(self._on_model_changed)
        cl.addWidget(self.cmb_quick_model)
        cl.addWidget(QLabel("高亮:"))
        self.cmb_quick_hl = QComboBox()
        for code, title in HIGHLIGHT_LEVELS:
            self.cmb_quick_hl.addItem(title, code)
        self.cmb_quick_hl.currentIndexChanged.connect(self._on_hl_changed)
        cl.addWidget(self.cmb_quick_hl)
        cl.addStretch(1)
        lay.addWidget(ctrl)

        live_box = QGroupBox("实时字幕流（只读对照）")
        ll = QVBoxLayout(live_box)
        self.lbl_live_preview = QLabel("listening…")
        self.lbl_live_preview.setWordWrap(True)
        self.lbl_live_preview.setStyleSheet(
            "background:#101520; border:1px solid #27344c; border-radius:7px;"
            " padding:10px 12px; font-size:15px; color:#7fb2ff;"
        )
        ll.addWidget(self.lbl_live_preview)
        self.txt_live_feed = QPlainTextEdit()
        self.txt_live_feed.setReadOnly(True)
        self.txt_live_feed.setPlaceholderText("实时识别的英文终稿将按时间顺序滚动显示在这里…")
        ll.addWidget(self.txt_live_feed, 1)
        lay.addWidget(live_box, 1)

    def sync_from_config(self, cfg):
        self.cfg = cfg
        self._syncing = True
        try:
            populate_model_combo(self.cmb_quick_model, cfg.get("model", "small"))
            hl = str(cfg.get("highlight_level", "off") or "off").lower()
            select_combo_data(self.cmb_quick_hl, hl)
        finally:
            self._syncing = False
        self.btn_click_th.setText("点击穿透：开" if cfg.get("click_through") else "点击穿透：关")
        self.btn_source.setText("音源：麦克风" if cfg.get("source_name") == "mic" else "音源：系统声")

    def refresh_study_card(self):
        v_cnt = self.store.vocab_count()
        d_st = self.dict_db.stats()
        d_txt = f"离线词库 {d_st['entries']:,} 词" if d_st["available"] else "离线词库未构建"
        self.card_study.set_data(f"{self._session_finals} 句 / {v_cnt} 词", d_txt, accent="#8ff0c0")

    def set_hotkey_warnings(self, failed):
        if not failed:
            self.lbl_hk_warn.hide()
            return
        labels = "、".join(label for _name, label in failed)
        self.lbl_hk_warn.setText(
            f"快捷键冲突提示：{labels} 已被系统或其他软件占用（如网易云音乐），"
            "对应热键暂不可用；仍可通过右下角托盘图标或右键字幕窗正常操作。"
        )
        self.lbl_hk_warn.show()

    def on_message(self, msg):
        kind = msg.get("type")
        if kind == "state":
            st = msg.get("state")
            mname = os.path.basename(str(self.cfg.get("model", "")).replace("\\", "/").rstrip("/")) or "model"
            if st == "loading":
                self.card_model.set_data("加载中…", mname, accent="#ffd479")
                self.lbl_live_preview.setText("model loading…")
            elif st == "ready":
                dev = str(msg.get("device") or self.cfg.get("device", "")).upper()
                ctype = str(msg.get("compute_type") or self.cfg.get("compute_type", ""))
                vad = str(msg.get("vad") or self.cfg.get("vad_mode", "silero"))
                stream = str(msg.get("streaming") or self.cfg.get("streaming_mode", "local_agreement"))
                load_s = msg.get("load_seconds", 0)
                accent = "#8ff0c0" if dev == "CUDA" else "#ffd479"
                self.card_model.set_data(f"{dev} · {ctype}", f"{mname}（加载 {load_s}s）", accent=accent)
                vad_lbl = "Silero VAD v6" if vad == "silero" else "EnergyVAD"
                st_lbl = "LocalAgreement-2" if stream == "local_agreement" else "Legacy"
                bgm_ready = msg.get("bgm_ready")
                diar_ready = msg.get("diar_ready")
                missing = []
                if bgm_ready is False and self.cfg.get("bgm_detection", True):
                    missing.append("BGM 音乐/伴唱模型 (ced_tiny.int8.onnx)")
                if diar_ready is False and self.cfg.get("diarization", True):
                    missing.append("说话人分离模型 (campplus_voxceleb.onnx)")
                if missing:
                    self.card_algo.set_data(vad_lbl, f"{st_lbl} · 辅助模型未安装", accent="#ffd479")
                    self.lbl_aux_warn.setText(
                        f"BGM / 说话人模型未安装：未找到 {'、'.join(missing)}（位于 models\\aux_models\\）。"
                        "对应功能暂不生效；源码用户请运行 python fetch_aux_models.py，绿包用户请确认完整解压。"
                    )
                    self.lbl_aux_warn.show()
                else:
                    aux_note = " · BGM/说话人就绪" if (bgm_ready and diar_ready) else ""
                    self.card_algo.set_data(vad_lbl, f"流式策略：{st_lbl}{aux_note}", accent="#7fb2ff")
                    self.lbl_aux_warn.hide()
                self.lbl_live_preview.setText("listening…")
            elif st == "error":
                self.card_model.set_data("异常", str(msg.get("error", ""))[:80], accent="#ff7a85")
        elif kind == "preview":
            conf = msg.get("confirmed", "")
            pend = msg.get("pending", "")
            txt = msg.get("text", "")
            if conf or pend:
                self.lbl_live_preview.setText(f"{conf}  [{pend}]" if (conf and pend) else (conf or pend))
            elif txt:
                self.lbl_live_preview.setText(txt)
            else:
                self.lbl_live_preview.setText("listening…")
            self._update_metrics(msg.get("metrics"))
        elif kind == "final":
            text = (msg.get("text") or "").strip()
            if not text:
                return
            self._session_finals += 1
            tstr = time.strftime("%H:%M:%S", time.localtime(msg.get("ts") or time.time()))
            self.txt_live_feed.appendPlainText(f"[{tstr}] {text}")
            self._update_metrics(msg.get("metrics"))
            self.refresh_study_card()

    def _update_metrics(self, m):
        if not isinstance(m, dict):
            return
        ms = m.get("infer_ms", 0)
        rtf = m.get("rtf", 0)
        audio_s = m.get("audio_s", 0)
        if rtf <= 0.2:
            grade, color = "极速流畅", "#8ff0c0"
        elif rtf <= 0.6:
            grade, color = "流畅实时", "#7fb2ff"
        else:
            grade, color = "算力偏紧", "#ffd479"
        self.card_perf.set_data(f"{ms:.0f} ms · RTF {rtf:.2f}x", f"{audio_s:.1f}s 音频窗 · {grade}", accent=color)

    def _on_model_changed(self):
        if self._syncing:
            return
        val = self.cmb_quick_model.currentData()
        if val:
            self.switch_model_requested.emit(val)

    def _on_hl_changed(self):
        if self._syncing:
            return
        code = self.cmb_quick_hl.currentData()
        if code is not None:
            self.highlight_level_changed.emit(code)
