"""Tab 5：可视化参数与音频设备设置（通过独立子进程扫描设备，杜绝 Qt COM 冲突）。"""
import json
import os
import subprocess
import sys

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QCheckBox, QComboBox, QDoubleSpinBox, QFormLayout, QGroupBox, QHBoxLayout,
    QLineEdit, QMessageBox, QPushButton, QScrollArea, QSpinBox, QVBoxLayout, QWidget,
)

import config as cfgmod
from ui.theme import populate_model_combo, select_combo_data
from vocab import HIGHLIGHT_LEVELS


class SettingsTab(QWidget):
    settings_applied = Signal(dict)
    status_hint = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._build_ui()

    def _build_ui(self):
        outer = QVBoxLayout(self)
        outer.setContentsMargins(14, 14, 14, 14)
        outer.setSpacing(10)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        inner = QWidget()
        sl = QVBoxLayout(inner)
        sl.setSpacing(10)

        g1 = QGroupBox("模型与计算设备")
        f1 = QFormLayout(g1)
        self.cmb_model = QComboBox()
        self.cmb_device = QComboBox()
        for dev in ("cuda", "auto", "cpu"):
            self.cmb_device.addItem(dev, dev)
        self.cmb_ctype = QComboBox()
        for ct in ("int8_float16", "int8", "float16", "int8_float32"):
            self.cmb_ctype.addItem(ct, ct)
        self.spn_threads = QSpinBox()
        self.spn_threads.setRange(1, 32)
        f1.addRow("默认模型:", self.cmb_model)
        f1.addRow("运行设备 (无 N 卡自动降级 CPU):", self.cmb_device)
        f1.addRow("量化/精度类型:", self.cmb_ctype)
        f1.addRow("CPU 推理线程数:", self.spn_threads)
        sl.addWidget(g1)

        g2 = QGroupBox("VAD 与 LocalAgreement-2 流式算法")
        f2 = QFormLayout(g2)
        self.cmb_vad_mode = QComboBox()
        self.cmb_vad_mode.addItem("Silero VAD v6 (ONNX 抗 BGM 推荐)", "silero")
        self.cmb_vad_mode.addItem("EnergyVAD (轻量能量阈值对照)", "energy")
        self.spn_vad_thr = QDoubleSpinBox()
        self.spn_vad_thr.setRange(0.15, 0.85)
        self.spn_vad_thr.setSingleStep(0.05)
        self.cmb_stream_mode = QComboBox()
        self.cmb_stream_mode.addItem("LocalAgreement-2 (前缀锁定 + 词边界滑动窗)", "local_agreement")
        self.cmb_stream_mode.addItem("Legacy (传统整段预览对照)", "legacy")
        end_sil_row = QHBoxLayout()
        self.spn_end_sil = QSpinBox()
        self.spn_end_sil.setRange(180, 1500)
        self.spn_end_sil.setSingleStep(20)
        self.spn_end_sil.setSuffix(" ms")
        btn_pre_fast = QPushButton("快语速视频 (380ms)")
        btn_pre_fast.clicked.connect(lambda: self.spn_end_sil.setValue(380))
        btn_pre_slow = QPushButton("慢板书网课/演讲 (560ms)")
        btn_pre_slow.clicked.connect(lambda: self.spn_end_sil.setValue(560))
        end_sil_row.addWidget(self.spn_end_sil)
        end_sil_row.addWidget(btn_pre_fast)
        end_sil_row.addWidget(btn_pre_slow)
        end_sil_row.addStretch(1)

        self.spn_partial_ms = QSpinBox()
        self.spn_partial_ms.setRange(200, 1500)
        self.spn_partial_ms.setSingleStep(50)
        self.spn_partial_ms.setSuffix(" ms")
        self.spn_trim_s = QDoubleSpinBox()
        self.spn_trim_s.setRange(4.0, 16.0)
        self.spn_trim_s.setSingleStep(0.5)
        self.spn_trim_s.setSuffix(" s")
        self.ed_hotwords = QLineEdit()
        self.ed_hotwords.setPlaceholderText("可选，仅建议填罕见专有名词/缩写如 CUDA, PyTorch（默认留空；勿填常见词组或数字）")
        self.chk_bgm = QCheckBox("开启纯音乐 / 强人声伴唱识别，自动显示 (BGM) 并拦截歌词幻觉")
        self.chk_diar = QCheckBox("开启实时说话人分离 (本地 CAM++，多人时自动标 [S1] / [S2] 区分颜色)")
        self.spn_diar_thr = QDoubleSpinBox()
        self.spn_diar_thr.setRange(0.25, 0.75)
        self.spn_diar_thr.setSingleStep(0.02)
        f2.addRow("VAD 引擎:", self.cmb_vad_mode)
        f2.addRow("Silero 灵敏度阈值:", self.spn_vad_thr)
        f2.addRow("流式确认策略:", self.cmb_stream_mode)
        f2.addRow("句末静音判定:", end_sil_row)
        f2.addRow("预览刷新间隔:", self.spn_partial_ms)
        f2.addRow("长独白从句裁切阈值:", self.spn_trim_s)
        f2.addRow("领域热词提示 (可选):", self.ed_hotwords)
        f2.addRow("音乐 / 伴唱识别:", self.chk_bgm)
        f2.addRow("说话人分离:", self.chk_diar)
        f2.addRow("声纹聚类余弦阈值:", self.spn_diar_thr)
        sl.addWidget(g2)

        g3 = QGroupBox("悬浮窗外观与音频捕获")
        f3 = QFormLayout(g3)
        self.spn_font_size = QSpinBox()
        self.spn_font_size.setRange(14, 72)
        self.spn_font_size.setSuffix(" px")
        self.spn_opacity = QDoubleSpinBox()
        self.spn_opacity.setRange(0.25, 1.0)
        self.spn_opacity.setSingleStep(0.05)
        self.spn_auto_hide = QSpinBox()
        self.spn_auto_hide.setRange(0, 120)
        self.spn_auto_hide.setSuffix(" s (0=不淡出)")
        self.cmb_hl = QComboBox()
        for code, title in HIGHLIGHT_LEVELS:
            self.cmb_hl.addItem(title, code)

        dev_row = QHBoxLayout()
        self.cmb_sys_dev = QComboBox()
        self.cmb_sys_dev.addItem("自动跟随系统默认输出（推荐，支持蓝牙热切换）", "")
        btn_ref = QPushButton("扫描设备")
        btn_ref.clicked.connect(self.refresh_audio_devices)
        dev_row.addWidget(self.cmb_sys_dev, 1)
        dev_row.addWidget(btn_ref)

        self.cmb_mic_dev = QComboBox()
        self.cmb_mic_dev.addItem("自动跟随系统默认麦克风", "")

        f3.addRow("字幕字号:", self.spn_font_size)
        f3.addRow("背景透明度:", self.spn_opacity)
        f3.addRow("空闲自动淡出:", self.spn_auto_hide)
        f3.addRow("默认考纲词表高亮:", self.cmb_hl)
        f3.addRow("系统声环回设备:", dev_row)
        f3.addRow("麦克风设备:", self.cmb_mic_dev)
        sl.addWidget(g3)
        sl.addStretch(1)

        scroll.setWidget(inner)
        outer.addWidget(scroll, 1)

        bbar = QHBoxLayout()
        self.btn_apply = QPushButton("应用并保存配置")
        self.btn_apply.setObjectName("PrimaryBtn")
        self.btn_apply.clicked.connect(self.apply_settings)
        btn_reset = QPushButton("恢复推荐默认")
        btn_reset.clicked.connect(self._reset_defaults)
        bbar.addStretch(1)
        bbar.addWidget(btn_reset)
        bbar.addWidget(self.btn_apply)
        outer.addLayout(bbar)

    def sync_from_config(self, cfg):
        self.cfg = cfg
        populate_model_combo(self.cmb_model, cfg.get("model", "small"))
        select_combo_data(self.cmb_device, str(cfg.get("device", "cuda")).lower())
        select_combo_data(self.cmb_ctype, str(cfg.get("compute_type", "int8_float16")).lower())
        self.spn_threads.setValue(int(cfg.get("cpu_threads", 6)))
        select_combo_data(self.cmb_vad_mode, str(cfg.get("vad_mode", "silero")).lower())
        self.spn_vad_thr.setValue(float(cfg.get("vad_threshold", 0.45)))
        select_combo_data(self.cmb_stream_mode, str(cfg.get("streaming_mode", "local_agreement")).lower())
        self.spn_end_sil.setValue(int(cfg.get("end_silence_ms", 380)))
        self.spn_partial_ms.setValue(int(cfg.get("partial_interval_ms", 350)))
        self.spn_trim_s.setValue(float(cfg.get("trim_threshold_seconds", 7.5)))
        self.ed_hotwords.setText(str(cfg.get("hotwords", "") or ""))
        self.chk_bgm.setChecked(bool(cfg.get("bgm_detection", True)))
        self.chk_diar.setChecked(bool(cfg.get("diarization", True)))
        self.refresh_aux_status()
        self.spn_diar_thr.setValue(float(cfg.get("diarization_threshold", 0.46)))
        self.spn_font_size.setValue(int(cfg.get("font_size", 30)))
        self.spn_opacity.setValue(float(cfg.get("opacity", 0.55)))
        self.spn_auto_hide.setValue(int(cfg.get("auto_hide_seconds", 12)))
        select_combo_data(self.cmb_hl, str(cfg.get("highlight_level", "off") or "off").lower())

        for cmb, key in ((self.cmb_sys_dev, "input_device"), (self.cmb_mic_dev, "mic_device")):
            val = str(cfg.get(key) or "")
            if val and cmb.findData(val) < 0:
                cmb.addItem(val, val)
            select_combo_data(cmb, val)

    def refresh_aux_status(self, bgm_ready=None, diar_ready=None):
        """在设置页复选框上明确标注辅助 ONNX 模型是否已安装，杜绝静默失效。"""
        if bgm_ready is None:
            bgm_ready = os.path.isfile(os.path.join(cfgmod.APP_DIR, "models", "aux_models", "ced_tiny.int8.onnx"))
        if diar_ready is None:
            diar_ready = os.path.isfile(os.path.join(cfgmod.APP_DIR, "models", "aux_models", "campplus_voxceleb.onnx"))
        self.chk_bgm.setText(
            "开启纯音乐 / 强人声伴唱识别，自动显示 (BGM) 并拦截歌词幻觉"
            + ("" if bgm_ready else "  [⚠ 未安装模型]")
        )
        self.chk_diar.setText(
            "开启实时说话人分离 (本地 CAM++，多人时自动标 [S1] / [S2] 区分颜色)"
            + ("" if diar_ready else "  [⚠ 未安装模型]")
        )

    def refresh_audio_devices(self):
        """通过子进程枚举音频设备，避免在 Qt 主进程中 import soundcard 引发 COM 冲突。"""
        try:
            flags = 0x08000000 if os.name == "nt" else 0
            if getattr(sys, "frozen", False):
                cmd = [sys.executable, "--scan-devices"]
            else:
                code = (
                    "import json, sys; sys.path.insert(0, sys.argv[1]); "
                    "from audio import list_loopbacks, list_mics; "
                    "print(json.dumps({'loopbacks': list_loopbacks(), 'mics': list_mics()}, ensure_ascii=False))"
                )
                cmd = [sys.executable, "-c", code, cfgmod.APP_DIR]
            out = subprocess.check_output(
                cmd, text=True, encoding="utf-8", timeout=8, creationflags=flags,
            )
            data = json.loads(out.strip())
            cur_sys = self.cmb_sys_dev.currentData() or ""
            cur_mic = self.cmb_mic_dev.currentData() or ""
            self.cmb_sys_dev.clear()
            self.cmb_sys_dev.addItem("自动跟随系统默认输出（推荐，支持蓝牙热切换）", "")
            for d in data.get("loopbacks") or []:
                self.cmb_sys_dev.addItem(d["name"], d["name"])
            select_combo_data(self.cmb_sys_dev, cur_sys)

            self.cmb_mic_dev.clear()
            self.cmb_mic_dev.addItem("自动跟随系统默认麦克风", "")
            for d in data.get("mics") or []:
                self.cmb_mic_dev.addItem(d["name"], d["name"])
            select_combo_data(self.cmb_mic_dev, cur_mic)
            self.status_hint.emit("已刷新本机音频设备列表。")
        except Exception as e:
            QMessageBox.warning(self, "扫描失败", f"读取音频设备失败：{e}")

    def apply_settings(self):
        updated = dict(self.cfg)
        if self.cmb_model.currentData():
            updated["model"] = self.cmb_model.currentData()
        updated["device"] = self.cmb_device.currentData() or "cuda"
        updated["compute_type"] = self.cmb_ctype.currentData() or "int8_float16"
        updated["cpu_threads"] = int(self.spn_threads.value())
        updated["vad_mode"] = self.cmb_vad_mode.currentData() or "silero"
        updated["vad_threshold"] = round(float(self.spn_vad_thr.value()), 2)
        updated["streaming_mode"] = self.cmb_stream_mode.currentData() or "local_agreement"
        updated["end_silence_ms"] = int(self.spn_end_sil.value())
        updated["partial_interval_ms"] = int(self.spn_partial_ms.value())
        updated["trim_threshold_seconds"] = round(float(self.spn_trim_s.value()), 1)
        updated["hotwords"] = " ".join(self.ed_hotwords.text().split())
        updated["bgm_detection"] = bool(self.chk_bgm.isChecked())
        updated["diarization"] = bool(self.chk_diar.isChecked())
        updated["diarization_threshold"] = round(float(self.spn_diar_thr.value()), 2)
        updated["font_size"] = int(self.spn_font_size.value())
        updated["opacity"] = round(float(self.spn_opacity.value()), 2)
        updated["auto_hide_seconds"] = int(self.spn_auto_hide.value())
        updated["highlight_level"] = self.cmb_hl.currentData() or "off"
        updated["input_device"] = self.cmb_sys_dev.currentData() or ""
        updated["mic_device"] = self.cmb_mic_dev.currentData() or ""
        self.settings_applied.emit(updated)
        self.status_hint.emit("设置已保存并实时生效。")

    def _reset_defaults(self):
        d = dict(cfgmod.DEFAULTS)
        d["model"] = self.cfg.get("model", d["model"])
        self.sync_from_config(d)
        self.status_hint.emit("已恢复默认参数，点击「应用并保存配置」生效。")
