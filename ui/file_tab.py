"""Tab 4：本地视频 / 音频后台离线高精度转写为 .en.srt。"""
import os
import threading

from PySide6.QtCore import QThread, Signal
from PySide6.QtWidgets import (
    QComboBox, QFileDialog, QGridLayout, QGroupBox, QHBoxLayout, QLabel,
    QLineEdit, QMessageBox, QPlainTextEdit, QProgressBar, QPushButton,
    QSpinBox, QVBoxLayout, QWidget,
)

from filemode import run_file_mode, srt_time
from ui.theme import populate_model_combo


class FileTranscribeWorker(QThread):
    status_msg = Signal(str)
    segment_added = Signal(float, float, str)
    progress_changed = Signal(int)
    done_ok = Signal(str, int)
    done_err = Signal(str)

    def __init__(self, cfg, in_path, out_path="", beam_size=5):
        super().__init__()
        self.cfg = dict(cfg)
        self.in_path = in_path
        self.out_path = out_path
        self.beam_size = int(beam_size)
        self._cancel = threading.Event()

    def cancel(self):
        self._cancel.set()

    def run(self):
        try:
            out_p, cnt = run_file_mode(
                self.cfg,
                self.in_path,
                out=self.out_path,
                beam_size=self.beam_size,
                on_status=self.status_msg.emit,
                on_segment=lambda s, e, t: self.segment_added.emit(float(s), float(e), t),
                on_progress=self.progress_changed.emit,
                cancel_event=self._cancel,
            )
            self.done_ok.emit(out_p, int(cnt))
        except Exception as e:
            self.done_err.emit(f"{type(e).__name__}: {e}")


class FileTab(QWidget):
    status_hint = Signal(str)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self._worker = None
        self._last_srt_path = ""
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        box = QGroupBox("离线整段高精度转写（生成 .en.srt 字幕文件）")
        fl = QGridLayout(box)
        fl.setSpacing(8)

        self.ed_in = QLineEdit()
        self.ed_in.setPlaceholderText("选择本地视频或音频文件（mp4 / mkv / mov / mp3 / wav 等）…")
        btn_in = QPushButton("选择文件…")
        btn_in.clicked.connect(self._pick_input)

        self.ed_out = QLineEdit()
        self.ed_out.setPlaceholderText("默认输出到同目录同名 .en.srt")
        btn_out = QPushButton("输出路径…")
        btn_out.clicked.connect(self._pick_output)

        self.cmb_model = QComboBox()
        self.cmb_lang = QComboBox()
        self.cmb_lang.addItem("仅英文 (en)", "en")
        self.cmb_lang.addItem("自动检测 (auto)", "auto")
        self.spn_beam = QSpinBox()
        self.spn_beam.setRange(1, 8)
        self.spn_beam.setValue(5)

        fl.addWidget(QLabel("输入媒体:"), 0, 0)
        fl.addWidget(self.ed_in, 0, 1, 1, 4)
        fl.addWidget(btn_in, 0, 5)
        fl.addWidget(QLabel("输出 SRT:"), 1, 0)
        fl.addWidget(self.ed_out, 1, 1, 1, 4)
        fl.addWidget(btn_out, 1, 5)
        fl.addWidget(QLabel("模型:"), 2, 0)
        fl.addWidget(self.cmb_model, 2, 1)
        fl.addWidget(QLabel("语言:"), 2, 2)
        fl.addWidget(self.cmb_lang, 2, 3)
        fl.addWidget(QLabel("Beam:"), 2, 4)
        fl.addWidget(self.spn_beam, 2, 5)
        lay.addWidget(box)

        act = QHBoxLayout()
        self.btn_start = QPushButton("开始生成 SRT")
        self.btn_start.setObjectName("PrimaryBtn")
        self.btn_start.clicked.connect(self._start)
        self.btn_cancel = QPushButton("取消")
        self.btn_cancel.setEnabled(False)
        self.btn_cancel.clicked.connect(self._cancel)
        self.btn_open_dir = QPushButton("打开输出目录")
        self.btn_open_dir.setEnabled(False)
        self.btn_open_dir.clicked.connect(self._open_dir)
        self.prg = QProgressBar()
        self.prg.setValue(0)
        act.addWidget(self.btn_start)
        act.addWidget(self.btn_cancel)
        act.addWidget(self.btn_open_dir)
        act.addWidget(self.prg, 1)
        lay.addLayout(act)

        self.txt_log = QPlainTextEdit()
        self.txt_log.setReadOnly(True)
        self.txt_log.setPlaceholderText("转写日志与带时间戳的字幕条将在此实时输出…")
        lay.addWidget(self.txt_log, 1)

    def sync_from_config(self, cfg):
        self.cfg = cfg
        populate_model_combo(self.cmb_model, cfg.get("model", "small"))

    def _pick_input(self):
        path, _ = QFileDialog.getOpenFileName(
            self, "选择本地视频或音频", "",
            "媒体文件 (*.mp4 *.mkv *.mov *.avi *.webm *.mp3 *.wav *.m4a *.flac);;所有文件 (*)"
        )
        if not path:
            return
        self.ed_in.setText(path)
        base, _ = os.path.splitext(path)
        self.ed_out.setText(base + ".en.srt")

    def _pick_output(self):
        path, _ = QFileDialog.getSaveFileName(self, "选择输出 SRT 路径", self.ed_out.text() or "output.en.srt", "SRT 字幕 (*.srt)")
        if path:
            self.ed_out.setText(path)

    def _start(self):
        in_p = self.ed_in.text().strip()
        if not in_p or not os.path.isfile(in_p):
            QMessageBox.warning(self, "请选择文件", "请先选择一个有效的本地视频或音频文件。")
            return
        out_p = self.ed_out.text().strip()
        fcfg = dict(self.cfg)
        if self.cmb_model.currentData():
            fcfg["model"] = self.cmb_model.currentData()
        fcfg["language"] = self.cmb_lang.currentData() or "en"

        self.txt_log.clear()
        self.prg.setValue(0)
        self.btn_start.setEnabled(False)
        self.btn_cancel.setEnabled(True)
        self.btn_open_dir.setEnabled(False)

        w = FileTranscribeWorker(fcfg, in_p, out_p, beam_size=self.spn_beam.value())
        w.status_msg.connect(self.txt_log.appendPlainText)
        w.segment_added.connect(lambda s, e, t: self.txt_log.appendPlainText(f"  {srt_time(s)} --> {srt_time(e)}  {t}"))
        w.progress_changed.connect(self.prg.setValue)
        w.done_ok.connect(self._on_done)
        w.done_err.connect(self._on_err)
        self._worker = w
        w.start()

    def _cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self.btn_cancel.setEnabled(False)

    def _on_done(self, out_p, cnt):
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        if out_p and cnt > 0:
            self._last_srt_path = out_p
            self.btn_open_dir.setEnabled(True)
            self.status_hint.emit(f"SRT 生成完成：{out_p}（共 {cnt} 条）")

    def _on_err(self, err):
        self.btn_start.setEnabled(True)
        self.btn_cancel.setEnabled(False)
        self.txt_log.appendPlainText(f"[ERROR] {err}")
        QMessageBox.warning(self, "转写失败", err)

    def _open_dir(self):
        if self._last_srt_path and os.path.exists(self._last_srt_path):
            try:
                os.startfile(os.path.dirname(os.path.abspath(self._last_srt_path)))
            except Exception:
                pass
