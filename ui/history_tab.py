"""Tab 2：实时字幕历史检索、复制与 TXT/SRT 导出。"""
import os
import time

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QApplication, QFileDialog, QHBoxLayout, QHeaderView, QLineEdit,
    QMessageBox, QPushButton, QTableWidget, QTableWidgetItem, QVBoxLayout, QWidget,
)


class HistoryTab(QWidget):
    status_hint = Signal(str)

    def __init__(self, store):
        super().__init__()
        self.store = store
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        bar = QHBoxLayout()
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("按关键词搜索历史英文字幕…")
        self.ed_search.textChanged.connect(self.refresh)
        btn_ref = QPushButton("刷新")
        btn_ref.clicked.connect(self.refresh)
        btn_copy = QPushButton("复制选中句")
        btn_copy.clicked.connect(self.copy_selected)
        btn_txt = QPushButton("导出 TXT")
        btn_txt.clicked.connect(self._export_txt)
        btn_srt = QPushButton("导出 SRT")
        btn_srt.clicked.connect(self._export_srt)
        btn_clr = QPushButton("清空历史")
        btn_clr.setObjectName("DangerBtn")
        btn_clr.clicked.connect(self._clear)
        for w in (self.ed_search, btn_ref, btn_copy, btn_txt, btn_srt, btn_clr):
            bar.addWidget(w)
        lay.addLayout(bar)

        self.tbl = QTableWidget(0, 4)
        self.tbl.setHorizontalHeaderLabels(["时间", "时长", "英文字幕内容", "模型"])
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl.verticalHeader().setVisible(False)
        hh = self.tbl.horizontalHeader()
        hh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        hh.setSectionResizeMode(2, QHeaderView.Stretch)
        hh.setSectionResizeMode(3, QHeaderView.ResizeToContents)
        self.tbl.itemDoubleClicked.connect(lambda _it: self.copy_selected())
        lay.addWidget(self.tbl, 1)

    def refresh(self):
        rows = self.store.list_history(search=self.ed_search.text(), limit=300)
        self.tbl.setRowCount(len(rows))
        for r_idx, r in enumerate(rows):
            tstr = time.strftime("%m-%d %H:%M:%S", time.localtime(r["ts"]))
            dur = f"{float(r['seconds'] or 0):.1f}s"
            mname = os.path.basename(str(r["model"] or "").replace("\\", "/").rstrip("/"))
            self.tbl.setItem(r_idx, 0, QTableWidgetItem(tstr))
            self.tbl.setItem(r_idx, 1, QTableWidgetItem(dur))
            self.tbl.setItem(r_idx, 2, QTableWidgetItem(r["text"]))
            self.tbl.setItem(r_idx, 3, QTableWidgetItem(mname))

    def copy_selected(self):
        row = self.tbl.currentRow()
        if row < 0:
            return
        it = self.tbl.item(row, 2)
        if it is not None and QApplication.clipboard():
            QApplication.clipboard().setText(it.text())
            self.status_hint.emit("已复制选中字幕到剪贴板。")

    def _export_txt(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出历史字幕 TXT", "lexwave_history.txt", "文本文件 (*.txt)")
        if not path:
            return
        cnt = self.store.export_history_txt(path)
        QMessageBox.information(self, "导出完成", f"已导出 {cnt} 条历史字幕至：\n{path}")

    def _export_srt(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出历史字幕 SRT", "lexwave_history.srt", "SRT 字幕 (*.srt)")
        if not path:
            return
        cnt = self.store.export_history_srt(path)
        QMessageBox.information(self, "导出完成", f"已导出 {cnt} 条 SRT 字幕至：\n{path}")

    def _clear(self):
        ans = QMessageBox.question(self, "确认清空", "确定要清空全部历史字幕记录吗？此操作不可撤销。")
        if ans == QMessageBox.Yes:
            self.store.clear_history()
            self.refresh()
            self.status_hint.emit("历史字幕已清空。")
