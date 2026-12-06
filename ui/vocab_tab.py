"""Tab 3：生词本管理、个人笔记编辑与 CSV/Anki 导出。"""
import time

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFileDialog, QFrame, QHBoxLayout, QHeaderView, QLabel, QLineEdit,
    QMessageBox, QPushButton, QSplitter, QTableWidget, QTableWidgetItem,
    QVBoxLayout, QWidget,
)

from vocab import TAG_LABELS


class VocabTab(QWidget):
    vocab_changed = Signal()
    import_wordlist_requested = Signal()
    status_hint = Signal(str)

    def __init__(self, store):
        super().__init__()
        self.store = store
        self._rows = []
        self._selected_word = ""
        self._build_ui()

    def _build_ui(self):
        lay = QVBoxLayout(self)
        lay.setContentsMargins(14, 14, 14, 14)
        lay.setSpacing(10)

        bar = QHBoxLayout()
        self.ed_search = QLineEdit()
        self.ed_search.setPlaceholderText("搜索单词、中文释义、原句或笔记…")
        self.ed_search.textChanged.connect(self.refresh)
        self.lbl_count = QLabel("共 0 词")
        self.lbl_count.setStyleSheet("color:#8ff0c0; font-weight:600; padding:0 6px;")
        btn_csv = QPushButton("导出 CSV (Excel)")
        btn_csv.clicked.connect(self._export_csv)
        btn_anki = QPushButton("导出 Anki (.tsv)")
        btn_anki.setObjectName("PrimaryBtn")
        btn_anki.clicked.connect(self._export_anki)
        btn_imp = QPushButton("导入自定义高亮词表…")
        btn_imp.clicked.connect(self.import_wordlist_requested.emit)
        for w in (self.ed_search, self.lbl_count, btn_csv, btn_anki, btn_imp):
            bar.addWidget(w)
        lay.addLayout(bar)

        splitter = QSplitter(Qt.Vertical)
        self.tbl = QTableWidget(0, 6)
        self.tbl.setHorizontalHeaderLabels(["单词", "音标", "考纲标签", "中文释义", "次数", "收藏时间"])
        self.tbl.setAlternatingRowColors(True)
        self.tbl.setSelectionBehavior(QTableWidget.SelectRows)
        self.tbl.setEditTriggers(QTableWidget.NoEditTriggers)
        self.tbl.verticalHeader().setVisible(False)
        vh = self.tbl.horizontalHeader()
        vh.setSectionResizeMode(0, QHeaderView.ResizeToContents)
        vh.setSectionResizeMode(1, QHeaderView.ResizeToContents)
        vh.setSectionResizeMode(2, QHeaderView.ResizeToContents)
        vh.setSectionResizeMode(3, QHeaderView.Stretch)
        vh.setSectionResizeMode(4, QHeaderView.ResizeToContents)
        vh.setSectionResizeMode(5, QHeaderView.ResizeToContents)
        self.tbl.itemSelectionChanged.connect(self.on_selected)
        splitter.addWidget(self.tbl)

        detail = QFrame()
        detail.setObjectName("MetricCard")
        dl = QVBoxLayout(detail)
        dl.setContentsMargins(14, 10, 14, 10)
        dl.setSpacing(6)
        self.lbl_head = QLabel("选中上方任意生词查看原句上下文与个人笔记")
        self.lbl_head.setStyleSheet("font-size:15px; font-weight:700; color:#ffffff;")
        self.lbl_trans = QLabel("")
        self.lbl_trans.setWordWrap(True)
        self.lbl_trans.setStyleSheet("color:#dbe4f3;")
        self.lbl_ctx = QLabel("")
        self.lbl_ctx.setWordWrap(True)
        self.lbl_ctx.setStyleSheet("color:#ffd479; font-style:italic;")
        dl.addWidget(self.lbl_head)
        dl.addWidget(self.lbl_trans)
        dl.addWidget(self.lbl_ctx)

        nbar = QHBoxLayout()
        self.ed_note = QLineEdit()
        self.ed_note.setPlaceholderText("添加记忆笔记或例句补充…")
        self.btn_save_note = QPushButton("保存笔记")
        self.btn_save_note.clicked.connect(self.save_note)
        self.btn_del = QPushButton("移出生词本")
        self.btn_del.setObjectName("DangerBtn")
        self.btn_del.clicked.connect(self.delete_selected)
        nbar.addWidget(self.ed_note, 1)
        nbar.addWidget(self.btn_save_note)
        nbar.addWidget(self.btn_del)
        dl.addLayout(nbar)
        splitter.addWidget(detail)
        splitter.setSizes([380, 160])
        lay.addWidget(splitter, 1)

    def refresh(self):
        rows = self.store.list_vocab(search=self.ed_search.text(), limit=500)
        self._rows = rows
        self.lbl_count.setText(f"共 {self.store.vocab_count()} 词")
        self.tbl.setRowCount(len(rows))
        for r_idx, r in enumerate(rows):
            tags_disp = " ".join(TAG_LABELS.get(t, t) for t in (r["tags"] or "").split() if t in TAG_LABELS)
            trans_1l = (r["translation"] or "").replace("\n", " ; ")
            tstr = time.strftime("%m-%d %H:%M", time.localtime(r["updated_at"]))
            self.tbl.setItem(r_idx, 0, QTableWidgetItem(r["display"]))
            self.tbl.setItem(r_idx, 1, QTableWidgetItem(f"/{r['phonetic']}/" if r["phonetic"] else ""))
            self.tbl.setItem(r_idx, 2, QTableWidgetItem(tags_disp))
            self.tbl.setItem(r_idx, 3, QTableWidgetItem(trans_1l))
            self.tbl.setItem(r_idx, 4, QTableWidgetItem(str(r["lookup_count"])))
            self.tbl.setItem(r_idx, 5, QTableWidgetItem(tstr))

    def on_selected(self):
        row = self.tbl.currentRow()
        if row < 0 or row >= len(self._rows):
            return
        r = self._rows[row]
        self._selected_word = r["word"]
        phon = f"  /{r['phonetic']}/" if r["phonetic"] else ""
        self.lbl_head.setText(f"{r['display']}{phon}")
        self.lbl_trans.setText(r["translation"] or "暂无释义")
        self.lbl_ctx.setText(f"原句：{r['context']}" if r["context"] else "（未记录原句上下文）")
        self.ed_note.setText(r["note"] or "")

    def save_note(self):
        if not self._selected_word:
            return
        self.store.update_note(self._selected_word, self.ed_note.text())
        self.refresh()
        self.status_hint.emit(f"已保存「{self._selected_word}」的笔记。")

    def delete_selected(self):
        if not self._selected_word:
            return
        word = self._selected_word
        self.store.unsave_word(word)
        self._selected_word = ""
        self.lbl_head.setText("已移出生词本")
        self.lbl_trans.setText("")
        self.lbl_ctx.setText("")
        self.ed_note.setText("")
        self.refresh()
        self.vocab_changed.emit()

    def _export_csv(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出生词本 CSV", "lexwave_vocab.csv", "CSV 表格 (*.csv)")
        if not path:
            return
        cnt = self.store.export_vocab_csv(path)
        QMessageBox.information(self, "导出完成", f"已导出 {cnt} 个生词（Excel 直接打开无乱码）：\n{path}")

    def _export_anki(self):
        path, _ = QFileDialog.getSaveFileName(self, "导出 Anki 卡片", "lexwave_anki.tsv", "Anki TSV (*.tsv *.txt)")
        if not path:
            return
        cnt = self.store.export_vocab_anki(path)
        QMessageBox.information(self, "导出完成", f"已导出 {cnt} 张 Anki 卡片（制表符分隔，含原句上下文）：\n{path}")
