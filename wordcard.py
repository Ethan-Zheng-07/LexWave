"""悬浮离线词卡弹窗：点击字幕中的任意英文单词即刻展示音标、释义、考纲标签与一键收藏。"""
import re

from PySide6.QtCore import Qt, QPoint, QTimer, Signal
from PySide6.QtGui import QGuiApplication, QPainterPath, QRegion
from PySide6.QtWidgets import (
    QApplication, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget,
)

from vocab import WordEntry, clean_word


def _esc(text):
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _highlight_in_context(sentence, word):
    s = (sentence or "").strip()
    if not s:
        return ""
    target = clean_word(word)
    if not target:
        return _esc(s)
    pat = re.compile(rf"(\b{re.escape(target)}\b)", re.IGNORECASE)
    parts = pat.split(s)
    out = []
    for idx, p in enumerate(parts):
        if idx % 2 == 1:
            out.append(f'<b style="color:#ffd479;">{_esc(p)}</b>')
        else:
            out.append(_esc(p))
    return "".join(out)


class WordCardPopup(QWidget):
    """无边框置顶离线词典卡片，支持一键收藏/取消生词和复制释义。"""

    save_toggled = Signal(object, str, bool)  # (WordEntry, context, now_saved)
    closed = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        self._entry = None
        self._context = ""
        self._saved = False
        self._mask_size = None

        self.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setFixedWidth(380)
        self.setStyleSheet(
            "QWidget#WordCardRoot { background:#141923; border:1px solid #303c52; border-radius:12px; }"
            "QLabel { background:transparent; color:#e8edf5; }"
            "QPushButton { background:#222a3a; color:#dbe3f0; border:1px solid #36435c;"
            " border-radius:6px; padding:5px 12px; font-size:12px; }"
            "QPushButton:hover { background:#2d384d; }"
            "QPushButton#BtnClose { background:transparent; border:none; color:#8a96ab;"
            " font-size:16px; padding:0px 6px; }"
            "QPushButton#BtnClose:hover { color:#ffffff; }"
        )

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self.root = QWidget(self)
        self.root.setObjectName("WordCardRoot")
        outer.addWidget(self.root)

        lay = QVBoxLayout(self.root)
        lay.setContentsMargins(16, 12, 14, 12)
        lay.setSpacing(7)

        # 顶栏：词头 + 音标 + 关闭
        top = QHBoxLayout()
        top.setSpacing(8)
        self.lbl_word = QLabel()
        self.lbl_word.setStyleSheet("font-size:20px; font-weight:700; color:#ffffff;")
        self.lbl_phon = QLabel()
        self.lbl_phon.setStyleSheet("font-size:13px; color:#8fb3e8;")
        top.addWidget(self.lbl_word)
        top.addWidget(self.lbl_phon)
        top.addStretch(1)
        self.btn_close = QPushButton("×")
        self.btn_close.setObjectName("BtnClose")
        self.btn_close.setCursor(Qt.PointingHandCursor)
        self.btn_close.clicked.connect(self.hide)
        top.addWidget(self.btn_close)
        lay.addLayout(top)

        # 词形还原提示（如：原型: run ← running）
        self.lbl_lemma = QLabel()
        self.lbl_lemma.setStyleSheet("font-size:11px; color:#8c98ad;")
        self.lbl_lemma.hide()
        lay.addWidget(self.lbl_lemma)

        # 考纲与星级标签
        self.lbl_tags = QLabel()
        self.lbl_tags.setTextFormat(Qt.RichText)
        self.lbl_tags.setWordWrap(True)
        self.lbl_tags.hide()
        lay.addWidget(self.lbl_tags)

        # 中文释义
        self.lbl_trans = QLabel()
        self.lbl_trans.setWordWrap(True)
        self.lbl_trans.setStyleSheet("font-size:13.5px; color:#e6ecf5; line-height:1.4;")
        lay.addWidget(self.lbl_trans)

        # 原句上下文
        self.lbl_ctx = QLabel()
        self.lbl_ctx.setTextFormat(Qt.RichText)
        self.lbl_ctx.setWordWrap(True)
        self.lbl_ctx.setStyleSheet(
            "background:#1b2230; color:#9eabc0; border-radius:6px;"
            " padding:6px 9px; font-size:12px;"
        )
        self.lbl_ctx.hide()
        lay.addWidget(self.lbl_ctx)

        # 底部操作栏
        bar = QHBoxLayout()
        bar.setSpacing(8)
        self.btn_save = QPushButton("☆ 收藏生词")
        self.btn_save.setCursor(Qt.PointingHandCursor)
        self.btn_save.clicked.connect(self._on_toggle_save)
        self.btn_copy = QPushButton("复制释义")
        self.btn_copy.setCursor(Qt.PointingHandCursor)
        self.btn_copy.clicked.connect(self._on_copy)
        bar.addWidget(self.btn_save)
        bar.addWidget(self.btn_copy)
        bar.addStretch(1)
        lay.addLayout(bar)

    def _apply_mask(self):
        size = (self.width(), self.height())
        if size == self._mask_size:
            return
        self._mask_size = size
        path = QPainterPath()
        path.addRoundedRect(0.0, 0.0, float(size[0]), float(size[1]), 12.0, 12.0)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))

    def _refresh_save_btn(self):
        if self._saved:
            self.btn_save.setText("★ 已收藏")
            self.btn_save.setStyleSheet(
                "QPushButton { background:#1d3b32; color:#8ff0c0; border:1px solid #35755e;"
                " border-radius:6px; padding:5px 12px; font-size:12px; font-weight:600; }"
                "QPushButton:hover { background:#244a3f; }"
            )
        else:
            self.btn_save.setText("☆ 收藏生词")
            self.btn_save.setStyleSheet("")

    def show_entry(self, entry, raw_word, context, is_saved, anchor_global, overlay_top_y=None):
        """展示查词结果并智能定位到字幕条上方。"""
        cleaned = clean_word(raw_word)
        if entry is None:
            entry = WordEntry(
                word=cleaned.lower() or raw_word.lower(),
                display=cleaned or raw_word,
                queried=cleaned or raw_word,
                translation="离线词库暂未收录该词（仍可收藏原句至生词本）",
            )
        self._entry = entry
        self._context = (context or "").strip()
        self._saved = bool(is_saved)

        self.lbl_word.setText(entry.display)
        if entry.phonetic:
            self.lbl_phon.setText(f"/{entry.phonetic}/")
            self.lbl_phon.show()
        else:
            self.lbl_phon.hide()

        if entry.is_redirect:
            self.lbl_lemma.setText(f"词形还原：{entry.queried}  →  {entry.display}")
            self.lbl_lemma.show()
        else:
            self.lbl_lemma.hide()

        tags = entry.formatted_tags()
        if tags:
            pills = " ".join(
                f'<span style="background:#242e42;color:#ffd479;padding:1px 6px;'
                f'font-size:11px;">&nbsp;{_esc(t)}&nbsp;</span>'
                for t in tags[:6]
            )
            self.lbl_tags.setText(pills)
            self.lbl_tags.show()
        else:
            self.lbl_tags.hide()

        trans_lines = [ln.strip() for ln in (entry.translation or "").splitlines() if ln.strip()]
        self.lbl_trans.setText("\n".join(trans_lines[:5]) or "暂无中文释义")

        if self._context:
            self.lbl_ctx.setText(_highlight_in_context(self._context, entry.queried))
            self.lbl_ctx.show()
        else:
            self.lbl_ctx.hide()

        self.btn_copy.setText("复制释义")
        self._refresh_save_btn()
        self.adjustSize()
        self._apply_mask()

        # 定位在点击词上方（优先贴字幕窗顶边之上），并自动限制在屏幕可视区内
        screen = QGuiApplication.primaryScreen().availableGeometry()
        x = int(anchor_global.x() - self.width() // 2)
        x = max(screen.left() + 8, min(x, screen.right() - self.width() - 8))
        ref_top = overlay_top_y if overlay_top_y is not None else anchor_global.y()
        y = int(ref_top - self.height() - 10)
        if y < screen.top() + 8:
            y = min(screen.bottom() - self.height() - 8, int(anchor_global.y() + 26))
        self.move(QPoint(x, y))
        self.show()
        self.raise_()

    def _on_toggle_save(self):
        if self._entry is None:
            return
        self._saved = not self._saved
        self._refresh_save_btn()
        self.save_toggled.emit(self._entry, self._context, self._saved)

    def _on_copy(self):
        if self._entry is None:
            return
        parts = [self._entry.display]
        if self._entry.phonetic:
            parts.append(f"[{self._entry.phonetic}]")
        if self._entry.translation:
            parts.append(self._entry.translation.replace("\n", " ; "))
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText("  ".join(parts))
        self.btn_copy.setText("已复制 ✓")
        QTimer.singleShot(1200, lambda: self.btn_copy.setText("复制释义"))

    def keyPressEvent(self, e):
        if e.key() == Qt.Key_Escape:
            self.hide()
            return
        super().keyPressEvent(e)

    def hideEvent(self, e):
        super().hideEvent(e)
        self.closed.emit()
