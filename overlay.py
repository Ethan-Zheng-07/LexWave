"""无边框置顶悬浮字幕窗。支持词级点击查词、考纲高频词高亮、已确认/预览双色渲染与拖拽防误触。"""
import ctypes
import re
from urllib.parse import quote, unquote

from PySide6.QtCore import Qt, QTimer, QPoint, Signal
from PySide6.QtGui import QFont, QColor, QGuiApplication, QRegion, QPainterPath, QPainter
from PySide6.QtWidgets import QApplication, QLabel, QMenu, QWidget

from vocab import HIGHLIGHT_LEVELS, clean_word

GWL_EXSTYLE = -20
WS_EX_TRANSPARENT = 0x00000020
WS_EX_LAYERED = 0x00080000
WS_EX_TOOLWINDOW = 0x00000080

PAD_X = 26
PAD_Y = 14
_WORD_SPLIT_RE = re.compile(r"([A-Za-z]+(?:['’-][A-Za-z]+)*)")


def _mix(hex_color, ratio):
    h = hex_color.lstrip("#")
    r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
    return f"#{int(r*ratio):02x}{int(g*ratio):02x}{int(b*ratio):02x}"


def _esc(text):
    return (text or "").replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _model_tag(name):
    n = str(name or "").replace("\\", "/").rstrip("/")
    last = n.split("/")[-1].lower()
    for key in ("turbo", "large", "medium", "small", "base", "tiny"):
        if key in last:
            return key
    return last[:12] or "?"


class _SubtitleLabel(QLabel):
    """支持单词点击与窗口左键拖拽智能区分的字幕标签。"""

    word_link_clicked = Signal(str, QPoint)
    blank_clicked = Signal()

    def __init__(self, owner):
        super().__init__(owner)
        self._owner = owner
        self._hovered_link = ""
        self._press_global = None
        self._press_link = ""
        self._dragging = False
        self.setTextFormat(Qt.RichText)
        self.setTextInteractionFlags(Qt.LinksAccessibleByMouse)
        self.setOpenExternalLinks(False)
        self.setWordWrap(True)
        self.setMouseTracking(True)
        self.setAlignment(Qt.AlignHCenter | Qt.AlignBottom)
        self.setStyleSheet("background: transparent; color: #ffffff;")
        self.linkHovered.connect(self._on_link_hovered)

    def _on_link_hovered(self, link):
        self._hovered_link = link or ""

    def enterEvent(self, e):
        self._owner._set_hovering(True)
        super().enterEvent(e)

    def leaveEvent(self, e):
        self._hovered_link = ""
        self._owner._set_hovering(False)
        super().leaveEvent(e)

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            gpos = e.globalPosition().toPoint()
            self._press_global = gpos
            self._press_link = self._hovered_link
            self._dragging = False
            self._owner._begin_drag(gpos)
            e.accept()
            return
        if e.button() == Qt.RightButton:
            self._owner._context_menu(e.globalPosition().toPoint())
            e.accept()
            return
        super().mousePressEvent(e)

    def mouseMoveEvent(self, e):
        if self._press_global is not None:
            gpos = e.globalPosition().toPoint()
            if not self._dragging and (gpos - self._press_global).manhattanLength() > 5:
                self._dragging = True
            if self._dragging:
                self._owner._update_drag(gpos)
                e.accept()
                return
        super().mouseMoveEvent(e)

    def mouseReleaseEvent(self, e):
        if e.button() == Qt.LeftButton and self._press_global is not None:
            was_dragging = self._dragging
            link = self._press_link
            gpos = e.globalPosition().toPoint()
            self._press_global = None
            self._press_link = ""
            self._dragging = False
            self._owner._end_drag()
            if not was_dragging:
                if link:
                    self.word_link_clicked.emit(link, gpos)
                else:
                    self.blank_clicked.emit()
            e.accept()
            return
        super().mouseReleaseEvent(e)

    def wheelEvent(self, e):
        self._owner.wheelEvent(e)


class SubtitleOverlay(QWidget):
    toggle_mic_requested = Signal()
    toggle_click_through_requested = Signal()
    switch_model_requested = Signal(str)
    word_clicked = Signal(str, str, QPoint)
    blank_clicked = Signal()
    highlight_level_changed = Signal(str)
    import_wordlist_requested = Signal()
    open_panel_requested = Signal(int)
    toggle_bgm_requested = Signal(bool)
    toggle_diarization_requested = Signal(bool)
    reset_speakers_requested = Signal()
    mute_speaker_toggled = Signal(str, bool)

    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.font_size = int(cfg.get("font_size", 30))
        self.base_opacity = float(cfg.get("opacity", 0.86))
        self.colors = list(cfg.get("lane_colors") or ["#7fb2ff", "#ffd479", "#8ff0c0", "#ff9ec7", "#c9a6ff"])
        self.order = []
        self.lanes = {}
        self.click_through = bool(cfg.get("click_through", False))
        self.source_kind = str(cfg.get("source_name", "system"))
        self.current_model = str(cfg.get("model", "small"))
        self.active_device = ""
        self.highlight_level = str(cfg.get("highlight_level", "off") or "off").lower()
        self.bgm_enabled = bool(cfg.get("bgm_detection", True))
        self.diar_enabled = bool(cfg.get("diarization", True))
        self._speaker_count = 0
        self._seen_speakers = []
        self._muted_speakers = set()
        self._highlight_words = frozenset()
        self._saved_words = frozenset()
        self._line_contexts = {}
        self._hovering = False
        self._card_open = False
        self._anchor_bottom = None
        self._user_placed = False
        self._user_x = None
        self._drag = None
        self._ready = False
        self._mask_size = None
        self.tag = _model_tag(self.current_model)

        self._setup_window()
        self.setWindowOpacity(self.base_opacity)
        self._build_ui()
        self._set_text("listening…", preview=True, color="#6b7280")

        self._idle = QTimer(self)
        self._idle.setSingleShot(True)
        self._idle.timeout.connect(self._go_idle)
        self._auto_hide_s = float(cfg.get("auto_hide_seconds", 12))

    # ---------- 窗口 ----------
    def _setup_window(self):
        self.setWindowFlags(Qt.Tool | Qt.FramelessWindowHint | Qt.WindowStaysOnTopHint)
        self.setAttribute(Qt.WA_ShowWithoutActivating, True)
        self.setAutoFillBackground(True)
        pal = self.palette()
        pal.setColor(pal.ColorRole.Window, QColor(4, 5, 8))
        self.setPalette(pal)
        self.setWindowTitle("听澜拾词 · LexWave")
        self.setMouseTracking(True)
        screen = QGuiApplication.primaryScreen().availableGeometry()
        self._win_width = max(520, int(screen.width() * 0.62))
        self.setFixedWidth(self._win_width)
        self._anchor_bottom = screen.bottom() - int(screen.height() * 0.07)

    def _build_ui(self):
        self.label = _SubtitleLabel(self)
        self.label.word_link_clicked.connect(self._on_word_link_clicked)
        self.label.blank_clicked.connect(self.blank_clicked.emit)

    def _font(self):
        f = QFont("Segoe UI")
        f.setPixelSize(self.font_size)
        f.setWeight(QFont.Weight.Medium)
        return f

    # ---------- 数据 ----------
    def set_word_sets(self, highlight_words, saved_words, level=None):
        self._highlight_words = frozenset(highlight_words or ())
        self._saved_words = frozenset(saved_words or ())
        if level is not None:
            self.highlight_level = str(level or "off").lower()
        self._apply()

    def set_card_open(self, is_open):
        self._card_open = bool(is_open)
        if self._card_open:
            self._wake()

    def _set_hovering(self, on):
        self._hovering = bool(on)
        if self._hovering:
            self._wake()

    def _on_word_link_clicked(self, href, gpos):
        if not href.startswith("w:"):
            return
        payload = href[2:]
        if "|" in payload:
            raw_w, line_id = payload.rsplit("|", 1)
        else:
            raw_w, line_id = payload, ""
        word = unquote(raw_w)
        ctx = self._line_contexts.get(line_id, "")
        self.word_clicked.emit(word, ctx, gpos)

    def _render_words_html(self, text, base_color, line_id, is_history=False):
        """把英文文本渲染为词级可点击 HTML，并对考纲高频词/已收藏生词着淡色高亮。"""
        if not text:
            return ""
        parts = _WORD_SPLIT_RE.split(text)
        out = []
        hl_color = _mix("#ffd479", 0.64) if is_history else "#ffd479"
        sv_color = _mix("#8ff0c0", 0.64) if is_history else "#8ff0c0"
        for idx, tok in enumerate(parts):
            if not tok:
                continue
            if idx % 2 == 1:
                low = clean_word(tok).lower()
                if low and low in self._saved_words:
                    wc = sv_color
                elif low and low in self._highlight_words:
                    wc = hl_color
                else:
                    wc = base_color
                href = f"w:{quote(tok, safe='')}|{line_id}"
                out.append(
                    f'<a href="{href}" style="text-decoration:none;color:{wc};">{_esc(tok)}</a>'
                )
            else:
                out.append(f'<span style="color:{base_color};">{_esc(tok)}</span>')
        return "".join(out)

    def _speaker_color(self, speaker):
        if not speaker:
            return self.colors[0]
        m = re.search(r"(\d+)$", str(speaker))
        idx = (int(m.group(1)) - 1) if m else 0
        return self.colors[idx % len(self.colors)]

    def _speaker_badge(self, speaker, is_history=False):
        if not speaker or not self.diar_enabled or self._speaker_count < 2:
            return ""
        c = self._speaker_color(speaker)
        if is_history:
            c = _mix(c, 0.68)
        sz = max(11, self.font_size - (12 if is_history else 10))
        return f'<span style="color:{c};font-size:{sz}px;font-weight:700;">[{_esc(speaker)}]</span>&nbsp;'

    def _ensure_lane(self, name):
        if name in self.lanes:
            return self.lanes[name]
        idx = len(self.order)
        self.order.append(name)
        self.lanes[name] = {"color": self.colors[idx % len(self.colors)],
                            "current": "", "current_speaker": "",
                            "confirmed": "", "pending": "",
                            "history": [], "preview": False,
                            "status_color": None, "bgm_active": False}
        return self.lanes[name]

    def _build_html(self):
        blocks = []
        self._line_contexts = {}
        multi = len(self.order) > 1
        line_seq = 0
        for name in self.order:
            st = self.lanes[name]
            color = st["color"]
            cur = st.get("current") or ""
            cur_sp = st.get("current_speaker") or ""
            confirmed = st.get("confirmed") or ""
            pending = st.get("pending") or ""
            bgm_on = bool(st.get("bgm_active"))
            hist = list(st.get("history") or [])
            if hist:
                last_txt = hist[-1][1] if isinstance(hist[-1], tuple) else hist[-1]
                if last_txt == cur and not bgm_on:
                    hist = hist[:-1]
            hist_color = _mix(color, 0.52)
            for item in hist[-2:]:
                sp_h, line = item if isinstance(item, tuple) else ("", item)
                lid = str(line_seq)
                line_seq += 1
                self._line_contexts[lid] = line
                badge = self._speaker_badge(sp_h, is_history=True)
                rendered = self._render_words_html(line, hist_color, lid, is_history=True)
                blocks.append(
                    f'<div style="font-size:{max(12, self.font_size - 8)}px;">{badge}{rendered}</div>'
                )
            if bgm_on and not confirmed and not pending:
                bgm_sz = max(14, self.font_size - 4)
                blocks.append(
                    f'<div style="font-size:{bgm_sz}px;color:#8ba3c7;font-style:italic;">(BGM)</div>'
                )
                continue
            if not cur and not confirmed and not pending:
                continue
            prefix = self._speaker_badge(cur_sp, is_history=False)
            if multi and not prefix:
                prefix = (f'<span style="color:{_mix(color, 0.55)};'
                          f'font-size:{max(11, self.font_size - 12)}px;">{_esc(name)}</span>&nbsp;&nbsp;')
            status_color = st.get("status_color")
            if status_color:
                body = f'<span style="color:{status_color};">{_esc(cur)}</span>'
            else:
                lid = str(line_seq)
                line_seq += 1
                full_ctx = cur or f"{confirmed} {pending}".strip()
                self._line_contexts[lid] = full_ctx
                pend_color = _mix(self._speaker_color(cur_sp) if cur_sp else color, 0.88)
                if st.get("preview"):
                    if confirmed and pending:
                        body = (self._render_words_html(confirmed, "#ffffff", lid, is_history=False)
                                + " "
                                + self._render_words_html(pending, pend_color, lid, is_history=False))
                    elif confirmed:
                        body = self._render_words_html(confirmed, "#ffffff", lid, is_history=False)
                    else:
                        body = self._render_words_html(pending or cur, pend_color, lid, is_history=False)
                else:
                    body = self._render_words_html(cur, "#ffffff", lid, is_history=False)
            blocks.append(f'<div style="font-size:{self.font_size}px;">{prefix}{body}</div>')
        return "".join(blocks) if blocks else "&nbsp;"

    def _set_text(self, text, preview=False, color=None):
        self.order = ["system"]
        self.lanes = {"system": {"color": self.colors[0], "current": text, "current_speaker": "",
                                 "confirmed": "", "pending": "",
                                 "history": [], "preview": preview,
                                 "status_color": color or "#ffffff", "bgm_active": False}}
        self._apply()

    # ---------- 排版 ----------
    def _apply_mask(self):
        size = (self.width(), self.height())
        if size == self._mask_size:
            return
        self._mask_size = size
        radius = 14
        path = QPainterPath()
        path.addRoundedRect(0.0, 0.0, float(size[0]), float(size[1]),
                            radius, radius)
        self.setMask(QRegion(path.toFillPolygon().toPolygon()))

    def _apply(self):
        self.label.setFont(self._font())
        self.label.setText(self._build_html())
        inner = self._win_width - PAD_X * 2
        h = self.label.heightForWidth(inner)
        if h <= 0:
            h = self.label.sizeHint().height()
        h = max(28, h)
        self.label.setGeometry(PAD_X, PAD_Y, inner, h)
        self.setFixedHeight(h + PAD_Y * 2)
        self._apply_mask()
        self._relayout()
        self.update()

    def _relayout(self):
        geo = self.frameGeometry()
        screen = QGuiApplication.primaryScreen().availableGeometry()
        x = self._user_x if (self._user_placed and self._user_x is not None) \
            else (screen.width() - self.width()) // 2
        y = self._anchor_bottom - geo.height()
        if y < screen.top() + 10:
            y = screen.top() + 10
        self.move(QPoint(int(x), int(y)))

    # ---------- 淡出 ----------
    def set_source_kind(self, kind):
        self.source_kind = str(kind or "system")
        self.update()

    def set_model(self, model_name):
        self.current_model = str(model_name or "small")
        self.tag = _model_tag(self.current_model)
        self.update()

    def paintEvent(self, e):
        super().paintEvent(e)
        # 左上角标模型名与当前状态（如 cpu / mic / 穿透）
        p = QPainter(self)
        f = QFont("Segoe UI")
        f.setPixelSize(11)
        p.setFont(f)
        p.setPen(QColor(115, 125, 145))
        parts = [self.tag]
        if self.active_device == "cpu":
            parts.append("cpu")
        if self.source_kind == "mic":
            parts.append("mic")
        if self.click_through:
            parts.append("穿透")
        if self.diar_enabled and self._speaker_count >= 2:
            parts.append(f"{self._speaker_count}人")
        p.drawText(9, 13, " · ".join(parts))

    def _go_idle(self):
        if self.click_through or self._hovering or self._card_open:
            return
        self.setWindowOpacity(0.3)

    def _wake(self):
        self.setWindowOpacity(self.base_opacity)
        if self._auto_hide_s > 0:
            self._idle.start(int(self._auto_hide_s * 1000))

    # ---------- 消息 ----------
    def on_message(self, msg):
        kind = msg.get("type")
        lane = msg.get("lane", "system")
        if kind == "state":
            state = msg.get("state")
            if state == "loading":
                self._ready = True
                self._set_text("model loading…", preview=True, color="#9aa4b2")
                self.show()
                self._wake()
            elif state == "ready":
                self._ready = True
                self.active_device = str(msg.get("device") or "")
                self._set_text("listening…", preview=True, color="#6b7280")
                self.show()
            elif state == "error":
                self._ready = True
                self._set_text(f"! {msg.get('error', '')}", preview=False, color="#ff6b6b")
                self.show()
        elif kind == "bgm":
            self._ready = True
            st = self._ensure_lane(lane)
            active = bool(msg.get("active"))
            st["bgm_active"] = active
            if active:
                st["confirmed"] = ""
                st["pending"] = ""
                st["preview"] = False
                st["status_color"] = None
                self._apply()
                self._wake()
            else:
                self._apply()
        elif kind == "preview":
            self._ready = True
            st = self._ensure_lane(lane)
            sp = msg.get("speaker") or ""
            if sp and sp not in self._seen_speakers:
                self._seen_speakers.append(sp)
            sc = int(msg.get("speaker_count") or 0)
            if sc > self._speaker_count:
                self._speaker_count = sc
            st["status_color"] = None
            st["current"] = msg.get("text", "")
            st["current_speaker"] = sp
            st["confirmed"] = msg.get("confirmed", "")
            st["pending"] = msg.get("pending", "")
            st["preview"] = True
            if st["current"] or st["confirmed"] or st["pending"]:
                st["bgm_active"] = False
                self._wake()
            self._apply()
        elif kind == "final":
            self._ready = True
            st = self._ensure_lane(lane)
            new_text = msg.get("text", "")
            if not new_text:
                return
            sp = msg.get("speaker") or ""
            if sp and sp not in self._seen_speakers:
                self._seen_speakers.append(sp)
            sc = int(msg.get("speaker_count") or 0)
            if sc > self._speaker_count:
                self._speaker_count = sc
            st["bgm_active"] = False
            st["status_color"] = None
            st["history"] = ((st.get("history") or []) + [(sp, new_text)])[-4:]
            st["current"] = new_text
            st["current_speaker"] = sp
            st["confirmed"] = ""
            st["pending"] = ""
            st["preview"] = False
            self._apply()
            self._wake()
        elif kind == "clear":
            if lane in self.lanes:
                self.lanes[lane]["current"] = ""
                self.lanes[lane]["current_speaker"] = ""
                self.lanes[lane]["confirmed"] = ""
                self.lanes[lane]["pending"] = ""
                self.lanes[lane]["history"] = []
                self.lanes[lane]["status_color"] = None
                self.lanes[lane]["bgm_active"] = False
            self._apply()

    def reset_speakers_ui(self):
        self._speaker_count = 0
        self._seen_speakers = []
        self._muted_speakers.clear()
        for st in self.lanes.values():
            st["current_speaker"] = ""
        self._apply()

    # ---------- 交互 ----------
    def apply_click_through(self, on):
        self.click_through = bool(on)
        if self.isVisible():
            try:
                hwnd = int(self.winId())
                user32 = ctypes.windll.user32
                ex = user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
                if on:
                    ex |= WS_EX_TRANSPARENT | WS_EX_LAYERED | WS_EX_TOOLWINDOW
                else:
                    ex &= ~WS_EX_TRANSPARENT
                user32.SetWindowLongW(hwnd, GWL_EXSTYLE, ex)
            except Exception:
                pass
        self.cfg["click_through"] = self.click_through
        self.update()

    def set_font_size(self, delta):
        self.font_size = max(14, min(72, self.font_size + delta))
        self.cfg["font_size"] = self.font_size
        self._apply()

    def apply_appearance(self, cfg):
        """从主控面板设置实时更新字号、透明度与空闲淡出时间。"""
        self.font_size = max(14, min(72, int(cfg.get("font_size", self.font_size))))
        self.base_opacity = max(0.2, min(1.0, float(cfg.get("opacity", self.base_opacity))))
        self._auto_hide_s = float(cfg.get("auto_hide_seconds", self._auto_hide_s))
        self.bgm_enabled = bool(cfg.get("bgm_detection", self.bgm_enabled))
        self.diar_enabled = bool(cfg.get("diarization", self.diar_enabled))
        self.setWindowOpacity(self.base_opacity)
        self._apply()
        self._wake()

    def _context_menu(self, pos):
        import config as cfgmod

        menu = QMenu(self)
        menu.setStyleSheet(
            "QMenu { background:#1a1d24; color:#e8eaf0; border:1px solid #3a4050;"
            " padding:4px; }"
            "QMenu::item { padding:6px 26px; }"
            "QMenu::item:selected { background:#2e3648; }"
        )
        act_panel = menu.addAction("打开主控面板 (Ctrl+Alt+O)")
        act_vocab = menu.addAction("查看生词本…")
        menu.addSeparator()

        models = cfgmod.list_local_models()
        if not any("small" in name.lower() for name, _ in models):
            models.append(("small (缓存)", "small"))
        cur_key = cfgmod.normalize_model_key(self.current_model)
        model_actions = {}
        if models:
            sub = menu.addMenu("切换模型")
            for label, val in models:
                prefix = "✓ " if cfgmod.normalize_model_key(val) == cur_key else "   "
                act = sub.addAction(f"{prefix}{label}")
                model_actions[act] = val

        hl_sub = menu.addMenu("词表高亮")
        hl_actions = {}
        for code, title in HIGHLIGHT_LEVELS:
            prefix = "✓ " if code == self.highlight_level else "   "
            act = hl_sub.addAction(f"{prefix}{title}")
            hl_actions[act] = code
        hl_sub.addSeparator()
        act_import_wl = hl_sub.addAction("导入自定义词表 (.txt/.csv/.docx)…")

        sc_sub = menu.addMenu("场景与说话人")
        act_bgm = sc_sub.addAction(f"{'✓ ' if self.bgm_enabled else '   '}音乐 / 伴唱识别显示 (BGM)")
        act_diar = sc_sub.addAction(f"{'✓ ' if self.diar_enabled else '   '}实时说话人分离 (本地 Diarization)")
        act_reset_sp = sc_sub.addAction("重置说话人编号 (回 S1)")
        mute_actions = {}
        if self._seen_speakers:
            sc_sub.addSeparator()
            for sp in self._seen_speakers:
                muted = sp in self._muted_speakers
                act = sc_sub.addAction(f"{'🔇 取消屏蔽 ' if muted else '   屏蔽说话人 '}{sp}")
                mute_actions[act] = (sp, not muted)
        menu.addSeparator()

        act_source = menu.addAction("切回系统声" if self.source_kind == "mic" else "切到麦克风")
        act_click = menu.addAction("关闭点击穿透" if self.click_through else "开启点击穿透")
        menu.addSeparator()
        act_toggle = menu.addAction("隐藏")
        menu.addSeparator()
        act_quit = menu.addAction("退出")
        chosen = menu.exec(pos)
        if chosen == act_panel:
            self.open_panel_requested.emit(0)
        elif chosen == act_vocab:
            self.open_panel_requested.emit(2)
        elif chosen in model_actions:
            self.switch_model_requested.emit(model_actions[chosen])
        elif chosen in hl_actions:
            self.highlight_level_changed.emit(hl_actions[chosen])
        elif chosen == act_import_wl:
            self.import_wordlist_requested.emit()
        elif chosen == act_bgm:
            self.bgm_enabled = not self.bgm_enabled
            self.toggle_bgm_requested.emit(self.bgm_enabled)
        elif chosen == act_diar:
            self.diar_enabled = not self.diar_enabled
            self.toggle_diarization_requested.emit(self.diar_enabled)
            self._apply()
        elif chosen == act_reset_sp:
            self.reset_speakers_ui()
            self.reset_speakers_requested.emit()
        elif chosen in mute_actions:
            sp, new_m = mute_actions[chosen]
            if new_m:
                self._muted_speakers.add(sp)
            else:
                self._muted_speakers.discard(sp)
            self.mute_speaker_toggled.emit(sp, new_m)
        elif chosen == act_source:
            self.toggle_mic_requested.emit()
        elif chosen == act_click:
            self.toggle_click_through_requested.emit()
        elif chosen == act_toggle:
            self.hide()
        elif chosen == act_quit:
            app = QApplication.instance()
            if app is not None:
                # 菜单卡在嵌套事件循环里，直接 quit 会被吞，延后一拍
                QTimer.singleShot(0, app.quit)

    def _begin_drag(self, global_pos):
        self._drag = global_pos - self.frameGeometry().topLeft()

    def _update_drag(self, global_pos):
        if self._drag is not None:
            p = global_pos - self._drag
            self.move(p)
            self._user_placed = True
            self._user_x = p.x()
            self._anchor_bottom = p.y() + self.height()
            self._wake()

    def _end_drag(self):
        self._drag = None

    def mousePressEvent(self, e):
        if e.button() == Qt.LeftButton:
            self._begin_drag(e.globalPosition().toPoint())
        elif e.button() == Qt.RightButton:
            self._context_menu(e.globalPosition().toPoint())

    def mouseMoveEvent(self, e):
        self._update_drag(e.globalPosition().toPoint())

    def mouseReleaseEvent(self, e):
        self._end_drag()

    def wheelEvent(self, e):
        self.set_font_size(2 if e.angleDelta().y() > 0 else -2)
