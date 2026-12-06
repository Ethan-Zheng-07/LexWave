"""听澜拾词 (LexWave) — 本地离线实时英文字幕与精听助手。

用法：
  python app.py                 系统声实时字幕
  python app.py --mic           麦克风实时字幕
  python app.py --list          列出音频设备
  python app.py --file a.mp4    给本地视频生成 SRT
"""
import argparse
import os
import sys
import threading

# 冻结态 (.exe) 子进程分发：必须在 import PySide6 之前执行，严格隔离 Qt 与 Windows COM 线程模型
if len(sys.argv) >= 2 and sys.argv[1] == "--audio-worker":
    sys.argv = [sys.argv[0]] + sys.argv[2:]
    import audio_worker
    sys.exit(audio_worker.main() or 0)

if len(sys.argv) >= 2 and sys.argv[1] == "--scan-devices":
    import json
    from audio import list_loopbacks, list_mics
    print(json.dumps({"loopbacks": list_loopbacks(), "mics": list_mics()}, ensure_ascii=True), flush=True)
    sys.exit(0)

from PySide6.QtCore import QObject, Signal, Qt
from PySide6.QtWidgets import QApplication, QFileDialog, QMenu, QMessageBox, QSystemTrayIcon

import config as cfgmod
from audio import AudioCapture, list_loopbacks, list_mics, list_speakers
from engine import StreamWorker
from hotkeys import start as start_hotkeys, MOD_ALT, MOD_CONTROL, VK
from overlay import SubtitleOverlay
from ui.panel import ControlPanel
from ui.theme import make_app_icon
from vocab import OfflineDict, StudyStore, clean_word
from wordcard import WordCardPopup


class Bridge(QObject):
    message = Signal(dict)
    hotkey = Signal(str)
    hotkeys_ready = Signal(list, list)


def parse_args():
    p = argparse.ArgumentParser(description="English realtime subtitles")
    p.add_argument("--mic", action="store_true", help="use microphone instead of system audio")
    p.add_argument("--device", default="", help="input device id or name")
    p.add_argument("--model", default="", help="model alias or local path")
    p.add_argument("--language", default="", help="en / auto")
    p.add_argument("--list", action="store_true", help="list audio devices")
    p.add_argument("--file", default="", help="generate SRT for a local video/audio file")
    p.add_argument("--out", default="", help="output SRT path")
    return p.parse_args()


def print_devices():
    print("== speakers ==")
    for d in list_speakers():
        print(f"  {d['name']}")
    print("== loopback ==")
    for d in list_loopbacks():
        print(f"  {d['name']}")
    print("== microphones ==")
    for d in list_mics():
        print(f"  {d['name']}")


def _acquire_single_instance():
    """同一份代码只允许一个实例；不同目录（不同版本）可以各开一个对比。"""
    try:
        import ctypes
        import hashlib
        key = hashlib.md5(
            os.path.abspath(cfgmod.APP_DIR).lower().encode("utf-8")
        ).hexdigest()[:10]
        kernel32 = ctypes.windll.kernel32
        handle = kernel32.CreateMutexW(None, False, f"Local\\EnglishSubs_{key}")
        if not handle:
            return None
        if kernel32.GetLastError() == 183:  # ERROR_ALREADY_EXISTS
            kernel32.CloseHandle(handle)
            return None
        return handle
    except Exception:
        return object()  # 非 Windows 或异常时不阻塞


def _warn_already_running():
    try:
        import ctypes
        ctypes.windll.user32.MessageBoxW(
            0, "听澜拾词 (LexWave) 已经在运行了。\n如果看不到字幕窗，按 Ctrl+Alt+S；按 Ctrl+Alt+O 或点右下角托盘图标打开主控面板。",
            "听澜拾词 · LexWave", 0x00000040)
    except Exception:
        print("already running", file=sys.stderr)


def main():
    args = parse_args()
    if args.list:
        print_devices()
        return

    cfg = cfgmod.load_config()
    if args.model:
        cfg["model"] = args.model
    if args.language:
        cfg["language"] = args.language
    if args.mic:
        cfg["source_name"] = "mic"
    if args.file:
        from filemode import run_file_mode
        run_file_mode(cfg, args.file, args.out)
        return

    lock = _acquire_single_instance()
    if lock is None:
        _warn_already_running()
        return

    app = QApplication(sys.argv)
    app.setQuitOnLastWindowClosed(False)
    app_icon = make_app_icon()
    app.setWindowIcon(app_icon)

    dict_db = OfflineDict()
    store = StudyStore()

    overlay = SubtitleOverlay(cfg)
    word_card = WordCardPopup()
    panel = ControlPanel(cfg, dict_db, store)

    def refresh_highlights():
        level = str(cfg.get("highlight_level", "off") or "off").lower()
        custom = store.get_custom_words() if level == "custom" else None
        hl = dict_db.get_highlight_set(level, custom_words=custom)
        saved = store.saved_words_set()
        if saved and dict_db.available:
            saved = dict_db._expand_inflections(saved)
        overlay.set_word_sets(hl, saved, level=level)

    refresh_highlights()
    overlay.show()
    if cfg.get("click_through", False):
        overlay.apply_click_through(True)

    bridge = Bridge()
    worker = StreamWorker(cfg, lane="system", emit=bridge.message.emit)

    state = {"capture": None, "started": False, "kind": cfg.get("source_name", "system")}

    def on_capture_error(err):
        bridge.message.emit({"type": "state", "state": "error", "lane": "system",
                             "error": err})

    def start_capture():
        if state["capture"] is not None:
            return
        kind = state["kind"]
        device_id = cfg.get("input_device" if kind == "system" else "mic_device") or args.device
        cap = AudioCapture(worker.audio_q, kind=kind, device_id=device_id or None,
                           on_error=on_capture_error)
        cap.start()
        state["capture"] = cap

    def handle_message(msg):
        overlay.on_message(msg)
        if msg.get("type") == "final" and msg.get("text"):
            try:
                store.add_history(
                    msg["text"],
                    lane=msg.get("speaker") or msg.get("lane", "system"),
                    seconds=msg.get("seconds", 0.0),
                    model=cfg.get("model", ""),
                    ts=msg.get("ts"),
                )
            except Exception:
                pass
        elif msg.get("type") == "state" and msg.get("state") == "ready" and not state["started"]:
            state["started"] = True
            start_capture()
            missing_aux = []
            if msg.get("bgm_ready") is False and cfg.get("bgm_detection", True):
                missing_aux.append("BGM 音乐/伴唱")
            if msg.get("diar_ready") is False and cfg.get("diarization", True):
                missing_aux.append("说话人分离")
            if missing_aux and tray is not None:
                tray.showMessage(
                    "听澜拾词 · 辅助模型未安装",
                    f"{'、'.join(missing_aux)}模型未找到（models\\aux_models\\），对应功能暂不可用。",
                    QSystemTrayIcon.MessageIcon.Warning,
                    5000,
                )
        panel.on_message(msg)

    bridge.message.connect(handle_message, Qt.QueuedConnection)

    def switch_source(kind):
        old = state["capture"]
        if old is not None:
            old.stop()
            try:
                old.join(timeout=1.0)
            except Exception:
                pass
        worker.reset_stream()
        worker.reset_speakers()
        overlay.reset_speakers_ui()
        state["capture"] = None
        state["kind"] = kind
        cfg["source_name"] = kind
        overlay.set_source_kind(kind)
        panel.sync_from_config(cfg)
        bridge.message.emit({"type": "preview", "lane": "system", "text": "", "active": False})
        start_capture()

    def on_hotkey(name):
        if name == "toggle":
            show = not overlay.isVisible()
            overlay.setVisible(show)
            if not show:
                word_card.hide()
            elif overlay.click_through:
                overlay.apply_click_through(True)
        elif name == "click":
            new_ct = not overlay.click_through
            overlay.apply_click_through(new_ct)
            panel.sync_from_config(cfg)
            if new_ct:
                word_card.hide()
        elif name == "font_up":
            overlay.set_font_size(2)
            panel.sync_from_config(cfg)
        elif name == "font_down":
            overlay.set_font_size(-2)
            panel.sync_from_config(cfg)
        elif name == "mic":
            switch_source("mic" if state["kind"] != "mic" else "system")
        elif name == "panel":
            panel.open_tab(0)
        elif name == "quit":
            shutdown(app)

    def switch_model(model_value):
        if cfgmod.normalize_model_key(model_value) == cfgmod.normalize_model_key(cfg.get("model", "")):
            return
        cfg["model"] = model_value
        try:
            cfgmod.save_config(cfg)
        except Exception:
            pass
        overlay.set_model(model_value)
        panel.sync_from_config(cfg)
        worker.switch_model(model_value)

    def on_word_clicked(raw_word, context, gpos):
        entry = dict_db.lookup(raw_word)
        key = entry.word if entry is not None else clean_word(raw_word).lower()
        saved = store.is_saved(key) if key else False
        word_card.show_entry(
            entry, raw_word, context, saved, gpos,
            overlay_top_y=overlay.frameGeometry().top(),
        )
        overlay.set_card_open(True)

    def on_save_toggled(entry, context, now_saved):
        if now_saved:
            store.save_word(entry, context=context)
        else:
            store.unsave_word(entry.word)
        refresh_highlights()
        panel.refresh_vocab()

    def on_highlight_changed(level):
        cfg["highlight_level"] = level
        try:
            cfgmod.save_config(cfg)
        except Exception:
            pass
        refresh_highlights()
        panel.sync_from_config(cfg)

    def on_import_wordlist():
        parent_w = panel if panel.isVisible() else overlay
        path, _ = QFileDialog.getOpenFileName(
            parent_w, "导入自定义高频词表", "",
            "词表文件 (*.txt *.csv *.docx);;所有文件 (*)"
        )
        if not path:
            return
        try:
            count = store.import_wordlist(path)
            cfg["highlight_level"] = "custom"
            cfgmod.save_config(cfg)
            refresh_highlights()
            panel.sync_from_config(cfg)
            QMessageBox.information(
                parent_w, "词表导入成功",
                f"已导入 {count} 个英文词汇，并切换为「自定义词表」高亮。"
            )
        except Exception as e:
            QMessageBox.warning(parent_w, "导入失败", f"{type(e).__name__}: {e}")

    def on_settings_applied(new_cfg):
        need_reload = (
            cfgmod.normalize_model_key(new_cfg.get("model", "")) != cfgmod.normalize_model_key(cfg.get("model", ""))
            or str(new_cfg.get("device", "")).lower() != str(cfg.get("device", "")).lower()
            or str(new_cfg.get("compute_type", "")).lower() != str(cfg.get("compute_type", "")).lower()
            or int(new_cfg.get("cpu_threads", 6)) != int(cfg.get("cpu_threads", 6))
        )
        need_recapture = (
            str(new_cfg.get("input_device", "")) != str(cfg.get("input_device", ""))
            or str(new_cfg.get("mic_device", "")) != str(cfg.get("mic_device", ""))
        )
        cfg.update(new_cfg)
        try:
            cfgmod.save_config(cfg)
        except Exception:
            pass
        overlay.set_model(cfg.get("model", "small"))
        overlay.apply_appearance(cfg)
        refresh_highlights()
        panel.sync_from_config(cfg)
        worker.apply_settings(cfg, reload_model=need_reload)
        if need_recapture and state["started"]:
            switch_source(state["kind"])

    def on_bgm_toggled(enabled):
        cfg["bgm_detection"] = bool(enabled)
        try:
            cfgmod.save_config(cfg)
        except Exception:
            pass
        worker.cfg["bgm_detection"] = bool(enabled)
        if not enabled:
            bridge.message.emit({"type": "bgm", "lane": "system", "active": False})
        panel.sync_from_config(cfg)

    def on_diarization_toggled(enabled):
        cfg["diarization"] = bool(enabled)
        try:
            cfgmod.save_config(cfg)
        except Exception:
            pass
        worker.cfg["diarization"] = bool(enabled)
        panel.sync_from_config(cfg)

    overlay.toggle_mic_requested.connect(lambda: on_hotkey("mic"))
    overlay.toggle_click_through_requested.connect(lambda: on_hotkey("click"))
    overlay.switch_model_requested.connect(switch_model)
    overlay.word_clicked.connect(on_word_clicked)
    overlay.blank_clicked.connect(word_card.hide)
    overlay.highlight_level_changed.connect(on_highlight_changed)
    overlay.import_wordlist_requested.connect(on_import_wordlist)
    overlay.open_panel_requested.connect(panel.open_tab)
    overlay.toggle_bgm_requested.connect(on_bgm_toggled)
    overlay.toggle_diarization_requested.connect(on_diarization_toggled)
    overlay.reset_speakers_requested.connect(worker.reset_speakers)
    overlay.mute_speaker_toggled.connect(worker.set_speaker_muted)
    word_card.save_toggled.connect(on_save_toggled)
    word_card.closed.connect(lambda: overlay.set_card_open(False))

    panel.toggle_overlay_requested.connect(lambda: on_hotkey("toggle"))
    panel.toggle_click_through_requested.connect(lambda: on_hotkey("click"))
    panel.toggle_mic_requested.connect(lambda: on_hotkey("mic"))
    panel.switch_model_requested.connect(switch_model)
    panel.highlight_level_changed.connect(on_highlight_changed)
    panel.import_wordlist_requested.connect(on_import_wordlist)
    panel.settings_applied.connect(on_settings_applied)
    panel.vocab_changed.connect(refresh_highlights)

    # 系统托盘
    tray = None
    if QSystemTrayIcon.isSystemTrayAvailable():
        tray = QSystemTrayIcon(app_icon, app)
        tray.setToolTip("听澜拾词 · LexWave v2.0 — 实时英文字幕与精听助手")
        tmenu = QMenu()
        tmenu.addAction("打开主控面板 (Ctrl+Alt+O)", lambda: panel.open_tab(0))
        tmenu.addAction("生词本", lambda: panel.open_tab(2))
        tmenu.addAction("字幕历史", lambda: panel.open_tab(1))
        tmenu.addAction("本地视频转 SRT", lambda: panel.open_tab(3))
        tmenu.addSeparator()
        tmenu.addAction("显示 / 隐藏字幕 (Ctrl+Alt+S)", lambda: on_hotkey("toggle"))
        tmenu.addAction("点击穿透开关 (Ctrl+Alt+P)", lambda: on_hotkey("click"))
        tmenu.addAction("切换系统声 / 麦克风 (Ctrl+Alt+M)", lambda: on_hotkey("mic"))
        tmenu.addSeparator()
        tmenu.addAction("退出 (Ctrl+Alt+Q)", lambda: shutdown(app))
        tray.setContextMenu(tmenu)

        def _on_tray_activated(reason):
            if reason in (QSystemTrayIcon.ActivationReason.Trigger, QSystemTrayIcon.ActivationReason.DoubleClick):
                panel.open_tab(0)

        tray.activated.connect(_on_tray_activated)
        tray.show()

    def on_hotkeys_ready(_ok, failed):
        panel.set_hotkey_warnings(failed)
        if failed and tray is not None:
            labels = "、".join(lbl for _n, lbl in failed)
            tray.showMessage(
                "听澜拾词 · 快捷键冲突提醒",
                f"{labels} 已被其他软件占用，可通过托盘图标或右键字幕窗操作。",
                QSystemTrayIcon.MessageIcon.Warning,
                5000,
            )

    def shutdown(a):
        try:
            cfgmod.save_config(cfg)
        except Exception:
            pass
        worker.stop()
        if state["capture"] is not None:
            state["capture"].stop()
        a.quit()

    bindings = [
        ("toggle", MOD_CONTROL | MOD_ALT, VK["S"]),
        ("click", MOD_CONTROL | MOD_ALT, VK["P"]),
        ("mic", MOD_CONTROL | MOD_ALT, VK["M"]),
        ("panel", MOD_CONTROL | MOD_ALT, VK["O"]),
        ("font_up", MOD_CONTROL | MOD_ALT, VK["PLUS"]),
        ("font_down", MOD_CONTROL | MOD_ALT, VK["MINUS"]),
        ("quit", MOD_CONTROL | MOD_ALT, VK["Q"]),
    ]
    start_hotkeys(
        bindings,
        lambda n: bridge.hotkey.emit(n),
        on_ready=lambda ok, failed: bridge.hotkeys_ready.emit(ok, failed),
    )
    bridge.hotkey.connect(on_hotkey, Qt.QueuedConnection)
    bridge.hotkeys_ready.connect(on_hotkeys_ready, Qt.QueuedConnection)

    worker.start()

    def _on_quit():
        if tray is not None:
            try:
                tray.hide()
            except Exception:
                pass
        try:
            cfgmod.save_config(cfg)
        except Exception:
            pass
        try:
            worker.stop()
        except Exception:
            pass
        if state["capture"] is not None:
            try:
                state["capture"].stop()
            except Exception:
                pass
        try:
            store.close()
            dict_db.close()
        except Exception:
            pass
        # 用户要求点退出就彻底结束，别留后台进程
        os._exit(0)

    app.aboutToQuit.connect(_on_quit)
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
