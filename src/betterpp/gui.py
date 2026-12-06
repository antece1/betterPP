"""简单的设置窗口（tkinter，不需要额外依赖）。"""

from __future__ import annotations

import queue
import sys
import time
import tkinter as tk
from collections.abc import Callable
from pathlib import Path
from tkinter import ttk

from betterpp import hotkey, win32
from betterpp.config import (
    ADVANCE_CLICK,
    ADVANCE_F,
    ADVANCE_SPACE,
    OPTION_FIRST,
    OPTION_LAST,
    OPTION_NONE,
    OPTION_RANDOM,
    AppConfig,
)
from betterpp.engine import Engine
from betterpp.ocr import ocr_available

ADVANCE_LABELS = {ADVANCE_SPACE: "空格", ADVANCE_F: "F 键", ADVANCE_CLICK: "点击对话框"}
OPTION_LABELS = {OPTION_FIRST: "第一个", OPTION_LAST: "最后一个", OPTION_RANDOM: "随机", OPTION_NONE: "不自动选"}
# 热键设置里的几项：(HotkeyConfig 字段名, 显示名)
HOTKEY_ACTIONS = [
    ("toggle_dialogue", "自动对话开关"),
    ("toggle_pick", "自动拾取开关"),
    ("toggle_all", "全部开关"),
]
HOTKEY_LABELS = dict(HOTKEY_ACTIONS)
WARN = "#b91c1c"


class App:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.logs: queue.Queue[str] = queue.Queue()
        self.engine = Engine(config, self._log)
        self.root = tk.Tk()
        self.root.title("BetterPP · 星布谷地自动对话 / 自动拾取")
        icon = Path(__file__).parent / "assets" / "betterpp.ico"
        if icon.exists():
            self.root.iconbitmap(default=str(icon))
        self.root.geometry("500x780")
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.hotkey: win32.HotkeyThread | None = None
        # 正在录哪个热键（HotkeyConfig 字段名），没在录是 None
        self._recording: str | None = None
        self._build()

    # ------------------------------------------------------------ 界面

    def _build(self) -> None:
        cfg = self.config.auto_dialogue
        pad = {"padx": 8, "pady": 4}
        frm = ttk.Frame(self.root)
        frm.pack(fill="both", expand=True)

        self.status_var = tk.StringVar()
        ttk.Label(frm, textvariable=self.status_var, justify="left").pack(anchor="w", **pad)
        if not win32.is_admin():
            row = ttk.Frame(frm)
            row.pack(fill="x", **pad)
            ttk.Label(row, text="⚠ 没有以管理员身份运行，按键可能发不到游戏", foreground="#b45309").pack(side="left")
            ttk.Button(row, text="以管理员重启", command=self._relaunch_admin).pack(side="right")

        self.dialogue_btn = ttk.Button(frm, command=lambda: self._toggle(self.engine.toggle_dialogue))
        self.dialogue_btn.pack(fill="x", **pad)
        self.pick_btn = ttk.Button(frm, command=lambda: self._toggle(self.engine.toggle_pick))
        self.pick_btn.pack(fill="x", **pad)

        box = ttk.LabelFrame(frm, text="自动对话")
        box.pack(fill="x", **pad)

        self.advance_var = tk.StringVar(value=ADVANCE_LABELS.get(cfg.advance, "空格"))
        self._combo(box, 0, "推进对话", self.advance_var, list(ADVANCE_LABELS.values()))
        self.option_var = tk.StringVar(value=OPTION_LABELS.get(cfg.option_mode, "第一个"))
        self._combo(box, 1, "有选项时选", self.option_var, list(OPTION_LABELS.values()))

        ttk.Label(box, text="推进前等待 (ms)").grid(row=2, column=0, sticky="w", **pad)
        self.delay_var = tk.IntVar(value=cfg.before_advance_delay_ms)
        ttk.Spinbox(box, from_=0, to=3000, increment=50, textvariable=self.delay_var, width=8).grid(
            row=2, column=1, sticky="w", **pad
        )

        has_ocr = ocr_available()
        self.ocr_var = tk.BooleanVar(value=cfg.ocr_enabled and has_ocr)
        ocr_text = "读选项文字 (OCR)" if has_ocr else "读选项文字 (OCR，未安装：uv sync --extra ocr)"
        ttk.Checkbutton(box, text=ocr_text, variable=self.ocr_var, state="normal" if has_ocr else "disabled").grid(
            row=3, column=0, columnspan=2, sticky="w", **pad
        )
        self.black_var = tk.BooleanVar(value=cfg.click_black_screen)
        ttk.Checkbutton(box, text="对话结束后点击黑屏", variable=self.black_var).grid(
            row=4, column=0, columnspan=2, sticky="w", **pad
        )

        ttk.Label(box, text="优先选（分号隔开）").grid(row=5, column=0, sticky="w", **pad)
        self.priority_var = tk.StringVar(value="；".join(cfg.priority_keywords))
        ttk.Entry(box, textvariable=self.priority_var, width=30).grid(row=5, column=1, sticky="we", **pad)
        ttk.Label(box, text="不自动选（分号隔开）").grid(row=6, column=0, sticky="w", **pad)
        self.pause_var = tk.StringVar(value="；".join(cfg.pause_keywords))
        ttk.Entry(box, textvariable=self.pause_var, width=30).grid(row=6, column=1, sticky="we", **pad)
        box.columnconfigure(1, weight=1)

        pick_box = ttk.LabelFrame(frm, text="自动拾取（出现「F 拾取」就按 F）")
        pick_box.pack(fill="x", **pad)
        ttk.Label(pick_box, text="不拾取（分号隔开）").grid(row=0, column=0, sticky="w", **pad)
        self.blacklist_var = tk.StringVar(value="；".join(self.config.auto_pick.blacklist))
        ttk.Entry(pick_box, textvariable=self.blacklist_var, width=30).grid(row=0, column=1, sticky="we", **pad)
        hint = "只对「拾取」后面还带字的提示（如「拾取雪球」）有用"
        hint += "" if has_ocr else "；没装 OCR 时这种提示一律不拾取"
        ttk.Label(pick_box, text=hint, foreground="#6b7280", wraplength=440).grid(
            row=1, column=0, columnspan=2, sticky="w", **pad
        )
        pick_box.columnconfigure(1, weight=1)

        ttk.Button(frm, text="保存设置", command=self._apply).pack(fill="x", **pad)

        hk_box = ttk.LabelFrame(frm, text="热键（点按钮，再按下新热键；Esc 清空）")
        hk_box.pack(fill="x", **pad)
        self.hotkey_buttons: dict[str, ttk.Button] = {}
        self.hotkey_notes: dict[str, tk.StringVar] = {}
        for row, (name, label) in enumerate(HOTKEY_ACTIONS):
            ttk.Label(hk_box, text=label).grid(row=row, column=0, sticky="w", **pad)
            btn = ttk.Button(hk_box, width=18, command=lambda n=name: self._start_record(n))
            btn.grid(row=row, column=1, sticky="w", **pad)
            btn.bind("<KeyPress>", lambda e, n=name: self._on_record_key(n, e))
            btn.bind("<FocusOut>", lambda _e, n=name: self._cancel_record(n))
            self.hotkey_buttons[name] = btn
            note = tk.StringVar()
            ttk.Label(hk_box, textvariable=note, foreground=WARN, wraplength=220).grid(
                row=row, column=2, sticky="w", **pad
            )
            self.hotkey_notes[name] = note
        hk_box.columnconfigure(2, weight=1)
        self._refresh_hotkey_buttons()

        self.log_box = tk.Listbox(frm, height=8)
        self.log_box.pack(fill="both", expand=True, **pad)

    def _combo(self, parent: ttk.LabelFrame, row: int, label: str, var: tk.StringVar, values: list[str]) -> None:
        ttk.Label(parent, text=label).grid(row=row, column=0, sticky="w", padx=8, pady=4)
        ttk.Combobox(parent, textvariable=var, values=values, state="readonly", width=12).grid(
            row=row, column=1, sticky="w", padx=8, pady=4
        )

    # ------------------------------------------------------------ 操作

    def _apply(self) -> None:
        cfg = self.config.auto_dialogue
        cfg.advance = next(k for k, v in ADVANCE_LABELS.items() if v == self.advance_var.get())
        cfg.option_mode = next(k for k, v in OPTION_LABELS.items() if v == self.option_var.get())
        try:
            cfg.before_advance_delay_ms = min(3000, max(0, int(self.delay_var.get())))
            self.delay_var.set(cfg.before_advance_delay_ms)
        except (tk.TclError, ValueError):
            pass
        cfg.ocr_enabled = bool(self.ocr_var.get())
        cfg.click_black_screen = bool(self.black_var.get())
        cfg.priority_keywords = _split(self.priority_var.get())
        cfg.pause_keywords = _split(self.pause_var.get())
        self.config.auto_pick.blacklist = _split(self.blacklist_var.get())
        if self._save():
            self._log("设置已保存")

    def _save(self) -> bool:
        try:
            self.config.save()
            return True
        except OSError as e:
            self._log(f"保存设置失败：{e}")
            return False

    def _toggle(self, action: Callable[[], None]) -> None:
        # 可能在热键线程里调用
        action()
        self._save()

    def _relaunch_admin(self) -> None:
        # 新进程起来要注册同样的热键、操作同一个游戏：先把这边的热键放掉、截图循环暂停
        self.engine.paused.set()
        self._stop_hotkey()
        if win32.relaunch_as_admin():
            self._close()
            return
        self.engine.paused.clear()
        self._start_hotkey(retry_seconds=0)  # 是自己刚放掉的，注册不上就是被占了，不用重试
        self._log("以管理员重启没有成功（UAC 被取消，或新进程启动后立即退出）")

    # ------------------------------------------------------------ 热键

    def _bindings(self) -> dict[str, tuple[str, Callable[[], None]]]:
        hk = self.config.hotkeys
        return {
            "toggle_dialogue": (hk.toggle_dialogue, lambda: self._toggle(self.engine.toggle_dialogue)),
            "toggle_pick": (hk.toggle_pick, lambda: self._toggle(self.engine.toggle_pick)),
            "toggle_all": (hk.toggle_all, lambda: self._toggle(self.engine.toggle_all)),
        }

    def _start_hotkey(self, retry_seconds: float = 3.0, announce: bool = False) -> None:
        """起热键线程。不在这里等注册结果（注册不上时要重试几秒，等的话窗口会卡住），由 _hotkey_ready 去看。"""
        self.hotkey = win32.HotkeyThread(
            self._bindings(), on_error=self._log, retry_seconds=retry_seconds, labels=HOTKEY_LABELS
        )
        self.hotkey.start()
        self.root.after(50, self._hotkey_ready, self.hotkey, announce)

    def _hotkey_ready(self, thread: win32.HotkeyThread, announce: bool) -> None:
        if thread is not self.hotkey:
            return  # 已经换成新的线程了
        if not thread.ok.is_set():
            self.root.after(100, self._hotkey_ready, thread, announce)
            return
        for name, var in self.hotkey_notes.items():
            if name != self._recording:
                var.set(thread.failures.get(name, ""))
        for name, reason in thread.failures.items():
            self._log(f"热键「{HOTKEY_LABELS[name]}」{getattr(self.config.hotkeys, name)} 不能用：{reason}")
        if announce:
            keys = "，".join(f"{HOTKEY_LABELS[name]} {key}" for name, key in self._working_hotkeys().items())
            self._log(f"已启动。热键：{keys or '没有'}")

    def _working_hotkeys(self) -> dict[str, str]:
        """真正注册上、按了会起作用的热键：{名字: 热键文字}。"""
        thread = self.hotkey
        if thread is None or not thread.ok.is_set() or self._recording is not None:
            return {}
        hk = self.config.hotkeys
        return {
            name: getattr(hk, name) for name, _ in HOTKEY_ACTIONS if getattr(hk, name) and name not in thread.failures
        }

    def _stop_hotkey(self) -> None:
        if self.hotkey:
            self.hotkey.stop()
            self.hotkey.join(1)
            self.hotkey = None

    def _refresh_hotkey_buttons(self) -> None:
        for name, btn in self.hotkey_buttons.items():
            if name != self._recording:
                btn.configure(text=getattr(self.config.hotkeys, name) or "未设置")

    def _start_record(self, name: str) -> None:
        if self._recording == name:
            return
        if self._recording is not None:
            self._cancel_record(self._recording)
        # 已注册的热键按下去窗口收不到（被系统拦走了），录之前先全部放掉
        self._stop_hotkey()
        self._recording = name
        self.hotkey_buttons[name].configure(text="请按下新热键…")
        self.hotkey_notes[name].set("Esc / 退格清空，点别处取消")
        self.hotkey_buttons[name].focus_set()

    def _on_record_key(self, name: str, event: tk.Event) -> str | None:
        if self._recording != name:
            return None
        result = hotkey.record_key(event.keycode, win32.modifier_state())
        if result.kind == "wait":
            return "break"
        if result.kind == "reject":
            self.hotkey_notes[name].set(result.message)
            return "break"
        text = result.text if result.kind == "set" else ""
        if text:
            new = hotkey.parse_hotkey(text)
            for other, label in HOTKEY_ACTIONS:
                value = getattr(self.config.hotkeys, other)
                if other != name and value and hotkey.check_hotkey(value) is None and hotkey.parse_hotkey(value) == new:
                    self.hotkey_notes[name].set(f"{text} 已经给「{label}」用了")
                    return "break"
        setattr(self.config.hotkeys, name, text)
        self._save()
        self._log(f"热键「{HOTKEY_LABELS[name]}」改为 {text or '未设置'}")
        self._finish_record()
        # 不让 F10 / Alt 再去触发窗口菜单之类的默认行为
        return "break"

    def _cancel_record(self, name: str) -> None:
        if self._recording == name:
            self._finish_record()

    def _finish_record(self) -> None:
        self._recording = None
        self._refresh_hotkey_buttons()
        self.root.focus_set()
        # 刚才是自己放掉的，不用等别的进程：注册不上就是被占用了，不重试（免得窗口卡几秒）
        self._start_hotkey(retry_seconds=0)

    # ------------------------------------------------------------ 日志 / 状态

    def _log(self, text: str) -> None:
        # 可能从截图线程 / 热键线程调用，放进队列由界面线程显示
        self.logs.put(f"{time.strftime('%H:%M:%S')} {text}")

    def _poll(self) -> None:
        while not self.logs.empty():
            self.log_box.insert("end", self.logs.get())
            if self.log_box.size() > 500:
                self.log_box.delete(0)
            self.log_box.see("end")
        st = self.engine.status
        game = f"{st.size[0]}x{st.size[1]}，{'在前台' if st.foreground else '不在前台'}" if st.game_found else "没找到"
        self.status_var.set(
            f"游戏窗口：{game}\n管理员：{'是' if st.admin else '否'}　　上一个动作：{st.last_action or '-'}"
        )
        working = self._working_hotkeys()
        for btn, label, on, key in (
            (self.dialogue_btn, "自动对话", st.dialogue_enabled, working.get("toggle_dialogue")),
            (self.pick_btn, "自动拾取", st.pick_enabled, working.get("toggle_pick")),
        ):
            how = f"点这里或按 {key} 切换" if key else "点这里切换"
            btn.configure(text=f"{label}：{'开' if on else '关'}（{how}）")
        self.root.after(200, self._poll)

    def _close(self) -> None:
        self.engine.stop()
        self._stop_hotkey()
        self.root.destroy()

    def run(self) -> None:
        self.engine.start()
        self._start_hotkey(announce=True)
        self._poll()
        self.root.mainloop()


def _split(text: str) -> list[str]:
    return [p.strip() for p in text.replace(";", "；").replace("\n", "；").split("；") if p.strip()]


def main(config: AppConfig) -> None:
    App(config).run()
    sys.exit(0)
