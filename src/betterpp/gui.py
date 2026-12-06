"""简单的设置窗口（tkinter，不需要额外依赖）。"""

from __future__ import annotations

import queue
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import ttk

from betterpp import win32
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


class App:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self.logs: queue.Queue[str] = queue.Queue()
        self.engine = Engine(config, self._log)
        self.root = tk.Tk()
        self.root.title("BetterPP · 星布谷地自动对话")
        icon = Path(__file__).parent / "assets" / "betterpp.ico"
        if icon.exists():
            self.root.iconbitmap(default=str(icon))
        self.root.geometry("460x560")
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self._build()
        self.hotkey: win32.HotkeyThread | None = None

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

        self.toggle_btn = ttk.Button(frm, command=self._toggle)
        self.toggle_btn.pack(fill="x", **pad)

        box = ttk.LabelFrame(frm, text="设置")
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

        ttk.Button(box, text="保存设置", command=self._apply).grid(row=7, column=0, columnspan=2, sticky="we", **pad)

        self.log_box = tk.Listbox(frm, height=10)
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
        if self._save():
            self._log("设置已保存")

    def _save(self) -> bool:
        try:
            self.config.save()
            return True
        except OSError as e:
            self._log(f"保存设置失败：{e}")
            return False

    def _toggle(self) -> None:
        # 可能在热键线程里调用
        self.engine.toggle()
        self._save()

    def _relaunch_admin(self) -> None:
        # 新进程起来要注册同一个热键、操作同一个游戏：先把这边的热键放掉、截图循环暂停
        self.engine.paused.set()
        self._stop_hotkey()
        if win32.relaunch_as_admin():
            self._close()
            return
        self.engine.paused.clear()
        self._start_hotkey()
        self._log("以管理员重启没有成功（UAC 被取消，或新进程启动后立即退出）")

    def _start_hotkey(self) -> None:
        try:
            self.hotkey = win32.HotkeyThread(self.config.toggle_hotkey, self._toggle, on_error=self._log)
        except ValueError as e:
            self.hotkey = None
            self._log(str(e))
            return
        self.hotkey.start()
        self.hotkey.ok.wait(4)
        if self.hotkey.failed:
            self._log(f"热键 {self.config.toggle_hotkey} 注册失败（可能被别的程序占用）")

    def _stop_hotkey(self) -> None:
        if self.hotkey:
            self.hotkey.stop()
            self.hotkey.join(1)
            self.hotkey = None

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
        self.toggle_btn.configure(
            text=f"自动对话：{'开' if st.enabled else '关'}（点这里或按 {self.config.toggle_hotkey} 切换）"
        )
        self.root.after(200, self._poll)

    def _close(self) -> None:
        self.engine.stop()
        self._stop_hotkey()
        self.root.destroy()

    def run(self) -> None:
        self.engine.start()
        self._start_hotkey()
        self._log(f"已启动。在游戏里按 {self.config.toggle_hotkey} 开关自动对话")
        self._poll()
        self.root.mainloop()


def _split(text: str) -> list[str]:
    return [p.strip() for p in text.replace(";", "；").replace("\n", "；").split("；") if p.strip()]


def main(config: AppConfig) -> None:
    App(config).run()
    sys.exit(0)
