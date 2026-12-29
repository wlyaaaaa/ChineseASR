"""Windows live captions. Show without activation, accept focus on click."""
from collections import deque
import ctypes
import json
import os
import time

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    os.environ.setdefault("MKL_NUM_THREADS", "2")

from .config import project_root
from .dictation_windows import SingleInstanceGuard, _WinApi

GREEN, INK, BODY = "#00A650", "#13171D", "#F4F7FC"
FONT = "Microsoft YaHei UI"
MIN_W, MIN_H = 510, 140
PREFS = project_root() / "outputs" / "dictation" / "caption.json"


def defaults(screen):
    w = min(screen.width, max(680, min(1440, round(screen.width * .45))))
    h = min(240, screen.height)
    return (screen.left + (screen.width - w) // 2, screen.top + max(0, screen.height - h - 96),
            w, h, max(21, min(28, round(screen.width / 100))))


def placement(path, monitors):
    primary = next((m for m in monitors if m.primary), monitors[0])
    layout = defaults(primary)
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("v") != 2:
            return layout
        x, y, w, h, size = (int(saved.get(k, v)) for k, v in zip(("x", "y", "w", "h", "size"), layout))
    except (OSError, ValueError, TypeError, OverflowError):
        return layout
    screen = next((m for m in monitors if m.left <= x < m.left + m.width
                   and m.top <= y < m.top + m.height), None)
    if not screen:
        screen = primary
        x, y = screen.left + (screen.width - w) // 2, screen.top + screen.height - h - 96
    w, h = min(screen.width, max(w, MIN_W)), min(screen.height, max(h, MIN_H))
    return (max(screen.left, min(x, screen.left + screen.width - w)),
            max(screen.top, min(y, screen.top + screen.height - h)), w, h, max(16, min(size, 56)))


class History(deque):
    def expire(self, now):
        old = len(self)
        while self and self[0][0] < now - 180:
            self.popleft()
        return old - len(self)

    def copy(self, window):
        import tkinter as tk
        self.expire(time.monotonic())
        if not self:
            return "暂无字幕"
        try:
            window.clipboard_clear()
            window.clipboard_append("\n".join(line for _, line in self))
            return "已复制"
        except tk.TclError:
            return "复制失败"


class CaptionSwitch:
    """Publish and retire the owner and its auto-reset close event together."""
    def __init__(self, api, name=r"Local\ChineseASR.LiveCaption"):
        self.api, self.name = api, name + ".close"
        self.owner = SingleInstanceGuard(api, name)
        self.gate = SingleInstanceGuard(api, name + ".switch")
        self.event = 0

    def toggle(self):
        deadline = time.monotonic() + 1
        while time.monotonic() < deadline:
            if self.gate.acquire():
                try:
                    if self.owner.acquire():
                        self.event = self.api.create_quit_event(self.name)
                        if not self.event:
                            error = ctypes.WinError(ctypes.get_last_error())
                            self.owner.release()
                            raise error
                        return True
                    # An older host may have published only the mutex so far.
                    if self.api.toggle_caption_event(self.name):
                        return False
                finally:
                    self.gate.release()
            time.sleep(.01)
        raise TimeoutError("实时字幕开关未就绪")

    def close(self, *, if_requested=False):
        if not self.event:
            return False
        # Never block the UI. A concurrent press finishes before the next poll.
        deadline = time.monotonic() + 1
        while not self.gate.acquire():
            if if_requested:
                return False
            if time.monotonic() >= deadline:
                raise TimeoutError("实时字幕开关未就绪")
            time.sleep(.01)
        try:
            if if_requested and not self.api.event_is_signaled(self.event):
                return False
            self.api.close_handle(self.event)
            self.event = 0
            self.owner.release()
            return True
        finally:
            self.gate.release()


class CaptionWindow:
    def __init__(self, api, switch, session):
        import tkinter as tk
        from tkinter.font import Font
        self.api, self.switch = api, switch
        self.history, self.session, self.running = History(), session, True
        self.pinned = self.follow = True
        self.status = self.hover = self.notice = ""
        self.skip_notice = ""
        self.skip_seen = self.skip_until = 0
        self.size_timer = None
        self.tip_timer = self.reset_timer = None
        self.drag = None
        root = self.root = tk.Tk()
        root.withdraw()
        root.title("实时字幕")
        root.overrideredirect(True)
        root.attributes("-topmost", True, "-alpha", .96)
        monitors = api.list_monitors()
        self.defaults = defaults(next((m for m in monitors if m.primary), monitors[0]))
        x, y, w, h, self.size = placement(PREFS, monitors)
        root.geometry(f"{w}x{h}+{x}+{y}")
        self.canvas = tk.Canvas(root, bg=BODY, highlightthickness=0)
        self.canvas.pack(fill="both", expand=True)
        self.body = tk.Text(root, highlightthickness=0, bd=0, bg=BODY, fg=INK, wrap="char",
                            spacing1=4, spacing2=8, spacing3=4, pady=0, cursor="arrow", takefocus=False)
        self.font = Font(root, family=FONT, size=-self.size)
        self.body.configure(font=self.font)
        self.body.bindtags((str(self.body), str(root)))
        self.body.tag_configure("old", foreground="#777C85")
        self.body.bind("<Motion>", self.point)
        self.body.bind("<Button-1>", self.listen)
        self.highlight = tk.Canvas(root, bg=BODY, highlightthickness=0, cursor="hand2")
        self.highlight.bind("<Button-1>", self.listen)
        self.replay_view = None
        self.tip = tk.Label(root, font=(FONT, -14), bg="white", fg=INK, padx=9, pady=4)
        self.actions = {"A-": lambda: self.zoom(-2), "A+": lambda: self.zoom(2),
                        "pin": self.pin, "pause": self.toggle, "copy": self.copy, "close": self.close}
        self.canvas.bind("<Configure>", self.layout)
        self.canvas.bind("<Motion>", self.motion)
        self.canvas.bind("<Leave>", lambda _: self.hint(""))
        self.canvas.bind("<Button-1>", self.press)
        self.canvas.bind("<B1-Motion>", self.move)
        self.canvas.bind("<ButtonRelease-1>", lambda _: setattr(self, "drag", None))
        root.bind("<MouseWheel>", self.scroll)
        root.bind("<Control-KeyPress>", self.key_zoom)
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.fit(h)

    def run(self):
        if self.switch.close(if_requested=True):
            self.root.destroy()
            return
        self.root.update_idletasks()
        self.api.make_window_nonactivating(self.root.winfo_id(), show=False)
        self.root.deiconify()
        self.api.make_window_nonactivating(self.root.winfo_id(), allow_click=True)
        hwnd = ctypes.c_void_p(self.api.get_root_window(self.root.winfo_id()))
        # DWMSBT_TRANSIENTWINDOW on Windows 11, tinted surface when unavailable.
        ctypes.windll.dwmapi.DwmSetWindowAttribute(hwnd, 38, ctypes.byref(ctypes.c_int(3)), 4)
        self.tick()
        self.root.mainloop()

    def geometry(self):
        return (self.root.winfo_x(), self.root.winfo_y(),
                self.root.winfo_width(), self.root.winfo_height())

    def layout(self, event):
        self.api.round_panel(self.root.winfo_id(), event.width, event.height)
        self.paint()
        self.fit(event.height)

    def fit(self, height):
        row = self.font.metrics("linespace") + 8
        pixels = max(1, (height-72)//row) * row
        self.body.place(x=32, y=min(58, height-pixels-8), relwidth=1, width=-60, height=pixels)
        if self.follow:
            self.root.after_idle(self.bottom)

    def paint(self):
        c = self.canvas
        w, h = c.winfo_width(), c.winfo_height()
        c.delete("all")
        c.create_rectangle(0, 0, w, 44, fill="#E9EFF9", outline="")
        c.create_line(0, 44, w, 44, fill="#D5DEEB")
        c.create_oval(21, 17, 32, 28, fill=GREEN if self.running else "#9097A0", outline="")
        title = f"字号 {self.size}" if self.size_timer else self.skip_notice or "实时字幕"
        title_size = min(17, (max(w, MIN_W)-405)//len(title))
        c.create_text(44, 22, text=title, anchor="w", font=(FONT, -title_size), fill=INK)
        self.centers = dict(zip(self.actions, (w-341, w-296, w-248, w-203, w-117, w-31)))
        for name, x in self.centers.items():
            if name == "copy":
                for width, color in ((30, GREEN), (28, "#FCFEFF")):
                    c.create_line(x-41, 22, x+41, 22, width=width, capstyle="round", fill=color)
                c.create_text(x, 22, text=self.notice or "复制近 3 分钟", font=(FONT, -15), fill=GREEN)
                continue
            if name == self.hover:
                c.create_oval(x-16, 6, x+16, 38, fill="#D9E3F1", outline="")
            symbol = {"pin": "\ue718" if self.pinned else "\ue77a",
                      "pause": "\ue769" if self.running else "\ue768", "close": "\ue711"}.get(name)
            font = ("Segoe Fluent Icons", -16) if symbol else ("Segoe UI", -17)
            c.create_text(x, 22, text=symbol or name, font=font, fill=INK)
        for n in (5, 10, 15):
            c.create_line(w-10-n, h-10, w-10, h-10-n, fill="#8898B1")

    def target(self, e):
        w, h = self.canvas.winfo_width(), self.canvas.winfo_height()
        if e.x > w-28 and e.y > h-24:
            return "se"
        edges = ("n" if e.y < 5 else "s" if e.y >= h-6 else "")
        edges += ("w" if e.x < 6 else "e" if e.x >= w-6 else "")
        if edges or e.y > 44:
            return edges
        return next((key for key, x in self.centers.items()
                     if abs(e.x-x) <= (56 if key == "copy" else 19)), "move")

    def motion(self, e):
        key = self.target(e)
        cursor = {"n": "size_ns", "s": "size_ns", "e": "size_we", "w": "size_we",
                  "nw": "size_nw_se", "se": "size_nw_se", "ne": "size_ne_sw", "sw": "size_ne_sw"}
        self.canvas.config(cursor=cursor.get(key, "hand2" if key in self.actions else "arrow"))
        self.hint(key if key in self.actions else "")

    def hint(self, key):
        if self.hover == key:
            return
        self.hover = key
        self.paint()
        self.tip.place_forget()
        if self.tip_timer:
            self.root.after_cancel(self.tip_timer)
        labels = {"pause": "暂停字幕" if self.running else "继续字幕", "A-": "缩小字号",
                  "A+": "放大字号", "pin": "取消置顶" if self.pinned else "置顶", "close": "关闭"}
        if key in labels:
            self.tip.config(text=labels[key])
            self.tip_timer = self.root.after(420, lambda: self.tip.place(
                x=min(self.centers[key], self.root.winfo_width()-48), y=44, anchor="n"))

    def press(self, e):
        self.root.focus_set()
        key = self.target(e)
        self.hint("")
        if key in self.actions:
            self.actions[key]()
        elif key:
            self.drag = (key, e.x_root, e.y_root, *self.geometry())

    def move(self, e):
        if not self.drag:
            return
        key, px, py, x, y, w, h = self.drag
        dx, dy = e.x_root-px, e.y_root-py
        if key == "move":
            self.api.move_window(self.root.winfo_id(), x+dx, y+dy)
            return
        if "w" in key:
            dx = min(dx, w-MIN_W)
            x, w = x+dx, w-dx
        if "n" in key:
            dy = min(dy, h-MIN_H)
            y, h = y+dy, h-dy
        w = max(MIN_W, w+dx) if "e" in key else w
        h = max(MIN_H, h+dy) if "s" in key else h
        self.root.geometry(f"{w}x{h}+{x}+{y}")

    def pin(self):
        self.pinned = not self.pinned
        self.root.attributes("-topmost", self.pinned)
        self.paint()

    def zoom(self, delta):
        self.size = max(16, min(56, self.size+delta)) if delta else self.defaults[4]
        self.font.configure(size=-self.size)
        self.fit(self.root.winfo_height())
        if self.size_timer:
            self.root.after_cancel(self.size_timer)
        def reset():
            self.size_timer = None
            self.paint()
        self.size_timer = self.root.after(1200, reset)
        self.paint()

    def key_zoom(self, e):
        # Windows reports OEM virtual keys even when Ctrl changes the character.
        delta = {189: -2, 109: -2, 187: 2, 107: 2, 48: 0, 96: 0}.get(e.keycode)
        if delta is None:
            delta = {"minus": -2, "KP_Subtract": -2, "equal": 2, "plus": 2,
                     "KP_Add": 2, "0": 0, "KP_0": 0}.get(e.keysym)
        if delta is not None:
            self.zoom(delta)
            return "break"

    def bottom(self):
        self.body.yview("end")
        self.body.see("end-1c")

    def scroll(self, e):
        if e.state & 4:
            self.zoom(2 if e.delta > 0 else -2)
            return "break"
        self.body.yview_scroll(-1 if e.delta > 0 else 1, "units")
        self.follow = self.body.yview()[1] >= .9999
        self.draw_replay()

    def point(self, event):
        index = self.body.index(f"@0,{event.y}")
        info = self.body.dlineinfo(index)
        row = int(index.split(".")[0]) - 1
        if info and event.y < info[1] + info[3] and row < len(self.history):
            stamp = self.history[row][0]
            if self.session.available(stamp):
                self.body.config(cursor="hand2")
                return stamp
        self.body.config(cursor="arrow")

    def listen(self, event):
        self.root.focus_set()
        stamp = self.session.playing if event.widget == self.highlight else self.point(event)
        if stamp is not None:
            self.session.replay(stamp)
            self.draw_replay()

    def draw_replay(self):
        c, seconds = self.highlight, self.session.poll_replay()
        if seconds is None:
            if c.winfo_manager():
                c.place_forget()
                if self.follow:
                    self.bottom()
            return
        # Read the visible display lines so wrapping, scrolling and zoom stay unchanged.
        y, lines = 0, []
        while y < self.body.winfo_height():
            index = self.body.index(f"@0,{y}")
            info = self.body.dlineinfo(index)
            if not info or info[1] + info[3] <= y:
                break
            y = info[1] + info[3]
            row = int(index.split(".")[0]) - 1
            if row < len(self.history) and self.history[row][0] == self.session.playing:
                text = self.body.get(index, f"{index} +1 display lines").partition("\n")[0]
                lines.append((info[1], info[3], text))
        if not lines:
            c.place_forget()
            return
        top = lines[0][0]
        w, h = self.body.winfo_width()+16, lines[-1][0]+lines[-1][1]-top
        view = (lines, w, self.size, seconds)
        if self.replay_view == view and c.winfo_manager():
            return
        self.replay_view = view
        c.place(x=24, y=self.body.winfo_y()+top, width=w, height=h)
        c.delete("all")
        c.create_polygon(0, 8, 0, 0, 8, 0, w-8, 0, w, 0, w, 8, w, h-8,
                         w, h, w-8, h, 8, h, 0, h, 0, h-8, fill="#EAF7F0", smooth=True)
        for i, (y, height, text) in enumerate(lines):
            mid = y-top+height//2
            size = self.size
            item = c.create_text(8, mid, text=text, anchor="w", font=self.font, fill=INK)
            if i == len(lines)-1:
                while size > 9 and c.bbox(item)[2] > w-123:
                    size -= 1
                    c.itemconfigure(item, font=(FONT, -size))
                c.create_line(w-105, mid, w-21, mid, width=24, capstyle="round", fill=GREEN)
                c.create_rectangle(w-108, mid-4, w-100, mid+4, fill="white", outline="")
                c.create_text(w-95, mid, anchor="w", text=f"停止回听 0:{seconds:02}",
                              font=(FONT, -13), fill="white")

    def _drain_results(self):
        while self.session.results:
            stamp, line = self.session.results.popleft()
            self.history.append((stamp, " ".join(line.splitlines())))

    def copy(self):
        if self.running:
            self._drain_results()
        self.notice = self.history.copy(self.root)
        self.status = None
        self.paint()
        if self.reset_timer:
            self.root.after_cancel(self.reset_timer)
        def reset():
            self.notice = ""
            self.paint()
        self.reset_timer = self.root.after(1300, reset)

    def toggle(self):
        if self.running:
            self.session.pause()
            self._drain_results()
            self.history.expire(time.monotonic())
            self.status = None
        else:
            self.session.start()
        self.running = not self.running
        self.paint()

    def update_skip_notice(self, now):
        samples = self.session.skipped_samples
        if samples != self.skip_seen:
            if not self.skip_notice:
                self.skip_start = self.skip_seen
            self.skip_seen = samples
            seconds = (samples - self.skip_start) / self.session.settings.sample_rate
            self.skip_notice = f"已跳过约{seconds:.1f}秒语音"
            self.skip_until = now + 8
            self.paint()
        elif self.skip_notice:
            if self.session.loading_since is not None:
                self.skip_until = now + 8
            elif now >= self.skip_until:
                self.skip_notice = ""
                self.paint()

    def tick(self):
        if self.switch.close(if_requested=True):
            self.close()
            return
        self.update_skip_notice(time.monotonic())
        status, preview = "已暂停", ""
        before = len(self.history)
        if self.running:
            self._drain_results()
            preview = self.session.preview
            status = self.session.audio_status or self.session.model_status or preview
            loading = self.session.loading_since
            if loading is not None and not status:
                status = f"正在加载字幕模型… {int(time.monotonic() - loading)} 秒"
            if not self.history and not status:
                status = "等待电脑播放声音…"
        removed = self.history.expire(time.monotonic())
        changed = removed or before != len(self.history) or self.status is None
        if changed or self.status != status:
            self.status = status
            row, column = self.body.index("@0,0").split(".")
            if changed:
                self.body.delete("1.0", "end")
                for i, (_, line) in enumerate(self.history):
                    self.body.insert("end", ("\n" if i else "") + line,
                                     "old" if i < len(self.history)-2 else "")
            start = f"{len(self.history)}.end" if self.history else "1.0"
            tail = ("\n" if self.history else "") + status if status and (not self.history or self.running) else ""
            self.body.replace(start, "end-1c", tail, "" if preview and status == preview else "old")
            if self.follow and self.session.playing is None:
                self.bottom()
            else:
                self.body.yview(f"{max(1, int(row)-removed)}.{column}")
        self.draw_replay()
        self.root.after(80, self.tick)

    def close(self):
        self.switch.close()
        self.session.close()
        try:
            PREFS.parent.mkdir(parents=True, exist_ok=True)
            # Keep untouched defaults responsive to a change of primary display.
            saved = {"v": 2}
            geometry = self.geometry()
            if geometry != self.defaults[:4]:
                saved.update(zip(("x", "y", "w", "h"), geometry))
            if self.size != self.defaults[4]:
                saved["size"] = self.size
            PREFS.write_text(json.dumps(saved), encoding="utf-8")
        finally:
            self.root.destroy()


def main():
    os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"
    api = _WinApi()
    switch = CaptionSwitch(api)
    if not switch.toggle():
        return
    try:
        from .caption_audio import Session
        if switch.close(if_requested=True):
            return
        api.enable_pixel_coordinates()
        session = Session()
        session.start()  # Load the CPU model and collect audio while Tk starts.
        try:
            CaptionWindow(api, switch, session).run()
        finally:
            if not session.quit.is_set():
                session.close()
    finally:
        switch.close()


if __name__ == "__main__":
    main()
