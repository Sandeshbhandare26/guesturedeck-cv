"""AirCommand - Desktop Overlay & Management Interface

Provides:
1. Always-on-top, draggable, non-focus-stealing Desktop Overlay (compact & expandable,
   optional click-through on Windows, minimize/restore, pause/resume, mode toggle).
2. Management Interface with 4 tabs:
   - Dashboard (camera status, recognition status, active shortcut count, hand states, history)
   - Shortcut Manager (CRUD, gesture registry dropdown, conflict detection, explicit Test)
   - Gesture Monitor (optional live webcam preview + landmarks + stabilization progress)
   - Settings (camera index, hold/cooldown, overlay position/opacity, preview, logging)
"""

from __future__ import annotations

import ctypes
import json
import sys
import tkinter as tk
from tkinter import messagebox, ttk
from typing import Any, Dict, Optional

from PIL import Image, ImageTk

from aircommand_service import AirCommandService
from app_settings import AppSettings
from guesture_test import SUPPORTED_GESTURES
from keyboard_engine import SUPPORTED_ACTION_TYPES

# Windows extended style constants for non-focus-stealing & click-through overlay
GWL_EXSTYLE = -20
WS_EX_LAYERED = 0x00080000
WS_EX_TRANSPARENT = 0x00000020
WS_EX_NOACTIVATE = 0x08000000


def _apply_windows_overlay_styles(window: tk.Toplevel, click_through: bool = False) -> None:
    """Apply WS_EX_NOACTIVATE (and optional WS_EX_TRANSPARENT) on Windows."""
    if sys.platform != "win32":
        return
    try:
        hwnd = ctypes.windll.user32.GetParent(window.winfo_id())
        if not hwnd:
            hwnd = window.winfo_id()
        style = ctypes.windll.user32.GetWindowLongW(hwnd, GWL_EXSTYLE)
        style |= WS_EX_NOACTIVATE | WS_EX_LAYERED
        if click_through:
            style |= WS_EX_TRANSPARENT
        else:
            style &= ~WS_EX_TRANSPARENT
        ctypes.windll.user32.SetWindowLongW(hwnd, GWL_EXSTYLE, style)
    except Exception:
        pass


class DesktopOverlay(tk.Toplevel):
    """Floating always-on-top status overlay that avoids stealing focus."""

    def __init__(self, master: tk.Tk, service: AirCommandService, on_open_manager: Any) -> None:
        super().__init__(master)
        self.service = service
        self.on_open_manager = on_open_manager
        self.settings = service.settings

        self.overrideredirect(True)
        self.attributes("-topmost", True)
        self.attributes("-alpha", self.settings.overlay_opacity)
        self.configure(bg="#18181b")

        self.geometry(f"+{self.settings.overlay_x}+{self.settings.overlay_y}")
        self._drag_x = 0
        self._drag_y = 0
        self.compact = self.settings.overlay_compact
        self.minimized = False

        self._build_ui()
        self.after(100, self._apply_styles)

    def _apply_styles(self) -> None:
        _apply_windows_overlay_styles(self, click_through=self.service.settings.overlay_click_through)

    def _start_drag(self, event: tk.Event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event: tk.Event) -> None:
        x = self.winfo_x() + (event.x - self._drag_x)
        y = self.winfo_y() + (event.y - self._drag_y)
        self.geometry(f"+{x}+{y}")
        self.service.settings.overlay_x = x
        self.service.settings.overlay_y = y

    def _build_ui(self) -> None:
        self.header = tk.Frame(self, bg="#27272a", padx=8, pady=4)
        self.header.pack(fill=tk.X)
        self.header.bind("<Button-1>", self._start_drag)
        self.header.bind("<B1-Motion>", self._on_drag)

        self.title_lbl = tk.Label(
            self.header, text="AirCommand", fg="#f4f4f5", bg="#27272a", font=("Segoe UI", 9, "bold")
        )
        self.title_lbl.pack(side=tk.LEFT)
        self.title_lbl.bind("<Button-1>", self._start_drag)
        self.title_lbl.bind("<B1-Motion>", self._on_drag)

        self.status_badge = tk.Label(
            self.header, text="PAUSED", fg="#18181b", bg="#f59e0b", padx=6, font=("Segoe UI", 8, "bold")
        )
        self.status_badge.pack(side=tk.LEFT, padx=6)

        tk.Button(
            self.header, text="UI", command=self.on_open_manager, bg="#3f3f46", fg="#fff",
            relief=tk.FLAT, font=("Segoe UI", 8), padx=4, takefocus=0
        ).pack(side=tk.RIGHT, padx=2)
        self.pause_btn = tk.Button(
            self.header, text="Resume", command=self._toggle_pause, bg="#3f3f46", fg="#fff",
            relief=tk.FLAT, font=("Segoe UI", 8), padx=4, takefocus=0
        )
        self.pause_btn.pack(side=tk.RIGHT, padx=2)
        self.compact_btn = tk.Button(
            self.header, text="-", command=self._toggle_compact, bg="#3f3f46", fg="#fff",
            relief=tk.FLAT, font=("Segoe UI", 8), padx=4, takefocus=0
        )
        self.compact_btn.pack(side=tk.RIGHT, padx=2)

        self.body = tk.Frame(self, bg="#18181b", padx=10, pady=6)
        if not self.compact:
            self.body.pack(fill=tk.BOTH, expand=True)

        self.cam_lbl = tk.Label(self.body, text="Camera: STOPPED", fg="#a1a1aa", bg="#18181b", font=("Segoe UI", 8), anchor="w")
        self.cam_lbl.pack(fill=tk.X)

        self.state_desc_lbl = tk.Label(
            self.body, text="Gesture shortcuts disabled", fg="#a1a1aa", bg="#18181b", font=("Segoe UI", 8, "bold"), anchor="w"
        )
        self.state_desc_lbl.pack(fill=tk.X, pady=(2, 0))

        self.ctrl_instr_lbl = tk.Label(
            self.body, text="Show \U0001f918 with both hands to activate.", fg="#d4d4d8", bg="#18181b", font=("Segoe UI", 8), anchor="w"
        )
        self.ctrl_instr_lbl.pack(fill=tk.X, pady=(0, 2))

        self.ctrl_prog_lbl = tk.Label(
            self.body, text="", fg="#38bdf8", bg="#18181b", font=("Segoe UI", 8, "bold"), anchor="w"
        )
        self.ctrl_prog_lbl.pack(fill=tk.X)
        self.ctrl_prog = ttk.Progressbar(self.body, maximum=100, length=240)
        self.ctrl_prog.pack(fill=tk.X, pady=(0, 4))

        self.left_lbl = tk.Label(self.body, text="Left: —", fg="#4ade80", bg="#18181b", font=("Segoe UI", 9), anchor="w")
        self.left_lbl.pack(fill=tk.X, pady=(2, 0))
        self.left_prog = ttk.Progressbar(self.body, maximum=100, length=240)
        self.left_prog.pack(fill=tk.X, pady=(0, 3))

        self.right_lbl = tk.Label(self.body, text="Right: —", fg="#e879f9", bg="#18181b", font=("Segoe UI", 9), anchor="w")
        self.right_lbl.pack(fill=tk.X)
        self.right_prog = ttk.Progressbar(self.body, maximum=100, length=240)
        self.right_prog.pack(fill=tk.X, pady=(0, 4))

        self.last_lbl = tk.Label(
            self.body, text="Last: NONE", fg="#d4d4d8", bg="#18181b", font=("Segoe UI", 8), anchor="w", wraplength=250, justify="left"
        )
        self.last_lbl.pack(fill=tk.X)

    def _toggle_pause(self) -> None:
        snap = self.service.get_snapshot()
        self.service.set_paused(not snap["is_paused"])

    def _toggle_compact(self) -> None:
        self.compact = not self.compact
        self.service.settings.overlay_compact = self.compact
        if self.compact:
            self.body.pack_forget()
            self.compact_btn.config(text="+")
        else:
            self.body.pack(fill=tk.BOTH, expand=True)
            self.compact_btn.config(text="-")

    def refresh(self, snap: Dict[str, Any]) -> None:
        app_state = snap.get("app_state", "STANDBY")
        ctrl_status = snap.get("control_status", "IDLE")
        ctrl_progress = snap.get("control_progress", 0.0)

        if snap["is_paused"]:
            self.status_badge.config(text="PAUSED", bg="#f59e0b", fg="#18181b")
            self.pause_btn.config(text="Resume")
        elif app_state == "STANDBY":
            self.status_badge.config(text="STANDBY", bg="#71717a", fg="#ffffff")
            self.pause_btn.config(text="Pause")
        else:
            self.status_badge.config(text="ACTIVE", bg="#22c55e", fg="#052e16")
            self.pause_btn.config(text="Pause")

        if self.compact:
            return

        self.cam_lbl.config(text=f"Camera: {snap['camera_status']} | Mode: {snap['mode']}")

        if app_state == "STANDBY":
            self.state_desc_lbl.config(text="Gesture shortcuts disabled", fg="#a1a1aa")
            self.ctrl_instr_lbl.config(text="Show \U0001f918 with both hands to activate.")
        else:
            self.state_desc_lbl.config(text="Gesture shortcuts enabled", fg="#4ade80")
            self.ctrl_instr_lbl.config(text="Show \U0001f44c with both hands to enter standby.")

        pct = int(ctrl_progress * 100)
        if ctrl_status == "ACTIVATING":
            self.ctrl_prog_lbl.config(text=f"Activating... {pct}%", fg="#22c55e")
            self.ctrl_prog["value"] = pct
        elif ctrl_status == "ENTERING_STANDBY":
            self.ctrl_prog_lbl.config(text=f"Entering standby... {pct}%", fg="#f59e0b")
            self.ctrl_prog["value"] = pct
        elif ctrl_status == "AWAITING_RELEASE":
            self.ctrl_prog_lbl.config(text="Release both hands...", fg="#38bdf8")
            self.ctrl_prog["value"] = 100
        else:
            self.ctrl_prog_lbl.config(text="")
            self.ctrl_prog["value"] = 0
        lh = snap["hand_states"]["Left"]
        rh = snap["hand_states"]["Right"]

        self.left_lbl.config(
            text=f"L: {lh['raw']} ({lh['status']}) -> {lh['assigned_shortcut']}" if lh["detected"] else "L: Not detected"
        )
        self.left_prog["value"] = int(lh["progress"] * 100)

        self.right_lbl.config(
            text=f"R: {rh['raw']} ({rh['status']}) -> {rh['assigned_shortcut']}" if rh["detected"] else "R: Not detected"
        )
        self.right_prog["value"] = int(rh["progress"] * 100)

        succ = snap["last_action_success"]
        color = "#4ade80" if succ is True else ("#f87171" if succ is False else "#d4d4d8")
        self.last_lbl.config(text=f"Last: {snap['last_action_text']}", fg=color)


class AirCommandApp(tk.Tk):
    """Main Management Interface & Overlay Controller."""

    def __init__(self, service: Optional[AirCommandService] = None) -> None:
        super().__init__()
        self.service = service or AirCommandService()
        self.title("AirCommand — Gesture Desktop Controller")
        self.geometry("920x640")
        self.minsize(820, 560)
        self.protocol("WM_DELETE_WINDOW", self._on_close)

        self._preview_photo: Optional[ImageTk.PhotoImage] = None
        self._build_main_ui()
        self.overlay = DesktopOverlay(self, self.service, self._restore_main_window)

        if self.service.settings.start_minimized:
            self.iconify()

        self.service.start()
        self.after(80, self._poll_ui)

    def _restore_main_window(self) -> None:
        self.deiconify()
        self.lift()
        self.focus_force()

    def _build_main_ui(self) -> None:
        # Top control bar
        top = ttk.Frame(self, padding=8)
        top.pack(fill=tk.X)

        self.mode_lbl = ttk.Label(top, text="Status: PAUSED (DRY-RUN)", font=("Segoe UI", 10, "bold"))
        self.mode_lbl.pack(side=tk.LEFT)

        ttk.Button(top, text="Enable LIVE", command=lambda: self.service.set_mode("LIVE")).pack(side=tk.RIGHT, padx=4)
        ttk.Button(top, text="Dry-Run Mode", command=lambda: self.service.set_mode("DRY_RUN")).pack(side=tk.RIGHT, padx=4)
        ttk.Button(top, text="EMERGENCY PAUSE", command=lambda: self.service.set_paused(True)).pack(side=tk.RIGHT, padx=4)

        self.notebook = ttk.Notebook(self)
        self.notebook.pack(fill=tk.BOTH, expand=True, padx=8, pady=4)

        self.tab_dashboard = ttk.Frame(self.notebook, padding=10)
        self.tab_shortcuts = ttk.Frame(self.notebook, padding=10)
        self.tab_monitor = ttk.Frame(self.notebook, padding=10)
        self.tab_settings = ttk.Frame(self.notebook, padding=10)

        self.notebook.add(self.tab_dashboard, text="Dashboard")
        self.notebook.add(self.tab_shortcuts, text="Shortcut Manager")
        self.notebook.add(self.tab_monitor, text="Gesture Monitor")
        self.notebook.add(self.tab_settings, text="Settings")

        self._build_dashboard_tab()
        self._build_shortcuts_tab()
        self._build_monitor_tab()
        self._build_settings_tab()

    # -------------------------------------------------------------------------
    # Dashboard Tab
    # -------------------------------------------------------------------------
    def _build_dashboard_tab(self) -> None:
        info = ttk.LabelFrame(self.tab_dashboard, text="System Status", padding=10)
        info.pack(fill=tk.X, pady=(0, 8))

        self.dash_cam_lbl = ttk.Label(info, text="Camera: STOPPED")
        self.dash_cam_lbl.pack(anchor="w")
        self.dash_rec_lbl = ttk.Label(info, text="Recognition: PAUSED")
        self.dash_rec_lbl.pack(anchor="w")
        self.dash_cnt_lbl = ttk.Label(info, text="Active Shortcuts: 0")
        self.dash_cnt_lbl.pack(anchor="w")
        self.dash_left_lbl = ttk.Label(info, text="Left Hand: Not detected")
        self.dash_left_lbl.pack(anchor="w")
        self.dash_right_lbl = ttk.Label(info, text="Right Hand: Not detected")
        self.dash_right_lbl.pack(anchor="w")
        self.dash_last_lbl = ttk.Label(info, text="Last Action: NONE")
        self.dash_last_lbl.pack(anchor="w")

        hist_frame = ttk.LabelFrame(self.tab_dashboard, text="Recent Execution History (Local Only)", padding=10)
        hist_frame.pack(fill=tk.BOTH, expand=True)
        self.history_list = tk.Listbox(hist_frame, font=("Consolas", 9))
        self.history_list.pack(fill=tk.BOTH, expand=True)

    # -------------------------------------------------------------------------
    # Shortcut Manager Tab
    # -------------------------------------------------------------------------
    def _build_shortcuts_tab(self) -> None:
        cols = ("id", "name", "hand", "gesture", "type", "target", "hold_ms", "cooldown_ms", "mode", "enabled")
        self.tree = ttk.Treeview(self.tab_shortcuts, columns=cols, show="headings", height=12)
        for c in cols:
            self.tree.heading(c, text=c.upper())
            self.tree.column(c, width=82, anchor="w")
        self.tree.column("name", width=130)
        self.tree.column("target", width=130)
        self.tree.pack(fill=tk.BOTH, expand=True)

        btns = ttk.Frame(self.tab_shortcuts, padding=(0, 8))
        btns.pack(fill=tk.X)
        ttk.Button(btns, text="Add Shortcut", command=self._add_shortcut_dialog).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Edit Selected", command=self._edit_shortcut_dialog).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Delete Selected", command=self._delete_shortcut).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Toggle Enable", command=self._toggle_shortcut).pack(side=tk.LEFT, padx=3)
        ttk.Button(btns, text="Test Selected Action", command=self._test_shortcut).pack(side=tk.LEFT, padx=3)

        self.conflict_lbl = ttk.Label(self.tab_shortcuts, text="", foreground="red")
        self.conflict_lbl.pack(anchor="w")
        self._refresh_shortcuts_table()

    def _refresh_shortcuts_table(self) -> None:
        for item in self.tree.get_children():
            self.tree.delete(item)
        for e in self.service.shortcut_manager.entries:
            self.tree.insert(
                "", tk.END, iid=e.id,
                values=(e.id, e.name, e.hand, e.gesture, e.action_type, e.hotkey, e.hold_ms, e.cooldown_ms, e.trigger_mode, "Yes" if e.enabled else "No")
            )
        conflicts = self.service.shortcut_manager.detect_conflicts()
        if conflicts:
            self.conflict_lbl.config(text=f"Warning: Conflicting enabled mappings detected: {conflicts}")
        else:
            self.conflict_lbl.config(text="No mapping conflicts.")

    def _shortcut_form_dialog(self, title: str, existing: Optional[Any] = None) -> None:
        dlg = tk.Toplevel(self)
        dlg.title(title)
        dlg.geometry("430x420")
        dlg.transient(self)
        dlg.grab_set()

        f = ttk.Frame(dlg, padding=12)
        f.pack(fill=tk.BOTH, expand=True)

        name_var = tk.StringVar(value=existing.name if existing else "")
        hand_var = tk.StringVar(value=existing.hand if existing else "Left")
        gest_var = tk.StringVar(value=existing.gesture if existing else SUPPORTED_GESTURES[0])
        type_var = tk.StringVar(value=existing.action_type if existing else "hotkey")
        param_var = tk.StringVar(value=json.dumps(existing.action) if existing else '{"type": "hotkey", "keys": ["ctrl", "c"]}')
        hold_var = tk.IntVar(value=existing.hold_ms if existing else 500)
        cd_var = tk.IntVar(value=existing.cooldown_ms if existing else 800)
        mode_var = tk.StringVar(value=existing.trigger_mode if existing else "once")
        enabled_var = tk.BooleanVar(value=existing.enabled if existing else True)

        row = 0
        for label, widget in [
            ("Name:", ttk.Entry(f, textvariable=name_var, width=35)),
            ("Hand:", ttk.Combobox(f, textvariable=hand_var, values=["Left", "Right"], state="readonly")),
            ("Gesture:", ttk.Combobox(f, textvariable=gest_var, values=list(SUPPORTED_GESTURES), state="readonly")),
            ("Action Type:", ttk.Combobox(f, textvariable=type_var, values=sorted(SUPPORTED_ACTION_TYPES), state="readonly")),
            ("Action JSON:", ttk.Entry(f, textvariable=param_var, width=35)),
            ("Hold (ms):", ttk.Entry(f, textvariable=hold_var, width=15)),
            ("Cooldown (ms):", ttk.Entry(f, textvariable=cd_var, width=15)),
            ("Trigger Mode:", ttk.Combobox(f, textvariable=mode_var, values=["once", "continuous"], state="readonly")),
        ]:
            ttk.Label(f, text=label).grid(row=row, column=0, sticky="w", pady=4)
            widget.grid(row=row, column=1, sticky="ew", pady=4)
            row += 1

        ttk.Checkbutton(f, text="Enabled", variable=enabled_var).grid(row=row, column=1, sticky="w", pady=4)
        row += 1

        def on_save() -> None:
            try:
                action_dict = json.loads(param_var.get())
                if existing is None:
                    self.service.shortcut_manager.create_mapping(
                        name=name_var.get(), hand=hand_var.get(), gesture=gest_var.get(),
                        action=action_dict, hold_ms=hold_var.get(), cooldown_ms=cd_var.get(),
                        trigger_mode=mode_var.get(), enabled=enabled_var.get(),
                    )
                else:
                    self.service.shortcut_manager.update_mapping(
                        existing.id, name=name_var.get(), hand=hand_var.get(), gesture=gest_var.get(),
                        action=action_dict, hold_ms=hold_var.get(), cooldown_ms=cd_var.get(),
                        trigger_mode=mode_var.get(), enabled=enabled_var.get(),
                    )
                self._refresh_shortcuts_table()
                dlg.destroy()
            except Exception as exc:
                messagebox.showerror("Validation Error", str(exc), parent=dlg)

        ttk.Button(f, text="Save", command=on_save).grid(row=row, column=1, sticky="e", pady=10)

    def _add_shortcut_dialog(self) -> None:
        self._shortcut_form_dialog("Add Shortcut")

    def _edit_shortcut_dialog(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        entry = next((e for e in self.service.shortcut_manager.entries if e.id == sel[0]), None)
        if entry:
            self._shortcut_form_dialog(f"Edit {entry.id}", existing=entry)

    def _delete_shortcut(self) -> None:
        sel = self.tree.selection()
        if sel and messagebox.askyesno("Delete", f"Delete shortcut {sel[0]}?"):
            self.service.shortcut_manager.delete_mapping(sel[0])
            self._refresh_shortcuts_table()

    def _toggle_shortcut(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        entry = next((e for e in self.service.shortcut_manager.entries if e.id == sel[0]), None)
        if entry:
            self.service.shortcut_manager.set_mapping_enabled(entry.id, not entry.enabled)
            self._refresh_shortcuts_table()

    def _test_shortcut(self) -> None:
        sel = self.tree.selection()
        if not sel:
            return
        res = self.service.shortcut_manager.test_mapping(sel[0])
        messagebox.showinfo("Action Test Result", f"Success: {res.success}\n{res.message}")

    # -------------------------------------------------------------------------
    # Gesture Monitor Tab
    # -------------------------------------------------------------------------
    def _build_monitor_tab(self) -> None:
        ctrl = ttk.Frame(self.tab_monitor)
        ctrl.pack(fill=tk.X, pady=(0, 6))

        self.preview_var = tk.BooleanVar(value=self.service.settings.show_camera_preview)
        ttk.Checkbutton(ctrl, text="Show Camera Preview", variable=self.preview_var, command=self._toggle_preview).pack(side=tk.LEFT)

        self.test_mode_var = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            ctrl, text="Gesture Testing Mode (Suppress Action Execution)",
            variable=self.test_mode_var,
            command=lambda: self.service.set_testing_mode(self.test_mode_var.get()),
        ).pack(side=tk.LEFT, padx=16)

        self.mon_status_lbl = ttk.Label(self.tab_monitor, text="Left: — | Right: —")
        self.mon_status_lbl.pack(anchor="w", pady=4)

        self.preview_label = ttk.Label(self.tab_monitor, text="Camera preview hidden (enable checkbox above to view).")
        self.preview_label.pack(fill=tk.BOTH, expand=True)

    def _toggle_preview(self) -> None:
        self.service.settings.show_camera_preview = self.preview_var.get()
        self.service.settings_manager.save(self.service.settings)
        if not self.preview_var.get():
            self.preview_label.config(image="", text="Camera preview hidden (enable checkbox above to view).")

    # -------------------------------------------------------------------------
    # Settings Tab
    # -------------------------------------------------------------------------
    def _build_settings_tab(self) -> None:
        s = self.service.settings
        f = ttk.Frame(self.tab_settings, padding=6)
        f.pack(fill=tk.BOTH, expand=True)

        self.set_cam = tk.IntVar(value=s.camera_index)
        self.set_hold = tk.IntVar(value=s.global_hold_ms)
        self.set_cd = tk.IntVar(value=s.global_cooldown_ms)
        self.set_opacity = tk.DoubleVar(value=s.overlay_opacity)
        self.set_click_through = tk.BooleanVar(value=s.overlay_click_through)
        self.set_start_min = tk.BooleanVar(value=s.start_minimized)
        self.set_logging = tk.BooleanVar(value=s.enable_local_logging)

        rows = [
            ("Camera Index:", ttk.Entry(f, textvariable=self.set_cam, width=10)),
            ("Global Hold Duration (ms):", ttk.Entry(f, textvariable=self.set_hold, width=10)),
            ("Global Cooldown (ms):", ttk.Entry(f, textvariable=self.set_cd, width=10)),
            ("Overlay Opacity (0.3–1.0):", ttk.Entry(f, textvariable=self.set_opacity, width=10)),
        ]
        for idx, (lbl, w) in enumerate(rows):
            ttk.Label(f, text=lbl).grid(row=idx, column=0, sticky="w", pady=4)
            w.grid(row=idx, column=1, sticky="w", pady=4)

        ttk.Checkbutton(f, text="Overlay Click-Through (Windows)", variable=self.set_click_through).grid(row=4, column=1, sticky="w", pady=4)
        ttk.Checkbutton(f, text="Start Minimized", variable=self.set_start_min).grid(row=5, column=1, sticky="w", pady=4)
        ttk.Checkbutton(f, text="Enable Local Execution Logging", variable=self.set_logging).grid(row=6, column=1, sticky="w", pady=4)

        ttk.Button(f, text="Save & Apply Settings", command=self._save_settings).grid(row=7, column=1, sticky="w", pady=12)

    def _save_settings(self) -> None:
        s = self.service.settings
        updated = AppSettings(
            camera_index=self.set_cam.get(),
            global_hold_ms=self.set_hold.get(),
            global_cooldown_ms=self.set_cd.get(),
            release_ms=s.release_ms,
            overlay_x=s.overlay_x,
            overlay_y=s.overlay_y,
            overlay_opacity=self.set_opacity.get(),
            overlay_compact=s.overlay_compact,
            overlay_click_through=self.set_click_through.get(),
            show_camera_preview=self.preview_var.get(),
            start_minimized=self.set_start_min.get(),
            pause_hotkey=s.pause_hotkey,
            enable_local_logging=self.set_logging.get(),
        )
        self.service.apply_settings(updated)
        self.overlay.attributes("-alpha", updated.overlay_opacity)
        _apply_windows_overlay_styles(self.overlay, click_through=updated.overlay_click_through)
        messagebox.showinfo("Settings", "Settings saved and applied.")

    # -------------------------------------------------------------------------
    # Periodic UI Refresh & Clean Shutdown
    # -------------------------------------------------------------------------
    def _poll_ui(self) -> None:
        snap = self.service.get_snapshot()
        self.overlay.refresh(snap)

        app_state = snap.get("app_state", "STANDBY")
        state_str = "PAUSED" if snap["is_paused"] else f"{app_state} ({snap['mode']})"
        self.mode_lbl.config(text=f"Status: {state_str}")
        self.dash_cam_lbl.config(text=f"Camera: {snap['camera_status']}")
        self.dash_rec_lbl.config(text=f"Recognition: {state_str} | Test Mode: {snap['testing_mode']}")
        self.dash_cnt_lbl.config(text=f"Active Shortcuts: {snap['active_shortcuts']}")

        lh = snap["hand_states"]["Left"]
        rh = snap["hand_states"]["Right"]
        self.dash_left_lbl.config(text=f"Left Hand: {lh['raw']} [{lh['status']}] -> {lh['assigned_shortcut']}")
        self.dash_right_lbl.config(text=f"Right Hand: {rh['raw']} [{rh['status']}] -> {rh['assigned_shortcut']}")
        self.dash_last_lbl.config(text=f"Last Action: {snap['last_action_text']}")

        self.history_list.delete(0, tk.END)
        for item in snap["history"]:
            self.history_list.insert(tk.END, item)

        self.mon_status_lbl.config(
            text=f"Left: {lh['raw']} ({lh['status']}, {int(lh['progress']*100)}%)  |  Right: {rh['raw']} ({rh['status']}, {int(rh['progress']*100)}%)"
        )

        if self.preview_var.get() and self.notebook.index(self.notebook.select()) == 2:
            frame = self.service.get_latest_frame_rgb()
            if frame is not None:
                img = Image.fromarray(frame).resize((640, 360))
                self._preview_photo = ImageTk.PhotoImage(image=img)
                self.preview_label.config(image=self._preview_photo, text="")

        self.after(80, self._poll_ui)

    def _on_close(self) -> None:
        self.service.settings_manager.save(self.service.settings)
        self.service.stop()
        self.destroy()


def main() -> None:
    app = AirCommandApp()
    app.mainloop()


if __name__ == "__main__":
    main()
