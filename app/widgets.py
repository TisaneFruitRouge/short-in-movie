"""Reusable Tkinter widgets for the application."""

import tkinter as tk
from datetime import datetime
from pathlib import Path
from tkinter import filedialog

import ttkbootstrap as ttk


class FileSelector(ttk.Frame):
    """A labeled entry with a Browse button for selecting files or directories."""

    def __init__(
        self,
        parent,
        label: str,
        mode: str = "file",
        filetypes: list[tuple[str, str]] | None = None,
        **kwargs,
    ):
        super().__init__(parent, **kwargs)
        self._mode = mode
        self._filetypes = filetypes or [("All files", "*.*")]

        self._label = ttk.Label(self, text=label, width=14, anchor="w")
        self._label.pack(side="left", padx=(0, 5))

        self._var = tk.StringVar()
        self._entry = ttk.Entry(self, textvariable=self._var)
        self._entry.pack(side="left", fill="x", expand=True, padx=(0, 5))

        self._button = ttk.Button(
            self,
            text="Browse",
            command=self._browse,
            style="Outline.TButton",
            width=8,
        )
        self._button.pack(side="right")

    def _browse(self) -> None:
        if self._mode == "file":
            path = filedialog.askopenfilename(filetypes=self._filetypes)
        elif self._mode == "directory":
            path = filedialog.askdirectory()
        else:
            return

        if path:
            self._var.set(path)

    @property
    def path(self) -> str:
        return self._var.get().strip()

    @path.setter
    def path(self, value: str) -> None:
        self._var.set(value)

    def set_state(self, state: str) -> None:
        self._entry.configure(state=state)
        self._button.configure(state=state)


class LogConsole(ttk.Frame):
    """A scrollable text widget for displaying log messages."""

    def __init__(self, parent, height: int = 8, **kwargs):
        super().__init__(parent, **kwargs)

        self._text = tk.Text(
            self,
            height=height,
            wrap="word",
            state="disabled",
            font=("Menlo", 11),
            bg="#1a1a2e",
            fg="#e0e0e0",
            insertbackground="#e0e0e0",
            selectbackground="#4a4a6a",
            borderwidth=1,
            relief="solid",
        )
        scrollbar = ttk.Scrollbar(self, orient="vertical", command=self._text.yview)
        self._text.configure(yscrollcommand=scrollbar.set)

        self._text.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

    def log(self, message: str) -> None:
        """Append a timestamped message to the log."""
        timestamp = datetime.now().strftime("%H:%M:%S")
        self._text.configure(state="normal")
        self._text.insert("end", f"[{timestamp}] {message}\n")
        self._text.see("end")
        self._text.configure(state="disabled")

    def clear(self) -> None:
        """Clear all log messages."""
        self._text.configure(state="normal")
        self._text.delete("1.0", "end")
        self._text.configure(state="disabled")
