"""Main application window assembling the full GUI and orchestrating the pipeline."""

import platform
import subprocess
import threading
import tkinter as tk
from pathlib import Path
from tkinter import messagebox

import ttkbootstrap as ttk
from ttkbootstrap.constants import *

from app.widgets import FileSelector, LogConsole
from core.downloader import download_short
from core.frame_extractor import extract_frames
from core.matcher import get_or_compute_features, match_features
from core.scene_builder import Scene, build_scenes
from core.scene_exporter import export_scenes
from utils.cache import clear_cache, get_cache_size
from utils.config import AppConfig
from utils.ffmpeg import check_ffmpeg, get_duration
from utils.threading_utils import WorkerThread


class MainWindow:
    """The main application window."""

    PIPELINE_STEPS = [
        "Downloading short",
        "Extracting short frames",
        "Computing short features",
        "Extracting movie frames",
        "Computing movie features",
        "Matching frames",
        "Building scenes",
        "Exporting scenes",
    ]

    def __init__(self) -> None:
        self.root = ttk.Window(
            title="Short in Movie — Scene Extractor",
            themename="darkly",
            minsize=(850, 700),
        )
        self.root.geometry("900x750")

        self.config = AppConfig()
        self._cancel_event = threading.Event()
        self._worker: WorkerThread | None = None
        self._current_step = 0

        self._build_ui()
        self._check_dependencies()

    def _build_ui(self) -> None:
        """Build the complete UI layout."""
        main = ttk.Frame(self.root, padding=15)
        main.pack(fill="both", expand=True)

        self._build_input_section(main)
        self._build_settings_section(main)
        self._build_action_buttons(main)
        self._build_progress_section(main)
        self._build_results_section(main)
        self._build_log_section(main)

    # ── Input Section ──────────────────────────────────────────────────

    def _build_input_section(self, parent) -> None:
        frame = ttk.LabelFrame(parent, text="  Input  ")
        frame.pack(fill="x", pady=(0, 8), ipadx=10, ipady=5)

        self._movie_selector = FileSelector(
            frame,
            label="Movie file:",
            mode="file",
            filetypes=[("MP4 files", "*.mp4"), ("All video", "*.mkv *.avi *.mov")],
        )
        self._movie_selector.pack(fill="x", pady=(0, 5))

        url_frame = ttk.Frame(frame)
        url_frame.pack(fill="x")

        ttk.Label(url_frame, text="YouTube URL:", width=14, anchor="w").pack(
            side="left", padx=(0, 5)
        )
        self._url_var = tk.StringVar()
        self._url_entry = ttk.Entry(url_frame, textvariable=self._url_var)
        self._url_entry.pack(side="left", fill="x", expand=True)

    # ── Settings Section ───────────────────────────────────────────────

    def _build_settings_section(self, parent) -> None:
        frame = ttk.LabelFrame(parent, text="  Settings  ")
        frame.pack(fill="x", pady=(0, 8), ipadx=10, ipady=5)

        # Row 1: Confidence + Frame interval
        row1 = ttk.Frame(frame)
        row1.pack(fill="x", pady=(0, 5))

        # Confidence slider (min good keypoint matches)
        conf_frame = ttk.Frame(row1)
        conf_frame.pack(side="left", fill="x", expand=True, padx=(0, 15))

        self._confidence_label = ttk.Label(
            conf_frame, text=f"Min keypoint matches: {self.config.min_good_matches}"
        )
        self._confidence_label.pack(anchor="w")

        self._confidence_var = tk.IntVar(value=self.config.min_good_matches)
        self._confidence_slider = ttk.Scale(
            conf_frame,
            from_=5,
            to=50,
            variable=self._confidence_var,
            command=self._on_confidence_change,
            style="info.Horizontal.TScale",
        )
        self._confidence_slider.pack(fill="x")

        hint = ttk.Label(
            conf_frame,
            text="Lower = more matches (more false positives)  |  Higher = fewer matches (more precise)",
            font=("", 9),
            foreground="#888888",
        )
        hint.pack(anchor="w")

        # Frame interval
        interval_frame = ttk.Frame(row1)
        interval_frame.pack(side="left")

        ttk.Label(interval_frame, text="Frame interval (s):").pack(anchor="w")
        self._interval_var = tk.DoubleVar(value=self.config.short_frame_interval)
        self._interval_spin = ttk.Spinbox(
            interval_frame,
            from_=0.1,
            to=2.0,
            increment=0.1,
            textvariable=self._interval_var,
            width=6,
        )
        self._interval_spin.pack(anchor="w")

        # Row 2: Padding + Gap tolerance + Output dir
        row2 = ttk.Frame(frame)
        row2.pack(fill="x", pady=(5, 0))

        # Padding
        pad_frame = ttk.Frame(row2)
        pad_frame.pack(side="left", padx=(0, 15))
        ttk.Label(pad_frame, text="Padding (s):").pack(anchor="w")
        self._padding_var = tk.DoubleVar(value=self.config.padding)
        ttk.Spinbox(
            pad_frame,
            from_=0.0,
            to=10.0,
            increment=0.5,
            textvariable=self._padding_var,
            width=6,
        ).pack(anchor="w")

        # Gap tolerance
        gap_frame = ttk.Frame(row2)
        gap_frame.pack(side="left", padx=(0, 15))
        ttk.Label(gap_frame, text="Gap tolerance (s):").pack(anchor="w")
        self._gap_var = tk.DoubleVar(value=self.config.gap_tolerance)
        ttk.Spinbox(
            gap_frame,
            from_=1.0,
            to=10.0,
            increment=0.5,
            textvariable=self._gap_var,
            width=6,
        ).pack(anchor="w")

        # Output directory
        out_frame = ttk.Frame(row2)
        out_frame.pack(side="left", fill="x", expand=True)
        ttk.Label(out_frame, text="Output folder:").pack(anchor="w")
        self._output_selector = FileSelector(out_frame, label="", mode="directory")
        self._output_selector.path = str(self.config.output_dir)
        self._output_selector.pack(fill="x")

    def _on_confidence_change(self, value: str) -> None:
        val = int(float(value))
        self._confidence_label.configure(text=f"Min keypoint matches: {val}")

    # ── Action Buttons ─────────────────────────────────────────────────

    def _build_action_buttons(self, parent) -> None:
        frame = ttk.Frame(parent)
        frame.pack(fill="x", pady=(0, 8))

        self._start_btn = ttk.Button(
            frame,
            text="Start Matching",
            command=self._on_start,
            style="success.TButton",
            width=18,
        )
        self._start_btn.pack(side="left", padx=(0, 10))

        self._cancel_btn = ttk.Button(
            frame,
            text="Cancel",
            command=self._on_cancel,
            style="danger.TButton",
            state="disabled",
            width=10,
        )
        self._cancel_btn.pack(side="left")

        self._clear_cache_btn = ttk.Button(
            frame,
            text="Clear Cache",
            command=self._on_clear_cache,
            style="warning.Outline.TButton",
            width=12,
        )
        self._clear_cache_btn.pack(side="right")

    # ── Progress Section ───────────────────────────────────────────────

    def _build_progress_section(self, parent) -> None:
        frame = ttk.LabelFrame(parent, text="  Progress  ")
        frame.pack(fill="x", pady=(0, 8), ipadx=10, ipady=5)

        self._status_label = ttk.Label(frame, text="Ready", font=("", 11, "bold"))
        self._status_label.pack(anchor="w", pady=(0, 5))

        # Overall progress
        ttk.Label(frame, text="Overall:", font=("", 9)).pack(anchor="w")
        self._overall_progress = ttk.Progressbar(
            frame, mode="determinate", style="success.Horizontal.TProgressbar"
        )
        self._overall_progress.pack(fill="x", pady=(0, 5))

        # Step progress
        self._step_label = ttk.Label(frame, text="Current step:", font=("", 9))
        self._step_label.pack(anchor="w")
        self._step_progress = ttk.Progressbar(
            frame, mode="determinate", style="info.Horizontal.TProgressbar"
        )
        self._step_progress.pack(fill="x")

    # ── Results Section ────────────────────────────────────────────────

    def _build_results_section(self, parent) -> None:
        frame = ttk.LabelFrame(parent, text="  Results  ")
        frame.pack(fill="x", pady=(0, 8), ipadx=10, ipady=5)

        columns = ("scene", "start", "end", "duration", "matches", "confidence")
        self._tree = ttk.Treeview(frame, columns=columns, show="headings", height=5)

        self._tree.heading("scene", text="#")
        self._tree.heading("start", text="Start")
        self._tree.heading("end", text="End")
        self._tree.heading("duration", text="Duration")
        self._tree.heading("matches", text="Matches")
        self._tree.heading("confidence", text="Avg Score")

        self._tree.column("scene", width=40, anchor="center")
        self._tree.column("start", width=80, anchor="center")
        self._tree.column("end", width=80, anchor="center")
        self._tree.column("duration", width=80, anchor="center")
        self._tree.column("matches", width=70, anchor="center")
        self._tree.column("confidence", width=80, anchor="center")

        scrollbar = ttk.Scrollbar(frame, orient="vertical", command=self._tree.yview)
        self._tree.configure(yscrollcommand=scrollbar.set)

        self._tree.pack(side="left", fill="both", expand=True)
        scrollbar.pack(side="right", fill="y")

        self._open_folder_btn = ttk.Button(
            frame,
            text="Open Output Folder",
            command=self._open_output_folder,
            state="disabled",
        )
        self._open_folder_btn.pack(side="bottom", pady=(5, 0))

    # ── Log Section ────────────────────────────────────────────────────

    def _build_log_section(self, parent) -> None:
        frame = ttk.LabelFrame(parent, text="  Log  ")
        frame.pack(fill="both", expand=True, ipadx=5, ipady=5)

        self._log = LogConsole(frame, height=6)
        self._log.pack(fill="both", expand=True)

    # ── Dependency Check ───────────────────────────────────────────────

    def _check_dependencies(self) -> None:
        try:
            check_ffmpeg()
            self._log.log("ffmpeg and ffprobe found on PATH")
        except Exception as e:
            self._log.log(f"WARNING: {e}")
            messagebox.showwarning(
                "Dependency Missing",
                str(e),
            )

    # ── Action Handlers ────────────────────────────────────────────────

    def _on_start(self) -> None:
        """Validate inputs and start the matching pipeline."""
        movie_path = self._movie_selector.path
        url = self._url_var.get().strip()

        if not movie_path:
            messagebox.showerror("Error", "Please select a movie file.")
            return
        if not Path(movie_path).is_file():
            messagebox.showerror("Error", f"Movie file not found:\n{movie_path}")
            return
        if not url:
            messagebox.showerror("Error", "Please enter a YouTube URL.")
            return

        # Update config from UI
        self.config.min_good_matches = int(self._confidence_var.get())
        self.config.short_frame_interval = self._interval_var.get()
        self.config.movie_frame_interval = self._interval_var.get() + 0.1
        self.config.padding = self._padding_var.get()
        self.config.gap_tolerance = self._gap_var.get()

        output_path = self._output_selector.path
        if output_path:
            self.config.output_dir = Path(output_path)

        # Reset UI
        self._set_running(True)
        self._log.clear()
        self._clear_results()
        self._cancel_event.clear()
        self._current_step = 0

        self._log.log(f"Movie: {movie_path}")
        self._log.log(f"YouTube URL: {url}")
        self._log.log(f"Min keypoint matches: {self.config.min_good_matches}")
        self._log.log(f"Frame interval: {self.config.short_frame_interval}s")
        self._log.log(
            f"Padding: {self.config.padding}s | Gap tolerance: {self.config.gap_tolerance}s"
        )

        self._worker = WorkerThread(
            target=self._run_pipeline,
            args=(Path(movie_path), url),
            on_success=lambda result: self.root.after(
                0, self._on_pipeline_done, result
            ),
            on_error=lambda e, tb: self.root.after(0, self._on_pipeline_error, e, tb),
            cancel_event=self._cancel_event,
        )
        self._worker.start()

    def _on_cancel(self) -> None:
        """Cancel the running pipeline."""
        self._cancel_event.set()
        self._log.log("Cancellation requested...")
        self._cancel_btn.configure(state="disabled")

    def _on_clear_cache(self) -> None:
        """Clear the feature cache."""
        size = get_cache_size(self.config.cache_dir)
        if size == 0:
            messagebox.showinfo("Cache", "Cache is already empty.")
            return
        size_mb = size / (1024 * 1024)
        if messagebox.askyesno(
            "Clear Cache",
            f"Delete cached features ({size_mb:.1f} MB)?",
        ):
            count = clear_cache(self.config.cache_dir)
            self._log.log(f"Cleared {count} cache files ({size_mb:.1f} MB)")
            messagebox.showinfo("Cache", f"Cleared {count} cache files.")

    def _set_running(self, running: bool) -> None:
        """Toggle UI state between running and idle."""
        state = "disabled" if running else "normal"
        self._start_btn.configure(state=state)
        self._movie_selector.set_state(state)
        self._url_entry.configure(state=state)
        self._confidence_slider.configure(state=state)
        self._interval_spin.configure(state=state)
        self._cancel_btn.configure(state="normal" if running else "disabled")

    def _clear_results(self) -> None:
        for item in self._tree.get_children():
            self._tree.delete(item)
        self._open_folder_btn.configure(state="disabled")

    # ── Pipeline ───────────────────────────────────────────────────────

    def _update_status(self, message: str, step_pct: float) -> None:
        """Thread-safe status update."""
        self.root.after(0, self._apply_status, message, step_pct)

    def _apply_status(self, message: str, step_pct: float) -> None:
        self._status_label.configure(text=message)
        self._step_progress["value"] = step_pct
        self._step_label.configure(
            text=f"Step {self._current_step + 1}/{len(self.PIPELINE_STEPS)}: "
            f"{self.PIPELINE_STEPS[self._current_step]}"
        )
        overall = (
            (self._current_step + step_pct / 100) / len(self.PIPELINE_STEPS)
        ) * 100
        self._overall_progress["value"] = overall

    def _advance_step(self) -> None:
        self._current_step += 1
        self.root.after(0, self._apply_status, "Processing...", 0)

    def _log_safe(self, message: str) -> None:
        self.root.after(0, self._log.log, message)

    def _run_pipeline(
        self, movie_path: Path, url: str
    ) -> tuple[list[Scene], list[Path]]:
        """Run the full matching pipeline (called in worker thread)."""
        total = len(self.PIPELINE_STEPS)

        # Step 1: Download short
        self._current_step = 0
        self._log_safe(f"Step 1/{total}: Downloading YouTube short...")
        self.config.temp_dir.mkdir(parents=True, exist_ok=True)

        # Clean temp dir
        for f in self.config.temp_dir.iterdir():
            if f.is_file():
                f.unlink()

        short_path = download_short(
            url,
            self.config.temp_dir,
            progress_callback=self._update_status,
            cancel_event=self._cancel_event,
        )
        self._log_safe(f"Short downloaded: {short_path}")
        self._advance_step()

        # Step 2: Extract short frames
        self._log_safe(f"Step 2/{total}: Extracting frames from short...")
        short_frames = extract_frames(
            short_path,
            interval=self.config.short_frame_interval,
            frame_size=self.config.frame_size,
            progress_callback=self._update_status,
            cancel_event=self._cancel_event,
        )
        self._log_safe(f"Extracted {len(short_frames)} frames from short")
        self._advance_step()

        # Step 3: Compute short features (with cache)
        self._log_safe(f"Step 3/{total}: Computing short features...")
        short_features = get_or_compute_features(
            short_frames,
            short_path,
            interval=self.config.short_frame_interval,
            frame_size=self.config.frame_size,
            n_features=self.config.n_features,
            cache_dir=self.config.cache_dir,
            progress_callback=self._update_status,
            label="short",
        )
        valid_short = sum(1 for _, _, d in short_features if d is not None)
        self._log_safe(
            f"Short: {valid_short}/{len(short_features)} frames have features"
        )
        self._advance_step()

        # Step 4: Extract movie frames
        self._log_safe(f"Step 4/{total}: Extracting frames from movie...")
        movie_frames = extract_frames(
            movie_path,
            interval=self.config.movie_frame_interval,
            frame_size=self.config.frame_size,
            progress_callback=self._update_status,
            cancel_event=self._cancel_event,
        )
        self._log_safe(f"Extracted {len(movie_frames)} frames from movie")
        self._advance_step()

        # Step 5: Compute movie features (with cache)
        self._log_safe(f"Step 5/{total}: Computing movie features...")
        movie_features = get_or_compute_features(
            movie_frames,
            movie_path,
            interval=self.config.movie_frame_interval,
            frame_size=self.config.frame_size,
            n_features=self.config.n_features,
            cache_dir=self.config.cache_dir,
            progress_callback=self._update_status,
            label="movie",
        )
        valid_movie = sum(1 for _, _, d in movie_features if d is not None)
        self._log_safe(
            f"Movie: {valid_movie}/{len(movie_features)} frames have features"
        )
        self._advance_step()

        # Step 6: Match features
        self._log_safe(f"Step 6/{total}: Matching features...")
        matches = match_features(
            short_features,
            movie_features,
            min_good_matches=self.config.min_good_matches,
            ratio_threshold=self.config.ratio_threshold,
            progress_callback=self._update_status,
            cancel_event=self._cancel_event,
        )
        self._log_safe(f"Found {len(matches)} confirmed matches")
        self._advance_step()

        if not matches:
            self._log_safe(
                "No matching scenes found. Try lowering the confidence threshold."
            )
            return ([], [])

        # Step 7: Build scenes
        self._log_safe(f"Step 7/{total}: Building scenes from matches...")
        self._update_status("Building scenes...", 50)
        movie_duration = get_duration(movie_path)
        scenes = build_scenes(
            matches,
            gap_tolerance=self.config.gap_tolerance,
            padding=self.config.padding,
            movie_duration=movie_duration,
        )
        self._log_safe(f"Built {len(scenes)} scenes")
        for i, s in enumerate(scenes, 1):
            self._log_safe(
                f"  Scene {i}: {s.start:.1f}s - {s.end:.1f}s "
                f"({s.end - s.start:.1f}s, {s.match_count} matches, "
                f"avg score: {s.avg_score:.3f})"
            )
        self._advance_step()

        # Step 8: Export scenes
        self._log_safe(f"Step 8/{total}: Exporting scenes...")
        exported = export_scenes(
            movie_path,
            scenes,
            self.config.output_dir,
            progress_callback=self._update_status,
            cancel_event=self._cancel_event,
        )
        self._log_safe(
            f"Exported {len(exported)} scene files to {self.config.output_dir}"
        )

        return (scenes, exported)

    def _on_pipeline_done(self, result: tuple[list[Scene], list[Path]]) -> None:
        """Handle successful pipeline completion."""
        scenes, exported = result
        self._set_running(False)
        self._overall_progress["value"] = 100
        self._step_progress["value"] = 100

        if not scenes:
            self._status_label.configure(text="Complete — no matches found")
            return

        self._status_label.configure(text=f"Complete — {len(scenes)} scenes extracted")
        self._populate_results(scenes)
        self._open_folder_btn.configure(state="normal")
        self._log.log("Done!")

    def _on_pipeline_error(self, error: Exception, tb: str) -> None:
        """Handle pipeline failure."""
        self._set_running(False)
        self._status_label.configure(text="Error")
        self._overall_progress["value"] = 0
        self._step_progress["value"] = 0

        self._log.log(f"ERROR: {error}")
        self._log.log(tb)
        messagebox.showerror("Pipeline Error", str(error))

    def _populate_results(self, scenes: list[Scene]) -> None:
        """Fill the results treeview with scene data."""
        self._clear_results()
        for i, scene in enumerate(scenes, 1):
            duration = scene.end - scene.start
            self._tree.insert(
                "",
                "end",
                values=(
                    i,
                    self._fmt_time(scene.start),
                    self._fmt_time(scene.end),
                    f"{duration:.1f}s",
                    scene.match_count,
                    f"{scene.avg_score:.3f}",
                ),
            )

    @staticmethod
    def _fmt_time(seconds: float) -> str:
        """Format seconds as MM:SS.s"""
        m, s = divmod(seconds, 60)
        return f"{int(m):02d}:{s:05.2f}"

    def _open_output_folder(self) -> None:
        """Open the output folder in the system file manager."""
        path = self.config.output_dir.resolve()
        if not path.exists():
            messagebox.showinfo("Info", "Output folder does not exist yet.")
            return

        system = platform.system()
        if system == "Darwin":
            subprocess.Popen(["open", str(path)])
        elif system == "Windows":
            subprocess.Popen(["explorer", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])

    def run(self) -> None:
        """Start the Tkinter main loop."""
        self.root.mainloop()
