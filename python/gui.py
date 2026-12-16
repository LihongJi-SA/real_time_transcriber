#!/usr/bin/env python3
"""Desktop window for running the Norwegian transcriber (Whisper KV + translator).

Run:
    python3 gui.py
    python3 gui.py path/to/audio.wav

Features:
  * Audio file mode or microphone recording
  * Language switch button: NO → EN (Norwegian speech → English translation)
    or EN → NO (English speech → English transcript + Norwegian transcription)
  * Norwegian transcription (nb-whisper-tiny KV-cache ONNX, CPU)
  * English translation (No-En-Transformer ONNX)
  * Background model loading / processing so the window stays responsive
"""
import argparse
import queue
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

_PYTHON_DIR = Path(__file__).resolve().parent
if str(_PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(_PYTHON_DIR))

from paths import SAMPLE_DEMO_1, TRANSLATOR_MODEL, WHISPER_KV_DIR  # noqa: E402


class TranscriberApp:
    def __init__(self, root, initial_audio=None, auto_load=True):
        self.root = root
        self.root.title("Norwegian Transcriber")
        self.root.geometry("920x680")
        self.root.minsize(720, 520)

        self.events = queue.Queue()
        self.kv_model = None
        self.translator = None
        self.models_ready = False
        self.models_loading = False
        self.busy = False
        self.recording = False
        self.direction = "no_en"  # "no_en" = Norwegian speech -> English, "en_no" = English speech -> Norwegian
        self.stop_event = threading.Event()
        self.recorded_audio = None

        self._build_ui(initial_audio)
        self.root.protocol("WM_DELETE_WINDOW", self.on_close)
        self._refresh_buttons()
        self.root.after(50, self._poll_events)
        if auto_load:
            self._start_model_load()

    # ------------------------------------------------------------------ UI
    def _build_ui(self, initial_audio):
        style = ttk.Style(self.root)
        try:
            style.theme_use("clam")
        except tk.TclError:
            pass

        container = ttk.Frame(self.root, padding=12)
        container.pack(fill="both", expand=True)

        input_frame = ttk.LabelFrame(container, text="Input", padding=10)
        input_frame.pack(fill="x")

        self.mode = tk.StringVar(value="file")
        mode_row = ttk.Frame(input_frame)
        mode_row.pack(fill="x")
        ttk.Radiobutton(mode_row, text="Audio file", variable=self.mode, value="file",
                        command=self._on_mode_change).pack(side="left", padx=(0, 12))
        ttk.Radiobutton(mode_row, text="Microphone", variable=self.mode, value="mic",
                        command=self._on_mode_change).pack(side="left")
        self.language_button = ttk.Button(mode_row, text="Language: NO → EN", command=self.toggle_language)
        self.language_button.pack(side="right")

        file_row = ttk.Frame(input_frame)
        file_row.pack(fill="x", pady=(8, 6))
        ttk.Label(file_row, text="Audio file:").pack(side="left")
        self.file_path = tk.StringVar(value=str(initial_audio) if initial_audio else str(SAMPLE_DEMO_1))
        self.file_entry = ttk.Entry(file_row, textvariable=self.file_path)
        self.file_entry.pack(side="left", fill="x", expand=True, padx=8)
        self.browse_button = ttk.Button(file_row, text="Browse...", command=self._browse)
        self.browse_button.pack(side="left")

        button_row = ttk.Frame(input_frame)
        button_row.pack(fill="x", pady=(4, 0))
        self.record_button = ttk.Button(button_row, text="● Record", command=self.start_recording)
        self.record_button.pack(side="left", padx=(0, 6))
        self.stop_button = ttk.Button(button_row, text="■ Stop", command=self.stop_recording)
        self.stop_button.pack(side="left", padx=(0, 6))
        self.transcribe_button = ttk.Button(button_row, text="Transcribe & Translate",
                                            command=self.start_processing)
        self.transcribe_button.pack(side="left", padx=(0, 6))
        self.clear_button = ttk.Button(button_row, text="Clear", command=self.clear_output)
        self.clear_button.pack(side="left")
        ttk.Button(button_row, text="Copy translation", command=self._copy_translation).pack(side="right")

        self.status_var = tk.StringVar(value="Starting...")
        status = ttk.Label(container, textvariable=self.status_var, anchor="w")
        status.pack(fill="x", pady=(8, 6))

        output = ttk.Frame(container)
        output.pack(fill="both", expand=True)
        output.columnconfigure(0, weight=1)
        output.rowconfigure(1, weight=1)
        output.rowconfigure(4, weight=1)

        self.transcript_label_var = tk.StringVar(value="Norwegian transcription")
        self.translation_label_var = tk.StringVar(value="English translation")
        ttk.Label(output, textvariable=self.transcript_label_var).grid(row=0, column=0, sticky="w")
        transcript_frame, self.transcript_text = self._make_text(output, height=9)
        transcript_frame.grid(row=1, column=0, sticky="nsew", pady=(2, 10))

        ttk.Label(output, textvariable=self.translation_label_var).grid(row=3, column=0, sticky="w")
        translation_frame, self.translation_text = self._make_text(output, height=7)
        translation_frame.grid(row=4, column=0, sticky="nsew", pady=(2, 0))

        self._on_mode_change()

    def _make_text(self, parent, height):
        frame = ttk.Frame(parent)
        frame.columnconfigure(0, weight=1)
        frame.rowconfigure(0, weight=1)
        text = tk.Text(frame, height=height, wrap="word", state="disabled",
                       font=("Helvetica", 14), relief="solid", borderwidth=1)
        scroll = ttk.Scrollbar(frame, orient="vertical", command=text.yview)
        text.configure(yscrollcommand=scroll.set)
        text.grid(row=0, column=0, sticky="nsew")
        scroll.grid(row=0, column=1, sticky="ns")
        return frame, text

    # ------------------------------------------------------------- helpers
    def _set_text(self, widget, value):
        widget.configure(state="normal")
        widget.delete("1.0", "end")
        widget.insert("1.0", value)
        widget.configure(state="disabled")

    def _set_status(self, text):
        self.status_var.set(text)

    def _on_mode_change(self):
        is_file = self.mode.get() == "file"
        state = "normal" if (is_file and not self.busy and not self.recording) else "disabled"
        self.file_entry.configure(state=state)
        self.browse_button.configure(state=state)
        self._refresh_buttons()

    def toggle_language(self):
        if self.busy or self.recording:
            return
        self.direction = "en_no" if self.direction == "no_en" else "no_en"
        self._update_language_labels()
        self._set_text(self.transcript_text, "")
        self._set_text(self.translation_text, "")
        if self.models_ready:
            self._set_status("Mode: " + ("Norwegian speech → English translation" if self.direction == "no_en"
                                         else "English speech → Norwegian transcription"))

    def _update_language_labels(self):
        if self.direction == "no_en":
            self.language_button.configure(text="Language: NO → EN")
            self.transcript_label_var.set("Norwegian transcription")
            self.translation_label_var.set("English translation")
        else:
            self.language_button.configure(text="Language: EN → NO")
            self.transcript_label_var.set("English transcription")
            self.translation_label_var.set("Norwegian transcription")

    def _refresh_buttons(self):
        idle = not self.busy
        file_mode = self.mode.get() == "file"
        self.record_button.configure(
            state="normal" if (idle and not self.recording and not file_mode) else "disabled")
        self.stop_button.configure(state="normal" if self.recording else "disabled")
        self.transcribe_button.configure(
            state="normal" if (idle and self.models_ready and not self.recording) else "disabled")
        self.clear_button.configure(state="normal" if idle else "disabled")
        self.language_button.configure(
            state="normal" if (idle and not self.recording) else "disabled")
        entry_state = "normal" if (idle and file_mode and not self.recording) else "disabled"
        self.file_entry.configure(state=entry_state)
        self.browse_button.configure(state=entry_state)

    def _browse(self):
        path = filedialog.askopenfilename(
            title="Choose an audio file",
            filetypes=[("Audio files", "*.wav *.mp3 *.flac *.ogg *.m4a"), ("All files", "*.*")],
        )
        if path:
            self.file_path.set(path)
            self.mode.set("file")
            self._on_mode_change()

    def _copy_translation(self):
        text = self.translation_text.get("1.0", "end").strip()
        if text:
            self.root.clipboard_clear()
            self.root.clipboard_append(text)
            self._set_status("Translation copied to clipboard.")

    def clear_output(self):
        self._set_text(self.transcript_text, "")
        self._set_text(self.translation_text, "")
        self._set_status("Cleared." if self.models_ready else self.status_var.get())

    # ----------------------------------------------------------- model load
    def _start_model_load(self):
        if self.models_loading or self.models_ready:
            return
        self.models_loading = True
        self._set_status("Loading Whisper KV model and translator...")
        self._refresh_buttons()
        threading.Thread(target=self._worker_load_models, daemon=True).start()

    def _worker_load_models(self):
        started = time.perf_counter()
        try:
            from onnx_export.kv_runner import WhisperKVModel
            from translator.model import ONNXModelExecutor

            kv = WhisperKVModel(WHISPER_KV_DIR)
            translator = ONNXModelExecutor(src="no", trg="en")
            translator.load_onnx_model(TRANSLATOR_MODEL)
            self.events.put(("models_ready", (kv, translator, time.perf_counter() - started)))
        except Exception as exc:  # pragma: no cover - shown to user
            self.events.put(("error", f"Failed to load models: {exc}"))

    # ----------------------------------------------------------- recording
    def start_recording(self):
        if self.busy or self.recording:
            return
        self.stop_event.clear()
        self.recording = True
        self._set_status("Recording... click Stop when finished.")
        self._refresh_buttons()
        threading.Thread(target=self._worker_record, daemon=True).start()

    def stop_recording(self):
        if self.recording:
            self.stop_event.set()
            self._set_status("Finishing recording...")

    def _worker_record(self):
        try:
            import speech_recognition as sr
            from audio_utils import SAMPLE_RATE, pcm16_to_float32

            recognizer = sr.Recognizer()
            recognizer.energy_threshold = 1000
            recognizer.dynamic_energy_threshold = False
            chunks = []
            with sr.Microphone(sample_rate=SAMPLE_RATE) as source:
                recognizer.adjust_for_ambient_noise(source)
                while not self.stop_event.is_set():
                    try:
                        chunks.append(recognizer.listen(source, timeout=1, phrase_time_limit=None))
                    except sr.WaitTimeoutError:
                        pass
            self.events.put(("recording_done", pcm16_to_float32(b"".join(c.get_raw_data() for c in chunks)) if chunks else None))
        except Exception as exc:  # pragma: no cover - shown to user
            self.events.put(("error", f"Recording failed: {exc}"))

    # ---------------------------------------------------------- processing
    def start_processing(self):
        if self.busy or self.recording or not self.models_ready:
            return
        if self.mode.get() == "mic":
            if self.recorded_audio is None or len(self.recorded_audio) == 0:
                messagebox.showinfo("No recording", "Record some audio with the microphone first, then stop and retry.")
                return
            source = ("array", self.recorded_audio)
        else:
            path = self.file_path.get().strip()
            if not path:
                messagebox.showinfo("No audio file", "Choose an audio file first.")
                return
            source = ("file", path)

        self.busy = True
        direction = self.direction
        self._set_status("Processing...")
        self._set_text(self.transcript_text, "")
        self._set_text(self.translation_text, "")
        self._refresh_buttons()
        threading.Thread(target=self._worker_process, args=(source, direction), daemon=True).start()

    def _worker_process(self, source, direction):
        try:
            from audio_utils import SAMPLE_RATE, load_audio_file

            kind, payload = source
            if kind == "file":
                audio = load_audio_file(payload, target_sr=SAMPLE_RATE)
            else:
                audio = payload

            if direction == "no_en":
                self.events.put(("status", "Transcribing Norwegian audio..."))
                t0 = time.perf_counter()
                transcript = self.kv_model.transcribe(audio, language="no").strip()
                t1 = time.perf_counter()
                self.events.put(("transcript", transcript))

                self.events.put(("status", "Translating to English..."))
                translation = self.translator.infer(transcript).strip() if transcript else ""
                t2 = time.perf_counter()
                self.events.put(("translation", translation))
                self.events.put(("done", (t1 - t0, t2 - t1, direction)))
            else:
                self.events.put(("status", "Transcribing English audio..."))
                t0 = time.perf_counter()
                english = self.kv_model.transcribe(audio, language="en").strip()
                t1 = time.perf_counter()
                self.events.put(("transcript", english))

                self.events.put(("status", "Transcribing into Norwegian..."))
                norwegian = self.kv_model.transcribe(audio, language="no").strip()
                t2 = time.perf_counter()
                self.events.put(("translation", norwegian))
                self.events.put(("done", (t1 - t0, t2 - t1, direction)))
        except Exception as exc:  # pragma: no cover - shown to user
            self.events.put(("error", f"Processing failed: {exc}"))

    # ---------------------------------------------------------- event loop
    def _poll_events(self):
        try:
            while True:
                event, payload = self.events.get_nowait()
                self._handle_event(event, payload)
        except queue.Empty:
            pass
        finally:
            if self.root.winfo_exists():
                self.root.after(50, self._poll_events)

    def _handle_event(self, event, payload):
        if event == "models_ready":
            self.kv_model, self.translator, elapsed = payload
            self.models_ready = True
            self.models_loading = False
            self._set_status(f"Models loaded in {elapsed:.2f}s. Ready.")
            self._refresh_buttons()
        elif event == "status":
            self._set_status(payload)
        elif event == "transcript":
            self._set_text(self.transcript_text, payload)
        elif event == "translation":
            self._set_text(self.translation_text, payload)
        elif event == "done":
            first_s, second_s, direction = payload
            self.busy = False
            if direction == "no_en":
                self._set_status(f"Done. Transcription {first_s*1000:.0f} ms, translation {second_s*1000:.0f} ms.")
            else:
                self._set_status(f"Done. English transcription {first_s*1000:.0f} ms, Norwegian {second_s*1000:.0f} ms.")
            self._refresh_buttons()
        elif event == "recording_done":
            self.recording = False
            self.recorded_audio = payload
            if payload is None:
                self._set_status("No audio recorded. Try again.")
            else:
                duration = len(payload) / 16000.0
                self._set_status(f"Recorded {duration:.1f}s. Click Transcribe & Translate.")
            self._refresh_buttons()
        elif event == "error":
            self.busy = False
            self.recording = False
            self.models_loading = False
            self._set_status(payload)
            self._refresh_buttons()
            messagebox.showerror("Transcriber error", payload)

    def on_close(self):
        try:
            if self.translator is not None:
                self.translator.close()
        except Exception:
            pass
        self.root.destroy()

    def wait_until_ready(self, timeout=30.0):
        deadline = time.time() + timeout
        while time.time() < deadline:
            self.root.update()
            if self.models_ready:
                return True
            if not self.models_loading and not self.models_ready:
                return False
            time.sleep(0.02)
        return False


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("audio", nargs="?", default=None, help="Optional audio file to pre-select")
    parser.add_argument("--self-test", action="store_true", help="Create the window, then close immediately")
    args = parser.parse_args()

    initial = Path(args.audio) if args.audio else None
    root = tk.Tk()
    if args.self_test:
        app = TranscriberApp(root, initial_audio=initial, auto_load=False)
        root.update()
        print("GUI self-test OK")
        app.on_close()
        return
    TranscriberApp(root, initial_audio=initial, auto_load=True)
    root.mainloop()


if __name__ == "__main__":
    main()
