#!/usr/bin/env python3
"""コーパス収録支援ソフト (ITA / 声優統計 / MANA / ROHAN / 任意の台本)

pip install PySide6 sounddevice soundfile numpy
python corpus_recorder.py

操作: Space=録音開始/停止  P=再生  ←↑/→↓=前後の文  N=次の未収録  Delete=録音削除
"""
from __future__ import annotations

import csv
import sys
import threading
import time
import urllib.request
from pathlib import Path

import numpy as np
import sounddevice as sd
import soundfile as sf
from PySide6 import QtCore, QtGui, QtWidgets

from corpora import ROHAN_SUBSETS, Sentence, is_rohan, parse_script, trim_silence

CLIP_LEVEL = 0.989          # 約 -0.1 dBFS
LOW_LEVEL = 0.05            # 約 -26 dBFS 未満は小さすぎ警告
SUBTYPES = {"16 bit": "PCM_16", "24 bit": "PCM_24"}
NoFocus = QtCore.Qt.FocusPolicy.NoFocus

# 台本は同梱せず、公式配布元から利用者のPCへ取得する(再配布はしない)。声優統計は CC BY-SA 4.0:
# 録音を公開する際は、クレジット表示と同ライセンスの付与が必要になる可能性がある。
_MANA_REPO = "https://raw.githubusercontent.com/shirowanisan/coeiroink-corpus-manager/main"
PRESETS = [
    ("声優統計コーパス (100文・読み付き / CC BY-SA 4.0)", "VOICEACTRESS100.txt",
     "https://raw.githubusercontent.com/voice-statistics/voice-statistics.github.com/master/assets/doc/balance_sentences.txt"),
    ("ITA コーパス (424文・読み付き)", "ITA.txt", f"{_MANA_REPO}/ita-corpus/ita-corpus-processed-by-mycoeiroink.txt"),
    ("MANA コーパス (228文・読み付き)", "MANA.txt", f"{_MANA_REPO}/mana-corpus/mana-corpus-processed-by-mycoeiroink.txt"),
    ("ROHAN コーパス (4600文)", "ROHAN4600.txt",
     "https://raw.githubusercontent.com/mmorise/rohan4600/main/Rohan4600_transcript_utf8.txt"),
]
SCRIPT_DIR = Path.home() / "corpus_scripts"


def resource_path(name: str) -> Path:
    """PyInstaller 実行時は展開先(_MEIPASS)、通常実行時はこのファイルのあるフォルダ。"""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).parent)) / name


def to_db(x: float) -> float:
    return 20 * np.log10(max(x, 1e-9))


class InputMonitor:
    """入力ストリームを常時開いてレベルを監視し、録音中だけバッファに貯める。"""

    def __init__(self):
        self.stream = None
        self.sr = 48000
        self.lock = threading.Lock()
        self.chunks: list[np.ndarray] = []
        self.recording = False
        self.peak = 0.0

    def open(self, device: int | None, sr: int):
        self.close()
        self.sr = sr
        extra = None
        if sys.platform == "win32" and device is not None:
            api = sd.query_hostapis(sd.query_devices(device)["hostapi"])["name"]
            if "WASAPI" in api:
                extra = sd.WasapiSettings(auto_convert=True)  # 共有モードでの Hz/ch 差を吸収
        self.stream = sd.InputStream(device=device, channels=1, samplerate=sr, dtype="float32",
                                     callback=self._cb, extra_settings=extra)
        self.stream.start()

    def close(self):
        if self.stream is not None:
            self.stream.stop()
            self.stream.close()
            self.stream = None

    def _cb(self, indata, frames, time_info, status):
        p = float(np.max(np.abs(indata)))
        with self.lock:
            self.peak = max(self.peak, p)
            if self.recording:
                self.chunks.append(indata[:, 0].copy())

    def start_rec(self):
        with self.lock:
            self.chunks = []
            self.recording = True

    def stop_rec(self) -> np.ndarray:
        with self.lock:
            self.recording = False
            data = np.concatenate(self.chunks) if self.chunks else np.zeros(0, dtype="float32")
            self.chunks = []
        return data

    def take_peak(self) -> float:
        with self.lock:
            p, self.peak = self.peak, 0.0
        return p


class MainWindow(QtWidgets.QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("コーパス収録支援")
        self.resize(1100, 720)
        self.settings = QtCore.QSettings("corpus-recorder", "corpus-recorder")

        self.sentences: list[Sentence] = []
        self.view: list[int] = []      # 表示中の文(self.sentences へのインデックス)
        self.cur = 0
        self.script_path: Path | None = None
        self.rohan = False
        self.done: set[str] = set()
        self.clipped: set[str] = set()
        self.is_recording = False
        self.t0 = 0.0
        self.hold_db = -90.0
        self.meter_red = False
        self.monitor = InputMonitor()

        self._build_ui()
        self._populate_devices()
        self._reopen_stream()

        self.timer = QtCore.QTimer(self)
        self.timer.timeout.connect(self.tick)
        self.timer.start(33)

        last = self.settings.value("script", "")
        if last and Path(last).exists():
            self.load_script(Path(last))
        self.setFocus()

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        central = QtWidgets.QWidget()
        self.setCentralWidget(central)
        root = QtWidgets.QHBoxLayout(central)

        # 左: 絞り込み + 文リスト
        left = QtWidgets.QVBoxLayout()
        self.filter = QtWidgets.QComboBox()
        self.filter.setFocusPolicy(NoFocus)
        self.filter.activated.connect(self.apply_filter)
        self.list = QtWidgets.QListWidget()
        self.list.setFocusPolicy(NoFocus)
        self.list.setMinimumWidth(300)
        self.list.currentRowChanged.connect(self._on_row)
        left.addWidget(self.filter)
        left.addWidget(self.list, 1)
        root.addLayout(left, 0)

        # 右
        right = QtWidgets.QVBoxLayout()
        root.addLayout(right, 1)

        top = QtWidgets.QHBoxLayout()
        self.preset_combo = QtWidgets.QComboBox()
        self.preset_combo.setFocusPolicy(NoFocus)
        for name, _, _ in PRESETS:
            self.preset_combo.addItem(name)
        top.addWidget(self.preset_combo)
        top.addWidget(self._btn("取得して開く", self.download_preset))
        top.addWidget(self._btn("ファイルを開く…", self.open_script))
        self.script_label = QtWidgets.QLabel("(台本未読み込み)")
        top.addWidget(self.script_label, 1)
        self.progress_label = QtWidgets.QLabel("")
        top.addWidget(self.progress_label)
        right.addLayout(top)

        self.id_label = QtWidgets.QLabel("")
        self.id_label.setStyleSheet("color: gray;")
        self.text_label = QtWidgets.QLabel("上のプルダウンで ITA / MANA / ROHAN を選び「取得して開く」を押すか、\n"
                                           "「ファイルを開く…」で手元の台本(txt/csv)を読み込んでください。")
        self.text_label.setWordWrap(True)
        self.text_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop | QtCore.Qt.AlignmentFlag.AlignLeft)
        f = self.text_label.font(); f.setPointSize(28); self.text_label.setFont(f)
        self.reading_label = QtWidgets.QLabel("")
        self.reading_label.setWordWrap(True)
        f = self.reading_label.font(); f.setPointSize(15); self.reading_label.setFont(f)
        self.hint_label = QtWidgets.QLabel("")
        self.hint_label.setStyleSheet("color: #b8860b;")
        self.next_label = QtWidgets.QLabel("")
        self.next_label.setStyleSheet("color: gray;")
        self.next_label.setWordWrap(True)
        right.addWidget(self.id_label)
        right.addWidget(self.text_label, 3)
        right.addWidget(self.reading_label, 1)
        right.addWidget(self.hint_label)
        right.addWidget(self.next_label)

        meter_row = QtWidgets.QHBoxLayout()
        self.meter = QtWidgets.QProgressBar()
        self.meter.setRange(0, 1000)
        self.meter.setTextVisible(False)
        self.meter.setFixedHeight(16)
        self.db_label = QtWidgets.QLabel("-90.0 dBFS")
        self.db_label.setMinimumWidth(90)
        self.rec_label = QtWidgets.QLabel("")
        self.rec_label.setMinimumWidth(110)
        meter_row.addWidget(self.meter, 1)
        meter_row.addWidget(self.db_label)
        meter_row.addWidget(self.rec_label)
        right.addLayout(meter_row)

        btns = QtWidgets.QHBoxLayout()
        self.rec_btn = self._btn("● 録音 (Space)", self.toggle_record)
        self.rec_btn.setMinimumHeight(44)
        btns.addWidget(self.rec_btn, 2)
        btns.addWidget(self._btn("◀ 前", lambda: self.go(-1)))
        btns.addWidget(self._btn("▶ 再生 (P)", self.play))
        btns.addWidget(self._btn("次 ▶", lambda: self.go(1)))
        btns.addWidget(self._btn("次の未収録 (N)", self.go_next_undone))
        btns.addWidget(self._btn("録音を削除", self.delete_take))
        right.addLayout(btns)

        box = QtWidgets.QGroupBox("設定")
        form = QtWidgets.QFormLayout(box)
        self.dev_combo = QtWidgets.QComboBox(); self.dev_combo.setFocusPolicy(NoFocus)
        self.dev_combo.activated.connect(self._reopen_stream)
        self.sr_combo = QtWidgets.QComboBox(); self.sr_combo.setFocusPolicy(NoFocus)
        for sr in (44100, 48000):
            self.sr_combo.addItem(f"{sr} Hz", sr)
        self.sr_combo.setCurrentIndex(int(self.settings.value("sr_idx", 1)))
        self.sr_combo.activated.connect(self._reopen_stream)
        self.bit_combo = QtWidgets.QComboBox(); self.bit_combo.setFocusPolicy(NoFocus)
        self.bit_combo.addItems(list(SUBTYPES))
        self.bit_combo.setCurrentText(self.settings.value("bit", "24 bit"))
        self.speaker_edit = QtWidgets.QLineEdit(self.settings.value("speaker", "speaker"))
        self.speaker_edit.editingFinished.connect(self._on_speaker)
        out_row = QtWidgets.QHBoxLayout()
        self.out_edit = QtWidgets.QLineEdit(self.settings.value("outdir", str(Path.home() / "corpus_recordings")))
        self.out_edit.editingFinished.connect(self._on_outdir)
        out_row.addWidget(self.out_edit, 1)
        out_row.addWidget(self._btn("参照…", self.choose_outdir))
        self.trim_cb = QtWidgets.QCheckBox("保存時に前後の無音をトリム (-50 dBFS, 余白0.15秒)")
        self.trim_cb.setFocusPolicy(NoFocus)
        self.play_cb = QtWidgets.QCheckBox("録音停止後に自動再生")
        self.play_cb.setFocusPolicy(NoFocus)
        self.play_cb.setChecked(True)
        form.addRow("入力デバイス", self.dev_combo)
        form.addRow("サンプリング周波数", self.sr_combo)
        form.addRow("量子化", self.bit_combo)
        form.addRow("話者名(フォルダ名)", self.speaker_edit)
        form.addRow("保存先", out_row)
        form.addRow(self.trim_cb)
        form.addRow(self.play_cb)
        form.addRow(self._btn("metadata.csv / transcript を書き出し", self.export_meta))
        right.addWidget(box)

        for key, slot in (("Space", self.toggle_record), ("P", self.play),
                          ("Right", lambda: self.go(1)), ("Down", lambda: self.go(1)),
                          ("Left", lambda: self.go(-1)), ("Up", lambda: self.go(-1)),
                          ("N", self.go_next_undone), ("Delete", self.delete_take)):
            QtGui.QShortcut(QtGui.QKeySequence(key), self, activated=slot)

    def _btn(self, label, slot):
        b = QtWidgets.QPushButton(label)
        b.setFocusPolicy(NoFocus)
        b.clicked.connect(lambda _=False: slot())
        return b

    # -------------------------------------------------------------- devices
    def _populate_devices(self):
        apis = sd.query_hostapis()
        default_in = sd.default.device[0]
        want = self.settings.value("device_name", "")
        self.dev_combo.clear()
        sel = 0
        for i, d in enumerate(sd.query_devices()):
            if d["max_input_channels"] > 0:
                self.dev_combo.addItem(f"{i}: {d['name']} [{apis[d['hostapi']]['name']}]", i)
                idx = self.dev_combo.count() - 1
                if want and d["name"] == want:
                    sel = idx
                elif not want and i == default_in:
                    sel = idx
        if not want and sys.platform == "win32":
            name = sd.query_devices(default_in)["name"] if default_in is not None and default_in >= 0 else ""
            for k in range(self.dev_combo.count()):
                if "WASAPI" in self.dev_combo.itemText(k) and name and name[:20] in self.dev_combo.itemText(k):
                    sel = k
                    break
        if self.dev_combo.count():
            self.dev_combo.setCurrentIndex(sel)

    def _reopen_stream(self):
        if self.is_recording:
            return
        dev = self.dev_combo.currentData()
        sr = self.sr_combo.currentData()
        try:
            self.monitor.open(dev, sr)
            self.statusBar().showMessage(f"入力: {self.dev_combo.currentText()} / {sr} Hz")
            name = sd.query_devices(dev)["name"] if dev is not None else ""
            self.settings.setValue("device_name", name)
            self.settings.setValue("sr_idx", self.sr_combo.currentIndex())
        except Exception as e:  # デバイスが対応しないレート等
            QtWidgets.QMessageBox.warning(self, "入力デバイスを開けません", str(e))

    # -------------------------------------------------------------- script
    def download_preset(self):
        _, fname, url = PRESETS[self.preset_combo.currentIndex()]
        dest = SCRIPT_DIR / fname
        if not dest.exists():
            QtWidgets.QApplication.setOverrideCursor(QtCore.Qt.CursorShape.WaitCursor)
            try:
                SCRIPT_DIR.mkdir(parents=True, exist_ok=True)
                with urllib.request.urlopen(url, timeout=20) as r:
                    dest.write_bytes(r.read())
            except Exception as e:
                QtWidgets.QMessageBox.warning(
                    self, "取得できませんでした",
                    f"{e}\n\nネットワークを確認するか、配布元から手動で保存して「ファイルを開く…」で読み込んでください。\n{url}")
                return
            finally:
                QtWidgets.QApplication.restoreOverrideCursor()
        self.load_script(dest)

    def open_script(self):
        start = str(self.script_path.parent) if self.script_path else str(SCRIPT_DIR if SCRIPT_DIR.exists() else Path.home())
        path, _ = QtWidgets.QFileDialog.getOpenFileName(
            self, "台本ファイルを選択", start, "台本 (*.txt *.csv *.tsv);;すべて (*)")
        if path:
            self.load_script(Path(path))

    def load_script(self, path: Path):
        try:
            sents = parse_script(path)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "読み込みエラー", str(e))
            return
        if not sents:
            QtWidgets.QMessageBox.warning(self, "読み込みエラー", "文が見つかりませんでした。")
            return
        self.script_path = path
        self.settings.setValue("script", str(path))
        self.sentences = sents
        self.rohan = is_rohan(sents)
        self.clipped.clear()
        self.script_label.setText(f"{path.name}  ({len(sents)}文)")

        self.filter.clear()
        self.filter.addItem("すべて", None)
        if self.rohan:
            for name, a, b in ROHAN_SUBSETS:
                self.filter.addItem(f"{name}  ({a}–{b})", ("range", a, b))
        else:
            groups = list(dict.fromkeys(s.group for s in sents))
            if len(groups) > 1:
                for g in groups:
                    n = sum(1 for s in sents if s.group == g)
                    self.filter.addItem(f"{g}  ({n}文)", ("group", g))
        self.apply_filter()
        self.go_next_undone()

    def apply_filter(self):
        data = self.filter.currentData()
        if data is None:
            self.view = list(range(len(self.sentences)))
        elif data[0] == "range":
            self.view = [i for i, s in enumerate(self.sentences) if data[1] <= s.no <= data[2]]
        else:
            self.view = [i for i, s in enumerate(self.sentences) if s.group == data[1]]
        self.cur = 0
        self.scan_done()
        self.rebuild_list()
        self.refresh()

    # ----------------------------------------------------------------- paths
    def out_dir(self) -> Path:
        speaker = self.speaker_edit.text().strip() or "speaker"
        stem = self.script_path.stem if self.script_path else "script"
        return Path(self.out_edit.text()) / speaker / stem

    def wav_path(self, s: Sentence) -> Path:
        return self.out_dir() / f"{s.id}.wav"

    def scan_done(self):
        self.done = {s.id for s in self.sentences if self.wav_path(s).exists()}

    def _on_speaker(self):
        self.settings.setValue("speaker", self.speaker_edit.text())
        self.scan_done(); self.rebuild_list(); self.refresh(); self.setFocus()

    def _on_outdir(self):
        self.settings.setValue("outdir", self.out_edit.text())
        self.scan_done(); self.rebuild_list(); self.refresh(); self.setFocus()

    def choose_outdir(self):
        d = QtWidgets.QFileDialog.getExistingDirectory(self, "保存先フォルダ", self.out_edit.text())
        if d:
            self.out_edit.setText(d)
            self._on_outdir()

    # ------------------------------------------------------------------ list
    def rebuild_list(self):
        self.list.blockSignals(True)
        self.list.clear()
        for _ in self.view:
            self.list.addItem(QtWidgets.QListWidgetItem())
        for vi in range(len(self.view)):
            self.update_item(vi)
        self.list.setCurrentRow(self.cur)
        self.list.blockSignals(False)

    def update_item(self, vi: int):
        s = self.sentences[self.view[vi]]
        item = self.list.item(vi)
        mark = "⚠" if s.id in self.clipped else ("✔" if s.id in self.done else "　")
        item.setText(f"{mark} {s.id}  {s.text[:18]}")
        color = "#d9534f" if s.id in self.clipped else ("#2e8b57" if s.id in self.done else None)
        item.setForeground(QtGui.QBrush(QtGui.QColor(color)) if color else QtGui.QBrush())

    def cur_sentence(self) -> Sentence | None:
        return self.sentences[self.view[self.cur]] if self.view else None

    def refresh(self):
        s = self.cur_sentence()
        if s is None:
            return
        self.id_label.setText(f"{s.id}    {self.cur + 1} / {len(self.view)}")
        self.text_label.setText(s.text)
        self.reading_label.setText(s.reading)
        self.hint_label.setText("ROHAN: 区切りは「、」のみ。改行は区切りではありません。声質・話速はできるだけ均一に。"
                                if self.rohan else "")
        nxt = self.sentences[self.view[self.cur + 1]].text if self.cur + 1 < len(self.view) else ""
        self.next_label.setText(f"次: {nxt}" if nxt else "")
        n_done = sum(1 for i in self.view if self.sentences[i].id in self.done)
        self.progress_label.setText(f"収録済み {n_done} / {len(self.view)}")
        self.list.blockSignals(True)
        self.list.setCurrentRow(self.cur)
        self.list.blockSignals(False)

    def _on_row(self, row: int):
        if row < 0 or self.is_recording:
            self.list.blockSignals(True); self.list.setCurrentRow(self.cur); self.list.blockSignals(False)
            return
        self.cur = row
        self.refresh()

    def go(self, delta: int):
        if self.is_recording or not self.view:
            return
        sd.stop()
        self.cur = max(0, min(len(self.view) - 1, self.cur + delta))
        self.refresh()

    def go_next_undone(self):
        if self.is_recording or not self.view:
            return
        n = len(self.view)
        for k in list(range(self.cur + 1, n)) + list(range(0, self.cur + 1)):
            if self.sentences[self.view[k]].id not in self.done:
                self.cur = k
                break
        self.refresh()

    # ------------------------------------------------------------- recording
    def toggle_record(self):
        if not self.view or self.monitor.stream is None:
            return
        if not self.is_recording:
            sd.stop()
            self.monitor.start_rec()
            self.is_recording = True
            self.t0 = time.monotonic()
            self.rec_btn.setText("■ 停止 (Space)")
            self.rec_btn.setStyleSheet("background-color: #d9534f; color: white;")
        else:
            data = self.monitor.stop_rec()
            self.is_recording = False
            self.rec_btn.setText("● 録音 (Space)")
            self.rec_btn.setStyleSheet("")
            self.rec_label.setText("")
            self.save_take(data)

    def save_take(self, data: np.ndarray):
        s = self.cur_sentence()
        sr = self.monitor.sr
        if s is None or data.size < sr * 0.1:
            self.statusBar().showMessage("録音が短すぎるため保存しませんでした")
            return
        peak = float(np.max(np.abs(data)))
        if self.trim_cb.isChecked():
            data = trim_silence(data, sr)
        path = self.wav_path(s)
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            sf.write(str(path), data, sr, subtype=SUBTYPES[self.bit_combo.currentText()])
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "保存エラー", str(e))
            return
        self.done.add(s.id)
        warn = ""
        if peak >= CLIP_LEVEL:
            self.clipped.add(s.id); warn = "  ⚠ クリッピングの恐れ: 録り直しを推奨"
        else:
            self.clipped.discard(s.id)
            if peak < LOW_LEVEL:
                warn = "  ⚠ 音量が小さめです"
        self.update_item(self.cur)
        self.refresh()
        self.statusBar().showMessage(f"保存: {path.name}  {len(data) / sr:.2f}秒  ピーク {to_db(peak):.1f} dBFS{warn}")
        if self.play_cb.isChecked():
            self.play()

    def play(self):
        s = self.cur_sentence()
        if s is None or self.is_recording:
            return
        p = self.wav_path(s)
        if not p.exists():
            return
        data, sr = sf.read(str(p), dtype="float32")
        sd.play(data, sr)

    def delete_take(self):
        s = self.cur_sentence()
        if s is None or self.is_recording or s.id not in self.done:
            return
        r = QtWidgets.QMessageBox.question(self, "削除の確認", f"{s.id}.wav を削除しますか？")
        if r != QtWidgets.QMessageBox.StandardButton.Yes:
            return
        sd.stop()
        try:
            self.wav_path(s).unlink(missing_ok=True)
        except Exception as e:
            QtWidgets.QMessageBox.warning(self, "削除エラー", str(e)); return
        self.done.discard(s.id); self.clipped.discard(s.id)
        self.update_item(self.cur); self.refresh()

    # --------------------------------------------------------------- meter
    def tick(self):
        p = self.monitor.take_peak()
        self.hold_db = max(to_db(p), self.hold_db - 1.2)
        self.meter.setValue(int(np.clip((self.hold_db + 60) / 60, 0, 1) * 1000))
        self.db_label.setText(f"{self.hold_db:6.1f} dBFS")
        red = self.hold_db > -1.0
        if red != self.meter_red:
            self.meter_red = red
            self.meter.setStyleSheet("QProgressBar::chunk { background: #d9534f; }" if red else "")
        if self.is_recording:
            self.rec_label.setText(f"● REC {time.monotonic() - self.t0:5.1f} s")

    # -------------------------------------------------------------- export
    def export_meta(self):
        if not self.sentences:
            return
        d = self.out_dir()
        rows = []
        for s in self.sentences:
            p = self.wav_path(s)
            if p.exists():
                info = sf.info(str(p))
                rows.append((s, p, info.samplerate, info.duration))
        if not rows:
            self.statusBar().showMessage("書き出す録音がありません")
            return
        with open(d / "metadata.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["id", "text", "reading", "wav", "sample_rate", "duration_sec"])
            for s, p, sr, dur in rows:
                w.writerow([s.id, s.text, s.reading, p.name, sr, f"{dur:.3f}"])
        with open(d / "transcript_utf8.txt", "w", encoding="utf-8") as f:
            for s, *_ in rows:
                f.write(f"{s.id}:{s.text}" + (f",{s.reading}" if s.reading else "") + "\n")
        self.statusBar().showMessage(f"{len(rows)}件を書き出しました: {d}")

    def closeEvent(self, e):
        sd.stop()
        self.monitor.close()
        super().closeEvent(e)


def main():
    if sys.platform == "win32":  # タスクバーにPython既定ではなく本アプリのアイコンを出す
        try:
            import ctypes
            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("corpus.recorder.app")
        except Exception:
            pass
    app = QtWidgets.QApplication(sys.argv)
    icon = resource_path("icon.png")
    if icon.exists():
        app.setWindowIcon(QtGui.QIcon(str(icon)))
    w = MainWindow()
    w.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
