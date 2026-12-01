"""Interface gráfica (PySide6). Execute:  uupscale-gui  ou  pythonw -m universal_upscaler.gui"""

from __future__ import annotations

import logging
import sys
import threading
import traceback
from pathlib import Path

from PySide6.QtCore import QObject, QSettings, Qt, QThread, Signal
from PySide6.QtGui import QColor, QPalette
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from . import __version__, hardware, models, paths, platform_check
from .engine import EngineOptions
from .image import IMAGE_EXTS
from .jobs import Callbacks, Session, Settings, collect_inputs
from .video import ENCODERS, VIDEO_EXTS, Cancelled

RESOLUTION_CHOICES = [
    ("Nativa do modelo (2x/4x)", None, None),
    ("2x", None, 2.0),
    ("720p", 720, None),
    ("1080p (Full HD)", 1080, None),
    ("1440p (QHD)", 1440, None),
    ("2160p (4K UHD)", 2160, None),
]
CUSTOM_MODEL = "__custom__"


def _fmt_time(sec: float | None) -> str:
    if sec is None:
        return "--:--:--"
    sec = int(sec)
    return f"{sec // 3600:d}:{sec % 3600 // 60:02d}:{sec % 60:02d}"


class CheckWorker(QObject):
    #: (ok, mensagem, falta_ffmpeg)
    done = Signal(bool, str, bool)

    def run(self) -> None:
        try:
            win, gpu = platform_check.verify_platform()
        except Exception as exc:  # noqa: BLE001
            self.done.emit(False, str(exc), False)
            return
        try:
            paths.reset_tool_cache()
            ff = paths.ffmpeg()
            paths.ffprobe()
        except paths.ToolNotFoundError:
            self.done.emit(False, f"{gpu.pretty}  •  FFmpeg não encontrado", True)
            return
        try:
            missing = [e.label for e in ENCODERS.values() if e.ffmpeg_name not in paths.available_encoders()]
            from . import trt_backend

            trt = "TensorRT disponível" if trt_backend.is_available() else "TensorRT não instalado (PyTorch CUDA)"
            host = hardware.host_info()
            msg = f"{win.pretty if win else 'SO não verificado'}  •  {gpu.pretty}  •  {trt}\n{host.pretty}"
            if host.is_ryzen_5500:
                msg += "  •  perfil Ryzen 5 5500 (PCIe 3.0: cor YUV na GPU, 6 threads decoder, 5 p/ imagens)"
            if missing:
                msg += f"\nAviso: FFmpeg sem {', '.join(missing)} ({ff})"
            self.done.emit(True, msg, False)
        except Exception as exc:  # noqa: BLE001
            self.done.emit(False, str(exc), False)


class FfmpegDownloader(QObject):
    progress = Signal(int, int)
    log = Signal(str)
    done = Signal(bool, str)

    def run(self) -> None:
        try:
            dest = paths.download_ffmpeg(lambda d, t: self.progress.emit(d, t), self.log.emit)
            self.done.emit(True, str(dest))
        except Exception as exc:  # noqa: BLE001
            self.done.emit(False, str(exc))


class Worker(QObject):
    log = Signal(str)
    progress = Signal(int, int, float, float)
    file_started = Signal(int, int, str)
    finished = Signal(bool, str)

    def __init__(self, settings: Settings, files: list[Path], out_dir: Path | None):
        super().__init__()
        self.settings = settings
        self.files = files
        self.out_dir = out_dir
        self.cancel = threading.Event()

    def run(self) -> None:
        try:
            session = Session(self.settings, self.log.emit)
            cb = Callbacks(
                progress=lambda p: self.progress.emit(p.done, p.total, p.fps, -1.0 if p.eta_s is None else p.eta_s),
                file_started=lambda i, n, f: self.file_started.emit(i, n, f.name),
                file_failed=lambda f, e: self.log.emit(f"ERRO em {f.name}: {e}"),
            )
            failures = session.process_all(self.files, self.out_dir, cb, self.cancel)
            self.finished.emit(failures == 0, f"Concluído. Falhas: {failures}")
        except Cancelled:
            self.finished.emit(False, "Cancelado.")
        except Exception as exc:  # noqa: BLE001
            self.log.emit(traceback.format_exc())
            self.finished.emit(False, f"Erro: {exc}")


class FileList(QListWidget):
    def __init__(self) -> None:
        super().__init__()
        self.setAcceptDrops(True)
        self.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self.setMinimumHeight(140)

    def add_paths(self, items) -> None:
        existing = {self.item(i).text() for i in range(self.count())}
        try:
            files = collect_inputs(items)
        except FileNotFoundError:
            return
        for f in files:
            if str(f) not in existing:
                self.addItem(str(f))

    def paths(self) -> list[Path]:
        return [Path(self.item(i).text()) for i in range(self.count())]

    def dragEnterEvent(self, e):  # noqa: N802
        if e.mimeData().hasUrls():
            e.acceptProposedAction()

    def dragMoveEvent(self, e):  # noqa: N802
        e.acceptProposedAction()

    def dropEvent(self, e):  # noqa: N802
        self.add_paths([u.toLocalFile() for u in e.mimeData().urls()])


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"Universal Upscaler {__version__} — RTX 4060")
        self.resize(980, 760)
        self.qs = QSettings("UniversalUpscaler", "UniversalUpscaler")
        self.thread: QThread | None = None
        self.worker: Worker | None = None
        self.platform_ok = False

        root = QWidget()
        lay = QVBoxLayout(root)
        self.status = QLabel("Verificando sistema e GPU...")
        self.status.setWordWrap(True)
        lay.addWidget(self.status)

        # --- entradas
        box = QGroupBox("Arquivos (arraste vídeos, imagens ou pastas aqui)")
        bl = QVBoxLayout(box)
        self.files = FileList()
        bl.addWidget(self.files)
        row = QHBoxLayout()
        for text, fn in [
            ("Adicionar arquivos", self.add_files),
            ("Adicionar pasta", self.add_folder),
            ("Remover selecionados", self.remove_selected),
            ("Limpar", self.files.clear),
        ]:
            b = QPushButton(text)
            b.clicked.connect(fn)
            row.addWidget(b)
        row.addStretch()
        bl.addLayout(row)
        out_row = QHBoxLayout()
        self.out_dir = QLineEdit()
        self.out_dir.setPlaceholderText("Mesma pasta do arquivo original")
        b = QPushButton("Pasta de saída...")
        b.clicked.connect(self.choose_out)
        out_row.addWidget(QLabel("Saída:"))
        out_row.addWidget(self.out_dir, 1)
        out_row.addWidget(b)
        bl.addLayout(out_row)
        lay.addWidget(box)

        # --- configurações
        cfg = QHBoxLayout()
        g1 = QGroupBox("Modelo e resolução")
        f1 = QFormLayout(g1)
        self.model = QComboBox()
        for m in models.MODELS.values():
            self.model.addItem(m.name, m.id)
        self.model.addItem("Personalizado (.pth / .safetensors)...", CUSTOM_MODEL)
        self.model.currentIndexChanged.connect(self.on_model_changed)
        self.model_desc = QLabel()
        self.model_desc.setWordWrap(True)
        self.model_desc.setStyleSheet("color: #9aa;")
        self.custom_path = ""
        self.denoise = QSlider(Qt.Orientation.Horizontal)
        self.denoise.setRange(0, 100)
        self.denoise.setValue(50)
        self.denoise_lbl = QLabel("0.50")
        self.denoise.valueChanged.connect(lambda v: self.denoise_lbl.setText(f"{v / 100:.2f}"))
        dn = QHBoxLayout()
        dn.addWidget(self.denoise, 1)
        dn.addWidget(self.denoise_lbl)
        self.resolution = QComboBox()
        for label, *_ in RESOLUTION_CHOICES:
            self.resolution.addItem(label)
        self.resolution.setCurrentIndex(5)
        f1.addRow("Modelo:", self.model)
        f1.addRow("", self.model_desc)
        self.denoise_row_label = QLabel("Denoise:")
        f1.addRow(self.denoise_row_label, dn)
        f1.addRow("Resolução final:", self.resolution)
        cfg.addWidget(g1, 3)

        g2 = QGroupBox("Vídeo (NVENC)")
        f2 = QFormLayout(g2)
        self.encoder = QComboBox()
        for key, e in ENCODERS.items():
            self.encoder.addItem(e.label, key)
        self.cq = QSpinBox()
        self.cq.setRange(10, 35)
        self.cq.setValue(19)
        self.cq.setToolTip("Qualidade constante: menor = melhor/maior arquivo. 17-21 é ótimo.")
        self.preset = QComboBox()
        for i in range(1, 8):
            self.preset.addItem(f"p{i}" + (" (rápido)" if i == 1 else " (qualidade máx.)" if i == 7 else ""), f"p{i}")
        self.preset.setCurrentIndex(4)
        self.container = QComboBox()
        self.container.addItem("MKV (mantém legendas e fontes)", ".mkv")
        self.container.addItem("MP4", ".mp4")
        self.preview = QCheckBox("Prévia (segundos):")
        self.preview_secs = QDoubleSpinBox()
        self.preview_secs.setRange(1, 600)
        self.preview_secs.setValue(10)
        self.preview_start = QDoubleSpinBox()
        self.preview_start.setRange(0, 86400)
        self.preview_start.setPrefix("a partir de ")
        self.preview_start.setSuffix(" s")
        pv = QHBoxLayout()
        pv.addWidget(self.preview)
        pv.addWidget(self.preview_secs)
        pv.addWidget(self.preview_start)
        self.deinterlace = QCheckBox("Desentrelaçar (bwdif)")
        f2.addRow("Codec:", self.encoder)
        f2.addRow("Qualidade (CQ):", self.cq)
        f2.addRow("Preset:", self.preset)
        f2.addRow("Contêiner:", self.container)
        f2.addRow(pv)
        f2.addRow(self.deinterlace)
        cfg.addWidget(g2, 3)

        g3 = QGroupBox("Desempenho")
        f3 = QFormLayout(g3)
        self.backend = QComboBox()
        self.backend.addItem("Automático", "auto")
        self.backend.addItem("TensorRT (mais rápido)", "tensorrt")
        self.backend.addItem("PyTorch CUDA", "pytorch")
        self.tile = QComboBox()
        for label, val in [("Automático", None), ("Quadro inteiro", 0), ("1024", 1024), ("768", 768), ("512", 512), ("384", 384), ("256", 256)]:
            self.tile.addItem(label, val)
        self.priority = QComboBox()
        self.priority.addItem("Normal", "normal")
        self.priority.addItem("Acima do normal", "above")
        self.priority.addItem("Alta", "high")
        self.priority.setCurrentIndex(1)
        self.overwrite = QCheckBox("Sobrescrever existentes")
        f3.addRow("Backend:", self.backend)
        f3.addRow("Blocos (tile):", self.tile)
        f3.addRow("Prioridade CPU:", self.priority)
        f3.addRow(self.overwrite)
        cfg.addWidget(g3, 2)
        lay.addLayout(cfg)

        # --- execução
        run = QHBoxLayout()
        self.start_btn = QPushButton("▶ Iniciar")
        self.start_btn.setMinimumHeight(36)
        self.start_btn.clicked.connect(self.start)
        self.start_btn.setEnabled(False)
        self.cancel_btn = QPushButton("■ Cancelar")
        self.cancel_btn.setMinimumHeight(36)
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        run.addWidget(self.start_btn, 2)
        run.addWidget(self.cancel_btn, 1)
        lay.addLayout(run)
        self.file_lbl = QLabel("")
        self.bar = QProgressBar()
        self.overall = QProgressBar()
        self.overall.setFormat("Fila: %v/%m")
        lay.addWidget(self.file_lbl)
        lay.addWidget(self.bar)
        lay.addWidget(self.overall)
        self.log = QPlainTextEdit()
        self.log.setReadOnly(True)
        self.log.setMaximumBlockCount(5000)
        lay.addWidget(self.log, 1)
        self.setCentralWidget(root)

        self.load_settings()
        self.on_model_changed()
        self.run_check()

    # ------------------------------------------------------------------ ações
    def run_check(self) -> None:
        self._check_thread = QThread(self)
        self._check = CheckWorker()
        self._check.moveToThread(self._check_thread)
        self._check_thread.started.connect(self._check.run)
        self._check.done.connect(self.on_check)
        self._check.done.connect(self._check_thread.quit)
        self._check_thread.start()

    def on_check(self, ok: bool, msg: str, ffmpeg_missing: bool = False) -> None:
        self.platform_ok = ok
        self.status.setText(("✔ " if ok else "✖ ") + msg)
        self.status.setStyleSheet(f"color: {'#7c7' if ok else '#f77'}; font-weight: bold;")
        self.start_btn.setEnabled(ok)
        if ffmpeg_missing:
            answer = QMessageBox.question(
                self,
                "FFmpeg necessário",
                "O FFmpeg (usado para ler e gravar vídeos com NVDEC/NVENC) não foi encontrado.\n\n"
                "Baixar agora uma versão portátil verificada (~100 MB)?\n"
                f"Ela fica em {paths.bundled_ffmpeg_dir()}",
            )
            if answer == QMessageBox.StandardButton.Yes:
                self.download_ffmpeg()
        elif not ok:
            QMessageBox.critical(self, "Plataforma não suportada", msg)

    def download_ffmpeg(self) -> None:
        self.status.setText("Baixando FFmpeg...")
        self.status.setStyleSheet("color: #fc6; font-weight: bold;")
        self.file_lbl.setText("Baixando FFmpeg...")
        self.bar.setRange(0, 0)
        self._dl_thread = QThread(self)
        self._dl = FfmpegDownloader()
        self._dl.moveToThread(self._dl_thread)
        self._dl_thread.started.connect(self._dl.run)
        self._dl.log.connect(self.append_log)
        self._dl.progress.connect(self._on_dl_progress)
        self._dl.done.connect(self._on_dl_done)
        self._dl.done.connect(self._dl_thread.quit)
        self._dl_thread.start()

    def _on_dl_progress(self, done: int, total: int) -> None:
        if total:
            self.bar.setRange(0, 1000)
            self.bar.setValue(int(done * 1000 / total))
            self.bar.setFormat(f"FFmpeg: {done / 1024**2:.0f}/{total / 1024**2:.0f} MB")

    def _on_dl_done(self, ok: bool, msg: str) -> None:
        self.bar.setRange(0, 1)
        self.bar.setValue(1 if ok else 0)
        self.bar.setFormat("%p%")
        self.file_lbl.setText("FFmpeg instalado." if ok else "Falha ao baixar o FFmpeg.")
        if not ok:
            QMessageBox.critical(
                self,
                "Falha ao baixar o FFmpeg",
                f"{msg}\n\nAlternativa: abra o Terminal e rode\n  winget install --id Gyan.FFmpeg -e\n"
                "e depois reinicie o computador.",
            )
        self.run_check()

    def add_files(self) -> None:
        exts = " ".join(f"*{e}" for e in sorted(VIDEO_EXTS | IMAGE_EXTS))
        files, _ = QFileDialog.getOpenFileNames(self, "Escolher arquivos", "", f"Mídia ({exts});;Todos (*.*)")
        self.files.add_paths(files)

    def add_folder(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Escolher pasta")
        if d:
            self.files.add_paths([d])

    def remove_selected(self) -> None:
        for it in self.files.selectedItems():
            self.files.takeItem(self.files.row(it))

    def choose_out(self) -> None:
        d = QFileDialog.getExistingDirectory(self, "Pasta de saída")
        if d:
            self.out_dir.setText(d)

    def on_model_changed(self) -> None:
        mid = self.model.currentData()
        if mid == CUSTOM_MODEL:
            if not self.custom_path:
                path, _ = QFileDialog.getOpenFileName(self, "Modelo", "", "Modelos (*.pth *.safetensors)")
                if not path:
                    self.model.setCurrentIndex(0)
                    return
                self.custom_path = path
            self.model_desc.setText(f"Arquivo: {self.custom_path}")
            self._show_denoise(False)
            return
        spec = models.MODELS[mid]
        self.model_desc.setText(spec.description)
        self._show_denoise(spec.denoise_partner is not None)

    def _show_denoise(self, visible: bool) -> None:
        # O controle de denoise só existe para o modelo "Filme • Rápido"
        for wdg in (self.denoise, self.denoise_lbl, self.denoise_row_label):
            wdg.setVisible(visible)
        self.denoise.setEnabled(visible)

    def gather(self) -> Settings:
        _, height, scale = RESOLUTION_CHOICES[self.resolution.currentIndex()]
        mid = self.model.currentData()
        return Settings(
            model=self.custom_path if mid == CUSTOM_MODEL else mid,
            denoise=self.denoise.value() / 100,
            engine=EngineOptions(backend=self.backend.currentData(), tile=self.tile.currentData()),
            encoder=self.encoder.currentData(),
            cq=self.cq.value(),
            preset=self.preset.currentData(),
            target_height=height,
            target_scale=scale,
            video_container=self.container.currentData(),
            start=self.preview_start.value() if self.preview.isChecked() else None,
            duration=self.preview_secs.value() if self.preview.isChecked() else None,
            deinterlace=self.deinterlace.isChecked(),
            overwrite=self.overwrite.isChecked(),
            priority=self.priority.currentData(),
            suffix="_preview" if self.preview.isChecked() else "_upscaled",
        )

    def start(self) -> None:
        files = self.files.paths()
        if not files:
            QMessageBox.information(self, "Nada a fazer", "Adicione arquivos de vídeo ou imagem.")
            return
        self.save_settings()
        out = Path(self.out_dir.text()) if self.out_dir.text().strip() else None
        self.worker = Worker(self.gather(), files, out)
        self.thread = QThread(self)
        self.worker.moveToThread(self.thread)
        self.thread.started.connect(self.worker.run)
        self.worker.log.connect(self.append_log)
        self.worker.progress.connect(self.on_progress)
        self.worker.file_started.connect(self.on_file_started)
        self.worker.finished.connect(self.on_finished)
        self.worker.finished.connect(self.thread.quit)
        self.overall.setRange(0, len(files))
        self.overall.setValue(0)
        self.start_btn.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.thread.start()

    def cancel(self) -> None:
        if self.worker:
            self.worker.cancel.set()
            self.append_log("Cancelando...")
            self.cancel_btn.setEnabled(False)

    def append_log(self, text: str) -> None:
        self.log.appendPlainText(text)

    def on_file_started(self, idx: int, total: int, name: str) -> None:
        self.overall.setValue(idx)
        self.bar.setRange(0, 0)
        self.file_lbl.setText(f"[{idx + 1}/{total}] {name}")

    def on_progress(self, done: int, total: int, fps: float, eta: float) -> None:
        if total > 0:
            self.bar.setRange(0, total)
            self.bar.setValue(min(done, total))
        self.bar.setFormat(f"%p%  —  {done}/{total or '?'} quadros  •  {fps:.2f} fps  •  ETA {_fmt_time(eta if eta >= 0 else None)}")

    def on_finished(self, ok: bool, msg: str) -> None:
        self.append_log(msg)
        self.overall.setValue(self.overall.maximum() if ok else self.overall.value())
        self.bar.setRange(0, 1)
        self.bar.setValue(1 if ok else 0)
        self.start_btn.setEnabled(self.platform_ok)
        self.cancel_btn.setEnabled(False)
        self.file_lbl.setText(msg)

    def closeEvent(self, e):  # noqa: N802
        if self.thread and self.thread.isRunning():
            if QMessageBox.question(self, "Sair", "Há um processamento em andamento. Cancelar e sair?") != QMessageBox.StandardButton.Yes:
                e.ignore()
                return
            self.cancel()
            self.thread.wait(15000)
        self.save_settings()
        super().closeEvent(e)

    # ------------------------------------------------------------------ persistência
    _COMBOS = ("model", "resolution", "encoder", "preset", "container", "backend", "tile", "priority")

    def save_settings(self) -> None:
        for name in self._COMBOS:
            self.qs.setValue(name, getattr(self, name).currentIndex())
        self.qs.setValue("cq", self.cq.value())
        self.qs.setValue("denoise", self.denoise.value())
        self.qs.setValue("out_dir", self.out_dir.text())
        self.qs.setValue("custom_path", self.custom_path)

    def load_settings(self) -> None:
        self.custom_path = str(self.qs.value("custom_path", "") or "")
        for name in self._COMBOS:
            combo = getattr(self, name)
            idx = int(self.qs.value(name, combo.currentIndex()))
            if 0 <= idx < combo.count():
                if name == "model" and combo.itemData(idx) == CUSTOM_MODEL and not Path(self.custom_path).is_file():
                    continue
                combo.setCurrentIndex(idx)
        self.cq.setValue(int(self.qs.value("cq", 19)))
        self.denoise.setValue(int(self.qs.value("denoise", 50)))
        self.out_dir.setText(str(self.qs.value("out_dir", "") or ""))


def _dark_palette(app: QApplication) -> None:
    app.setStyle("Fusion")
    pal = QPalette()
    base, alt, text, hl = QColor(32, 34, 37), QColor(43, 45, 49), QColor(230, 230, 230), QColor(118, 185, 0)
    pal.setColor(QPalette.ColorRole.Window, alt)
    pal.setColor(QPalette.ColorRole.WindowText, text)
    pal.setColor(QPalette.ColorRole.Base, base)
    pal.setColor(QPalette.ColorRole.AlternateBase, alt)
    pal.setColor(QPalette.ColorRole.Text, text)
    pal.setColor(QPalette.ColorRole.Button, alt)
    pal.setColor(QPalette.ColorRole.ButtonText, text)
    pal.setColor(QPalette.ColorRole.Highlight, hl)
    pal.setColor(QPalette.ColorRole.HighlightedText, QColor(0, 0, 0))
    pal.setColor(QPalette.ColorRole.ToolTipBase, base)
    pal.setColor(QPalette.ColorRole.ToolTipText, text)
    # Controles desativados precisam parecer desativados no tema escuro
    dim, dis = QColor(110, 110, 110), QPalette.ColorGroup.Disabled
    for role in (QPalette.ColorRole.WindowText, QPalette.ColorRole.Text, QPalette.ColorRole.ButtonText):
        pal.setColor(dis, role, dim)
    pal.setColor(dis, QPalette.ColorRole.Highlight, QColor(70, 70, 70))
    pal.setColor(dis, QPalette.ColorRole.Button, QColor(38, 40, 43))
    app.setPalette(pal)


def main() -> int:
    log_file = paths.logs_dir() / "gui.log"
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[logging.FileHandler(log_file, encoding="utf-8")],
    )
    app = QApplication(sys.argv)
    app.setApplicationName("Universal Upscaler")
    _dark_palette(app)
    w = MainWindow()
    w.show()
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
