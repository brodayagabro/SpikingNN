"""Экспорт отмеченных окон с общей временной шкалой в MP4."""
import math
from pathlib import Path

from PyQt6 import QtCore as C, QtGui as G, QtWidgets as W
from imageio_ffmpeg import get_ffmpeg_exe


def pane_rects(widget, rect, selected):
    """Keep the splitter proportions and reclaim space from unchecked panes."""
    if widget in selected:
        return [(widget, rect)]
    if not isinstance(widget, W.QSplitter):
        return []
    children = []
    for i, size in enumerate(widget.sizes()):
        child = widget.widget(i)
        if any(child is pane or child.isAncestorOf(pane) for pane in selected):
            children.append((child, max(1, size)))
    horizontal = widget.orientation() == C.Qt.Orientation.Horizontal
    length = rect.width() if horizontal else rect.height()
    available = length - 4 * (len(children) - 1)
    total = sum(size for _, size in children)
    offset = 0.
    panes = []
    for child, size in children:
        part = available * size / total
        area = C.QRectF(rect)
        if horizontal:
            area.setX(rect.x() + offset)
            area.setWidth(part)
        else:
            area.setY(rect.y() + offset)
            area.setHeight(part)
        panes.extend(pane_rects(child, area, selected))
        offset += part + 4
    return panes


class VideoExport(W.QDialog):
    fps = 30

    def __init__(self, view, panes, output_path):
        super().__init__(view)
        self.view = view
        self.output_path = Path(output_path)
        self.speed = view.speed.currentData()
        self.frame_number = 0
        self.duration = view.times[-1] - view.times[0]
        self.count = 1 + math.ceil(self.duration * self.fps / (1000 * self.speed))
        self.areas = pane_rects(view.root, C.QRectF(8, 8, 1264, 670), panes)
        self.process = C.QProcess(self)
        self.timer = C.QTimer(self)
        self.timer.setInterval(5)
        self.timer.timeout.connect(self.send_frame)
        self.process.started.connect(self.timer.start)
        self.process.finished.connect(self.finished_encoding)
        self.process.errorOccurred.connect(self.process_error)
        self.error = None
        self.setWindowTitle("Экспорт MP4")
        form = W.QVBoxLayout(self)
        self.status = W.QLabel("Подготовка видео…")
        form.addWidget(self.status)
        self.progress = W.QProgressBar()
        form.addWidget(self.progress)
        cancel = W.QPushButton("Отменить")
        cancel.clicked.connect(self.reject)
        form.addWidget(cancel)
        self.resize(330, 110)

    def encode(self):
        codec = get_ffmpeg_exe()
        args = ["-hide_banner", "-loglevel", "error", "-f", "rawvideo", "-pixel_format", "rgba",
                "-video_size", "1280x720", "-framerate", str(self.fps), "-i", "pipe:0",
                "-an", "-c:v", "libx264", "-preset", "veryfast", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", "-y", str(self.output_path)]
        self.process.start(codec, args)
        try:
            accepted = self.exec() == W.QDialog.DialogCode.Accepted
            if self.error:
                raise RuntimeError(self.error)
            return accepted
        finally:
            self.timer.stop()
            self.process.blockSignals(True)
            if self.process.state() != C.QProcess.ProcessState.NotRunning:
                self.process.kill()
                self.process.waitForFinished()

    def send_frame(self):
        if self.process.bytesToWrite() > 0:
            return
        try:
            ms = min(self.duration, self.frame_number * 1000 * self.speed / self.fps)
            index = self.view.index_at(self.view.times[0] + ms)
            self.view.frame.setValue(index)
            image = G.QImage(1280, 720, G.QImage.Format.Format_RGBA8888)
            image.fill(G.QColor(self.view.colors["canvas"]))
            painter = G.QPainter(image)
            try:
                painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
                for pane, rect in self.areas:
                    painter.save()
                    try:
                        painter.setClipRect(rect)
                        pane.paint_video(painter, rect)
                    finally:
                        painter.restore()
                painter.setPen(G.QColor(self.view.colors["text"]))
                painter.drawText(C.QRectF(12, 680, 1256, 32), C.Qt.AlignmentFlag.AlignCenter,
                                 f"t = {self.view.times[index]:.4f} мс")
            finally:
                painter.end()
            data = image.constBits().asstring(image.sizeInBytes())
            if self.process.write(data) != len(data):
                raise OSError("Не удалось передать кадр видеокодеку.")
            self.frame_number += 1
            self.progress.setValue(100 * self.frame_number // self.count)
            self.status.setText(f"Кадр {self.frame_number} из {self.count}")
            if self.frame_number == self.count:
                self.timer.stop()
                self.process.closeWriteChannel()
                self.status.setText("Сохранение видео…")
        except Exception as exc:
            self.error = str(exc)
            self.reject()

    def process_error(self, error):
        if error == C.QProcess.ProcessError.FailedToStart:
            self.error = self.process.errorString()
            self.reject()

    def finished_encoding(self, code, status):
        if code == 0 and status == C.QProcess.ExitStatus.NormalExit and self.frame_number == self.count:
            self.accept()
        else:
            detail = bytes(self.process.readAllStandardError()).decode("utf-8", errors="replace")
            self.error = detail.strip() or "Не удалось записать MP4."
            self.reject()
