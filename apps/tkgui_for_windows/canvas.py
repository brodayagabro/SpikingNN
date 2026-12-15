"""Интерактивная карта сети на QGraphicsScene."""
import math

from PyQt6 import QtCore as C, QtGui as G, QtWidgets as W
from PyQt6.QtOpenGLWidgets import QOpenGLWidget

from .project import AFFERENTS, KINDS, LINKS, MUSCLES
from .theme import THEMES
from .mechanics import draw_limb

Qt = C.Qt
Point = C.QPointF


class NodeItem(W.QGraphicsItem):
    def __init__(self, view, node):
        super().__init__()
        self.view, self.node = view, node
        self.edges = []
        self.setFlags(self.GraphicsItemFlag.ItemIsMovable | self.GraphicsItemFlag.ItemIsSelectable |
                      self.GraphicsItemFlag.ItemSendsGeometryChanges)
        self.setPos(node["x"], node["y"])
        self.setZValue(2)

    def boundingRect(self):
        if self.node["kind"] == "neuron":
            return C.QRectF(-41, -41, 82, 82)
        return C.QRectF(-124, -91, 248, 182) if self.node["kind"] == "limb" else C.QRectF(-59, -21, 118, 42)

    def shape(self):
        path = G.QPainterPath()
        rect = self.boundingRect().adjusted(2, 2, -2, -2)
        if self.node["kind"] == "neuron":
            path.addEllipse(rect)
        else:
            path.addRoundedRect(rect, 13, 13)
        return path

    def boundary(self, toward):
        vec = toward - self.pos()
        rect = self.boundingRect().adjusted(2, 2, -2, -2)
        if self.node["kind"] == "neuron":
            scale = math.hypot(vec.x(), vec.y()) / (rect.width() / 2)
        else:
            scale = max(abs(vec.x()) / (rect.width()/2), abs(vec.y()) / (rect.height()/2))
        return self.pos() + vec / max(scale, .001)

    def paint(self, painter, option, widget):
        kind = self.node["kind"]
        rect = self.boundingRect().adjusted(2, 2, -2, -2)
        colors = self.view.colors
        color = G.QColor(colors[kind])
        fill = G.QColor(colors["selected" if self.isSelected() else "panel"])
        text_color = G.QColor(colors["text"])
        if kind == "neuron" and self.node.get("color"):
            fill = G.QColor(self.node["color"])
            # Compare black and white text against the fill in linear sRGB.
            rgb = (fill.redF(), fill.greenF(), fill.blueF())
            luminance = sum(weight * (v / 12.92 if v <= .04045 else ((v + .055) / 1.055) ** 2.4)
                            for weight, v in zip((.2126, .7152, .0722), rgb))
            text_color = G.QColor("black" if luminance > .179 else "white")
            if self.isSelected():
                color = G.QColor(colors["text"])
        painter.setBrush(fill)
        painter.setPen(G.QPen(color, 2.8 if self.isSelected() else 1.25))
        painter.drawPath(self.shape())
        if kind == "limb":
            mechanics = self.node["mechanics"]
            draw_limb(painter, rect.adjusted(6, 6, -6, -24), mechanics, mechanics["q0"], colors)
            rect.setTop(rect.bottom() - 24)
        painter.setPen(text_color)
        if kind == "neuron":
            font = painter.font()
            if self.node["font_family"]:
                font.setFamily(self.node["font_family"])
            font.setBold(self.node["bold"])
            font.setItalic(self.node["italic"])
            painter.setFont(font)
        text = G.QFontMetricsF(painter.font()).elidedText(self.node["name"], Qt.TextElideMode.ElideRight, rect.width()-10)
        painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, text)

    def itemChange(self, change, value):
        if change == self.GraphicsItemChange.ItemPositionHasChanged:
            self.node.update(x=value.x(), y=value.y())
            for edge in self.edges:
                edge.refresh()
            self.view.changed.emit()
        return super().itemChange(change, value)


class EdgeItem(W.QGraphicsPathItem):
    def __init__(self, edge, start, end):
        super().__init__()
        self.edge, self.start, self.end = edge, start, end
        start.edges.append(self)
        if end is not start:
            end.edges.append(self)
        self.setFlag(self.GraphicsItemFlag.ItemIsSelectable)
        self.setZValue(0)
        self.refresh()

    def refresh(self):
        a, b = self.start.pos(), self.end.pos()
        path = G.QPainterPath()
        channel = self.edge["channel"]
        if self.start is self.end:
            left = self.start.boundary(a + Point(-1, -1))
            right = self.end.boundary(a + Point(1, -1))
            path.moveTo(left)
            path.cubicTo(a + Point(-80, -110), a + Point(80, -110), right)
        else:
            dx, dy = b.x() - a.x(), b.y() - a.y()
            length = max(1., math.hypot(dx, dy))
            bend = 30 + 24 * channel
            normal = Point(-dy / length, dx / length)
            mid = (a + b) * 0.5 + normal * bend

            path.moveTo(self.start.boundary(mid))
            path.quadTo(mid, self.end.boundary(mid))
        self.setPath(path)
        # Keep the arrowhead and the wide mouse hit area inside the scene index.
        self.setPen(G.QPen(Qt.GlobalColor.transparent, 14))

    def shape(self):
        stroker = G.QPainterPathStroker()
        stroker.setWidth(14)
        return stroker.createStroke(self.path())

    def paint(self, painter, option, widget):
        colors = self.start.view.colors
        color = G.QColor(colors["text" if self.isSelected() else self.edge["kind"]])
        pen = G.QPen(color, 3 if self.isSelected() else 1.8)
        if self.edge.get("mask") == 0:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = self.path()
        painter.drawPath(path)
        tip = path.pointAtPercent(1)
        angle = math.radians(path.angleAtPercent(1))
        direction = Point(math.cos(angle), -math.sin(angle))
        wing = Point(-direction.y(), direction.x()) * 4
        painter.setBrush(color)
        painter.drawPolygon(G.QPolygonF([tip, tip-direction*10+wing, tip-direction*10-wing]))


class Canvas(W.QGraphicsView):
    changed = C.pyqtSignal()
    selected = C.pyqtSignal(object)
    message = C.pyqtSignal(str)

    def __init__(self, project, use_gl):
        super().__init__()
        self.project = project
        self.setScene(W.QGraphicsScene(self))
        if use_gl:
            viewport = QOpenGLWidget()
            surface_format = viewport.format()
            surface_format.setSamples(4)
            viewport.setFormat(surface_format)
            self.setViewport(viewport)
            self.setViewportUpdateMode(self.ViewportUpdateMode.FullViewportUpdate)
        self.setRenderHint(G.QPainter.RenderHint.Antialiasing)
        self.setTransformationAnchor(self.ViewportAnchor.AnchorUnderMouse)
        self.setSceneRect(-30000, -30000, 60000, 60000)
        self.colors = THEMES["dark"]
        self.setBackgroundBrush(G.QColor(self.colors["canvas"]))
        self.mode = "select"
        self.preview = self.origin = self.pan = None
        self.nodes = {}
        self.scene().selectionChanged.connect(self.selection)

    def drawBackground(self, painter, rect):
        painter.fillRect(rect, self.backgroundBrush())
        step = 24 if self.transform().m11() > .5 else 96
        painter.setPen(G.QPen(G.QColor(self.colors["grid"]), 1.6))
        for x in range(math.floor(rect.left()/step)*step, math.ceil(rect.right()), step):
            painter.drawPoints([Point(x, y) for y in range(math.floor(rect.top()/step)*step,
                                                            math.ceil(rect.bottom()), step)])

    def reload(self, project):
        self.cancel_link()
        self.project = project
        self.scene().clear()
        self.nodes = {}
        for node in project.nodes.values():
            self.add_node(node)
        for edge in project.edges:
            self.add_edge(edge)
        self.fit()

    def fit(self):
        self.resetTransform()
        if self.nodes:
            rect = self.scene().itemsBoundingRect().adjusted(-70, -70, 70, 70)
            self.fitInView(rect, Qt.AspectRatioMode.KeepAspectRatio)
            if self.transform().m11() > 1.4:
                self.resetTransform()
            self.centerOn(rect.center())
        else:
            self.centerOn(0, 0)

    def selection(self):
        items = self.scene().selectedItems()
        item = items[0] if items else None
        self.selected.emit(item)

    def add_node(self, node):
        item = NodeItem(self, node)
        self.nodes[node["id"]] = item
        self.scene().addItem(item)
        return item

    def add_edge(self, edge):
        item = EdgeItem(edge, self.nodes[edge["source"]], self.nodes[edge["target"]])
        self.scene().addItem(item)
        return item

    def select(self, item):
        self.scene().clearSelection()
        item.setSelected(True)

    def set_mode(self, mode):
        self.cancel_link()
        self.mode = mode
        self.viewport().setCursor(Qt.CursorShape.ArrowCursor if mode == "select" else Qt.CursorShape.CrossCursor)

    def cancel_link(self):
        if self.preview is not None:
            self.scene().removeItem(self.preview)
        self.preview = self.origin = None

    def mousePressEvent(self, event):
        pos = event.position().toPoint()
        point = self.mapToScene(pos)
        item = self.itemAt(pos)
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan = pos
            return
        if event.button() == Qt.MouseButton.LeftButton:
            if self.mode in KINDS and item is None:
                self.select(self.add_node(self.project.add(self.mode, point.x(), point.y())))
                self.changed.emit()
                return
            if self.mode == "connect" and isinstance(item, NodeItem):
                self.origin = item
                self.preview = self.scene().addLine(C.QLineF(item.pos(), point), G.QPen(G.QColor(self.colors["text"]), 2))
                self.preview.setZValue(-1)
                return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event):
        pos = event.position().toPoint()
        if self.pan is not None:
            delta = pos - self.pan
            self.pan = pos
            for bar, shift in ((self.horizontalScrollBar(), delta.x()), (self.verticalScrollBar(), delta.y())):
                bar.setValue(bar.value()-shift)
            return
        if self.preview is not None:
            self.preview.setLine(C.QLineF(self.origin.pos(), self.mapToScene(pos)))
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.MiddleButton:
            self.pan = None
            return
        if self.preview is not None:
            source = self.origin
            self.cancel_link()
            target = self.itemAt(event.position().toPoint())
            if isinstance(target, NodeItem):
                self.finish_link(source, target)
            return
        super().mouseReleaseEvent(event)

    def finish_link(self, source, target):
        kind = LINKS.get((source.node["kind"], target.node["kind"]))
        channel = 0
        if kind in ("afferent", "motor"):
            choices = AFFERENTS if kind == "afferent" else MUSCLES
            value, ok = W.QInputDialog.getItem(self, "Канал связи", "Канал", choices, editable=False)
            if not ok:
                return
            channel = choices.index(value)
        try:
            edge = self.project.connect(source.node["id"], target.node["id"], channel)
        except ValueError as exc:
            self.message.emit(str(exc))
            return
        for item in source.edges:
            if item.edge is edge:
                self.select(item)
                return
        self.select(self.add_edge(edge))
        self.changed.emit()

    def delete_selected(self):
        for item in self.scene().selectedItems():
            if isinstance(item, NodeItem):
                for edge in list(item.edges):
                    self.detach(edge)
                self.project.remove(item.node)
                del self.nodes[item.node["id"]]
                self.scene().removeItem(item)
            elif item.scene() is not None:
                self.project.remove(item.edge)
                self.detach(item)
        self.changed.emit()

    def detach(self, edge):
        edge.start.edges.remove(edge)
        if edge.end is not edge.start:
            edge.end.edges.remove(edge)
        self.scene().removeItem(edge)

    def wheelEvent(self, event):
        factor = 1.2 if event.angleDelta().y() > 0 else 1/1.2
        if .15 < self.transform().m11() * factor < 5:
            self.scale(factor, factor)
