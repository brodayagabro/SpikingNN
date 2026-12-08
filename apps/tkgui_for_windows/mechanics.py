"""Общая схема стержня для карты и просмотра результатов MultiLimb."""
import math

from PyQt6 import QtCore as C, QtGui as G, QtWidgets as W

Point = C.QPointF
Qt = C.Qt


def arrow(painter, start, end, color, width=1.5):
    delta = end - start
    length = math.hypot(delta.x(), delta.y())
    if length < 1:
        return
    direction = delta / length
    wing = Point(-direction.y(), direction.x()) * 2.8
    painter.setPen(G.QPen(color, width))
    painter.drawLine(start, end)
    painter.setBrush(color)
    painter.drawPolygon(G.QPolygonF([end, end-direction*6+wing, end-direction*6-wing]))


def draw_limb(painter, rect, mechanics, angle, colors):
    """Schematic lengths use a compressed scale so short tendon offsets remain visible."""
    if not math.isfinite(angle):
        return
    length, a1, a2 = (mechanics[k] for k in ("length", "tendon_a1", "tendon_a2"))
    largest = max(length, a1, a2)
    span, anchor, offset = [112 * (value/largest)**(1/3) for value in (length, a1, a2)]
    direction = Point(math.cos(angle), math.sin(angle))
    pivot = Point()
    tip, joint = direction * span, direction * offset
    center = tip * .5
    bottom = max(73., tip.y() + 10, joint.y() + 10, center.y() + 40)
    top = min(-34., tip.y() - 13, joint.y() - 13)
    # Reserve room for the force labels at both fixed anchors.
    bounds = C.QRectF(-128, top, 256, bottom - top)
    scale = min(rect.width()/bounds.width(), rect.height()/bounds.height())
    painter.save()
    painter.setRenderHint(G.QPainter.RenderHint.Antialiasing)
    painter.translate(rect.center() - bounds.center()*scale)
    painter.scale(scale, scale)
    font = painter.font()
    font.setPixelSize(13)
    painter.setFont(font)
    ink, faint = G.QColor(colors["text"]), G.QColor(colors["muted"])
    left, right = Point(-anchor, 0), Point(anchor, 0)
    painter.setPen(G.QPen(faint, 1, Qt.PenStyle.DashLine))
    painter.drawLine(left - Point(10, 0), right + Point(10, 0))
    painter.setPen(G.QPen(ink, 4, cap=Qt.PenCapStyle.RoundCap))
    painter.drawLine(pivot, tip)
    for fixed, color, label in ((left, colors["extensor"], "Fext"), (right, colors["flexor"], "Fflex")):
        color = G.QColor(color)
        painter.setPen(G.QPen(color, 2.6))
        painter.drawLine(joint, fixed)
        arrow(painter, joint, joint + (fixed-joint)*.6, color)
        painter.setPen(color)
        painter.drawText(fixed + Point(-17 if fixed == left else 3, 17), label)
        painter.setPen(G.QPen(faint, .8))
        painter.drawLine(fixed + Point(0, -17), fixed)
        painter.drawLine(Point(0, -18), Point(fixed.x(), -18))
        painter.drawLine(Point(fixed.x(), -21), Point(fixed.x(), -15))
        painter.setPen(ink)
        painter.drawText(Point(fixed.x()*.5-5, -22), "a₁")

    painter.setPen(G.QPen(faint, 1))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    sweep = math.remainder(angle, 2*math.pi)
    painter.drawArc(C.QRectF(-18, -18, 36, 36), 0, round(-16*math.degrees(sweep)))
    painter.drawText(Point(23*math.cos(sweep/2), 23*math.sin(sweep/2)+4), "q")
    normal = Point(-direction.y(), direction.x())
    painter.drawText(joint*.68 + normal*15 + Point(-6, 0), "a₂")

    for pt in (pivot, left, right, joint):
        painter.setPen(G.QPen(ink, 1.4))
        painter.setBrush(G.QColor(colors["panel"]))
        painter.drawEllipse(pt, 3.6, 3.6)
    gravity_tip = center + Point(0, 29)
    arrow(painter, center, gravity_tip, ink)
    painter.setPen(ink)
    painter.drawText(gravity_tip + Point(4, -2), "mg")
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(G.QColor(colors["flexor"]))
    painter.drawEllipse(center, 3.1, 3.1)
    painter.restore()


class LimbPreview(W.QWidget):
    def __init__(self):
        super().__init__()
        self.mechanics = None
        self.angle = 0.
        self.setMinimumHeight(155)

    def paintEvent(self, event):
        painter = G.QPainter(self)
        if self.mechanics is not None:
            painter.fillRect(self.rect(), G.QColor(self.colors["canvas"]))
            draw_limb(painter, C.QRectF(self.rect()).adjusted(6, 6, -6, -6),
                      self.mechanics, self.angle, self.colors)
