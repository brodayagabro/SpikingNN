"""Палитры рабочего пространства, карты и графиков."""
from PyQt6 import QtGui as G, QtWidgets as W

THEMES = {
    "light": dict(window="#eef1f6", panel="#ffffff", canvas="#f7f9fc", grid="#c3ccda",
                  text="#182335", muted="#576579", border="#aebacb", selected="#e5ddfa",
                  highlight="#594493", highlight_text="#ffffff", neuron="#6f50a9",
                  source="#a4590e", limb="#147968", synapse="#7254a4",
                  current="#a65c15", motor="#2675af", afferent="#167d68", flexor="#be313d", extensor="#226dab",
                  traces=("#6742ba", "#187764", "#984e0c", "#2168ad", "#a93464", "#476c1e")),
    "dark": dict(window="#202934", panel="#293543", canvas="#17212c", grid="#354456",
                 text="#eff3f9", muted="#a6b3c5", border="#49576a", selected="#3e3956",
                 highlight="#c5afff", highlight_text="#211b30", neuron="#c1a8ff",
                 source="#f0bf74", limb="#69d8ba", synapse="#af9bdd",
                 current="#dfb062", motor="#78b9ed", afferent="#51c5aa", flexor="#ff7880", extensor="#74baff",
                 traces=("#b29bff", "#64d7bb", "#efbd75", "#83bffa", "#f5a1c4", "#aecf85")),
}


def apply_palette(colors):
    app = W.QApplication.instance()
    palette = G.QPalette()
    role = G.QPalette.ColorRole
    for key, roles in (
            ("window", (role.Window, role.Button, role.AlternateBase)),
            ("panel", (role.Base, role.ToolTipBase)),
            ("text", (role.WindowText, role.Text, role.ButtonText, role.ToolTipText)),
            ("border", (role.Mid, role.Dark)), ("muted", (role.PlaceholderText,)),
            ("highlight", (role.Highlight, role.Link)), ("highlight_text", (role.HighlightedText,))):
        for r in roles:
            palette.setColor(r, G.QColor(colors[key]))
    for r in (role.WindowText, role.Text, role.ButtonText):
        palette.setColor(G.QPalette.ColorGroup.Disabled, r, G.QColor(colors["muted"]))
    app.setPalette(palette)
    app.setStyleSheet("""
        QToolBar { padding: 4px; spacing: 4px; border: 0; }
        QToolButton { padding: 5px 8px; border-radius: 4px; }
        QToolButton:checked { background: %(selected)s; color: %(text)s; }
        QToolButton:hover { background: %(panel)s; }
        QLabel#section { color: %(highlight)s; font-weight: bold; padding: 7px 0 3px; }
        QTabBar::tab:selected { color: %(text)s; border-bottom: 2px solid %(neuron)s; }
    """ % colors)
