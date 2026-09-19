from contextlib import redirect_stdout
from dataclasses import dataclass
import html
from io import StringIO
import sys
import threading

from PySide6.QtCore import QObject, Qt, Signal
from PySide6.QtGui import QColor, QFont, QIcon, QPixmap
from PySide6.QtWidgets import (
    QApplication, QComboBox, QHBoxLayout, QLabel, QLineEdit, QMainWindow, QPushButton,
    QSizePolicy, QTextEdit, QVBoxLayout, QWidget,
)

from conversation import ConversationContext
from genaiparser import ask_genai
from main import run_query
from responsegenerator import generate_natural_response


# Change these names and hex codes to customize the available button colors.
BUTTON_COLORS = [
    ("Debut - Teal", "#60E0B5"),
    ("Fearless - Gold", "#C0A36C"),
    ("Speak Now - Purple", "#663570"),
    ("Red - Red", "#5B1F0C"),
    ("1989 - Light Blue", "#769CC5"),
    ("Reputation - Dark Gray", "#181818"),
    ("Lover - Pink", "#F3B8D8"),
    ("folklore - Light Gray", "#ADADAD"),
    ("evermore - Brown", "#5D3734"),
    ("Midnights - Dark Blue", "#2F2C42"),
    ("The Tortured Poets Department - White", "#E3E1DD"),
    ("The Life of a Showgirl - Orange", "#D16841"),
]


@dataclass
class AnalysisOutput:
    text: str
    success: bool
    details: str = ""


class AnalysisEngine:
    def __init__(self, parser=ask_genai, runner=run_query, responder=generate_natural_response):
        self.context = ConversationContext()
        self.parser = parser
        self.runner = runner
        self.responder = responder

    def clear(self):
        self.context.reset()

    @staticmethod
    def _result_respects_album_filter(query, result):
        """Prevent filtered answers from being generated from out-of-scope rows."""
        album = (query.get("filters") or {}).get("album")
        columns = getattr(result, "columns", [])
        if not album or "album_name" not in columns:
            return True
        returned_albums = result["album_name"].dropna().astype(str).str.casefold().unique()
        return all(value == str(album).casefold() for value in returned_albums)

    def analyze(self, question):
        standalone, _rewritten = self.context.resolve(question)
        query = self.parser(standalone)
        if query is None:
            return AnalysisOutput("The model returned an invalid query. Please try again.", False)

        query, _inherited = self.context.complete_query(query, standalone)
        output = StringIO()
        with redirect_stdout(output):
            result = self.runner(query)

        if result is None:
            return AnalysisOutput(output.getvalue().strip(), False)
        if not self._result_respects_album_filter(query, result):
            return AnalysisOutput(
                "The result did not respect the requested album filter. Please try again.",
                False,
            )

        self.context.update(query, result)
        answer = self.responder(standalone, query, result)
        return AnalysisOutput(answer, True, output.getvalue().strip())


class ResultBridge(QObject):
    finished = Signal(object)


class SwiftChatUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.engine = AnalysisEngine()
        self.bridge = ResultBridge()
        self.bridge.finished.connect(self._finish_analysis)
        self._build_window()

    def _build_window(self):
        self.setWindowTitle("SwiftChat - Taylor Swift Data Analyst")
        self.resize(900, 650)
        self.setMinimumSize(680, 480)

        central = QWidget()
        central.setObjectName("central")
        self.setCentralWidget(central)
        layout = QVBoxLayout(central)
        layout.setContentsMargins(22, 20, 22, 20)
        layout.setSpacing(10)

        self.output = QTextEdit()
        self.output.setObjectName("output")
        self.output.setReadOnly(True)
        self.output.setPlaceholderText("You knew that i'm a Mastermind about Taylor Swift's Discography. Find out about her songs, albums, trends etc.")
        self.output.setFont(QFont("Menlo", 11))
        layout.addWidget(self.output, 1)

        self.status = QLabel("Ready")
        self.status.setObjectName("status")
        layout.addWidget(self.status)

        composer_container = QWidget()
        composer_container.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        composer = QHBoxLayout(composer_container)
        composer.setContentsMargins(0, 4, 0, 0)
        composer.setSpacing(12)
        composer.addStretch(1)

        self.question = QLineEdit()
        self.question.setObjectName("question")
        self.question.setPlaceholderText("Can I ask you a Question..?")
        self.question.setMinimumWidth(380)
        self.question.setMaximumWidth(580)
        self.question.setFixedHeight(44)
        self.question.returnPressed.connect(self._ask)
        composer.addWidget(self.question, 4)

        self.ask_button = QPushButton("Ask")
        self.ask_button.setObjectName("askButton")
        self.ask_button.setFixedHeight(44)
        self.ask_button.setMinimumWidth(82)
        self.ask_button.clicked.connect(self._ask)
        composer.addWidget(self.ask_button)

        self.clear_button = QPushButton("Clear")
        self.clear_button.setObjectName("clearButton")
        self.clear_button.setFixedHeight(44)
        self.clear_button.clicked.connect(self._clear)
        composer.addWidget(self.clear_button)

        self.color_picker = QComboBox()
        self.color_picker.setObjectName("colorPicker")
        self.color_picker.setFixedHeight(44)
        self.color_picker.setMinimumWidth(145)
        for name, hex_code in BUTTON_COLORS:
            swatch = QPixmap(16, 16)
            swatch.fill(QColor(hex_code))
            self.color_picker.addItem(QIcon(swatch), name, hex_code)
        self.color_picker.currentIndexChanged.connect(self._apply_button_color)
        composer.addWidget(self.color_picker)
        composer.addStretch(1)
        layout.addWidget(composer_container)

        self.setStyleSheet("""
            QWidget#central { background: #202124; }
            QTextEdit#output {
                background: #292a2d; color: #f3eef5;
                border: 1px solid #505158; border-radius: 10px;
                padding: 14px; selection-background-color: #9b72cf;
            }
            QLabel#status { color: #b9adbf; padding-left: 2px; }
            QLineEdit#question {
                background: #34353a; color: #f3eef5;
                border: 1px solid #505158; border-radius: 10px;
                padding: 0 14px; font-size: 14px;
                selection-background-color: #9b72cf;
            }
            QLineEdit#question:focus { border: 1px solid #9b72cf; }
            QPushButton {
                border: none; border-radius: 10px;
                padding: 0 18px; font-size: 14px;
            }
            QPushButton#askButton {
                background: #9b72cf; color: white; font-weight: 600;
            }
            QPushButton#askButton:hover { background: #ad84df; }
            QPushButton#askButton:pressed { background: #825db3; }
            QPushButton#clearButton { background: transparent; color: #ff6b6b; }
            QPushButton#clearButton:hover { background: #38292c; }
            QPushButton:disabled { color: #81758a; background: #39343e; }
            QComboBox#colorPicker {
                background: #34353a; color: #f3eef5;
                border: 1px solid #505158; border-radius: 10px;
                padding: 0 12px; font-size: 13px;
            }
            QComboBox#colorPicker:hover { border-color: #777982; }
            QComboBox#colorPicker::drop-down { border: none; width: 24px; }
            QComboBox#colorPicker QAbstractItemView {
                background: #34353a; color: #f3eef5;
                selection-background-color: #505158;
                border: 1px solid #505158;
            }
            QScrollBar:vertical {
                background: #292a2d; width: 12px; margin: 4px;
            }
            QScrollBar::handle:vertical {
                background: #505158; border-radius: 4px; min-height: 28px;
            }
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical { height: 0; }
        """)
        self._apply_button_color(0)
        self.question.setFocus(Qt.FocusReason.OtherFocusReason)

    def _apply_button_color(self, index):
        hex_code = self.color_picker.itemData(index)
        if not hex_code:
            return
        color = QColor(hex_code)
        hover_color = color.lighter(115).name()
        pressed_color = color.darker(125).name()
        disabled_color = color.darker(175).name()

        self.question.setStyleSheet(f"""
            QLineEdit {{
                background: #34353a; color: #f3eef5;
                border: 2px solid {hex_code}; border-radius: 10px;
                padding: 0 13px; font-size: 14px;
                selection-background-color: {hex_code};
            }}
            QLineEdit:disabled {{
                color: {disabled_color}; border-color: {disabled_color}; background: #2b2c30;
            }}
        """)
        self.ask_button.setStyleSheet(f"""
            QPushButton {{
                background: {hex_code}; color: white; font-weight: 600;
                border: none; border-radius: 10px; padding: 0 18px;
            }}
            QPushButton:hover {{ background: {hover_color}; }}
            QPushButton:pressed {{ background: {pressed_color}; }}
            QPushButton:disabled {{ color: #b8b0bc; background: {disabled_color}; }}
        """)
        self.output.setStyleSheet(f"""
            QTextEdit {{
                background: #292a2d; color: #f3eef5;
                border: 1px solid #505158; border-radius: 10px;
                padding: 14px; selection-background-color: {hex_code};
            }}
            QScrollBar:vertical {{ background: #292a2d; width: 12px; margin: 4px; }}
            QScrollBar::handle:vertical {{
                background: {disabled_color}; border-radius: 4px; min-height: 28px;
            }}
            QScrollBar::handle:vertical:hover {{ background: {hex_code}; }}
            QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {{ height: 0; }}
        """)
        self.color_picker.setStyleSheet(f"""
            QComboBox {{
                background: #34353a; color: #f3eef5;
                border: 1px solid {hex_code}; border-radius: 10px;
                padding: 0 12px; font-size: 13px;
                selection-background-color: {hex_code};
            }}
            QComboBox:hover {{ border: 2px solid {hover_color}; }}
            QComboBox::drop-down {{ border: none; width: 24px; }}
            QComboBox QAbstractItemView {{
                background: #34353a; color: #f3eef5;
                selection-background-color: {hex_code};
                border: 1px solid {disabled_color};
            }}
        """)

    def _set_busy(self, busy):
        self.ask_button.setDisabled(busy)
        self.clear_button.setDisabled(busy)
        self.question.setDisabled(busy)
        self.status.setText("Analyzing with local Llama 3.2…" if busy else "Ready for a follow-up")

    def _ask(self):
        question = self.question.text().strip()
        if not question or not self.ask_button.isEnabled():
            return
        self._set_busy(True)
        self.output.setPlainText("This is me trying to generate an answer...")
        threading.Thread(target=self._run_analysis, args=(question,), daemon=True).start()

    def _run_analysis(self, question):
        try:
            result = self.engine.analyze(question)
        except Exception as error:
            result = AnalysisOutput(f"Something went wrong:\n{type(error).__name__}: {error}", False)
        self.bridge.finished.emit(result)

    def _finish_analysis(self, result):
        answer = html.escape(result.text).replace("\n", "<br>")
        details = html.escape(result.details)
        details_block = ""
        if details:
            details_block = f"""
                <div style="margin-top: 24px; color: #c8bdcc; font-size: 12px;">
                    <pre style="font-family: Menlo, Consolas, monospace; white-space: pre-wrap;">{details}</pre>
                </div>
            """
        self.output.setHtml(f"""
            <div style="color: #f3eef5; font-size: 17px; line-height: 1.5;">
                {answer}
            </div>
            {details_block}
        """)
        self._set_busy(False)
        self.status.setText("Ready for a follow-up" if result.success else "Could not complete the question")
        self.question.clear()
        self.question.setFocus()

    def _clear(self):
        self.engine.clear()
        self.question.clear()
        self.output.clear()
        self.status.setText("Ready — conversation memory cleared")
        self.question.setFocus()


def main():
    app = QApplication.instance() or QApplication(sys.argv)
    app.setApplicationName("Taylor Swift Data Analyst")
    window = SwiftChatUI()
    window.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
