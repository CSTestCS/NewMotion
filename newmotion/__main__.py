"""Application entry point."""
from __future__ import annotations

import sys


def _report(text):
    from PySide6.QtWidgets import QApplication, QMessageBox

    from newmotion import crashlog

    box = QMessageBox(QMessageBox.Warning, "Something went wrong", "That did not work because of an error in NewMotion. Your project is still open; saving it under a new name is a good idea.", QMessageBox.Ok, QApplication.activeWindow())
    box.setInformativeText(f"The details are recorded in {crashlog.path()}")
    box.setDetailedText(text)
    box.exec()


def main(argv=None) -> int:
    argv = list(sys.argv if argv is None else argv)
    if "--self-test" in argv:
        from newmotion.selftest import run

        return run(argv[argv.index("--self-test") + 1 :])
    from PySide6.QtWidgets import QApplication

    from newmotion import APP_NAME
    from newmotion.ui import theme
    from newmotion.ui.main_window import MainWindow
    from newmotion.ui.viewport import configure_format

    from newmotion import crashlog

    crashlog.install(show=_report)
    configure_format()
    app = QApplication(argv)
    app.setApplicationName(APP_NAME)
    app.setStyle("Fusion")
    app.setStyleSheet(theme.QSS)
    win = MainWindow()
    win.show()
    for a in argv[1:]:
        if a.lower().endswith(".nmproj"):
            win.open_project(a)
            break
    return app.exec()


if __name__ == "__main__":
    sys.exit(main())
