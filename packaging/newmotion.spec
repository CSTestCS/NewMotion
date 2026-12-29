# PyInstaller build description:  pyinstaller packaging/newmotion.spec
from pathlib import Path

root = Path(SPECPATH).parent
a = Analysis(
    [str(root / "packaging" / "launch.py")],
    pathex=[str(root)],
    datas=[(str(root / "newmotion" / "ui" / "*.png"), "newmotion/ui"), (str(root / "THIRD_PARTY.md"), ".")],
    hiddenimports=["newmotion.selftest", "newmotion.pipeline.scan", "newmotion.pipeline.calibrate", "newmotion.pipeline.scene", "newmotion.pipeline.track", "glcontext", "onnx", "google._upb._message"],
    excludes=["tkinter", "matplotlib", "PIL", "IPython", "pytest", "PySide6.QtQml", "PySide6.QtQuick", "PySide6.QtNetwork", "onnx.backend", "onnx.reference"],
)
# Unused Qt parts that the hooks pull in.
drop = ("Qt6Quick", "Qt6Qml", "Qt6Pdf", "Qt6VirtualKeyboard", "translations")
a.binaries = [b for b in a.binaries if not any(d in b[0] for d in drop)]
a.datas = [d for d in a.datas if not any(x in d[0] for x in drop)]
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="NewMotion", console=False, icon=str(root / "packaging" / "newmotion.ico"), upx=False)
COLLECT(exe, a.binaries, a.datas, name="NewMotion", upx=False)
