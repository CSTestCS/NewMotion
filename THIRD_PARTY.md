# Third-party components

NewMotion downloads these network files on first use, each pinned to a revision and checked against a SHA-256 hash
(see `newmotion/core/model_manifest.py`).

| Purpose | Model | Licence |
|---|---|---|
| Character detection | YOLOX-m HumanArt (OpenMMLab) | Apache-2.0 |
| Whole-body pose | RTMW3D-x (OpenMMLab) | Apache-2.0 |
| Depth from motion | MotionBERT, ONNX export by bukuroo | Apache-2.0 |
| Identity | YoutuReID (OpenCV Zoo) | Apache-2.0 |
| Face identity | SFace (OpenCV Zoo) | Apache-2.0 |
| Face detection | YuNet (OpenCV Zoo) | MIT |
| Outlines | SAM 2.1 Hiera Tiny (Meta) | Apache-2.0 |
| Scene depth | Depth Anything 3 Small | Apache-2.0 |

The application bundles Python (PSF), Qt and PySide6 (LGPL-3.0, dynamically linked), NumPy and SciPy (BSD), OpenCV
(Apache-2.0), PyAV (BSD) with FFmpeg (LGPL/GPL, dynamically linked), ONNX Runtime (MIT), ONNX (Apache-2.0) with Protocol Buffers (BSD),
and moderngl (MIT).

Two of the networks are also kept in a variant that accepts other input sizes, made on your computer from the
downloaded files. Their weights are unchanged (see `newmotion/core/tune.py`).

`tests/data/sample.mp4` is a short, resized excerpt of *Tears of Steel*, (CC) Blender Foundation | mango.blender.org,
licensed under [CC BY 3.0](https://creativecommons.org/licenses/by/3.0/).
