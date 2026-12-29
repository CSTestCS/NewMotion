"""Pinned model downloads."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ModelFile:
    name: str
    url: str
    size: int
    sha256: str
    member: str | None = None  # path inside a downloaded zip
    label: str = ""


_HF = "https://huggingface.co"
MANIFEST = [
    ModelFile(
        "yolox_humanart.onnx",
        "https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/yolox_m_8xb8-300e_humanart-c2c7a14a.zip",
        101400344,
        "3dea6513388889f0fff4b77bf7a26013600321b9eb9ceb0e9a400a82572f5f23",
        member="20230928/yolox_onnx/yolox_m_8xb8-300e_humanart-c2c7a14a/end2end.onnx",
        label="character detector",
    ),
    ModelFile(
        "rtmw3d_x.onnx",
        _HF + "/Soykaf/RTMW3D-x/resolve/a4f0d54c52ee44ee4e1dda1936d714490c6234d2/onnx/rtmw3d-x_8xb64_cocktail14-384x288-b0a0eab7_20240626.onnx",
        369330857,
        "4a289c0e99d47eb595e99679d9d4a2d1def1b4241f9adcbafba44b9ff585ebcd",
        label="3D whole-body pose",
    ),
    ModelFile(
        "reid.onnx",
        _HF + "/opencv/person_reid_youtureid/resolve/b7bb1eda63dd4035eb7fa48d13d31b818877fc1a/person_reid_youtu_2021nov.onnx",
        106878407,
        "0579683334d4b9440221606dcb461656dd0dc64143b18f48faedaced9b4f580d",
        label="character identity",
    ),
    ModelFile(
        "sface.onnx",
        _HF + "/opencv/face_recognition_sface/resolve/3d7082438a6e4551e840c9b2bb60b71e8da4b524/face_recognition_sface_2021dec.onnx",
        38696353,
        "0ba9fbfa01b5270c96627c4ef784da859931e02f04419c829e83484087c34e79",
        label="face identity",
    ),
    ModelFile(
        "yunet.onnx",
        _HF + "/opencv/face_detection_yunet/resolve/3cc26e7f1014a5ee5d74a42acee58bafc9d0a310/face_detection_yunet_2023mar.onnx",
        232589,
        "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        label="face detector",
    ),
    ModelFile(
        "motionbert.onnx",
        _HF + "/bukuroo/MotionBERT-3d-ONNX/resolve/feac30ae48fdb7e3865e71afa2a2fa07d6fe7f67/motionbert_3d_243.onnx",
        170049517,
        "307d99e22763c1367dfae3725a9583fd408cf89e683f9dbf746e87bc7e3507b3",
        label="motion depth",
    ),
    ModelFile(
        "sam/vision_encoder.onnx",
        _HF + "/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/vision_encoder.onnx",
        354238,
        "4f30aacd3aaefbca81a0b7fe4c1fc96345570ea0a6f80ced599493d1b3be2e8c",
        label="segmentation",
    ),
    ModelFile(
        "sam/vision_encoder.onnx_data",
        _HF + "/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/vision_encoder.onnx_data",
        134084864,
        "e83df9866a5afe68ea7f0f721f18f65137fc3acbf0da1c74e946d363e09c69cc",
        label="segmentation",
    ),
    ModelFile(
        "sam/prompt_encoder_mask_decoder.onnx",
        _HF + "/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/prompt_encoder_mask_decoder.onnx",
        213114,
        "874414704c5d686db7d206a35f6e15d26563d50c8c4468fccc6739bd7e491dcf",
        label="segmentation",
    ),
    ModelFile(
        "sam/prompt_encoder_mask_decoder.onnx_data",
        _HF + "/onnx-community/sam2.1-hiera-tiny-ONNX/resolve/b9034919d2d898944252ac8984061e0efa48ed21/onnx/prompt_encoder_mask_decoder.onnx_data",
        20958208,
        "e9874d900dd4134ed60eab1e97910327c2419e0b2954485d8fd6e7f1a1470f47",
        label="segmentation",
    ),
    ModelFile(
        "da3/model.onnx",
        _HF + "/onnx-community/depth-anything-v3-small/resolve/0b6a7f3bf5595f9950b91389e0da3a0de130324c/onnx/model.onnx",
        640691,
        "396008798244a074297fd88e450433b1357fc687f534939375c804ded86e7b2a",
        label="depth",
    ),
    ModelFile(
        "da3/model.onnx_data",
        _HF + "/onnx-community/depth-anything-v3-small/resolve/0b6a7f3bf5595f9950b91389e0da3a0de130324c/onnx/model.onnx_data",
        104702464,
        "802bb24741e67f5bb2b369fc64d40afe11439cc895d676d658d65cfb75c9860f",
        label="depth",
    ),
]
