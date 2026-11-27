"""계획서의 SMP DeepLabv3+ / ResNet34 이진 분할 모델."""

MODEL_CONFIG = {
    "encoder_name": "resnet34",
    "encoder_depth": 5,
    "encoder_output_stride": 16,
    "decoder_channels": 256,
    "decoder_atrous_rates": (12, 24, 36),
    "decoder_aspp_separable": True,
    "decoder_aspp_dropout": 0.5,
    "in_channels": 3,
    "classes": 1,
    "activation": None,
    "upsampling": 4,
    "aux_params": None,
}


def build_model(*, pretrained=True):
    import segmentation_models_pytorch as smp

    # 로짓을 반환하므로 학습 손실은 BCEWithLogitsLoss를 사용한다.
    # 공통 evaluation/benchmark.py의 기본 DeepLabV3Plus 구조와 동일하다.
    return smp.DeepLabV3Plus(
        **MODEL_CONFIG, encoder_weights="imagenet" if pretrained else None
    )
