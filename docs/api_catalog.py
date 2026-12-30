"""Curated public reference entries; implementation names are resolved statically."""

# group, English title, Korean title, public import module, symbols
# A canonical implementation name can be supplied for lazy exports.
GROUPS = [
    (
        "trainer",
        "Training and add-ons",
        "학습 및 Add-on",
        [
            ("zae_engine.trainer", "Trainer", "class"),
            ("zae_engine.trainer", "ProgressChecker", "class"),
            ("zae_engine.trainer.addons", "AddOnBase", "class"),
            ("zae_engine.trainer.addons", "LifecycleAddon", "class"),
            ("zae_engine.trainer.addons", "AddOnSpec", "class"),
            ("zae_engine.trainer.addons", "TrainingContext", "class"),
            ("zae_engine.trainer.addons", "HookResult", "class"),
            ("zae_engine.trainer.addons", "AddOnMerger", "class"),
            ("zae_engine.trainer.addons", "AddOnError", "class"),
            ("zae_engine.trainer.addons", "CheckpointError", "class"),
            ("zae_engine.trainer.addons", "StateManagerAddon", "class"),
            ("zae_engine.trainer.addons", "PrecisionMixerAddon", "class"),
            ("zae_engine.trainer.addons", "MultiGPUAddon", "class"),
            ("zae_engine.trainer.addons", "WandBLoggerAddon", "class"),
            ("zae_engine.trainer.addons", "SignalHandlerAddon", "class"),
        ],
    ),
    (
        "data",
        "Data and preprocessing",
        "데이터 및 전처리",
        [
            ("zae_engine.data", "CollateBase", "class"),
            ("zae_engine.data", "ParquetDataset", "class"),
            ("zae_engine.data", "UnifiedChunker", "class"),
            ("zae_engine.data", "Chunk", "class"),
            ("zae_engine.data", "HotEncoder", "class"),
            ("zae_engine.data", "SignalFilter", "class"),
            ("zae_engine.data", "Spliter", "class"),
            ("zae_engine.data", "SignalScaler", "class"),
        ],
    ),
    (
        "models",
        "Models and builders",
        "모델 및 빌더",
        [
            ("zae_engine.models", "CNNBase", "class"),
            ("zae_engine.models", "AutoEncoder", "class"),
            ("zae_engine.models", "VAE", "class"),
            ("zae_engine.models", "NestedUNet", "class"),
            ("zae_engine.models", "TransformerBase", "class"),
            ("zae_engine.models", "BertBase", "class"),
            ("zae_engine.models.converter", "DimConverter", "class"),
            ("zae_engine.models.foundations", "resnet18", "function"),
            ("zae_engine.models.foundations", "resnet34", "function"),
            ("zae_engine.models.foundations", "resnet50", "function"),
            ("zae_engine.models.foundations", "resnet101", "function"),
            ("zae_engine.models.foundations", "resnet152", "function"),
            ("zae_engine.models.foundations", "unet_brain", "function"),
            ("zae_engine.models.foundations", "u2net", "function"),
            ("zae_engine.models.foundations", "seresnet50", "function"),
            ("zae_engine.models.foundations", "cbamresnet50", "function"),
            ("zae_engine.models.foundations", "bert_base", "function"),
        ],
    ),
    (
        "objectives",
        "Losses and metrics",
        "손실 함수 및 평가 지표",
        [
            ("zae_engine.loss", "IoU", "function"),
            ("zae_engine.loss", "mIoU", "function"),
            ("zae_engine.loss", "GIoU", "function"),
            ("zae_engine.loss", "soft_miou", "function"),
            ("zae_engine.loss", "ArcFaceLoss", "class"),
            ("zae_engine.loss", "cross_entropy", "function"),
            ("zae_engine.metrics", "accuracy", "function"),
            ("zae_engine.metrics", "f_beta", "function"),
            ("zae_engine.metrics", "confusion_matrix", "function"),
            ("zae_engine.metrics", "rms", "function"),
            ("zae_engine.metrics", "mse", "function"),
            ("zae_engine.metrics", "signal_to_noise", "function"),
            ("zae_engine.metrics", "miou", "function"),
        ],
    ),
    (
        "components",
        "Neural network components",
        "신경망 구성 요소",
        [
            ("zae_engine.nn_night", "BasicBlock", "class"),
            ("zae_engine.nn_night", "Bottleneck", "class"),
            ("zae_engine.nn_night", "SE1d", "class"),
            ("zae_engine.nn_night", "CBAM1d", "class"),
            ("zae_engine.nn_night", "Inv1d", "class"),
            ("zae_engine.nn_night", "Inv2d", "class"),
            ("zae_engine.nn_night", "Residual", "class"),
            ("zae_engine.nn_night", "DynOPool1d", "class"),
            ("zae_engine.nn_night", "DynOPool2d", "class"),
            ("zae_engine.nn_night", "DynOPool", "class"),
            ("zae_engine.nn_night", "SKConv1D", "class"),
            ("zae_engine.nn_night", "ClippedReLU", "class"),
            ("zae_engine.nn_night", "GumbelSoftMax", "class"),
        ],
    ),
    (
        "schedulers",
        "Schedulers",
        "스케줄러",
        [
            ("zae_engine.schedulers", "SchedulerBase", "class"),
            ("zae_engine.schedulers", "SchedulerChain", "class"),
            ("zae_engine.schedulers", "WarmUpScheduler", "class"),
            ("zae_engine.schedulers", "CosineAnnealingScheduler", "class"),
        ],
    ),
    (
        "operations",
        "Operations and utilities",
        "연산 및 유틸리티",
        [
            ("zae_engine.operation", "RunLengthCodec", "class"),
            ("zae_engine.operation", "Run", "class"),
            ("zae_engine.operation", "RunList", "class"),
            ("zae_engine.operation", "arg_nearest", "function"),
            ("zae_engine.operation", "MorphologicalLayer", "class"),
            ("zae_engine.utils", "example_ecg", "function"),
            ("zae_engine.utils", "example_mri", "function"),
        ],
    ),
    (
        "deployment",
        "Deployment",
        "배포",
        [
            ("zae_engine.deployment", "export_onnx", "function"),
        ],
    ),
]

# Public methods that express the main contract. Private/internal hooks and
# inherited PyTorch internals are not all expanded in this curated reference.
MEMBERS = {
    "Trainer": "add_on, run, run_epoch, run_batch, train_step, test_step, metric_on_epoch_end, inference, toggle",
    "ProgressChecker": "get_epoch, get_step, set_epoch, update_epoch, update_step",
    "AddOnBase": "apply",
    "CollateBase": "add_fn, set_batch, io_check, accumulate, __call__",
    "DimConverter": "convert",
    "CNNBase": "forward, get_output_shape",
    "RunList": "raw, filtered",
    "RunLengthCodec": "encode, decode, sanitize, __call__",
    "Residual": "forward",
    "GumbelSoftMax": "forward, backward",
}


def page_name(symbol: str) -> str:
    """Avoid case-insensitive collision between loss mIoU and metric miou."""
    return "loss-miou" if symbol == "mIoU" else symbol
