from src.model_builder.resized import ResizedModelBuilder
from src.model_builder.standard import StandardModelBuilder
from src.training.mode import TrainingMode

_BUILDERS = {
    "standard": StandardModelBuilder,
    "resized": ResizedModelBuilder,
}


class ModelBuilderFactory:
    """Despacha el builder de Keras para ``standard`` (tamaño nativo) o ``resized`` (canvas discreto)."""

    @staticmethod
    def class_for(mode) -> type:
        return _BUILDERS[TrainingMode.parse(mode)]

    @staticmethod
    def create(
        config,
        IMG_SIZE,
        backbone,
        preprocess_input,
        *,
        mode="standard",
        initial_bias=None,
        focal_alpha=0.90,
        checkpoint_prefix=None,
        lateralized_inputs=True,
        steps_per_execution=32,
        backbone_trainable=False,
        top_dense=256,
        dropout=0.4,
        learning_rate=1e-3,
        reduce_lr_factor=0.5,
        min_lr=1e-7,
        checkpoint_monitor=None,
        jit_compile=True,
    ):
        general = config["GENERAL"]
        training = config["TRAINING"]
        metric_to_maximize = general["METRIC_TO_MAXIMIZE"]
        monitor_mode = "min" if metric_to_maximize == "loss" else "max"

        mode = TrainingMode.parse(mode)
        builder_cls = ModelBuilderFactory.class_for(mode)
        return builder_cls(
            IMG_SIZE=IMG_SIZE,
            backbone=backbone,
            preprocess_input=preprocess_input,
            backbone_trainable=backbone_trainable,
            top_dense=top_dense,
            dropout=dropout,
            learning_rate=learning_rate,
            focal_alpha=focal_alpha,
            focal_gamma=training["FOCAL_GAMMA"],
            metric_to_maximize=metric_to_maximize,
            checkpoint_monitor=checkpoint_monitor,
            monitor_mode=monitor_mode,
            early_stopping_patience=training["EARLY_STOPPING_PATIENCE"],
            reduce_lr_patience=training["REDUCE_LR_PATIENCE"],
            reduce_lr_factor=reduce_lr_factor,
            min_lr=min_lr,
            aggressive_augmentation=training["AGGRESSIVE_AUGMENTATION"],
            initial_bias=initial_bias,
            jit_compile=jit_compile,
            steps_per_execution=steps_per_execution,
            checkpoint_prefix=checkpoint_prefix,
            lateralized_inputs=lateralized_inputs,
            model_name=mode,
        )


def create_model_builder(*args, **kwargs):
    return ModelBuilderFactory.create(*args, **kwargs)
