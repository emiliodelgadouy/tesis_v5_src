"""Corrida completa de entrenamiento en TesisV5: 3 etapas, evaluacion global, por mama y por equipo."""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from src.backbones import get_backbone, resolve_backbone
from src.dataset.images import DEFAULT_NORMALIZATION
from src.dataset.provider import build_dataset_provider
from src.dataset.target import DEFAULT_LABEL, birads_of
from src.model_builder import ModelBuilder, ModelBuilderFactory
from src.tracking.comet import CometTracker
from src.training.evaluator import BreastAggregation, ClinicalMetrics, Predictor, ThresholdSelector
from src.training.mode import TrainingMode, resized_size_label, resolve_batch_size, resolve_resized_cache
from src.training.provenance import check_split_leakage, provenance
from src.training.resources import GpuResources
from src.training.resume import TrainingResume, epochs_completed
from src.training.stage_runner import TrainingStageRunner, stages_from_state, training_progress
from src.training.timer import TrainingTimer, sample_memory_usage


def _device_slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(name).strip().lower()).strip("_") or "unknown"


def resolve_experiment_name(config, mode, backbone_name, *, input_size=None, suffix=None, seed=None, include_seed=True):
    """Nombre Comet/checkpoint de una corrida y el input_size efectivo.

    Agrega sufijos cuando cambian ``NORMALIZATION``, ``ZSCORE_TAIL``, ``ZSCORE_CLIP`` o
    ``LABEL`` respecto del baseline por defecto, para no colisionar ni saltear ablaciones en Comet.
    """
    general = config["GENERAL"]
    parts = [suffix] if suffix else []
    norm = str(general.get("NORMALIZATION", DEFAULT_NORMALIZATION))
    if norm != DEFAULT_NORMALIZATION:
        parts.append(f"norm_{norm}")
    if norm in ("zscore_robust", "zscore"):
        tail = str(general.get("ZSCORE_TAIL", "soft"))
        clip = float(general.get("ZSCORE_CLIP", 5.0))
        if tail != "soft":
            parts.append(f"tail_{tail}")
        if clip != 5.0:
            parts.append(f"c{clip:g}".replace(".", "p"))
    label = str(general.get("LABEL", DEFAULT_LABEL))
    if label != DEFAULT_LABEL:
        parts.append(f"lbl{label}")
    if include_seed:
        seed = general["RANDOM_SEED"] if seed is None else seed
        parts.append(f"seed{int(seed)}")
    full_suffix = "_".join(parts) or None

    mode_name_raw = mode
    mode = TrainingMode.parse(mode)
    native_size = get_backbone(backbone_name).input_size
    builder_cls = ModelBuilderFactory.class_for(mode)
    resolved_size = builder_cls.resolve_input_size(
        config,
        native_size=native_size,
        requested=input_size,
        mode_name_raw=mode_name_raw,
    )
    name = builder_cls.experiment_name(
        backbone_name,
        mode=mode,
        input_size=resolved_size,
        suffix=full_suffix,
    )
    return name, resolved_size


class TrainingExperiment:
    """Corrida ``mode`` x ``backbone`` sobre los splits de TesisV5."""

    def __init__(
        self,
        config,
        mode,
        backbone_name,
        train_df,
        val_df,
        test_df,
        *,
        return_builder=False,
        return_summary=False,
        experiment_suffix=None,
        input_size=None,
        resume_store=None,
    ) -> None:
        self.config = config
        self.mode_name_raw = mode
        self.mode = TrainingMode.parse(mode)
        self.backbone_name = backbone_name
        self.train_df = train_df
        self.val_df = val_df
        self.test_df = test_df
        self.return_builder = return_builder
        self.return_summary = return_summary
        self.experiment_suffix = experiment_suffix
        self.requested_input_size = input_size
        self.resume_store = resume_store
        self.summary = None

    def run(self):
        config = self.config
        mode = self.mode
        backbone_name = self.backbone_name
        train_df, val_df, test_df = self.train_df, self.val_df, self.test_df
        frames = {"train": train_df, "val": val_df, "test": test_df}
        check_split_leakage(frames)

        general = config["GENERAL"]
        training = config["TRAINING"]
        native_size = get_backbone(backbone_name).input_size
        builder_cls = ModelBuilderFactory.class_for(mode)
        exp_name, input_size = resolve_experiment_name(
            config,
            self.mode_name_raw,
            backbone_name,
            input_size=self.requested_input_size,
            suffix=self.experiment_suffix,
        )
        if self.resume_store is not None and self.resume_store.experiment_name != exp_name:
            raise ValueError(f"resume_store es de {self.resume_store.experiment_name!r}, no de {exp_name!r}")
        resume = TrainingResume(self.resume_store) if self.resume_store is not None else None
        if resume is not None and resume.is_done:
            print(f"[resume] {exp_name}: ya terminada ({resume.store.location}); se saltea")
            self.summary = resume.summary
            return self.summary if self.return_summary else None

        experiment = model = builder = backbone = dataset_provider = train_ds = val_ds = ds_test = result_builder = summary = None
        GpuResources.release(clear_keras_session=True)
        batch_size, batch_size_source, batch_size_base = resolve_batch_size(config, mode, backbone_name, input_size=input_size)
        print(f"batch_size={batch_size} (source={batch_size_source}, base={batch_size_base})")

        wanted_cache = bool(general.get("CACHE_DATASET", builder_cls.cache_by_default))
        if mode == TrainingMode.RESIZED:
            per_size = resolve_resized_cache(config, input_size)
            cache_dataset = wanted_cache and (builder_cls.cache_by_default if per_size is None else per_size)
        else:
            cache_dataset = wanted_cache and builder_cls.cache_by_default
        print(f"cache_dataset={cache_dataset}")

        n_pos = int((train_df["cls"] == 1).sum())
        n_neg = int((train_df["cls"] == 0).sum())
        if n_pos == 0 or n_neg == 0:
            raise ValueError(f"train_df necesita ambas clases; recibido pos={n_pos}, neg={n_neg}")
        focal_alpha = float(training["FOCAL_ALPHA"]) if training.get("FOCAL_ALPHA") is not None else n_neg / len(train_df)
        bias = float(training["INITIAL_BIAS"]) if training.get("INITIAL_BIAS") is not None else Predictor.logit_initial_bias(n_pos, n_neg)

        try:
            backbone, preprocess_input, input_size = resolve_backbone(backbone_name, input_size=input_size)
            dataset_provider = build_dataset_provider(
                config,
                input_size,
                batch_size,
                mode=mode,
                cache_dataset=cache_dataset,
            )
            train_ds, val_ds, ds_test = dataset_provider.build_splits(train_df, val_df, test_df)

            run_config = {
                **general,
                **training,
                "BACKBONE_ARCHITECTURE": backbone_name,
                "MODE": mode,
                "INPUT_SIZE": list(input_size),
                "TRAIN_ROWS": len(train_df),
                "BATCH_SIZE": batch_size,
                "BATCH_SIZE_BASE": batch_size_base,
                "BATCH_SIZE_SOURCE": batch_size_source,
                "USE_CUSTOM_BATCH_SIZE": bool(general.get("USE_CUSTOM_BATCH_SIZE", False)),
                "CACHE_DATASET": cache_dataset,
                "JIT_COMPILE": True,
                "FOCAL_ALPHA_EFFECTIVE": focal_alpha,
                "INITIAL_BIAS_EFFECTIVE": bias,
                "NORMALIZATION": str(general.get("NORMALIZATION", DEFAULT_NORMALIZATION)),
                "ZSCORE_CLIP": float(general.get("ZSCORE_CLIP", 5.0)),
                "ZSCORE_TAIL": str(general.get("ZSCORE_TAIL", "soft")),
            }
            run_config.setdefault("LABEL", DEFAULT_LABEL)
            run_config.setdefault("EVAL_TASK", run_config["LABEL"])
            if "PROVENANCE_SRC_COMMIT" not in run_config:
                run_config.update(provenance(config, frames))
            run_config.update(builder_cls.extra_run_config(config, native_size=native_size, input_size=input_size))

            steps_per_execution = Predictor.resolve_steps_per_execution(len(train_df), batch_size, max_steps=32)
            if not get_backbone(backbone_name).supports_fused_train_steps:
                steps_per_execution = 1
            run_config["STEPS_PER_EXECUTION"] = steps_per_execution

            # Las imagenes de TesisV5 ya tienen la pared toracica a la izquierda -> lateralized_inputs=True
            # evita RandomFlip("horizontal") en la augmentacion.
            builder = ModelBuilder(
                config,
                input_size,
                backbone,
                preprocess_input,
                mode=mode,
                initial_bias=bias,
                focal_alpha=focal_alpha,
                checkpoint_prefix=exp_name,
                lateralized_inputs=True,
                steps_per_execution=steps_per_execution,
            )
            model = builder.build()
            run_config["CHECKPOINT_MONITOR"] = builder.checkpoint_monitor
            run_config["MONITOR_MODE"] = builder.monitor_mode
            run_config["METRIC_TO_MAXIMIZE"] = builder.metric_to_maximize

            if resume is not None:
                resume.attach(model)

            tracker = CometTracker.start(
                config,
                experiment_name=exp_name,
                run_config=run_config,
                model=model.model,
                experiment_key=resume.comet_key if resume is not None else None,
            )
            experiment = tracker.experiment
            comet_key = experiment.get_key()
            if resume is not None:
                resume.begin(comet_key)
                experiment.log_parameter("RESUME_COUNT", resume.resume_count)
                experiment.log_other("resume_store", resume.store.location)
            tracker.log_matrix_coordinates(
                backbone=backbone_name,
                arch=f"resized_{resized_size_label(input_size)}" if mode == TrainingMode.RESIZED else str(mode),
                seed=int(general["RANDOM_SEED"]),
                label=str(general.get("LABEL", DEFAULT_LABEL)),
            )
            tracker.log_run_status(
                "training",
                progress=training_progress(config, stages_from_state(resume.state)) if resume is not None else 0.0,
            )
            if not tracker.resumed:
                tracker.log_dataset_class_counts(train=train_df, val=val_df, test=test_df)
                tracker.log_deterministic_input_samples(config, train_ds, experiment_name=exp_name, split_name="train")

            training_timer = TrainingTimer()
            training_timer.start_training(offset_seconds=resume.elapsed_seconds if resume is not None else 0.0)
            if resume is not None:
                resume.restore_timer(training_timer)
            epoch_offset = 0
            stage_runner = TrainingStageRunner()
            stage_setups = {
                1: None,
                2: lambda: model.make_backbone_partially_trainable(
                    trainable_fraction=training["BACKBONE_TRAINABLE_FRACTION"],
                    learning_rate=1e-4,
                ),
                3: lambda: model.make_backbone_trainable(trainable=True, learning_rate=1e-5),
            }
            for stage, setup_fn in stage_setups.items():
                history, _, _ = stage_runner.run(
                    config,
                    model,
                    train_ds,
                    val_ds,
                    stage=stage,
                    training_timer=training_timer,
                    epoch_offset=epoch_offset,
                    experiment=experiment,
                    setup_fn=setup_fn,
                    resume=resume,
                )
                epoch_offset += epochs_completed(history)
            if resume is not None:
                resume.mark_trained()
            tracker.log_run_status("evaluating", progress=1.0)
            tracker.log_training_timing_summary(training_timer)
            best_global_checkpoint = model.load_best_global_checkpoint()
            tracker.log_global_checkpoint_restore(best_global_checkpoint)
            print(
                f"  Restore global: stage {best_global_checkpoint['stage']}, "
                f"epoca global {best_global_checkpoint['global_epoch']} "
                f"(epoca {best_global_checkpoint['epoch']} de la etapa)"
            )

            tracker.log_keras_eval_metrics(model, train_ds=train_ds, val_ds=val_ds, test_ds=ds_test)

            y_train_true, y_train_prob = Predictor.predict_probs_and_labels(model, train_ds.ordered())
            y_val_true, y_val_prob = Predictor.predict_probs_and_labels(model, val_ds)
            y_test_true, y_test_prob = Predictor.predict_probs_and_labels(model, ds_test)

            evaluation_cfg = config.get("EVALUATION") or {}
            if evaluation_cfg.get("LOG_PREDICTIONS", True):
                self._log_predictions(experiment, "val", val_df, y_val_prob)
                self._log_predictions(experiment, "test", test_df, y_test_prob)

            clinical = self._log_clinical_metrics(
                experiment,
                {"val": (val_df, y_val_true, y_val_prob), "test": (test_df, y_test_true, y_test_prob)},
                samples=int(evaluation_cfg.get("BOOTSTRAP_SAMPLES", 1000)),
                seed=int(general["RANDOM_SEED"]),
            )

            thr_youden = ThresholdSelector.youden_j(y_val_true, y_val_prob)
            thr_recall90 = ThresholdSelector.recall_target(y_val_true, y_val_prob, target_recall=0.90)
            y_train_pred_default = ThresholdSelector.apply(y_train_prob, general["PROBABILITY_THRESHOLD"])
            y_train_pred_youden = ThresholdSelector.apply(y_train_prob, thr_youden)
            y_val_pred_default = ThresholdSelector.apply(y_val_prob, general["PROBABILITY_THRESHOLD"])
            y_val_pred_youden = ThresholdSelector.apply(y_val_prob, thr_youden)
            y_pred_default = ThresholdSelector.apply(y_test_prob, general["PROBABILITY_THRESHOLD"])
            y_pred_youden = ThresholdSelector.apply(y_test_prob, thr_youden)

            tracker.log_run_status("done", progress=1.0)
            comet_url = tracker.log_test_results(
                config,
                backbone_name=exp_name,
                y_test_true=y_test_true,
                y_test_prob=y_test_prob,
                y_pred_default=y_pred_default,
                y_pred_youden=y_pred_youden,
                y_train_true=y_train_true,
                y_train_prob=y_train_prob,
                y_train_pred_default=y_train_pred_default,
                y_train_pred_youden=y_train_pred_youden,
                y_val_true=y_val_true,
                y_val_prob=y_val_prob,
                y_val_pred_default=y_val_pred_default,
                y_val_pred_youden=y_val_pred_youden,
                thr_youden=thr_youden,
                thr_recall90=thr_recall90,
                best_val_metric=best_global_checkpoint["value"],
                best_val_metric_name=best_global_checkpoint["monitor"],
                final_weights_path=best_global_checkpoint["path"],
                restore_epoch=best_global_checkpoint["global_epoch"],
                restore_stage=best_global_checkpoint["stage"],
                show_plots=False,
            )
            experiment = None

            from sklearn.metrics import average_precision_score, roc_auc_score

            summary = {
                "experiment": exp_name,
                "mode": mode,
                "backbone": backbone_name,
                "input_size": list(input_size),
                "normalization": run_config["NORMALIZATION"],
                "val_best_metric_name": str(best_global_checkpoint["monitor"]),
                "val_best_metric": float(best_global_checkpoint["value"]),
                "restore_epoch": int(best_global_checkpoint["global_epoch"]),
                "restore_stage": int(best_global_checkpoint["stage"]),
                "final_weights_file": str(best_global_checkpoint["path"]),
                "val_roc_auc": float(roc_auc_score(y_val_true, y_val_prob)),
                "val_pr_auc": float(average_precision_score(y_val_true, y_val_prob)),
                "test_roc_auc": float(roc_auc_score(y_test_true, y_test_prob)),
                "test_pr_auc": float(average_precision_score(y_test_true, y_test_prob)),
                "thr_youden": float(thr_youden),
                "training_wall_seconds": float(training_timer.elapsed_since_training_start()),
                "comet_url": comet_url,
                "comet_key": comet_key,
                "random_seed": int(general["RANDOM_SEED"]),
                **clinical,
                **sample_memory_usage(),
            }
            if resume is not None:
                summary["resume_count"] = resume.resume_count
                resume.mark_done(summary, best_file=Path(best_global_checkpoint["path"]).name)
            self.summary = summary
            if self.return_builder:
                result_builder = model
        except Exception as exc:
            import traceback

            print(f"\n[FALLO] {backbone_name}/{mode}: {exc}")
            traceback.print_exc()
            if experiment is not None:
                try:
                    CometTracker(experiment).log_run_status("failed")
                    experiment.log_other("run_error", f"{type(exc).__name__}: {exc}"[:500])
                except Exception:
                    pass
                try:
                    experiment.end()
                except Exception:
                    pass
            raise
        finally:
            keep_builder = self.return_builder and result_builder is not None
            del dataset_provider, train_ds, val_ds, ds_test
            if keep_builder:
                GpuResources.release(clear_keras_session=False)
            else:
                del model, builder, backbone
                GpuResources.release(clear_keras_session=True)

        return summary if self.return_summary else result_builder

    @staticmethod
    def _log_clinical_metrics(experiment, splits, *, samples: int, seed: int) -> dict[str, float]:
        """Metricas clinicas de val y test por imagen, por mama y por equipo (bootstrap por study_id)."""
        levels = {}
        for split, (frame, y_true, y_prob) in splits.items():
            group_col = "study_id" if "study_id" in frame.columns else ("patient_id" if "patient_id" in frame.columns else None)
            groups = frame[group_col].astype(str).to_numpy() if group_col and len(frame) == len(y_prob) else None
            levels[(split, "image")] = (y_true, y_prob, groups)
            breast = BreastAggregation.aggregate(frame, y_true, y_prob)
            if breast is not None:
                levels[(split, "breast")] = breast

        out: dict[str, float] = {}
        for (split, level), (y_true, y_prob, groups) in levels.items():
            if ("val", level) not in levels:
                continue
            threshold = ThresholdSelector.youden_j(*levels[("val", level)][:2])
            prefix = split if level == "image" else f"{split}_breast"
            metrics = ClinicalMetrics.compute(y_true, y_prob, threshold=threshold)
            if split == "test":
                metrics.update(ClinicalMetrics.bootstrap_ci(y_true, y_prob, groups=groups, samples=samples, seed=seed))
            out.update({f"{prefix}_{k}": float(v) for k, v in metrics.items() if v is not None and np.isfinite(v)})
            mean_prob, frac_pos, _ = ClinicalMetrics.calibration_curve(y_true, y_prob)
            experiment.log_curve(f"calibration_{prefix}", x=mean_prob.tolist(), y=frac_pos.tolist(), overwrite=True)

        # Metricas por equipo (el equipo es confusor fuerte en VinDr-Mammo).
        for split, (frame, y_true, y_prob) in splits.items():
            if "device" not in frame.columns or len(frame) != len(y_prob):
                continue
            devices = frame["device"].astype(str).to_numpy()
            for dev in sorted(set(devices)):
                mask = devices == dev
                dev_metrics = ClinicalMetrics.compute(y_true[mask], y_prob[mask])
                slug = _device_slug(dev)
                for key in ("roc_auc", "pr_auc", "n_pos", "n_neg"):
                    val = dev_metrics.get(key)
                    if val is not None and np.isfinite(val):
                        out[f"{split}_dev_{slug}_{key}"] = float(val)

        experiment.log_metrics(out)
        return out

    @staticmethod
    def _log_predictions(experiment, split_name: str, table, y_prob) -> None:
        if "image_id" not in table.columns or len(table) != len(y_prob):
            return
        cols = [c for c in ("image_id", "study_id", "device", "laterality", "view_position", "birads") if c in table.columns]
        frame = table[cols].reset_index(drop=True).copy()
        if "birads" not in frame.columns:
            try:
                frame["birads"] = birads_of(table).to_numpy()
            except KeyError:
                pass
        frame["y_prob"] = np.asarray(y_prob, dtype=np.float64)
        experiment.log_asset_data(frame.to_csv(index=False), name=f"predictions_{split_name}.csv", overwrite=True)
