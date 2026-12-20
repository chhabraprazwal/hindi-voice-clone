"""VITS training submodules: monotonic alignment, discriminator, pretraining wrapper, trainer."""

from hindi_voice_clone.model.monotonic_align import (
    maximum_path,
    maximum_path_c,
    maximum_path_numpy,
)
from hindi_voice_clone.model.vits_discriminator import (
    MelSpectrogramLoss,
    VitsDiscriminator,
    VitsHifiGanDiscriminatorPeriodResidualBlock,
    VitsHifiGanDiscriminatorScaleResidualBlock,
    apply_weight_norm_safe,
    compute_linear_spectrogram,
    discriminator_loss,
    feature_loss,
    generator_loss,
    kl_loss,
    load_mms_discriminator_weights,
    map_mms_discriminator_state_dict,
    mel_spectrogram_torch,
    prepare_base_training_checkpoint,
    remove_weight_norm_safe,
)
from hindi_voice_clone.model.vits_trainer import (
    evaluate_validation_mel,
    run_gan_microbatches,
    run_vits_training,
)
from hindi_voice_clone.model.vits_training import (
    VitsModelForPreTraining,
    VitsTrainingDataset,
    VitsTrainingOutput,
    rand_slice_segments,
    slice_segments,
    vits_collate_fn,
)

__all__ = [
    "MelSpectrogramLoss",
    "VitsDiscriminator",
    "VitsHifiGanDiscriminatorPeriodResidualBlock",
    "VitsHifiGanDiscriminatorScaleResidualBlock",
    "VitsModelForPreTraining",
    "VitsTrainingDataset",
    "VitsTrainingOutput",
    "apply_weight_norm_safe",
    "compute_linear_spectrogram",
    "discriminator_loss",
    "evaluate_validation_mel",
    "feature_loss",
    "generator_loss",
    "kl_loss",
    "load_mms_discriminator_weights",
    "map_mms_discriminator_state_dict",
    "maximum_path",
    "maximum_path_c",
    "maximum_path_numpy",
    "mel_spectrogram_torch",
    "prepare_base_training_checkpoint",
    "rand_slice_segments",
    "remove_weight_norm_safe",
    "run_gan_microbatches",
    "run_vits_training",
    "slice_segments",
    "vits_collate_fn",
]
