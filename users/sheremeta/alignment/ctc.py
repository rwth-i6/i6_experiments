from typing import Any, Callable, Dict, List, Optional, Tuple

import returnn.frontend as rf
from returnn.config import get_global_config
from returnn.tensor import Dim, Tensor, TensorDict, batch_dim
from sisyphus import tk

from returnn_common.datasets_old_2022_10.interface import DatasetConfig

from i6_experiments.users.sheremeta.alignment.shards import split_dataset
from i6_experiments.users.zeyer.forward_batched import batched_forward_to_hdf
from i6_experiments.users.zeyer.forward_to_hdf import forward_to_hdf
from i6_experiments.users.zeyer.model_interfaces import ModelDefWithCfg, ModelWithCheckpoint
from i6_experiments.users.zeyer.nn_rf.fsa import best_path_ctc


def ctc_viterbi_alignment(log_probs: Tensor, *, frames_dim: Dim, labels: Tensor, labels_dim: Dim) -> Tensor:
    """
    Finds the most likely CTC alignment of every transcript.

    :param log_probs: log probabilities of the output labels and the blank on every frame, the blank last
    :param frames_dim: the frames
    :param labels: the output labels of the transcripts
    :param labels_dim: the positions of the output labels
    :return: the output label or the blank of every frame, only blanks for an empty transcript and for one that needs
        more frames than its utterance has
    """
    assert log_probs.feature_dim is not None and log_probs.feature_dim.dimension is not None
    assert labels.sparse_dim is not None
    blank = log_probs.feature_dim.dimension - 1

    # a placeholder label for an empty transcript
    padded, (padded_dim,) = rf.pad(labels, axes=[labels_dim], padding=[(0, 1)], value=0, handle_dynamic_dims=True)
    targets_dim = Dim(rf.maximum(labels_dim.get_size_tensor(), 1), name="targets")
    targets = rf.gather(padded, indices=rf.range_over_dim(targets_dim, device=labels.device), axis=padded_dim)

    alignment, score = best_path_ctc(
        logits=log_probs,
        logits_normalized=True,
        input_spatial_dim=frames_dim,
        targets=rf.set_sparse_dim(targets, labels.sparse_dim),
        targets_spatial_dim=targets_dim,
        blank_index=blank,
    )
    is_aligned = rf.logical_and(labels_dim.get_size_tensor(device=score.device) > 0, rf.is_finite(score))

    return rf.where(is_aligned, alignment, blank)


def model_ctc_log_probs(
    model: Any, audio: Tensor, *, in_spatial_dim: Dim, aux_ctc_layer: Optional[int]
) -> Tuple[Tensor, Dim]:
    """
    Computes the log probabilities of a CTC head of an AED model or a CTC model.

    :param model: the model, with ``encode_and_get_ctc_log_probs``
    :param audio: the audio
    :param in_spatial_dim: the time dim of the audio
    :param aux_ctc_layer: the encoder layer of an auxiliary CTC head, None for the head the model takes itself
    :return: the log probabilities of the output labels and the blank on every frame, the blank last, and the frames
    """
    if aux_ctc_layer is not None and hasattr(model, "aux_logits_from_collected_outputs"):
        # a CTC model itself takes the head on its last encoder layer
        collected_outputs: Dict[str, Tensor] = {}
        _, _, frames_dim = model(audio, in_spatial_dim=in_spatial_dim, collected_outputs=collected_outputs)
        logits = model.aux_logits_from_collected_outputs(aux_ctc_layer, collected_outputs)
        log_probs = model.log_probs_wb_from_logits(logits, aux_layer=aux_ctc_layer)
    else:
        # an AED model itself takes the last of its auxiliary heads
        if aux_ctc_layer is not None:
            assert aux_ctc_layer in model.enc_aux_logits, f"no CTC head on encoder layer {aux_ctc_layer}"
            model.enc_aux_logits = [aux_ctc_layer]
        log_probs, _, frames_dim = model.encode_and_get_ctc_log_probs(audio, in_spatial_dim=in_spatial_dim)

    assert model.blank_idx == log_probs.feature_dim.dimension - 1, "the blank is the last label of an alignment"

    return log_probs, frames_dim


def ctc_alignment_forward_step(*, model: Any, extern_data: TensorDict, **_kwargs_unused: Any) -> None:
    """
    The forward step of :func:`ctc_align_dataset`, its output is the CTC alignment of every utterance.

    :param model: the model
    :param extern_data: the audio and the output labels
    """
    config = get_global_config()
    assert config is not None
    audio = extern_data[config.typed_value("default_input")]
    labels = extern_data[config.typed_value("target")]
    log_probs, frames_dim = config.typed_value("ctc_log_probs_def")(
        model, audio, in_spatial_dim=audio.get_time_dim_tag(), aux_ctc_layer=config.typed_value("aux_ctc_layer")
    )
    alignment = ctc_viterbi_alignment(
        log_probs, frames_dim=frames_dim, labels=labels, labels_dim=labels.get_time_dim_tag()
    )

    expected_outputs = rf.get_run_ctx().expected_outputs
    assert expected_outputs is not None
    output = expected_outputs["output"]
    assert output.sparse_dim is not None
    output.dims[-1].declare_same_as(frames_dim)
    rf.set_sparse_dim(alignment, output.sparse_dim).mark_as_default_output(shape=[batch_dim, frames_dim])


def ctc_align_dataset(
    dataset: DatasetConfig,
    model: ModelWithCheckpoint,
    *,
    aux_ctc_layer: Optional[int] = None,
    ctc_log_probs_def: Callable[..., Tuple[Tensor, Dim]] = model_ctc_log_probs,
    num_shards: int = 1,
    whole_node: bool = False,
    config: Optional[Dict[str, Any]] = None,
    alias: Optional[str] = None,
) -> List[tk.Path]:
    """
    Aligns the main dataset with a CTC head of a trained model.

    :param dataset: a dataset with the audio and the output labels of the model without an EOS label, a training dataset
        as its ``copy_train_as_static()``
    :param model: the model with its checkpoint
    :param aux_ctc_layer: the encoder layer of an auxiliary CTC head, counted from 1, by default a CTC model takes the
        head on its last encoder layer and an AED model its last auxiliary head
    :param ctc_log_probs_def: function that computes the log probabilities (see :func:`model_ctc_log_probs`)
    :param num_shards: number of HDFs, each with the alignments of its share of the utterances
    :param whole_node: whether one job on a node with four GPUs writes all HDFs, by default each has a job with one GPU
    :param config: further RETURNN options of the forward jobs, for example the behavior version of the training run.
        The call fails if the model definition sets one of them to another value, which would replace the given one.
    :param alias: name of the outputs, by default they are not registered
    :return: the HDFs with the output label or the blank of every frame, the blank at the vocabulary size, the input of
        :class:`i6_experiments.users.sheremeta.datasets.postprocessors.ctc.CtcAlignmentPostprocessorV1`
    """
    target_key = dataset.get_default_target()
    assert target_key, "the default target of the dataset are the output labels"
    labels = dataset.get_extern_data()[target_key]
    num_labels = Tensor(target_key, **{key: value for key, value in labels.items() if key != "vocab"}).dim
    assert num_labels is not None, f"the number of output labels is missing in {labels}"

    forward_config: Dict[str, Any] = {
        "model_outputs": {"output": {"shape": (None,), "dim": num_labels + 1, "sparse": True}},
        "ctc_log_probs_def": ctc_log_probs_def,
        "aux_ctc_layer": aux_ctc_layer,
    }
    if aux_ctc_layer is not None:
        forward_config["aux_loss_layers"] = [aux_ctc_layer]
    forward_config.update(config or {})

    # the options of the forward jobs after the model definition replaced some of them (see forward_to_hdf)
    behavior_version = max(model.definition.behavior_version, forward_config.get("behavior_version", 0))
    model_config = model.definition.config if isinstance(model.definition, ModelDefWithCfg) else {}
    job_config = {**forward_config, "behavior_version": behavior_version, **model_config}
    replaced = {name: job_config[name] for name, value in (config or {}).items() if job_config[name] != value}
    assert not replaced, f"the model definition sets options of config to other values: {replaced}"
    assert job_config.get("ctc_soft_collapse_threshold") is None, "ctc_soft_collapse_threshold merges frames"

    if whole_node:
        alignments = batched_forward_to_hdf(
            dataset=dataset,
            num_shards=num_shards,
            model=model,
            forward_step=ctc_alignment_forward_step,
            config=forward_config,
            alias_name=f"{alias}/align" if alias else None,
        )
    else:
        alignments = [
            forward_to_hdf(
                dataset=shard,
                model=model,
                forward_step=ctc_alignment_forward_step,
                config=forward_config,
                forward_alias_name=f"{alias}/align/shard_{index:04d}_of_{num_shards:04d}" if alias else None,
            )
            for index, shard in enumerate(split_dataset(dataset, num_shards))
        ]
    if alias:
        for index, alignment in enumerate(alignments):
            tk.register_output(f"{alias}/shard_{index:04d}_of_{num_shards:04d}.hdf", alignment)

    return alignments
