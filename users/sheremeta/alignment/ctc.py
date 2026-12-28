from typing import Any, Callable, Dict, List, Literal, Optional, Tuple, Union, overload

import returnn.frontend as rf
from returnn.config import get_global_config
from returnn.tensor import Dim, Tensor, TensorDict, batch_dim
from sisyphus import tk

from returnn_common.datasets_old_2022_10.interface import DatasetConfig

from i6_experiments.users.sheremeta.alignment.shards import MergeHdfShardsJob, split_dataset
from i6_experiments.users.zeyer.forward_to_hdf import forward_to_hdf
from i6_experiments.users.zeyer.model_interfaces import ModelDefWithCfg, ModelWithCheckpoint
from i6_experiments.users.zeyer.nn_rf.fsa import best_path_ctc


def ctc_viterbi_alignment(log_probs: Tensor, *, frames_dim: Dim, labels: Tensor, labels_dim: Dim) -> Tensor:
    """
    Finds the most likely CTC alignment of every transcript.

    :param log_probs: log probabilities of the output labels and the blank on every frame. The blank is the last label.
    :param frames_dim: dimension of the frames
    :param labels: output labels of the transcripts
    :param labels_dim: dimension of the output labels in a transcript
    :return: the output label or the blank on every frame. An utterance has the blank on all frames if its transcript is
        empty or needs more frames than the utterance has.
    """
    assert log_probs.feature_dim is not None and log_probs.feature_dim.dimension is not None
    assert labels.sparse_dim is not None
    blank = log_probs.feature_dim.dimension - 1

    # a placeholder label for an empty transcript
    padded, (padded_dim,) = rf.pad(labels, axes=[labels_dim], padding=[(0, 1)], value=0, handle_dynamic_dims=True)
    num_targets = rf.maximum(labels_dim.get_size_tensor(), 1)
    assert isinstance(num_targets, Tensor)
    targets_dim = Dim(num_targets, name="targets")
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

    :param model: AED model or CTC model with the method ``encode_and_get_ctc_log_probs``
    :param audio: audio of the utterances
    :param in_spatial_dim: time dimension of the audio
    :param aux_ctc_layer: number of the encoder layer whose auxiliary CTC head is used, counted from 1. If None, a CTC
        model uses the CTC head on its last encoder layer, and an AED model uses its last auxiliary CTC head.
    :return: the log probabilities of the output labels and the blank on every frame, and the dimension of the frames.
        The blank is the last label.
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
    Forward step of the jobs of :func:`ctc_align_dataset`. The default output is the CTC alignment of every utterance.

    :param model: trained model with a CTC head
    :param extern_data: audio and output labels of the utterances in the batch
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


# the result is one HDF if merge_shards is True and a list of HDFs if it is False
@overload
def ctc_align_dataset(
    dataset: DatasetConfig,
    model: ModelWithCheckpoint,
    *,
    aux_ctc_layer: Optional[int] = ...,
    ctc_log_probs_def: Callable[..., Tuple[Tensor, Dim]] = ...,
    num_shards: int = ...,
    merge_shards: Literal[True] = ...,
    config: Optional[Dict[str, Any]] = ...,
    alias: Optional[str] = ...,
) -> tk.Path:
    ...


@overload
def ctc_align_dataset(
    dataset: DatasetConfig,
    model: ModelWithCheckpoint,
    *,
    aux_ctc_layer: Optional[int] = ...,
    ctc_log_probs_def: Callable[..., Tuple[Tensor, Dim]] = ...,
    num_shards: int = ...,
    merge_shards: Literal[False],
    config: Optional[Dict[str, Any]] = ...,
    alias: Optional[str] = ...,
) -> List[tk.Path]:
    ...


def ctc_align_dataset(
    dataset: DatasetConfig,
    model: ModelWithCheckpoint,
    *,
    aux_ctc_layer: Optional[int] = None,
    ctc_log_probs_def: Callable[..., Tuple[Tensor, Dim]] = model_ctc_log_probs,
    num_shards: int = 1,
    merge_shards: bool = True,
    config: Optional[Dict[str, Any]] = None,
    alias: Optional[str] = None,
) -> Union[tk.Path, List[tk.Path]]:
    """
    Aligns the main dataset with a CTC head of a trained model and writes the CTC alignment of every utterance.

    :param dataset: dataset that returns the audio of each utterance as its default input, and the output labels of the
        transcript without an EOS label as its default target. For a training dataset, pass the result of its
        ``copy_train_as_static()``.
    :param model: trained model with its checkpoint. Its vocabulary is the one of the output labels in the dataset.
    :param aux_ctc_layer: number of the encoder layer whose auxiliary CTC head is used, counted from 1. If None, a CTC
        model uses the CTC head on its last encoder layer, and an AED model uses its last auxiliary CTC head.
    :param ctc_log_probs_def: function that computes the log probabilities of the CTC head, with the arguments and the
        return values of :func:`model_ctc_log_probs`. The default works for AED models and CTC models.
    :param num_shards: number of forward jobs. Each job aligns its share of the utterances and writes one HDF.
    :param merge_shards: whether one more job writes the HDFs of all forward jobs into a single HDF. If False, the
        function returns the HDFs of the forward jobs.
    :param config: further RETURNN options of the forward jobs, for example the behavior version of the training run.
        The call fails if the model definition sets one of them to another value.
    :param alias: prefix for the names of the sisyphus aliases and outputs. If None, none are registered.
    :return: one HDF with the output label or the blank on every frame. If ``merge_shards`` is False, the result is a
        list with the HDF of every forward job. The id of the blank is the number of output labels. Both forms are the
        input of :class:`i6_experiments.users.sheremeta.datasets.postprocessors.ctc.CtcAlignmentPostprocessorV1`.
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
    if not merge_shards:
        if alias:
            for index, alignment in enumerate(alignments):
                tk.register_output(f"{alias}/shard_{index:04d}_of_{num_shards:04d}.hdf", alignment)

        return alignments

    # a single forward job needs no merge job
    merged = alignments[0]
    if num_shards > 1:
        merge = MergeHdfShardsJob(alignments)
        if alias:
            merge.add_alias(f"{alias}/merge")
        merged = merge.out_hdf
    if alias:
        tk.register_output(f"{alias}/ctc_alignments.hdf", merged)

    return merged
