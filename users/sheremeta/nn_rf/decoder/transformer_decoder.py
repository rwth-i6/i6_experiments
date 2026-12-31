import copy
import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Protocol, Sequence, Tuple, Union, cast

import returnn.frontend as rf
from returnn.frontend.decoder.transformer import FeedForward, TransformerDecoder, TransformerDecoderLayer
from returnn.tensor import Dim as ReturnnDim
from returnn.tensor import Tensor as ReturnnTensor
from returnn.tensor import single_step_dim

from i6_experiments.users.sheremeta.embeddings import sinusoidal_embedding
from i6_experiments.users.sheremeta.nn_rf.decoder import ada_rms_norm, step_cache
from i6_experiments.users.sheremeta.nn_rf.decoder.cached_self_attention import CachedCausalSelfAttention
from i6_experiments.users.sheremeta.nn_rf.decoder.causal_decoder import CausalDecoderV1
from i6_experiments.users.sheremeta.nn_rf.decoder.chunked_cross_attention import ChunkCrossAttention

# the values that the options for the modules of the decoder take
# a dict is a build dict (see rf.build_dict)
_ClassOrBuildDict = Union[type, Dict[str, Any]]
_Norm = Union[type, Dict[str, Any], rf.Module, Callable[[ReturnnTensor], ReturnnTensor]]
_PosEnc = Union[None, Callable[..., ReturnnTensor], Dict[str, Any], rf.Module]


class DelayEmbedding(Protocol):
    """A delay embedding as the decoder calls it."""

    out_dim: ReturnnDim

    def __call__(self, delay_frames: ReturnnTensor) -> ReturnnTensor:
        """
        :param delay_frames: the alignment delay in frames
        :return: the delay embedding [..., out_dim]
        """
        ...


class SinusoidalDelayEmbedding(rf.Module):
    """The sinusoidal embedding of the alignment delay in frames. It has no parameters."""

    def __init__(self, out_dim: ReturnnDim):
        """
        :param out_dim: the dim of the delay embedding. Its size must be even.
        """
        super().__init__()
        self.out_dim = out_dim

    def __call__(self, delay_frames: ReturnnTensor) -> ReturnnTensor:
        """
        :param delay_frames: the alignment delay in frames
        :return: the delay embedding [..., out_dim]
        """
        return sinusoidal_embedding(delay_frames, feat_dim=self.out_dim)


class DecoderLayer(TransformerDecoderLayer):
    """
    The layer of :class:`TransformerDecoderV1`. Its cross-attention may attend under a chunk mask (see
    :class:`ChunkCrossAttention`). An optional adaptive RMS normalization scales the input of its feed-forward network.
    """

    def __init__(
        self,
        encoder_dim: Optional[ReturnnDim],
        out_dim: ReturnnDim,
        *,
        cross_att: Optional[_ClassOrBuildDict] = None,
        ada_rms_norm_dim: Optional[int] = None,
        cond_dim: Optional[ReturnnDim] = None,
        ff_output_dropout: bool = True,
        **kwargs: Any,
    ):
        """
        :param encoder_dim: the encoder dimension. It is None without cross-attention.
        :param out_dim: the decoder dimension
        :param cross_att: the cross-attention as a class or a build dict. With None it is RETURNN's cross-attention.
        :param ada_rms_norm_dim: the hidden dimension of the network of the adaptive RMS normalization. With None the
            layer has no adaptive RMS normalization.
        :param cond_dim: the dim of the conditioning vector that this network reads. It is given exactly with
            ``ada_rms_norm_dim``.
        :param ff_output_dropout: whether dropout is applied to the output of the feed-forward network
        :param kwargs: the other options of :class:`TransformerDecoderLayer`
        """
        # RETURNN's layer takes the cross-attention as a build dict
        cross_att_dict = rf.build_dict(cross_att) if isinstance(cross_att, type) else cross_att
        super().__init__(encoder_dim, out_dim, cross_att=cross_att_dict, **kwargs)

        self.ff_output_dropout = ff_output_dropout

        self.ada_rms_norm: Optional[ada_rms_norm.AdaRmsNorm] = None
        if ada_rms_norm_dim is not None:
            assert cond_dim is not None, "the adaptive RMS normalization needs cond_dim"

            hidden_dim = ReturnnDim(ada_rms_norm_dim, name="ada_rms_norm_hidden")
            self.ada_rms_norm = ada_rms_norm.AdaRmsNorm(cond_dim, out_dim, hidden_dim=hidden_dim)
        else:
            assert cond_dim is None, "cond_dim needs ada_rms_norm_dim"

    def __call__(
        self, x: ReturnnTensor, *, spatial_dim: ReturnnDim, state: rf.State, encoder: Optional[rf.State] = None
    ) -> Tuple[ReturnnTensor, rf.State]:
        """
        Runs the self-attention, the cross-attention and the feed-forward network with a residual connection each.

        :param x: the input of the layer
        :param spatial_dim: the dim of the positions. It is ``single_step_dim`` in a step of a search.
        :param state: the state of the self-attention
        :param encoder: the inputs of the layer besides x. ``cross_att`` holds the keys and values of the encoder
            frames. Under a chunk mask it also holds the chunk of every position as ``chunk_idx`` and the chunk of every
            frame as ``frame_chunk_idx``. ``cond`` is the conditioning vector of the adaptive RMS normalization. In a
            search ``rows_dim`` is the batch dim of x and ``hyp_dims`` are the dims that were merged into it (see
            :meth:`TransformerDecoderV1.initial_state`).
        :return: the output of the layer and the new state
        """
        new_state = rf.State()
        dropout_axis = self.dropout_broadcast and self.out_dim

        # the modules of the plain layer with their call types
        self_att = cast(rf.CausalSelfAttention, self.self_att)
        self_att_norm = cast(Callable[[ReturnnTensor], ReturnnTensor], self.self_att_layer_norm)
        ff_norm = cast(Callable[[ReturnnTensor], ReturnnTensor], self.ff_layer_norm)
        ff = cast(Callable[[ReturnnTensor], ReturnnTensor], self.ff)

        # self-attention
        x_sa, new_state.self_att = self_att(self_att_norm(x), axis=spatial_dim, state=state.self_att)
        x = rf.dropout(x_sa, self.dropout, axis=dropout_axis) + x

        # cross-attention
        if self.cross_att is not None:
            assert encoder is not None, "the cross-attention needs the encoder frames in the encoder input"

            cross_att_norm = cast(Callable[[ReturnnTensor], ReturnnTensor], self.cross_att_layer_norm)

            # the encoder frames are the same for all hypotheses of an utterance
            query = cross_att_norm(x)
            if "hyp_dims" in encoder:
                query = rf.split_dims(query, axis=encoder.rows_dim, dims=encoder.hyp_dims)

            x_ca = self.cross_att(query, encoder.cross_att)

            if "hyp_dims" in encoder:
                x_ca, _ = rf.merge_dims(x_ca, dims=encoder.hyp_dims, out_dim=encoder.rows_dim)

            x = rf.dropout(x_ca, self.dropout, axis=dropout_axis) + x

        # feed-forward network on the normalized input that the adaptive RMS normalization scales
        ff_in = ff_norm(x)
        if self.ada_rms_norm is not None:
            assert encoder is not None, "the adaptive RMS normalization needs the conditioning vector"

            ff_in = self.ada_rms_norm(ff_in, encoder.cond)

        x_ff = ff(ff_in)
        if self.ff_output_dropout:
            x_ff = rf.dropout(x_ff, self.dropout, axis=dropout_axis)
        x = x_ff + x

        return x, new_state


@dataclass
class EncoderFrames:
    """
    The encoder frames as the keys and values of the cross-attention of every layer.

    :param layers: for every layer the keys and values that its cross-attention computed from the encoder frames (see
        :meth:`rf.CrossAttention.transform_encoder`)
    :param spatial_dim: the dim of the frames
    :param frame_chunk_idx: the chunk of every frame [batch, frames] or [frames]. It is None without a chunk mask.
    """

    layers: rf.State
    spatial_dim: ReturnnDim
    frame_chunk_idx: Optional[ReturnnTensor] = None

    def tensors(self) -> List[ReturnnTensor]:
        """
        Lists the tensors that the cross-attention reads from these encoder frames. The frames must be padded.

        :return: the keys and values of every layer, the number of frames of every utterance, the mask of the frames
            before the padding and the chunk of every frame if it is given
        """
        found: List[ReturnnTensor] = []
        for layer in self.layers.values():
            found += [layer.cross_att.k, layer.cross_att.v]

        # the attention takes the lengths and the mask from the frame dim
        # the dim keeps one of each per device
        device = found[0].device
        found.append(self.spatial_dim.get_size_tensor(device=device))
        if self.spatial_dim.need_masking():
            found.append(self.spatial_dim.get_mask(device=device))
        if self.frame_chunk_idx is not None:
            found.append(self.frame_chunk_idx)

        return found


class TransformerDecoderV1(CausalDecoderV1):
    """
    A causal Transformer decoder built on RETURNN's TransformerDecoder with every architectural choice as an option.
    """

    def __init__(
        self,
        *,
        model_dim: int,
        target_dim: Union[int, ReturnnDim],
        num_layers: int,
        num_heads: int,
        dropout: float,
        ff_dim: Optional[int] = None,
        out_dim: Optional[int] = None,
        logits_with_bias: bool = False,
        dec_aux_layers: Sequence[int] = (),
        norm: _Norm = rf.LayerNorm,
        ff: _ClassOrBuildDict = FeedForward,
        ff_output_dropout: bool = True,
        self_att: _ClassOrBuildDict = CachedCausalSelfAttention,
        pos_enc: _PosEnc = rf.sinusoidal_positional_encoding,
        att_dropout: Optional[float] = None,
        input_dropout: Optional[float] = None,
        input_embedding_scale: float = 1.0,
        with_label_embedding: bool = True,
        share_embedding: bool = False,
        encoder_dim: Union[None, int, ReturnnDim] = None,
        cross_att: Optional[_ClassOrBuildDict] = None,
        ada_rms_norm_dim: Optional[int] = None,
        delay_embedding: Union[type, Dict[str, Any], DelayEmbedding] = SinusoidalDelayEmbedding,
    ):
        """
        Builds the embedding matrix and RETURNN's TransformerDecoder.

        :param model_dim: the decoder dimension
        :param target_dim: the dim of the labels of the embedding matrix or the number of these labels. The logits have
            this dim if ``out_dim`` is not given.
        :param num_layers: the number of layers
        :param num_heads: the number of attention heads per layer
        :param dropout: the dropout rate on the decoder input, in the layers and on the attention weights
        :param ff_dim: the hidden dimension of the feed-forward network. With None it is the default of the class of
            the feed-forward network.
        :param out_dim: the size of the logits. With None the logits have ``target_dim``.
        :param logits_with_bias: whether the output projections of the final decoder head and of the auxiliary decoder
            heads have a bias. The bias starts at zero.
        :param dec_aux_layers: the layers that get an auxiliary decoder head. The first layer has the number 1.
        :param norm: the normalization as a class, a module, a function or a build dict. The default is the one of
            RETURNN's decoder.
        :param ff: the feed-forward network as a class or a build dict, for example :class:`FeedForwardGated`. The
            default is the one of RETURNN's decoder.
        :param ff_output_dropout: whether dropout is applied to the output of the feed-forward network
        :param self_att: the causal self-attention as a class or a build dict, for example
            :class:`CachedRotaryPosCausalSelfAttention`. A search needs a subclass of
            :class:`CachedCausalSelfAttention`. The default is RETURNN's self-attention with the step cache.
        :param pos_enc: the position encoding of the decoder input as a function, a module or a build dict. With None
            the decoder input gets no position encoding. The default is the one of RETURNN's decoder.
        :param att_dropout: the dropout rate on the attention weights. With None it is ``dropout``.
        :param input_dropout: the dropout rate on the decoder input. With None it is ``dropout``.
        :param input_embedding_scale: the factor on the decoder input before the position encoding is added
        :param with_label_embedding: whether the decoder has an embedding matrix. It is False for a decoder whose
            decoder input holds no labels.
        :param share_embedding: whether the embedding matrix is the weight of the output projection
        :param encoder_dim: the encoder dimension as a dim or as a number. With None the decoder has no cross-attention.
        :param cross_att: the cross-attention as a class or a build dict, for example :class:`ChunkCrossAttention` for a
            chunk mask. With None it is RETURNN's cross-attention. It needs ``encoder_dim``.
        :param ada_rms_norm_dim: the hidden dimension of the network of the adaptive RMS normalization in every layer.
            With None the decoder has no delay conditioning.
        :param delay_embedding: the delay embedding that is the conditioning vector of the adaptive RMS normalization.
            A class or a build dict is built with the decoder dimension as ``out_dim`` unless the build dict names its
            own. A module is used as it is. The decoder builds it only with ``ada_rms_norm_dim``.
        """
        assert not share_embedding or with_label_embedding, "a shared embedding matrix needs with_label_embedding"
        assert not share_embedding or out_dim is None, "a shared embedding matrix takes no out_dim"
        assert cross_att is None or encoder_dim is not None, "the cross-attention needs encoder_dim"
        for layer_idx in dec_aux_layers:
            assert 1 <= layer_idx <= num_layers, (layer_idx, num_layers)

        # a shared embedding matrix is the input embedding of the backbone
        super().__init__(
            model_dim=model_dim,
            target_dim=target_dim,
            dec_aux_layers=dec_aux_layers,
            dim_name="backbone_dim",
            out_dim=out_dim,
            with_label_embedding=with_label_embedding and not share_embedding,
        )

        self._num_layers = num_layers
        self._ada_rms_norm_dim = ada_rms_norm_dim
        self._share_embedding = share_embedding

        self.delay_embedding: Optional[DelayEmbedding] = None
        if ada_rms_norm_dim is not None:
            if isinstance(delay_embedding, type):
                self.delay_embedding = delay_embedding(out_dim=self._model_dim)
            elif isinstance(delay_embedding, dict):
                built = rf.build_from_dict({"out_dim": self._model_dim, **delay_embedding})
                self.delay_embedding = cast(DelayEmbedding, built)
            else:
                self.delay_embedding = delay_embedding

        self._encoder_dim = None if encoder_dim is None else self._dim(encoder_dim, name="encoder_dim")

        self.backbone = self._build_backbone(
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            ff_dim=ff_dim,
            logits_with_bias=logits_with_bias,
            dec_aux_layers=dec_aux_layers,
            norm=norm,
            ff=ff,
            ff_output_dropout=ff_output_dropout,
            self_att=self_att,
            pos_enc=pos_enc,
            att_dropout=att_dropout,
            input_dropout=input_dropout,
            input_embedding_scale=input_embedding_scale,
            cross_att=cross_att,
        )

        # the chunk mask of the cross-attention with its chunk size
        layer_cross_att = cast(DecoderLayer, self.backbone.layers[0]).cross_att
        self._chunk_mask = isinstance(layer_cross_att, ChunkCrossAttention)
        self._chunk_size = cast(ChunkCrossAttention, layer_cross_att).chunk_size if self._chunk_mask else None

        self._attention_window: Optional[int] = None
        self._attention_sink = 0

    def _build_backbone(
        self,
        *,
        num_layers: int,
        num_heads: int,
        dropout: float,
        ff_dim: Optional[int],
        logits_with_bias: bool,
        dec_aux_layers: Sequence[int],
        norm: _Norm,
        ff: _ClassOrBuildDict,
        ff_output_dropout: bool,
        self_att: _ClassOrBuildDict,
        pos_enc: _PosEnc,
        att_dropout: Optional[float],
        input_dropout: Optional[float],
        input_embedding_scale: float,
        cross_att: Optional[_ClassOrBuildDict],
    ) -> TransformerDecoder:
        """
        Builds RETURNN's TransformerDecoder from the options of the constructor.

        :return: the backbone with the auxiliary decoder heads
        """
        extra: Dict[str, Any] = {}
        if ff_dim is not None:
            extra["ff_dim"] = ReturnnDim(ff_dim, name="backbone_ff_dim")

        # the options of every layer that RETURNN's decoder does not give it
        layer_opts: Dict[str, Any] = {
            "self_att": self_att,
            "self_att_opts": {"att_dropout_broadcast": False},
            "cross_att": cross_att,
            "ada_rms_norm_dim": self._ada_rms_norm_dim,
            "cond_dim": None if self.delay_embedding is None else self.delay_embedding.out_dim,
            "ff_output_dropout": ff_output_dropout,
        }

        backbone = TransformerDecoder(
            encoder_dim=self._encoder_dim,
            vocab_dim=self._out_dim,
            model_dim=self._model_dim,
            num_layers=num_layers,
            num_heads=num_heads,
            dropout=dropout,
            att_dropout=dropout if att_dropout is None else att_dropout,
            norm=norm,
            ff=ff,
            pos_enc=pos_enc,
            layer=DecoderLayer,
            layer_opts=layer_opts,
            input_embedding=self._share_embedding,
            share_embedding=self._share_embedding,
            input_embedding_scale=input_embedding_scale,
            input_dropout=dropout if input_dropout is None else input_dropout,
            logits_with_bias=logits_with_bias and not self._share_embedding,
            **extra,
        )

        # the bias of an output projection that shares its weight with the embedding matrix starts at zero
        if logits_with_bias and self._share_embedding:
            backbone.logits.bias = rf.Parameter((backbone.logits.out_dim,))
            backbone.logits.bias.initial = 0.0
            backbone.logits.with_bias = True

        # an auxiliary decoder head is built like the final decoder head and starts with values of its own
        for layer_idx in dec_aux_layers:
            setattr(backbone, f"dec_aux_final_layer_norm_{layer_idx}", copy.deepcopy(backbone.final_layer_norm))
            setattr(backbone, f"dec_aux_logits_{layer_idx}", copy.deepcopy(backbone.logits))

        return backbone

    @property
    def ada_rms_norm_dim(self) -> Optional[int]:
        """
        :return: the hidden dimension of the network of the adaptive RMS normalization. It is None for a decoder without
            delay conditioning.
        """
        return self._ada_rms_norm_dim

    @property
    def chunk_size(self) -> Optional[int]:
        """
        :return: the number of encoder frames per chunk. If the chunks vary in size it is the largest number of frames
            in a chunk. It is None without a chunk mask or without a limit.
        """
        return self._chunk_size

    def _final_norm(self, hidden: ReturnnTensor) -> ReturnnTensor:
        """
        :param hidden: the output of the last layer [..., decoder dimension]
        :return: this output after the final normalization
        """
        return cast(Callable[[ReturnnTensor], ReturnnTensor], self.backbone.final_layer_norm)(hidden)

    def _embedding_matrix(self) -> ReturnnTensor:
        """
        :return: the embedding matrix [labels, decoder dimension]. If it is shared with the output projection it is the
            input embedding of the backbone.
        """
        if not self._share_embedding:
            return super()._embedding_matrix()

        input_embedding = self.backbone.input_embedding
        assert input_embedding is not None

        return input_embedding.weight

    def set_attention_window(self, window: Optional[int], sink: int = 0) -> None:
        """
        Limits the history that the self-attention reads in the steps of a search. The limit holds for the decoder
        states that are built afterwards.

        :param window: the number of last positions that the self-attention reads in a step. With None it reads the
            whole history.
        :param sink: the number of first positions that the self-attention reads in addition to the window
        """
        assert window is None or window > 0, window
        assert sink >= 0, sink

        self._attention_window = window
        self._attention_sink = sink

    def frames(
        self, enc: ReturnnTensor, *, enc_spatial_dim: ReturnnDim, frame_chunk_idx: Optional[ReturnnTensor] = None
    ) -> EncoderFrames:
        """
        Computes the keys and values of the cross-attention of every layer from the encoder frames.

        :param enc: the encoder frames [batch, frames, encoder dimension]. Their feature dim is replaced by the dim of
            the encoder dimension that the layers were built with.
        :param enc_spatial_dim: the dim of the frames
        :param frame_chunk_idx: the chunk of every frame [batch, frames] if the chunks vary in size. With None every
            chunk has ``chunk_size`` frames.
        :return: the encoder frames as the layers read them
        """
        assert self._encoder_dim is not None, "the decoder has no cross-attention"
        assert frame_chunk_idx is None or self._chunk_mask, "the chunk of every frame needs a chunk mask"

        if self._encoder_dim not in enc.dims:
            in_dim = enc.feature_dim if enc.feature_dim is not None else enc.dims[-1]
            enc, _ = rf.replace_dim(enc, in_dim=in_dim, out_dim=self._encoder_dim)

        # chunks of one size give the chunk of every frame by the chunk size
        if self._chunk_mask and frame_chunk_idx is None:
            assert self._chunk_size is not None, "chunks of one size need the chunk size"

            frame_chunk_idx = rf.range_over_dim(enc_spatial_dim, device=enc.device) // self._chunk_size

        layers = self.backbone.transform_encoder(enc, axis=enc_spatial_dim)

        return EncoderFrames(layers=layers, spatial_dim=enc_spatial_dim, frame_chunk_idx=frame_chunk_idx)

    @staticmethod
    def _chunks(frames: EncoderFrames, chunk_idx: ReturnnTensor) -> Tuple[ReturnnTensor, ReturnnTensor]:
        """
        :param frames: the encoder frames of a decoder with a chunk mask
        :param chunk_idx: the chunk of every position. It may lie after the last chunk of its utterance.
        :return: the chunk of every position limited to the last chunk of its utterance and the chunk of every frame
        """
        assert frames.frame_chunk_idx is not None, "a chunk mask needs the chunk of every frame"

        # the last chunk of an utterance is the chunk of its last frame
        key = rf.cast(frames.frame_chunk_idx, chunk_idx.dtype)
        last_frame = rf.last_frame_position_of_dim(frames.spatial_dim, device=chunk_idx.device)
        last_chunk = rf.gather(key, indices=last_frame, axis=frames.spatial_dim)

        return rf.clip_by_value(chunk_idx, clip_value_max=last_chunk), key

    def _cond(self, delay_frames: Optional[ReturnnTensor]) -> Optional[ReturnnTensor]:
        """
        :param delay_frames: the alignment delay of every utterance in frames or one delay for all. It is given exactly
            for a decoder with delay conditioning.
        :return: the delay embedding as the conditioning vector of the adaptive RMS normalization. It is None for a
            decoder without delay conditioning.
        """
        if self.delay_embedding is None:
            assert delay_frames is None, "the decoder has no delay conditioning"

            return None

        assert delay_frames is not None, "the delay conditioning needs the alignment delay"

        return self.delay_embedding(delay_frames)

    def _layer_inputs(
        self,
        *,
        cond: Optional[ReturnnTensor] = None,
        frames: Optional[EncoderFrames] = None,
        chunk_idx: Optional[ReturnnTensor] = None,
        rows_dim: Optional[ReturnnDim] = None,
        hyp_dims: Optional[Sequence[ReturnnDim]] = None,
    ) -> Optional[rf.State]:
        """
        :param cond: the conditioning vector of the adaptive RMS normalization. It is given exactly for a decoder with
            delay conditioning.
        :param frames: the encoder frames. They are given exactly for a decoder with cross-attention.
        :param chunk_idx: the chunk of every position. It is given exactly for a decoder with a chunk mask.
        :param rows_dim: the batch dim of the decoder input in a search. With None the decoder input has the batch dim
            of the encoder frames.
        :param hyp_dims: the dims of the hypotheses that were merged into ``rows_dim``
        :return: the inputs of every layer besides the decoder input. It is None for a decoder that needs none.
        """
        assert (frames is None) == (self._encoder_dim is None), "encoder frames are given exactly with cross-attention"
        assert (chunk_idx is not None) == self._chunk_mask, "the chunks are given exactly with a chunk mask"
        assert (cond is None) == (self.delay_embedding is None), "cond is given exactly with delay conditioning"

        if frames is None and cond is None:
            return None

        # the cross-attention under a chunk mask also gets the chunk of every position and of every frame
        chunks: Dict[str, ReturnnTensor] = {}
        if self._chunk_mask:
            assert frames is not None and chunk_idx is not None

            chunks["chunk_idx"], chunks["frame_chunk_idx"] = self._chunks(frames, chunk_idx)

        layers = {}
        for name in step_cache.layer_names(self.backbone):
            inputs = rf.State()
            if frames is not None:
                inputs.cross_att = rf.State({**frames.layers[name].cross_att, **chunks})

                if hyp_dims is not None:
                    inputs.rows_dim, inputs.hyp_dims = rows_dim, list(hyp_dims)

            if cond is not None:
                inputs.cond = cond
            layers[name] = inputs

        return rf.State(layers)

    def _layers(
        self,
        decoder_input: ReturnnTensor,
        *,
        spatial_dim: ReturnnDim,
        state: rf.State,
        encoder: Optional[rf.State] = None,
        collected_outputs: Optional[Dict[str, ReturnnTensor]] = None,
    ) -> Tuple[ReturnnTensor, rf.State]:
        """
        Runs the steps of RETURNN's TransformerDecoder that follow its input embedding and then every layer.

        :param decoder_input: the decoder input [..., decoder dimension]
        :param spatial_dim: the dim of the positions. It is ``single_step_dim`` for one step.
        :param state: the state of the backbone
        :param encoder: the inputs of every layer besides the decoder input
        :param collected_outputs: a dict that gets the output of every layer if it is given
        :return: the output of the last layer before the final normalization and the new state
        """
        backbone = self.backbone
        new_state = rf.State()

        decoded = decoder_input
        if backbone.input_embedding_scale != 1:
            decoded = decoded * backbone.input_embedding_scale

        if backbone.pos_enc is not None:
            pos_enc = cast(Callable[..., ReturnnTensor], backbone.pos_enc)
            decoded = decoded + pos_enc(spatial_dim=spatial_dim, offset=state.pos)

        decoded = rf.dropout(decoded, backbone.input_dropout)

        # the sizes are read on the device of the decoder input
        new_state.pos = state.pos + (
            1 if spatial_dim == single_step_dim else spatial_dim.get_size_tensor(device=decoder_input.device)
        )

        for name, layer in backbone.layers.items():
            decoded, new_state[name] = layer(
                decoded, spatial_dim=spatial_dim, state=state[name], encoder=encoder[name] if encoder else None
            )

            if collected_outputs is not None:
                collected_outputs[name] = decoded

        return decoded, new_state

    def _call(
        self,
        decoder_input: ReturnnTensor,
        *,
        spatial_dim: ReturnnDim,
        state: rf.State,
        encoder: Optional[rf.State] = None,
        collected_outputs: Optional[Dict[str, ReturnnTensor]] = None,
        output_only_last_frame: bool = False,
    ) -> Tuple[ReturnnTensor, rf.State]:
        """
        Runs the call of RETURNN's TransformerDecoder without its input embedding.

        :param decoder_input: the decoder input [..., decoder dimension]
        :param spatial_dim: the dim of the positions. It is ``single_step_dim`` for one step.
        :param state: the state of the backbone
        :param encoder: the inputs of every layer besides the decoder input
        :param collected_outputs: a dict that gets the output of every layer if it is given
        :param output_only_last_frame: whether the logits are computed only at the last position of every utterance
        :return: the logits and the new state
        """
        backbone = self.backbone
        decoded, new_state = self._layers(
            decoder_input, spatial_dim=spatial_dim, state=state, encoder=encoder, collected_outputs=collected_outputs
        )

        if output_only_last_frame and spatial_dim != single_step_dim:
            decoded = rf.gather(decoded, axis=spatial_dim, indices=rf.last_frame_position_of_dim(spatial_dim))

        return backbone.logits(self._final_norm(decoded)), new_state

    def __call__(
        self,
        decoder_input: ReturnnTensor,
        *,
        spatial_dim: ReturnnDim,
        with_hidden: bool = False,
        with_aux: bool = False,
        delay_frames: Optional[ReturnnTensor] = None,
        frames: Optional[EncoderFrames] = None,
        chunk_idx: Optional[ReturnnTensor] = None,
    ) -> Tuple[ReturnnTensor, Optional[ReturnnTensor], Dict[int, Tuple[ReturnnTensor, ReturnnTensor]]]:
        """
        Runs the backbone over the whole decoder input of every utterance.

        :param decoder_input: the decoder input [batch, positions, decoder dimension]
        :param spatial_dim: the dim of the positions
        :param with_hidden: whether the output of the last layer after the final normalization is returned too
        :param with_aux: whether the auxiliary decoder heads are computed too
        :param delay_frames: the alignment delay of every utterance [batch] in frames or one delay for all []. It is
            given exactly for a decoder with delay conditioning.
        :param frames: the encoder frames from :meth:`frames`. They are given exactly for a decoder with
            cross-attention.
        :param chunk_idx: the chunk of every position [batch, positions]. It is given exactly for a decoder with a chunk
            mask.
        :return: the logits, the output of the last layer after the final normalization or None and for every auxiliary
            decoder head its logits and the output of its layer after its normalization
        """
        backbone = self.backbone
        batch_dims = decoder_input.remaining_dims((spatial_dim, self._model_dim))
        collected: Optional[Dict[str, ReturnnTensor]] = {} if (with_hidden or with_aux) else None

        logits, _ = self._call(
            decoder_input,
            spatial_dim=spatial_dim,
            encoder=self._layer_inputs(cond=self._cond(delay_frames), frames=frames, chunk_idx=chunk_idx),
            state=backbone.default_initial_state(batch_dims=batch_dims),
            collected_outputs=collected,
        )

        hidden = None
        if with_hidden:
            assert collected is not None

            hidden = self._final_norm(collected[str(self._num_layers - 1)])

        aux = {}
        if with_aux:
            assert collected is not None

            for layer_idx in self.dec_aux_layers:
                norm = getattr(backbone, f"dec_aux_final_layer_norm_{layer_idx}")
                head = getattr(backbone, f"dec_aux_logits_{layer_idx}")
                aux_hidden = norm(collected[str(layer_idx - 1)])
                aux[layer_idx] = (head(aux_hidden), aux_hidden)

        return logits, hidden, aux

    def default_initial_state(self, *, batch_dims: Sequence[ReturnnDim]) -> rf.State:
        """
        Builds the decoder state of RETURNN's TransformerDecoder before the first position.

        :param batch_dims: the batch dims of the decoder input
        :return: the decoder state that :meth:`call_with_state` takes and returns
        """
        return self.backbone.default_initial_state(batch_dims=batch_dims)

    def call_with_state(
        self, decoder_input: ReturnnTensor, *, spatial_dim: ReturnnDim, state: rf.State
    ) -> Tuple[ReturnnTensor, rf.State]:
        """
        Runs the backbone over the decoder input from a decoder state. A decoder with cross-attention or with delay
        conditioning refuses the call.

        :param decoder_input: the decoder input [..., decoder dimension]
        :param spatial_dim: the dim of the positions. It is ``single_step_dim`` for one step.
        :param state: the decoder state from :meth:`default_initial_state` or from an earlier call
        :return: the logits and the new decoder state
        """
        return self._call(decoder_input, spatial_dim=spatial_dim, state=state, encoder=self._layer_inputs())

    def hidden(
        self,
        decoder_input: ReturnnTensor,
        *,
        spatial_dim: ReturnnDim,
        with_aux: bool = False,
        delay_frames: Optional[ReturnnTensor] = None,
        frames: Optional[EncoderFrames] = None,
        chunk_idx: Optional[ReturnnTensor] = None,
    ) -> Tuple[ReturnnTensor, Dict[int, ReturnnTensor]]:
        """
        Runs the layers over the whole decoder input without the final normalization and the output projection. A
        caller can then select positions before it computes their logits (see :meth:`logits`).

        :param decoder_input: the decoder input [batch, positions, decoder dimension]
        :param spatial_dim: the dim of the positions
        :param with_aux: whether the layer outputs that the auxiliary decoder heads read are returned too
        :param delay_frames: the alignment delay of every utterance [batch] in frames or one delay for all []. It is
            given exactly for a decoder with delay conditioning.
        :param frames: the encoder frames from :meth:`frames`. They are given exactly for a decoder with
            cross-attention.
        :param chunk_idx: the chunk of every position [batch, positions]. It is given exactly for a decoder with a chunk
            mask.
        :return: the output of the last layer before the final normalization and for every auxiliary decoder head the
            output of its layer
        """
        backbone = self.backbone
        batch_dims = decoder_input.remaining_dims((spatial_dim, self._model_dim))
        collected: Dict[str, ReturnnTensor] = {}

        hidden, _ = self._layers(
            decoder_input,
            spatial_dim=spatial_dim,
            state=backbone.default_initial_state(batch_dims=batch_dims),
            encoder=self._layer_inputs(cond=self._cond(delay_frames), frames=frames, chunk_idx=chunk_idx),
            collected_outputs=collected,
        )

        aux_hidden = {layer_idx: collected[str(layer_idx - 1)] for layer_idx in self.dec_aux_layers} if with_aux else {}

        return hidden, aux_hidden

    def logits(self, hidden: ReturnnTensor) -> ReturnnTensor:
        """
        Applies the final decoder head.

        :param hidden: the output of the last layer before the final normalization [..., decoder dimension]
        :return: the logits [..., out dim]
        """
        backbone = self.backbone

        return backbone.logits(self._final_norm(hidden))

    def aux_logits(self, layer_idx: int, hidden: ReturnnTensor) -> ReturnnTensor:
        """
        Applies an auxiliary decoder head.

        :param layer_idx: the layer of the auxiliary decoder head. The first layer has the number 1.
        :param hidden: the output of this layer [..., decoder dimension]
        :return: the logits of the auxiliary decoder head [..., out dim]
        """
        backbone = self.backbone
        norm = getattr(backbone, f"dec_aux_final_layer_norm_{layer_idx}")
        head = getattr(backbone, f"dec_aux_logits_{layer_idx}")

        return head(norm(hidden))

    @staticmethod
    def _carried(new_state: Dict[str, Any], state: Dict[str, Any]) -> Dict[str, Any]:
        """
        :param new_state: the state of the step cache after a step or a reorder
        :param state: the decoder state that it was made from
        :return: the new state with the encoder frames and the conditioning vector of the old one. Both are the same for
            all hypotheses of an utterance. A reorder within the beams therefore does not change them.
        """
        for key in ("frames", "cond"):
            if key in state:
                new_state[key] = state[key]

        return new_state

    def _check_step_cache(self) -> None:
        """
        Fails if a layer has a self-attention that cannot step over the step cache of a search.
        """
        for _name, layer in self.backbone.layers.items():
            att_class = type(layer.self_att).__name__
            assert isinstance(layer.self_att, CachedCausalSelfAttention), f"{att_class} has no step cache for a search"

    def initial_state(
        self,
        *,
        hyp_dims: Sequence[ReturnnDim],
        capacity: Optional[int] = None,
        enc: Optional[ReturnnTensor] = None,
        enc_spatial_dim: Optional[ReturnnDim] = None,
        frame_chunk_idx: Optional[ReturnnTensor] = None,
        delay_frames: Optional[ReturnnTensor] = None,
        fixed: bool = False,
        apart: bool = False,
    ) -> Dict[str, Any]:
        """
        Builds the empty step cache of a search. Its rows are the hypotheses flattened in the order of their dims.

        :param hyp_dims: the dims of the hypotheses with the utterances first and the beam last
        :param capacity: the largest number of steps of the search. With None the step cache grows when it is full.
        :param enc: the encoder frames [utterance dims..., frames, encoder dimension]. They are given exactly for a
            decoder with cross-attention.
        :param enc_spatial_dim: the dim of the frames
        :param frame_chunk_idx: the chunk of every frame [utterance dims..., frames] if the chunks vary in size. With
            None every chunk has ``chunk_size`` frames.
        :param delay_frames: the alignment delay of every utterance [utterance dims...] in frames or one delay for all
            []. It is given exactly for a decoder with delay conditioning.
        :param fixed: whether the cache keeps the storage of its tables and buffers. A search needs this to record its
            step into a graph (see :meth:`assign_state`). Every step then advances all hypotheses and needs the
            capacity unless ``apart`` holds.
        :param apart: whether the hypotheses of a fixed cache may advance apart (see :meth:`with_room`)
        :return: the decoder state with the batch dim of the rows, the state of the backbone, the history of the step
            cache, the dims of the hypotheses, the encoder frames and the conditioning vector
        """
        assert (enc is None) == (self._encoder_dim is None), "encoder frames are given exactly with cross-attention"
        assert frame_chunk_idx is None or enc is not None, "the chunk of every frame needs the encoder frames"
        self._check_step_cache()

        hyp_dims = list(hyp_dims)
        state = step_cache.initial_state(
            self.backbone,
            batch_size=math.prod(int(dim.get_dim_value()) for dim in hyp_dims),
            capacity=capacity,
            window=self._attention_window,
            sink=self._attention_sink,
            fixed=fixed,
            apart=apart,
        )
        state["hyp_dims"] = hyp_dims

        if enc is not None:
            assert enc_spatial_dim is not None

            state["frames"] = self.frames(enc, enc_spatial_dim=enc_spatial_dim, frame_chunk_idx=frame_chunk_idx)

        cond = self._cond(delay_frames)
        if cond is not None:
            state["cond"] = cond

        return state

    @staticmethod
    def _rows(value: ReturnnTensor, state: Dict[str, Any]) -> ReturnnTensor:
        """
        :param value: a value of every hypothesis over some of their dims
        :param state: the state of the step cache. Its rows are the flattened hypotheses.
        :return: the value of every row of the cache
        """
        hyp_dims = state["hyp_dims"]
        extra = [dim for dim in hyp_dims if dim not in value.dims]
        rows, _ = rf.merge_dims(rf.expand_dims(value, extra), dims=hyp_dims, out_dim=state["batch_dim"])

        return rows

    @staticmethod
    def _picked_rows(state: Dict[str, Any], slots: ReturnnTensor) -> Tuple[ReturnnTensor, List[ReturnnDim]]:
        """
        :param state: the state of the step cache. Its rows are the flattened hypotheses.
        :param slots: places in the beam of the state [utterance dims..., new beam] with that beam as sparse dim. Slots
            over [new beam] alone are the same for all utterances.
        :return: the rows of the hypotheses in these places over one dim and the new dims. The new dims are those of the
            state with the new beam in place of its own. The rows are flattened in the order of the new dims.
        """
        hyp_dims, rows_dim, beam_dim = state["hyp_dims"], state["batch_dim"], slots.sparse_dim
        assert beam_dim is not None and beam_dim in hyp_dims, f"{slots} picks from no beam of {hyp_dims}"

        (next_dim,) = [dim for dim in slots.dims if dim not in hyp_dims] or [beam_dim]
        new_hyp_dims = [next_dim if dim == beam_dim else dim for dim in hyp_dims]
        rows = rf.range_over_dim(rows_dim, dtype="int64", device=slots.device)
        picked = rf.gather(rf.split_dims(rows, axis=rows_dim, dims=hyp_dims), indices=slots, axis=beam_dim)
        picked_rows, _ = rf.merge_dims(picked, dims=new_hyp_dims)

        return picked_rows, new_hyp_dims

    def _cached_step(
        self,
        decoder_input: ReturnnTensor,
        state: Dict[str, Any],
        *,
        active: Optional[ReturnnTensor] = None,
        keep: bool = True,
        chunk_idx: Optional[ReturnnTensor] = None,
        collected: Optional[Dict[str, ReturnnTensor]] = None,
    ) -> Tuple[ReturnnTensor, Dict[str, Any]]:
        """
        Takes one step with the step cache. The dims of the hypotheses are merged into the rows of the cache and the
        logits are split back.

        :param decoder_input: the decoder input at this position [hyps..., decoder dimension]
        :param state: the decoder state from :meth:`initial_state`, from a step or from a reorder. It stays valid.
        :param active: the hypotheses that advance (see :meth:`step`). With None all hypotheses advance.
        :param keep: whether the decoder input of this step is appended to the history
        :param chunk_idx: the chunk of the step for every hypothesis (see :meth:`step`)
        :param collected: a dict that gets the output of every layer over the rows if it is given
        :return: the logits [hyps..., out dim] and the new decoder state
        """
        hyp_dims, rows_dim = state["hyp_dims"], state["batch_dim"]

        active_rows = None
        if active is not None:
            active_rows = self._rows(active, state)

        # one delay for all hypotheses gives one conditioning vector for all rows
        cond = state.get("cond")
        if cond is not None and any(dim in hyp_dims for dim in cond.dims):
            cond = self._rows(cond, state)

        encoder = self._layer_inputs(
            cond=cond, frames=state.get("frames"), chunk_idx=chunk_idx, rows_dim=rows_dim, hyp_dims=hyp_dims
        )
        logits, new_state = step_cache.step(
            self.backbone,
            self._rows(decoder_input, state),
            state,
            active=active_rows,
            keep=keep,
            collected_outputs=collected,
            encoder=encoder,
            call=self._call,
        )

        new_state = self._carried(new_state, state)
        new_state["hyp_dims"] = hyp_dims

        return rf.split_dims(logits, axis=rows_dim, dims=hyp_dims), new_state

    def step(
        self,
        decoder_input: ReturnnTensor,
        state: Dict[str, Any],
        *,
        active: Optional[ReturnnTensor] = None,
        chunk_idx: Optional[ReturnnTensor] = None,
    ) -> Tuple[ReturnnTensor, Dict[str, Any]]:
        """
        Advances every hypothesis by one position with the step cache.

        :param decoder_input: the decoder input at this position [hyps..., decoder dimension]
        :param state: the decoder state from :meth:`initial_state`, from a step or from a reorder. It stays valid.
        :param active: the hypotheses that advance as a mask over some of their dims. The other hypotheses keep their
            history and their outputs must not be used. With None all hypotheses advance.
        :param chunk_idx: the chunk of the step for every hypothesis over some of their dims or as one value for all. It
            is given exactly for a decoder with a chunk mask.
        :return: the logits [hyps..., out dim] and the new decoder state
        """
        return self._cached_step(decoder_input, state, active=active, chunk_idx=chunk_idx)

    def step_with_hidden(
        self,
        decoder_input: ReturnnTensor,
        state: Dict[str, Any],
        *,
        active: Optional[ReturnnTensor] = None,
        chunk_idx: Optional[ReturnnTensor] = None,
    ) -> Tuple[ReturnnTensor, ReturnnTensor, Dict[str, Any]]:
        """
        Advances every hypothesis by one position and also returns the output of the last layer.

        :param decoder_input: the decoder input at this position [hyps..., decoder dimension]
        :param state: the decoder state from :meth:`initial_state`, from a step or from a reorder. It stays valid.
        :param active: the hypotheses that advance (see :meth:`step`)
        :param chunk_idx: the chunk of the step for every hypothesis (see :meth:`step`)
        :return: the logits [hyps..., out dim], the output of the last layer after the final normalization
            [hyps..., decoder dimension] and the new decoder state
        """
        collected: Dict[str, ReturnnTensor] = {}
        logits, new_state = self._cached_step(
            decoder_input, state, active=active, chunk_idx=chunk_idx, collected=collected
        )
        hidden = self._final_norm(collected[str(self._num_layers - 1)])

        return logits, rf.split_dims(hidden, axis=state["batch_dim"], dims=state["hyp_dims"]), new_state

    def peek(
        self, decoder_input: ReturnnTensor, state: Dict[str, Any], *, chunk_idx: Optional[ReturnnTensor] = None
    ) -> ReturnnTensor:
        """
        Computes the logits at one position without appending the decoder input of this position to the history.

        On a fixed cache this overwrites the column of the next step. A search must count it as a step when it makes
        room (see :meth:`with_room`).

        :param decoder_input: the decoder input at this position [hyps..., decoder dimension]
        :param state: the decoder state. It stays as it was.
        :param chunk_idx: the chunk of the step for every hypothesis (see :meth:`step`)
        :return: the logits [hyps..., out dim]
        """
        logits, _ = self._cached_step(decoder_input, state, keep=state["history"].fixed, chunk_idx=chunk_idx)

        return logits

    def prefill(
        self,
        decoder_input: ReturnnTensor,
        *,
        spatial_dim: ReturnnDim,
        beam_dim: ReturnnDim,
        capacity: Optional[int] = None,
        delay_frames: Optional[ReturnnTensor] = None,
    ) -> Dict[str, Any]:
        """
        Reads a whole prefix in one pass into the step cache. The logits are computed only at its last position.

        :param decoder_input: the decoder input of the prefix [batch, positions, decoder dimension]
        :param spatial_dim: the dim of the positions
        :param beam_dim: the dim of the hypotheses of every utterance
        :param capacity: the largest number of steps after the prefix. With None the step cache grows when it is full.
        :param delay_frames: the alignment delay of every utterance [batch] in frames or one delay for all []. It is
            given exactly for a decoder with delay conditioning.
        :return: the decoder state over the hypotheses [batch, beam]. The history of every hypothesis has the length of
            the prefix of its utterance.
        """
        assert self._encoder_dim is None, "a prefix is read without encoder frames"
        assert beam_dim.dimension is not None
        self._check_step_cache()

        if self._model_dim not in decoder_input.dims:
            in_dim = decoder_input.feature_dim if decoder_input.feature_dim is not None else decoder_input.dims[-1]
            decoder_input, _ = rf.replace_dim(decoder_input, in_dim=in_dim, out_dim=self._model_dim)

        (batch_dim,) = decoder_input.remaining_dims((spatial_dim, self._model_dim))
        backbone = self.backbone
        cond = self._cond(delay_frames)

        _last_logits, rf_state = self._call(
            decoder_input,
            spatial_dim=spatial_dim,
            encoder=self._layer_inputs(cond=cond),
            state=backbone.default_initial_state(batch_dims=[batch_dim]),
            output_only_last_frame=True,
        )

        state = step_cache.from_prefix(
            backbone,
            rf_state,
            batch_dim=batch_dim,
            prefix_dim=spatial_dim,
            prefix_lens=spatial_dim.get_size_tensor(device=decoder_input.device),
            beam_size=beam_dim.dimension,
            capacity=capacity,
            window=self._attention_window,
            sink=self._attention_sink,
        )
        state["hyp_dims"] = [batch_dim, beam_dim]
        if cond is not None:
            state["cond"] = cond

        return state

    def reorder_state(self, state: Dict[str, Any], parent: ReturnnTensor) -> Dict[str, Any]:
        """
        Gives every hypothesis the history of its parent. Only the tables of the step cache are reordered.

        :param state: the decoder state from :meth:`initial_state`, from a step or from a reorder
        :param parent: the parent of every hypothesis [utterance dims..., new beam] with the beam of the state as sparse
            dim. The new beam may be the beam of the state. A parent over [new beam] alone is the same for all
            utterances. Only the cache of :meth:`kept_state` takes a smaller beam.
        :return: the decoder state over the utterances and the new beam
        """
        backrefs, new_hyp_dims = self._picked_rows(state, parent)
        new_state = self._carried(step_cache.reordered(self.backbone, state, backrefs), state)
        new_state["hyp_dims"] = new_hyp_dims

        return new_state

    def kept_state(
        self,
        *,
        hyp_dims: Sequence[ReturnnDim],
        num_steps: Optional[int] = None,
        enc: Optional[ReturnnTensor] = None,
        enc_spatial_dim: Optional[ReturnnDim] = None,
        frame_chunk_idx: Optional[ReturnnTensor] = None,
        delay_frames: Optional[ReturnnTensor] = None,
    ) -> Dict[str, Any]:
        """
        Builds the empty step cache of a search that keeps one state in place. The hypotheses may advance apart.

        :param hyp_dims: the dims of the hypotheses with the utterances first and the beam last
        :param num_steps: the number of steps to reserve room for. With None the cache grows.
        :param enc: the encoder frames [utterance dims..., frames, encoder dimension] of a decoder with cross-attention
        :param enc_spatial_dim: the dim of the frames
        :param frame_chunk_idx: the chunk of every frame [utterance dims..., frames] if the chunks vary in size. With
            None every chunk has ``chunk_size`` frames.
        :param delay_frames: the alignment delay (see :meth:`initial_state`)
        :return: the decoder state of :meth:`initial_state` with ``fixed`` and ``apart``
        """
        return self.initial_state(
            hyp_dims=hyp_dims,
            capacity=num_steps,
            enc=enc,
            enc_spatial_dim=enc_spatial_dim,
            frame_chunk_idx=frame_chunk_idx,
            delay_frames=delay_frames,
            fixed=True,
            apart=True,
        )

    def with_room(self, state: Dict[str, Any], *, num_steps: int = 1) -> Dict[str, Any]:
        """
        Makes room for the next steps. All steps that an earlier call made room for must have been taken.

        :param state: the decoder state from :meth:`kept_state` or from this method
        :param num_steps: the number of steps
        :return: the same state or its replacement over a larger cache
        """
        return step_cache.with_room(state, num_steps=num_steps)

    @staticmethod
    def snapshot_state(state: Dict[str, Any]) -> Dict[str, Any]:
        """
        :param state: a decoder state of :meth:`initial_state` with ``fixed``, of a step or of a reorder
        :return: the state with copies of its tables. :meth:`assign_state` writes them back.
        """
        return step_cache.snapshot(state)

    @staticmethod
    def assign_state(
        target: Dict[str, Any], source: Dict[str, Any], *, slots: Optional[ReturnnTensor] = None
    ) -> None:
        """
        Writes a decoder state of a fixed cache into the storage of another one.

        :param target: the decoder state whose storage keeps its place. A recorded step starts from it.
        :param source: the decoder state after the step or a snapshot to start over from
        :param slots: [beam of the source] the target slot of every source hypothesis with the beam of the target as
            sparse dim. No slot comes twice. With None the source has the beam of the target.
        """
        rows = None
        if slots is not None:
            rows, hyp_dims = TransformerDecoderV1._picked_rows(target, slots)
            assert hyp_dims == source["hyp_dims"], f"{source['hyp_dims']} do not go into {slots}"

        step_cache.assign(target, source, rows=rows)

    def state_tensors(self, state: Dict[str, Any]) -> List[ReturnnTensor]:
        """
        Lists the tensors of a decoder state so that a compiled search step can take them as inputs.

        :param state: the decoder state from :meth:`kept_state` or :meth:`with_room` after a step
        :return: the tables and buffers of the cache, the encoder frames and the conditioning vector in a fixed order
        """
        found = step_cache.state_tensors(state)

        frames: Optional[EncoderFrames] = state.get("frames")
        if frames is not None:
            found += frames.tensors()

        cond: Optional[ReturnnTensor] = state.get("cond")
        if cond is not None:
            found.append(cond)

        return found


class LabelStepView:
    """
    A :class:`TransformerDecoderV1` with cross-attention behind the step interface of the label-synchronous beam search.
    """

    def __init__(
        self,
        decoder: TransformerDecoderV1,
        *,
        frame_chunk_idx: Optional[ReturnnTensor] = None,
        delay_frames: Optional[ReturnnTensor] = None,
    ):
        """
        :param decoder: the decoder with an embedding matrix and cross-attention
        :param frame_chunk_idx: the chunk of every frame [batch, frames] if the chunks vary in size. With None every
            chunk has the chunk size of the decoder.
        :param delay_frames: the alignment delay of every utterance [batch] in frames or one delay for all []. It is
            given exactly for a decoder with delay conditioning.
        """
        self._decoder = decoder
        self._frame_chunk_idx = frame_chunk_idx
        self._delay_frames = delay_frames

    def initial_state(
        self, enc: ReturnnTensor, *, enc_spatial_dim: ReturnnDim, hyp_dims: Sequence[ReturnnDim]
    ) -> Dict[str, Any]:
        """
        :param enc: the encoder frames [batch, frames, encoder dimension]
        :param enc_spatial_dim: the dim of the frames
        :param hyp_dims: the dims of the hypotheses with the batch dim first and the beam last
        :return: the decoder state with the encoder frames of every utterance
        """
        return self._decoder.initial_state(
            hyp_dims=hyp_dims,
            enc=enc,
            enc_spatial_dim=enc_spatial_dim,
            frame_chunk_idx=self._frame_chunk_idx,
            delay_frames=self._delay_frames,
        )

    def step(
        self, label: ReturnnTensor, state: Dict[str, Any], *, chunk_idx: Optional[ReturnnTensor] = None
    ) -> Tuple[ReturnnTensor, Dict[str, Any]]:
        """
        :param label: the label that the decoder embeds for every hypothesis [hyps...]
        :param state: the decoder state. It stays valid.
        :param chunk_idx: the chunk of the step for every hypothesis (see :meth:`TransformerDecoderV1.step`)
        :return: the logits [hyps..., out dim] and the new decoder state
        """
        return self._decoder.step(self._decoder.embed_labels(label), state, chunk_idx=chunk_idx)

    def reorder_state(self, state: Dict[str, Any], parent: ReturnnTensor) -> Dict[str, Any]:
        """
        :param state: the decoder state
        :param parent: the parent of every hypothesis (see :meth:`TransformerDecoderV1.reorder_state`)
        :return: the reordered decoder state
        """
        return self._decoder.reorder_state(state, parent)
