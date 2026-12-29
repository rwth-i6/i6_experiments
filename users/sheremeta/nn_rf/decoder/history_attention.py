from typing import Callable

import torch
import torch.nn.functional as F


def history_attention(
    query: torch.Tensor,
    keys: torch.Tensor,
    values: torch.Tensor,
    writers: torch.Tensor,
    columns: torch.Tensor,
    lengths: torch.Tensor,
) -> torch.Tensor:
    """
    Computes the self-attention of R hypotheses over their histories. The keys and values are in a KV cache with W slots
    and a capacity of C entries. W can be larger than R. The position table gives the entry of every position.

    :param query: the query of every hypothesis (R, H, D)
    :param keys: the keys in the KV cache (W, H, C, D)
    :param values: the values in the KV cache (W, H, C, V). V may differ from D.
    :param writers: the slot that computed the entry of every position of every hypothesis (R, P)
    :param columns: the index of this entry in its slot (R, P)
    :param lengths: the number of positions of every hypothesis (R,). It is at least one.
    :return: the attention output of every hypothesis (R, H, V)
    """
    rows, read = writers.long(), columns.long()
    history_keys = keys[rows, :, read].transpose(1, 2)
    history_values = values[rows, :, read].transpose(1, 2)
    visible = torch.arange(rows.size(1), device=keys.device) < lengths.view(-1, 1)
    att = F.scaled_dot_product_attention(
        query.unsqueeze(2), history_keys, history_values, attn_mask=visible[:, None, None]
    )
    return att.squeeze(2)


def attention_for(device: torch.device, *, key_dim: int, value_dim: int) -> Callable[..., torch.Tensor]:
    """
    Picks the kernel or the torch version of the attention. The kernel reads only as many positions as every hypothesis
    has.

    :param device: where the search runs
    :param key_dim: the key width per head
    :param value_dim: the value width per head
    :return: the kernel on cuda for keys and values of one power-of-two width and the torch version elsewhere
    """
    if device.type == "cuda" and key_dim == value_dim and key_dim & (key_dim - 1) == 0:
        from i6_experiments.users.sheremeta.nn_rf.decoder.history_attention_kernel import history_attention_kernel

        return history_attention_kernel
    return history_attention
