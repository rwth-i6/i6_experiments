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
    Attends the query of every row over its history. Each position is read from the buffer row of its writer and the
    column it was written to. There may be more writers than rows of the query.

    :param query: the query of every row (R, H, D)
    :param keys: the key every writer wrote to each column (W, H, C, D)
    :param values: the value every writer wrote to each column (W, H, C, V). V may differ from D.
    :param writers: the writer of each position of the history of every row (R, P)
    :param columns: the column each position of the history of every row is in (R, P)
    :param lengths: the number of positions in the history of every row (R,). It is at least one.
    :return: the attention output of every row (R, H, V)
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
    Picks the kernel or the torch version of the attention. The kernel reads only the positions of every history.

    :param device: where the search runs
    :param key_dim: the key width per head
    :param value_dim: the value width per head
    :return: the kernel on cuda for keys and values of one power-of-two width and the torch version elsewhere
    """
    if device.type == "cuda" and key_dim == value_dim and key_dim & (key_dim - 1) == 0:
        from i6_experiments.users.sheremeta.nn_rf.decoder.history_attention_kernel import history_attention_kernel

        return history_attention_kernel
    return history_attention
