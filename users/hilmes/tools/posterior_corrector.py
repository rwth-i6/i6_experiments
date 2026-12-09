"""
Learned posterior corrector ("n^-1" feasibility): a small residual 1-D conv net maps device CTC log-probs back
to the digital log-probs, trained with KL(p_digital || q) on dumps of some chips and tested on others.

Data split as in posterior_compare: utterances sorted by tag, even index = half A (training, every
VAL_EVERY-th A utterance held out for model selection), odd index = half B (test).
Test cells (half B): train chips (seen chip, unseen utterances) and test chips (unseen chip and utterances).
Model: q = log_softmax(l + f(l / 10)), l = max(lz, -30), f = conv stack with zero-initialised last layer
(starts as the identity); kernel 1 = per-frame MLP, larger kernels add temporal context.
"""
import json
import math
import time
from typing import Dict, List, Optional

import numpy as np

from sisyphus import tk, Job, Task

# recipe imports at module level: inside run() the cwd is the job dir
from i6_experiments.users.hilmes.tools import posterior_compare as pc

IN_FLOOR = -30.0
VAL_EVERY = 10
DEFAULT_VARIANTS = {
    "frame_mlp_h256": {"hidden": 256, "kernel": 1, "layers": 2},
    "conv_k5_h256": {"hidden": 256, "kernel": 5, "layers": 2},
    "conv_k5_h384_l3": {"hidden": 384, "kernel": 5, "layers": 3},
}


def build_model(n_classes: int, hidden: int, kernel: int, layers: int, dropout: float):
    import torch
    from torch import nn

    class Corrector(nn.Module):
        def __init__(self):
            super().__init__()
            mods, d_in = [], n_classes
            for _ in range(layers):
                mods += [nn.Conv1d(d_in, hidden, kernel, padding=kernel // 2), nn.GELU(), nn.Dropout(dropout)]
                d_in = hidden
            self.body = nn.Sequential(*mods)
            self.out = nn.Conv1d(hidden, n_classes, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)

        def forward(self, lz, mask):
            """lz [B, C, T] log-probs, mask [B, 1, T] -> corrected log-probs [B, C, T]"""
            x = torch.clamp(lz, min=IN_FLOOR)
            h = self.body(x / 10.0 * mask)
            return torch.log_softmax(x + self.out(h * mask), dim=1)

    return Corrector()


def _pad_batch(arrays: List[np.ndarray], device):
    import torch

    T = max(a.shape[0] for a in arrays)
    C = arrays[0].shape[1]
    x = np.zeros((len(arrays), T, C), dtype=np.float32)
    m = np.zeros((len(arrays), 1, T), dtype=np.float32)
    for i, a in enumerate(arrays):
        x[i, : a.shape[0]] = a
        m[i, 0, : a.shape[0]] = 1.0
    return torch.from_numpy(x).transpose(1, 2).to(device), torch.from_numpy(m).to(device)


def _kl_sum(lp_b, q, mask):
    """sum over valid frames of KL(p || q); lp_b, q [B, C, T]"""
    import torch

    p = torch.exp(lp_b)
    return ((p * (lp_b - q)).sum(dim=1, keepdim=True) * mask).sum()


def apply_model(model, lz, offs, lens, utts, device, batch_utts: int = 64) -> np.ndarray:
    """corrected log-probs of the given utterances, concatenated in the order of utts"""
    import torch

    out = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(utts), batch_utts):
            ub = utts[s : s + batch_utts]
            x, m = _pad_batch([lz[offs[u] : offs[u] + lens[u]] for u in ub], device)
            q = model(x, m).transpose(1, 2).cpu().numpy()
            out += [q[i, : lens[u]] for i, u in enumerate(ub)]
    return np.concatenate(out, axis=0)


def score(lp_sel, lq_sel, lens_sel, refs_sel, labels, blank_index):
    """KL(p||q), argmax agreement, label->blank rate and greedy WER of one system on a frame selection"""
    p = np.exp(lp_sel.astype(np.float64))
    kl = float((p * (lp_sel - lq_sel)).sum(axis=1).mean())
    am_p, am_q = lp_sel.argmax(axis=1), lq_sel.argmax(axis=1)
    lab = am_p != blank_index
    res = {
        "kl_pq": kl,
        "agree": float((am_p == am_q).mean()),
        "label_to_blank": float(((am_q == blank_index) & lab).sum() / max(lab.sum(), 1)),
    }
    if labels is not None:
        res.update(pc.word_error_rate(refs_sel, pc.greedy_texts(am_q, lens_sel, labels)))
    return res


def train_variant(name, cfg, lp, device_lz, offs, lens, train_cycles, train_utts, val_utts, epochs, lr, batch_utts,
                  weight_decay, dropout, seed, torch_device, log=print):
    import torch

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    C = lp.shape[1]
    model = build_model(C, cfg["hidden"], cfg["kernel"], cfg["layers"], dropout).to(torch_device)
    n_params = int(sum(p.numel() for p in model.parameters()))
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * math.ceil(len(train_cycles) * len(train_utts) / batch_utts)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=total_steps, pct_start=0.1)
    pairs = [(k, u) for k in train_cycles for u in train_utts]

    def val_kl():
        tot, n = 0.0, 0
        for k in train_cycles:
            lq = apply_model(model, device_lz[k], offs, lens, val_utts, torch_device)
            lp_v = np.concatenate([lp[offs[u] : offs[u] + lens[u]] for u in val_utts], axis=0)
            tot += float((np.exp(lp_v.astype(np.float64)) * (lp_v - lq)).sum())
            n += lp_v.shape[0]
        return tot / n

    best = {"val_kl": val_kl(), "epoch": 0, "state": {k: v.clone() for k, v in model.state_dict().items()}}
    curve = [{"epoch": 0, "train_kl": None, "val_kl": best["val_kl"]}]
    log(f"[{name}] {n_params} params, identity val KL {best['val_kl']:.4f}")
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        order = rng.permutation(len(pairs))
        for s in range(0, len(order), batch_utts):
            sel = [pairs[i] for i in order[s : s + batch_utts]]
            x, m = _pad_batch([device_lz[k][offs[u] : offs[u] + lens[u]] for k, u in sel], torch_device)
            t, _ = _pad_batch([lp[offs[u] : offs[u] + lens[u]] for _, u in sel], torch_device)
            loss_sum = _kl_sum(t, model(x, m), m)
            frames = m.sum()
            opt.zero_grad()
            (loss_sum / frames).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss_sum)
            n += float(frames)
        v = val_kl()
        curve.append({"epoch": ep, "train_kl": tot / n, "val_kl": v})
        log(f"[{name}] ep {ep}: train KL {tot / n:.4f}, val KL {v:.4f} ({time.time() - t0:.0f}s)")
        if v < best["val_kl"]:
            best = {"val_kl": v, "epoch": ep, "state": {k: x.clone() for k, x in model.state_dict().items()}}
    model.load_state_dict(best["state"])
    return model, {"n_params": n_params, "best_epoch": best["epoch"], "best_val_kl": best["val_kl"], "curve": curve}


def run_corrector(digital_dump: str, device_dumps: Dict[str, str], train_cycles: List[str], test_cycles: List[str],
                  reference_corpus: Optional[str], vocab: Optional[str], variants: Dict[str, dict], blank_index: int,
                  epochs: int, lr: float, batch_utts: int, weight_decay: float, dropout: float, seed: int,
                  threads: int, log=print):
    import torch

    torch.set_num_threads(threads)
    torch_device = "cuda" if torch.cuda.is_available() else "cpu"
    all_paths = {"digital": digital_dump, **{f"device {k}": p for k, p in device_dumps.items()}}
    common, n_trimmed = pc.common_lengths(all_paths)
    lp, tags, lens = pc.load_digital(digital_dump, common)
    C = lp.shape[1]
    offs = np.concatenate([[0], np.cumsum(lens)[:-1]]).astype(np.int64)
    device_lz = {k: pc.load_aligned(device_dumps[k], tags, lens, f"device {k}", C) for k in device_dumps}
    labels = pc.read_vocab_labels(vocab) if (vocab and reference_corpus) else None
    refs = pc.load_references(reference_corpus, tags) if labels is not None else None

    idx = np.arange(len(tags))
    half_a = idx[idx % 2 == 0]
    val_utts = half_a[::VAL_EVERY]
    train_utts = np.setdiff1d(half_a, val_utts)
    test_utts = idx[idx % 2 == 1]
    lens_b = lens[test_utts]
    refs_b = [refs[u] for u in test_utts] if refs is not None else None
    lp_b = np.concatenate([lp[offs[u] : offs[u] + lens[u]] for u in test_utts], axis=0)
    log(f"{len(tags)} seqs ({n_trimmed} trimmed), train {len(train_utts)} / val {len(val_utts)} / test {len(test_utts)} "
        f"utts, train chips {train_cycles}, test chips {test_cycles}, torch device {torch_device}")

    stats = {"n_seqs": int(len(tags)), "n_trimmed": int(n_trimmed), "train_cycles": train_cycles,
             "test_cycles": test_cycles, "torch_device": torch_device, "hparams": {
                 "epochs": epochs, "lr": lr, "batch_utts": batch_utts, "weight_decay": weight_decay,
                 "dropout": dropout, "seed": seed}, "baseline": {}, "variants": {}}
    sel = lambda a: np.concatenate([a[offs[u] : offs[u] + lens[u]] for u in test_utts], axis=0)
    stats["baseline"]["digital"] = score(lp_b, lp_b, lens_b, refs_b, labels, blank_index)
    for k in sorted(device_lz, key=pc._natural_key):
        stats["baseline"][f"device/{k}"] = score(lp_b, sel(device_lz[k]), lens_b, refs_b, labels, blank_index)
        log(f"uncorrected {k}: {stats['baseline'][f'device/{k}']}")

    for name, cfg in variants.items():
        model, info = train_variant(name, cfg, lp, device_lz, offs, lens, train_cycles, train_utts, val_utts, epochs,
                                    lr, batch_utts, weight_decay, dropout, seed, torch_device, log)
        res = {"config": cfg, **info, "test": {}}
        for k in sorted(device_lz, key=pc._natural_key):
            lq = apply_model(model, device_lz[k], offs, lens, test_utts, torch_device)
            res["test"][f"device/{k}"] = score(lp_b, lq, lens_b, refs_b, labels, blank_index)
            log(f"[{name}] corrected {k}: {res['test'][f'device/{k}']}")
        # sanity: the corrector applied to the clean digital output
        lq = apply_model(model, lp, offs, lens, test_utts, torch_device)
        res["test"]["digital"] = score(lp_b, lq, lens_b, refs_b, labels, blank_index)
        stats["variants"][name] = res
    return stats


def build_report(stats) -> str:
    keys = ["digital"] + [k for k in stats["baseline"] if k != "digital"]
    role = lambda k: ("train chip" if k.split("/")[-1] in stats["train_cycles"] else
                      "TEST chip" if k.split("/")[-1] in stats["test_cycles"] else "") if k != "digital" else "clean input"
    lines = [
        "Learned posterior corrector: device log-probs -> digital log-probs (KL distillation)",
        "=" * 80,
        f"train chips {stats['train_cycles']} (half A), test on half B; test chips {stats['test_cycles']} unseen",
        f"hparams {stats['hparams']}, torch device {stats['torch_device']}",
        "",
        "Greedy WER on half B (KL(p||q) / argmax agreement / label->blank rate in brackets)",
    ]
    cols = ["uncorrected"] + list(stats["variants"])
    rows = []
    for k in keys:
        cells = [stats["baseline"][k]] + [v["test"][k] for v in stats["variants"].values()]
        rows.append([f"{k} ({role(k)})"] + [
            f"{c.get('wer', float('nan')):.2f} ({c['kl_pq']:.3f}/{c['agree']:.3f}/{c['label_to_blank']:.3f})"
            for c in cells])
    lines.append(pc.format_table(["system"] + cols, rows))
    lines += ["", "Variants (best epoch by held-out half-A KL on the train chips)"]
    rows = [[n, str(v["config"]), v["n_params"], v["best_epoch"], f"{v['best_val_kl']:.4f}",
             f"{v['curve'][0]['val_kl']:.4f}"] for n, v in stats["variants"].items()]
    lines.append(pc.format_table(["variant", "config", "params", "best ep", "val KL", "val KL identity"], rows))
    return "\n".join(lines) + "\n"


class TrainPosteriorCorrectorJob(Job):
    """
    Trains small residual conv correctors (device -> digital CTC log-probs, KL distillation) on the dumps of
    train_cycles (half A) and reports greedy WER / KL on half B for all chips. Details: module docstring.
    """

    def __init__(
        self,
        digital_dump: tk.Path,
        device_dumps: Dict[str, tk.Path],
        train_cycles: List[str],
        test_cycles: List[str],
        reference_corpus: Optional[tk.Path] = None,
        vocab: Optional[tk.Path] = None,
        variants: Optional[Dict[str, dict]] = None,
        blank_index: int = 184,
        epochs: int = 30,
        lr: float = 1e-3,
        batch_utts: int = 16,
        weight_decay: float = 1e-2,
        dropout: float = 0.1,
        seed: int = 0,
        rqmt: Optional[dict] = None,
    ):
        """
        :param digital_dump: npz with logprobs [sum_T, C] float16, seq_lens [N], seq_tags [N]
        :param device_dumps: cycle name -> device dump
        :param train_cycles: keys of device_dumps used for training
        :param test_cycles: keys of device_dumps never seen in training
        :param variants: name -> {"hidden", "kernel", "layers"}
        """
        assert set(train_cycles) | set(test_cycles) <= set(device_dumps), "unknown cycle keys"
        assert not set(train_cycles) & set(test_cycles), "train and test chips overlap"
        self.digital_dump = digital_dump
        self.device_dumps = device_dumps
        self.train_cycles = list(train_cycles)
        self.test_cycles = list(test_cycles)
        self.reference_corpus = reference_corpus
        self.vocab = vocab
        self.variants = variants or DEFAULT_VARIANTS
        self.blank_index = blank_index
        self.epochs = epochs
        self.lr = lr
        self.batch_utts = batch_utts
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.seed = seed

        self.out_report = self.output_path("report.txt")
        self.out_stats = self.output_path("stats.json")

        self.rqmt = rqmt or {"cpu": 8, "mem": 16, "time": 8}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        import faulthandler
        import functools

        faulthandler.enable()  # 2026-10-13: 4 jobs segfaulted on cn-823 without a Python stack
        stats = run_corrector(
            str(self.digital_dump), {k: str(v) for k, v in self.device_dumps.items()}, self.train_cycles,
            self.test_cycles, str(self.reference_corpus) if self.reference_corpus else None,
            str(self.vocab) if self.vocab else None, self.variants, self.blank_index, self.epochs, self.lr,
            self.batch_utts, self.weight_decay, self.dropout, self.seed, threads=self.rqmt.get("cpu", 1),
            log=functools.partial(print, flush=True),
        )
        with open(self.out_report.get_path(), "wt") as f:
            f.write(build_report(stats))
        with open(self.out_stats.get_path(), "wt") as f:
            json.dump(pc._plain(stats), f, indent=1)
