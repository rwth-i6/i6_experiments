"""
Learned device corrector trained on a separate corpus (train-other slice) and tested on dev-other.

Inputs are encoder dumps (greedy_bpe_ctc_quant_v1_dump_enc: input of the digital output layer + its W, b), so
both corrector types can be trained from the same files:
- "logprobs": the residual conv of posterior_corrector on lz = log_softmax(x W^T + b)
- "encoder":  adapter on the 512-dim output-layer input, x' = x + g((x - mu) / sd), q = log_softmax(x' W^T + b),
              W, b frozen (the digital output layer), g = conv stack with zero-initialised last layer
Loss KL(p_digital || q) per frame. Model selection: every VAL_EVERY-th training utterance (sorted tags) held out,
all train chips. Test: full dev-other for each test chip (chips seen in training on unseen audio, and unseen
chips), greedy WER / KL / argmax agreement / label->blank rate, plus the corrector applied to the clean digital
output as sanity row.
"""
import json
import math
import time
from typing import Dict, List, Optional

import numpy as np

from sisyphus import tk, Job, Task

# recipe imports at module level: inside run() the cwd is the job dir
from i6_experiments.users.hilmes.tools import posterior_compare as pc
from i6_experiments.users.hilmes.tools.posterior_corrector import build_model, _pad_batch, score

VAL_EVERY = 20
DEFAULT_VARIANTS = {
    "lp_frame_mlp_h256": {"input": "logprobs", "hidden": 256, "kernel": 1, "layers": 2},
    "lp_conv_k5_h256": {"input": "logprobs", "hidden": 256, "kernel": 5, "layers": 2},
    "enc_frame_mlp_h512": {"input": "encoder", "hidden": 512, "kernel": 1, "layers": 2},
    "enc_conv_k5_h512": {"input": "encoder", "hidden": 512, "kernel": 5, "layers": 2},
}


def load_encoder_dump(path: str):
    with np.load(path, allow_pickle=False) as d:
        enc = d["encoder"]
        lens = np.asarray(d["seq_lens"]).astype(np.int64)
        tags = np.asarray(d["seq_tags"]).astype(str)
        w = np.asarray(d["out_weight"], dtype=np.float32)
        b = np.asarray(d["out_bias"], dtype=np.float32)
    if enc.ndim != 2 or enc.shape[0] != int(lens.sum()) or len(tags) != len(lens):
        raise ValueError(f"{path}: inconsistent dump, encoder {enc.shape}, {len(tags)} tags, sum(lens)={lens.sum()}")
    return enc, tags, lens, w, b


def load_set(digital: str, device: Dict[str, str], log=print):
    """digital + device encoder dumps aligned to sorted digital tags at the common lengths (float16 arrays)"""
    common, n_trimmed = pc.common_lengths({"digital": digital, **{f"device {k}": p for k, p in device.items()}})
    enc, tags, lens, w, b = load_encoder_dump(digital)
    order = np.argsort(tags, kind="stable")
    ref_tags = tags[order]
    ref_lens = np.array([common[t] for t in ref_tags], dtype=np.int64)
    dig = enc[pc.alignment_index(tags, lens, ref_tags, ref_lens, "digital")]
    del enc
    dev = {}
    for k, p in device.items():
        e, t, l, w_k, b_k = load_encoder_dump(p)
        if not (np.allclose(w_k, w, atol=1e-6) and np.allclose(b_k, b, atol=1e-6)):
            raise ValueError(f"device {k}: output layer differs from the digital one (max |dW| {np.abs(w_k - w).max()})")
        dev[k] = e[pc.alignment_index(t, l, ref_tags, ref_lens, f"device {k}")]
        del e
    offs = np.concatenate([[0], np.cumsum(ref_lens)[:-1]]).astype(np.int64)
    log(f"loaded {len(ref_tags)} seqs, {int(ref_lens.sum())} frames ({n_trimmed} trimmed), chips {sorted(device)}")
    return {"dig": dig, "dev": dev, "tags": ref_tags, "lens": ref_lens, "offs": offs, "w": w, "b": b}


def build_adapter(dim: int, hidden: int, kernel: int, layers: int, dropout: float, mu, sd, w, b):
    import torch
    from torch import nn

    class Adapter(nn.Module):
        def __init__(self):
            super().__init__()
            mods, d_in = [], dim
            for _ in range(layers):
                mods += [nn.Conv1d(d_in, hidden, kernel, padding=kernel // 2), nn.GELU(), nn.Dropout(dropout)]
                d_in = hidden
            self.body = nn.Sequential(*mods)
            self.out = nn.Conv1d(hidden, dim, 1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
            self.register_buffer("mu", torch.as_tensor(mu, dtype=torch.float32)[None, :, None])
            self.register_buffer("sd", torch.as_tensor(sd, dtype=torch.float32)[None, :, None])
            self.register_buffer("w", torch.as_tensor(w))
            self.register_buffer("b", torch.as_tensor(b))

        def forward(self, x, mask):
            """x [B, D, T] output-layer input, mask [B, 1, T] -> corrected log-probs [B, C, T]"""
            h = self.body((x - self.mu) / self.sd * mask)
            x2 = x + self.out(h * mask)
            return torch.log_softmax(torch.einsum("cd,bdt->bct", self.w, x2) + self.b[None, :, None], dim=1)

    return Adapter()


def run_device_corrector(train_digital: str, train_device: Dict[str, str], test_digital: str,
                         test_device: Dict[str, str], train_chips: List[str], reference_corpus: Optional[str],
                         vocab: Optional[str], variants: Dict[str, dict], blank_index: int, epochs: int, lr: float,
                         batch_utts: int, weight_decay: float, dropout: float, seed: int, threads: int, log=print):
    import torch

    torch.set_num_threads(threads)
    dev_t = "cuda" if torch.cuda.is_available() else "cpu"
    tr = load_set(train_digital, train_device, log)
    te = load_set(test_digital, test_device, log)
    if not (np.allclose(tr["w"], te["w"], atol=1e-6) and np.allclose(tr["b"], te["b"], atol=1e-6)):
        raise ValueError("train and test dumps come from different output layers")
    W = torch.as_tensor(tr["w"], device=dev_t)
    B = torch.as_tensor(tr["b"], device=dev_t)
    C, D = tr["w"].shape
    sample = tr["dig"][:: max(1, tr["dig"].shape[0] // 200000)].astype(np.float64)
    mu, sd = sample.mean(0), np.maximum(sample.std(0), 1e-3)

    def lp_of(x):
        """[B, D, T] -> log-probs [B, C, T]"""
        return torch.log_softmax(torch.einsum("cd,bdt->bct", W, x) + B[None, :, None], dim=1)

    def to_lp_np(enc_rows):
        out = np.empty((enc_rows.shape[0], C), dtype=np.float32)
        for s in range(0, enc_rows.shape[0], 65536):
            x = torch.as_tensor(enc_rows[s : s + 65536].astype(np.float32), device=dev_t)
            out[s : s + 65536] = torch.log_softmax(x @ W.T + B, -1).cpu().numpy()
        return out

    n_tr = len(tr["tags"])
    val_utts = np.arange(0, n_tr, VAL_EVERY)
    train_utts = np.setdiff1d(np.arange(n_tr), val_utts)
    pairs = [(k, u) for k in train_chips for u in train_utts]
    seg = lambda a, offs, lens, u: a[offs[u] : offs[u] + lens[u]]
    log(f"train {len(train_utts)} / val {len(val_utts)} utts x chips {train_chips}; test chips {sorted(test_device)}; "
        f"torch device {dev_t}")

    # test-set baselines
    lens_te, offs_te = te["lens"], te["offs"]
    labels = pc.read_vocab_labels(vocab) if (vocab and reference_corpus) else None
    refs = pc.load_references(reference_corpus, te["tags"]) if labels is not None else None
    lp_te = to_lp_np(te["dig"])
    stats = {"train_chips": train_chips, "test_chips": sorted(test_device), "n_train_utts": int(len(train_utts)),
             "n_train_frames": int(tr["lens"][train_utts].sum()), "n_test_utts": int(len(te["tags"])),
             "torch_device": dev_t, "hparams": {"epochs": epochs, "lr": lr, "batch_utts": batch_utts,
             "weight_decay": weight_decay, "dropout": dropout, "seed": seed}, "baseline": {}, "variants": {}}
    stats["baseline"]["digital"] = score(lp_te, lp_te, lens_te, refs, labels, blank_index)
    for k in sorted(te["dev"], key=pc._natural_key):
        stats["baseline"][f"device/{k}"] = score(lp_te, to_lp_np(te["dev"][k]), lens_te, refs, labels, blank_index)
        log(f"uncorrected {k}: {stats['baseline'][f'device/{k}']}")

    def run_model(model, cfg, x, m):
        return model(lp_of(x), m) if cfg["input"] == "logprobs" else model(x, m)

    def apply(model, cfg, enc, offs, lens, utts):
        out = []
        model.eval()
        with torch.no_grad():
            for s in range(0, len(utts), 64):
                ub = utts[s : s + 64]
                x, m = _pad_batch([seg(enc, offs, lens, u) for u in ub], dev_t)
                q = run_model(model, cfg, x, m).transpose(1, 2).cpu().numpy()
                out += [q[i, : lens[u]] for i, u in enumerate(ub)]
        return np.concatenate(out, axis=0)

    for name, cfg in variants.items():
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        if cfg["input"] == "logprobs":
            model = build_model(C, cfg["hidden"], cfg["kernel"], cfg["layers"], dropout)
        else:
            model = build_adapter(D, cfg["hidden"], cfg["kernel"], cfg["layers"], dropout, mu, sd, tr["w"], tr["b"])
        model = model.to(dev_t)
        params = [p for p in model.parameters() if p.requires_grad]
        n_params = int(sum(p.numel() for p in params))
        opt = torch.optim.AdamW(params, lr=lr, weight_decay=weight_decay)
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=lr, total_steps=epochs * math.ceil(len(pairs) / batch_utts),
                                                    pct_start=0.1)

        def val_kl():
            tot, n = 0.0, 0
            lp_v = to_lp_np(np.concatenate([seg(tr["dig"], tr["offs"], tr["lens"], u) for u in val_utts]))
            for k in train_chips:
                lq = apply(model, cfg, tr["dev"][k], tr["offs"], tr["lens"], val_utts)
                tot += float((np.exp(lp_v.astype(np.float64)) * (lp_v - lq)).sum())
                n += lp_v.shape[0]
            return tot / n

        best = {"val_kl": val_kl(), "epoch": 0, "state": {k: v.clone() for k, v in model.state_dict().items()}}
        curve = [{"epoch": 0, "train_kl": None, "val_kl": best["val_kl"]}]
        log(f"[{name}] {n_params} params, identity val KL {best['val_kl']:.4f}")
        for ep in range(1, epochs + 1):
            model.train()
            t0, tot, n = time.time(), 0.0, 0.0
            order = rng.permutation(len(pairs))
            for s in range(0, len(order), batch_utts):
                sel = [pairs[i] for i in order[s : s + batch_utts]]
                x, m = _pad_batch([seg(tr["dev"][k], tr["offs"], tr["lens"], u) for k, u in sel], dev_t)
                xd, _ = _pad_batch([seg(tr["dig"], tr["offs"], tr["lens"], u) for _, u in sel], dev_t)
                with torch.no_grad():
                    t = lp_of(xd)
                q = run_model(model, cfg, x, m)
                loss_sum = ((torch.exp(t) * (t - q)).sum(dim=1, keepdim=True) * m).sum()
                frames = m.sum()
                opt.zero_grad()
                (loss_sum / frames).backward()
                torch.nn.utils.clip_grad_norm_(params, 5.0)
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
        res = {"config": cfg, "n_params": n_params, "best_epoch": best["epoch"], "best_val_kl": best["val_kl"],
               "curve": curve, "test": {}}
        all_te = np.arange(len(te["tags"]))
        for k in sorted(te["dev"], key=pc._natural_key):
            lq = apply(model, cfg, te["dev"][k], offs_te, lens_te, all_te)
            res["test"][f"device/{k}"] = score(lp_te, lq, lens_te, refs, labels, blank_index)
            log(f"[{name}] corrected {k}: {res['test'][f'device/{k}']}")
        lq = apply(model, cfg, te["dig"], offs_te, lens_te, all_te)
        res["test"]["digital"] = score(lp_te, lq, lens_te, refs, labels, blank_index)
        stats["variants"][name] = res
    return stats


def build_report(stats) -> str:
    keys = ["digital"] + [k for k in stats["baseline"] if k != "digital"]

    def role(k):
        if k == "digital":
            return "clean input"
        return "seen chip" if k.split("/")[-1] in stats["train_chips"] else "UNSEEN chip"

    lines = [
        "Learned device corrector (KL distillation to the digital model), trained on a separate corpus",
        "=" * 80,
        f"train chips {stats['train_chips']}: {stats['n_train_utts']} utts, {stats['n_train_frames']} frames per chip; "
        f"test: dev-other ({stats['n_test_utts']} utts)",
        f"hparams {stats['hparams']}, torch device {stats['torch_device']}",
        "",
        "Greedy WER on dev-other (KL(p||q) / argmax agreement / label->blank rate in brackets)",
    ]
    rows = []
    for k in keys:
        cells = [stats["baseline"][k]] + [v["test"][k] for v in stats["variants"].values()]
        rows.append([f"{k} ({role(k)})"] + [
            f"{c.get('wer', float('nan')):.2f} ({c['kl_pq']:.3f}/{c['agree']:.3f}/{c['label_to_blank']:.3f})"
            for c in cells])
    lines.append(pc.format_table(["system", "uncorrected"] + list(stats["variants"]), rows))
    lines += ["", "Variants (best epoch by held-out training-corpus KL on the train chips)"]
    rows = [[n, str(v["config"]), v["n_params"], v["best_epoch"], f"{v['best_val_kl']:.4f}",
             f"{v['curve'][0]['val_kl']:.4f}"] for n, v in stats["variants"].items()]
    lines.append(pc.format_table(["variant", "config", "params", "best ep", "val KL", "val KL identity"], rows))
    return "\n".join(lines) + "\n"


class TrainDeviceCorrectorJob(Job):
    """
    Trains device correctors (log-prob or encoder-output input, see module docstring) on encoder dumps of
    train_chips on a training corpus, and evaluates them on dev-other dumps of test_device.
    """

    def __init__(
        self,
        train_digital: tk.Path,
        train_device: Dict[str, tk.Path],
        test_digital: tk.Path,
        test_device: Dict[str, tk.Path],
        reference_corpus: Optional[tk.Path] = None,
        vocab: Optional[tk.Path] = None,
        variants: Optional[Dict[str, dict]] = None,
        blank_index: int = 184,
        epochs: int = 20,
        lr: float = 1e-3,
        batch_utts: int = 16,
        weight_decay: float = 1e-2,
        dropout: float = 0.1,
        seed: int = 0,
        rqmt: Optional[dict] = None,
    ):
        """
        :param train_digital: encoder.npz of the digital model on the training corpus
        :param train_device: chip name -> encoder.npz of that chip on the training corpus
        :param test_digital: encoder.npz of the digital model on dev-other
        :param test_device: chip name -> encoder.npz on dev-other (keys in train_device = seen chips)
        :param variants: name -> {"input": "logprobs" | "encoder", "hidden", "kernel", "layers"}
        """
        self.train_digital = train_digital
        self.train_device = train_device
        self.test_digital = test_digital
        self.test_device = test_device
        self.reference_corpus = reference_corpus
        self.vocab = vocab
        self.variants = variants or DEFAULT_VARIANTS
        assert all(v["input"] in ("logprobs", "encoder") for v in self.variants.values()), self.variants
        self.blank_index = blank_index
        self.epochs = epochs
        self.lr = lr
        self.batch_utts = batch_utts
        self.weight_decay = weight_decay
        self.dropout = dropout
        self.seed = seed

        self.out_report = self.output_path("report.txt")
        self.out_stats = self.output_path("stats.json")

        self.rqmt = rqmt or {"cpu": 4, "gpu": 1, "mem": 40, "time": 12}

    def tasks(self):
        yield Task("run", rqmt=self.rqmt)

    def run(self):
        import faulthandler
        import functools

        faulthandler.enable()
        stats = run_device_corrector(
            str(self.train_digital), {k: str(v) for k, v in self.train_device.items()}, str(self.test_digital),
            {k: str(v) for k, v in self.test_device.items()}, sorted(self.train_device),
            str(self.reference_corpus) if self.reference_corpus else None, str(self.vocab) if self.vocab else None,
            self.variants, self.blank_index, self.epochs, self.lr, self.batch_utts, self.weight_decay, self.dropout,
            self.seed, threads=self.rqmt.get("cpu", 1), log=functools.partial(print, flush=True),
        )
        with open(self.out_report.get_path(), "wt") as f:
            f.write(build_report(stats))
        with open(self.out_stats.get_path(), "wt") as f:
            json.dump(pc._plain(stats), f, indent=1)
