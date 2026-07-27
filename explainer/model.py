"""文字レベルの小型 decoder-only Transformer — 依存は torch のみ。

盤面の ASCII (プロンプト) を読み、意図の日本語説明 (コンプリーション) を
1文字ずつ生成する。約 80 万パラメータ。外部の事前学習済みモデルは使わない。
"""
from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

EOS = "\x00"


@dataclass
class Config:
    vocab_size: int
    block_size: int = 192
    n_layer: int = 3
    n_head: int = 4
    n_embd: int = 128
    dropout: float = 0.1


class Vocab:
    def __init__(self, chars: list[str]):
        self.chars = chars
        self.stoi = {c: i for i, c in enumerate(chars)}

    @classmethod
    def build(cls, texts: list[str]) -> "Vocab":
        chars = sorted(set("".join(texts)) | {EOS})
        return cls(chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s if c in self.stoi]

    def decode(self, ids: list[int]) -> str:
        return "".join(self.chars[i] for i in ids)

    def save(self, path: Path) -> None:
        path.write_text(json.dumps(self.chars, ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "Vocab":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def __len__(self) -> int:
        return len(self.chars)


class Block(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.ln1 = nn.LayerNorm(cfg.n_embd)
        self.attn = nn.MultiheadAttention(
            cfg.n_embd, cfg.n_head, dropout=cfg.dropout, batch_first=True
        )
        self.ln2 = nn.LayerNorm(cfg.n_embd)
        self.mlp = nn.Sequential(
            nn.Linear(cfg.n_embd, 4 * cfg.n_embd),
            nn.GELU(),
            nn.Linear(4 * cfg.n_embd, cfg.n_embd),
            nn.Dropout(cfg.dropout),
        )

    def forward(self, x: torch.Tensor, causal_mask: torch.Tensor) -> torch.Tensor:
        h = self.ln1(x)
        a, _ = self.attn(h, h, h, attn_mask=causal_mask, need_weights=False)
        x = x + a
        x = x + self.mlp(self.ln2(x))
        return x


class TinyLM(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.pos = nn.Embedding(cfg.block_size, cfg.n_embd)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layer))
        self.ln_f = nn.LayerNorm(cfg.n_embd)
        self.head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        pos = torch.arange(t, device=idx.device)
        x = self.tok(idx) + self.pos(pos)[None]
        mask = torch.triu(
            torch.full((t, t), float("-inf"), device=idx.device), diagonal=1
        )
        for blk in self.blocks:
            x = blk(x, mask)
        return self.head(self.ln_f(x))

    @torch.no_grad()
    def generate(
        self,
        vocab: Vocab,
        prompt: str,
        max_new: int = 80,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> str:
        self.eval()
        device = next(self.parameters()).device
        ids = vocab.encode(prompt)
        out: list[int] = []
        eos_id = vocab.stoi[EOS]
        for _ in range(max_new):
            ctx = ids[-self.cfg.block_size:]
            logits = self(torch.tensor([ctx], device=device))[0, -1]
            if temperature <= 0:
                nxt = int(logits.argmax())
            else:
                # multinomial は MPS テンソル + CPU generator の組合せで落ちるため CPU で引く
                probs = F.softmax(logits / temperature, dim=-1).cpu()
                nxt = int(torch.multinomial(probs, 1, generator=generator))
            if nxt == eos_id:
                break
            out.append(nxt)
            ids.append(nxt)
        return vocab.decode(out)

    def completion_logprob(
        self, vocab: Vocab, prompt: str, completion: str
    ) -> torch.Tensor:
        """log P(completion | prompt) — GRPO の方策勾配に使う (勾配が流れる)。"""
        device = next(self.parameters()).device
        p_ids = vocab.encode(prompt)
        c_ids = vocab.encode(completion) + [vocab.stoi[EOS]]
        ids = (p_ids + c_ids)[-self.cfg.block_size:]
        n_prompt = len(ids) - len(c_ids)
        x = torch.tensor([ids[:-1]], device=device)
        logits = self(x)[0]
        logp = F.log_softmax(logits, dim=-1)
        targets = torch.tensor(ids[1:], device=device)
        token_lp = logp[torch.arange(len(targets)), targets]
        return token_lp[n_prompt - 1:].sum()

    def num_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"cfg": asdict(self.cfg), "state": self.state_dict()}, path)

    @classmethod
    def load(cls, path: Path, device: str = "cpu") -> "TinyLM":
        ckpt = torch.load(path, map_location=device, weights_only=False)
        model = cls(Config(**ckpt["cfg"]))
        model.load_state_dict(ckpt["state"])
        return model.to(device)


def pick_device() -> str:
    if torch.backends.mps.is_available():
        return "mps"
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"
