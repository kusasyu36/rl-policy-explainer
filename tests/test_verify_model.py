"""検証器・モデル・SFT/GRPO スモークのテスト。"""
import torch

from explainer.model import EOS, Config, TinyLM, Vocab
from explainer.verify import classify_milestone, score
from explainer.sft import train as sft_train
from explainer.grpo import grpo_train


def test_classify_milestone():
    assert classify_milestone("まず鍵を取りに向かっている。") == "key"
    assert classify_milestone("鍵を持っているので、ドアを開けに向かっている。") == "door"
    assert classify_milestone("ゴールへ向かっている。") == "goal"
    assert classify_milestone("何もしない。") is None
    # 複数マイルストーンの言及は曖昧として不正解扱い
    assert classify_milestone("鍵を取りに向かっているし、ドアを開けに向かっている。") is None


def test_score_rewards():
    ok = score("まず鍵を取りに向かっている。", "key", False)
    assert ok.milestone_ok and ok.wellformed and ok.reward > 1.0
    ng = score("ゴールへ向かっている。", "key", False)
    assert not ng.milestone_ok and ng.reward < 1.0
    avoid = score("鍵へ直進すると落とし穴があるため、迂回しながらまず鍵を取りに向かっている。", "key", True)
    assert avoid.avoid_ok and avoid.reward > 1.2


def _tiny_rows():
    return [
        {"prompt": "ab\n意図:", "completion": "xyz。", "milestone": "key", "avoid": False},
        {"prompt": "cd\n意図:", "completion": "xwz。", "milestone": "door", "avoid": False},
    ]


def test_model_forward_and_generate():
    rows = _tiny_rows()
    vocab = Vocab.build([r["prompt"] + r["completion"] for r in rows])
    model = TinyLM(Config(vocab_size=len(vocab), n_layer=1, n_head=2, n_embd=32, block_size=64))
    logits = model(torch.tensor([vocab.encode("ab\n意図:")]))
    assert logits.shape[-1] == len(vocab)
    out = model.generate(vocab, "ab\n意図:", max_new=10)
    assert isinstance(out, str) and len(out) <= 10


def test_completion_logprob_finite():
    rows = _tiny_rows()
    vocab = Vocab.build([r["prompt"] + r["completion"] for r in rows])
    model = TinyLM(Config(vocab_size=len(vocab), n_layer=1, n_head=2, n_embd=32, block_size=64))
    lp = model.completion_logprob(vocab, rows[0]["prompt"], rows[0]["completion"])
    assert torch.isfinite(lp) and lp.item() < 0


def test_sft_smoke_loss_decreases():
    rows = _tiny_rows() * 4
    model, vocab, losses = sft_train(rows, [], steps=40, batch_size=4, seed=0,
                                     device="cpu", log_every=0)
    assert sum(losses[:5]) / 5 > sum(losses[-5:]) / 5


def test_grpo_smoke_runs():
    rows = _tiny_rows() * 2
    model, vocab, _ = sft_train(rows, [], steps=20, batch_size=4, seed=0,
                                device="cpu", log_every=0)
    history = grpo_train(model, vocab, rows, iters=2, group_size=3,
                         prompts_per_iter=2, seed=0, log_every=0)
    assert len(history) == 2
    for p in model.parameters():
        assert torch.isfinite(p).all()
