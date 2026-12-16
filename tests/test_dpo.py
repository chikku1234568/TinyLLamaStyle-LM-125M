import pytest
import torch
import torch.nn.functional as F

from dpo import DPOConfig, compute_sequence_logprobs, dpo_loss, get_dpo_lr


def test_compute_sequence_logprobs_matches_dense_gather():
    torch.manual_seed(0)
    logits = torch.randn(3, 7, 16, requires_grad=True)
    labels = torch.tensor(
        [
            [-100, -100, 2, 5, 7, -100, -100],
            [-100, 1, 3, 4, 8, 9, 2],
            [-100, -100, -100, -100, -100, -100, -100],
        ]
    )

    ours = compute_sequence_logprobs(logits, labels)

    # Dense reference log_softmax + manual mask sum
    dense_lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
    shift_lbl = labels[:, 1:]
    valid = shift_lbl != -100
    safe_lbl = shift_lbl.clamp(min=0)
    gathered = dense_lp.gather(-1, safe_lbl.unsqueeze(-1)).squeeze(-1)
    ref = (gathered * valid).sum(dim=-1)

    assert torch.allclose(ours, ref, atol=1e-5, rtol=1e-5)

    # Check gradient flow matches dense reference
    g_ours = torch.autograd.grad(ours.sum(), logits, retain_graph=True)[0]
    g_ref = torch.autograd.grad(ref.sum(), logits)[0]
    assert torch.allclose(g_ours, g_ref, atol=1e-5, rtol=1e-5)


def test_dpo_loss_and_reward_signs():
    ref_c = torch.tensor([-10.0, -20.0])
    ref_r = torch.tensor([-10.0, -20.0])
    # Equal policy and reference logps -> zero rewards -> -log(sigmoid(0)) == ln(2)
    loss0, c0, r0 = dpo_loss(ref_c, ref_r, ref_c, ref_r, beta=0.1)
    assert pytest.approx(float(loss0.item()), rel=1e-5) == float(torch.log(torch.tensor(2.0)))
    assert torch.allclose(c0, torch.zeros(2))
    assert torch.allclose(r0, torch.zeros(2))

    # Increasing chosen logp and decreasing rejected logp lowers loss and yields positive margin
    pol_c = torch.tensor([-5.0, -15.0])
    pol_r = torch.tensor([-15.0, -25.0])
    loss1, c1, r1 = dpo_loss(pol_c, pol_r, ref_c, ref_r, beta=0.1)
    assert float(loss1.item()) < float(loss0.item())
    assert bool((c1 > r1).all())


def test_dpo_lr_schedule():
    cfg = DPOConfig(peak_lr=5e-6, min_lr_ratio=0.1, warmup_frac=0.1)
    assert pytest.approx(get_dpo_lr(0, 100, cfg)) == 5e-7
    assert pytest.approx(get_dpo_lr(9, 100, cfg)) == 5e-6
    assert pytest.approx(get_dpo_lr(99, 100, cfg)) == 5e-7
