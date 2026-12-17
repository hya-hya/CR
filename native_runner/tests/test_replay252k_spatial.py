import math
import torch

from native_runner.training.replay252k.train import objective, spatial_marginal_loss


def test_uniform_grid_marginals_and_padding():
    logits = torch.zeros(1, 3, 576, requires_grad=True)
    cell = torch.tensor([[1, 576, 0]])
    loss = spatial_marginal_loss(logits, cell)
    torch.testing.assert_close(loss, torch.tensor(math.log(576) / 2))
    loss.backward()
    assert logits.grad[0, 2].abs().sum() == 0
    assert torch.isfinite(logits.grad).all()


def test_spatial_correct_row_and_column_reduce_loss():
    logits = torch.zeros(1, 1, 576)
    cell = torch.tensor([[576]])
    loss = spatial_marginal_loss(logits, cell)
    logits[..., -1] = 8
    assert spatial_marginal_loss(logits, cell) < loss


def test_matching_weights_for_single_event_games():
    rng = torch.Generator().manual_seed(9)
    target = torch.tensor([[[2,1,1,0,1,0]], [[3,2,2,0,1,0]]])
    pred = tuple(torch.randn(2, 1, 4, generator=rng) for _ in range(4))
    torch.testing.assert_close(objective(pred, target, actor_weight=2),
                               objective(pred, target, game_weight=torch.tensor([1., 2.])))
