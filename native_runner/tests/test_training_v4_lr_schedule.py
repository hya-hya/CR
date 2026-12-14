import pytest

from native_runner.training.v4.train_imitation_cache import _cosine_lr


def test_cosine_warmup_decay_and_resume():
    options = dict(total=101, warmup=4, peak=3e-5, floor=3e-6)
    rates = [_cosine_lr(i, **options) for i in range(101)]
    assert rates[:4] == pytest.approx([7.5e-6, 1.5e-5, 2.25e-5, 3e-5])
    assert rates[4] == pytest.approx(3e-5)
    assert rates[52] == pytest.approx(1.65e-5)
    assert rates[-1] == pytest.approx(3e-6)
    assert all(a > b for a, b in zip(rates[4:-1], rates[5:], strict=True))
    assert [_cosine_lr(i, **options) for i in range(37, 101)] == rates[37:]


def test_cosine_without_warmup():
    assert _cosine_lr(0, total=1, warmup=0, peak=1, floor=0.1) == 1
    assert _cosine_lr(1, total=2, warmup=0, peak=1, floor=0.1) == 0.1


@pytest.mark.parametrize("step,warmup,floor", [(-1, 0, 0.1), (10, 0, 0.1), (0, 10, 0.1), (0, 0, 2)])
def test_cosine_rejects_invalid_plan(step, warmup, floor):
    with pytest.raises(ValueError):
        _cosine_lr(step, total=10, warmup=warmup, peak=1, floor=floor)
