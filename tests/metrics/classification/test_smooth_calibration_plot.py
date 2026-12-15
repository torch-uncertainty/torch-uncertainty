from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from torch_uncertainty.metrics.classification import SmoothCalibrationError


@pytest.mark.parametrize("kernel", ["logit", "reflected"])
def test_smoothed_outcomes_and_density(kernel: Literal["logit", "reflected"]) -> None:
    """Equal confidences give the same empirical success rate across the supported grid."""
    metric = SmoothCalibrationError(kernel_type=kernel, bandwidth=0.05, mesh_pts=201)
    metric.update(torch.tensor([0.2, 0.8, 0.8, 0.2]), torch.tensor([0, 1, 0, 0]))
    before = metric.compute()
    fig, axes = metric.plot(title="Validation set")
    try:
        reliability, density = axes
        assert reliability.get_title() == "Validation set"
        x, y = reliability.lines[0].get_data()
        xd, yd = density.lines[0].get_data()
        np.testing.assert_array_equal(x, xd)
        assert np.isfinite(y).any()
        assert np.isnan(y[0])
        np.testing.assert_allclose(y[np.isfinite(y)], 75, atol=1e-3)
        assert xd[yd.argmax()] == pytest.approx(80, abs=1)
        assert (yd >= 0).all()
        assert torch.trapezoid(torch.as_tensor(yd), torch.as_tensor(xd)).item() == pytest.approx(
            1, abs=1e-5
        )
        torch.testing.assert_close(metric.compute(), before)
    finally:
        plt.close(fig)


def test_plot_uses_current_predictions() -> None:
    """Recompute the automatic bandwidth after further multiclass updates."""
    metric = SmoothCalibrationError(kernel_type="reflected", mesh_pts=51)
    preds = torch.tensor([[0.1, 0.8, 0.1]])
    metric.update(preds, torch.tensor([0]))
    metric.compute()
    metric.update(preds.repeat(3, 1), torch.ones(3, dtype=torch.long))
    fig, axes = metric.plot()
    try:
        x, y = axes[0].lines[0].get_data()
        metric.compute()
        assert metric.final_bandwidth is not None
        assert len(x) == max(metric.mesh_pts, int(10 / metric.final_bandwidth))
        assert y[np.abs(x - 80).argmin()] == pytest.approx(75, abs=1e-3)
    finally:
        plt.close(fig)


def test_plot_requires_observations() -> None:
    """Report an empty state before creating any figure."""
    metric = SmoothCalibrationError()
    with pytest.raises(ValueError, match="update"):
        metric.plot()
