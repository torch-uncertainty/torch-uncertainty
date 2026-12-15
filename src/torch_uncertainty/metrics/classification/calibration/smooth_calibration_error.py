import logging
from typing import Literal

import matplotlib.pyplot as plt
import torch
from torch import Tensor
from torchmetrics import Metric
from torchmetrics.utilities.data import dim_zero_cat
from torchmetrics.utilities.plot import _PLOT_OUT_TYPE

from .smooth_calibration_kernels import LogitGaussianKernel, ReflectedGaussianKernel


class SmoothCalibrationError(Metric):
    is_differentiable: bool | None = False
    higher_is_better: bool | None = False
    full_state_update: bool | None = False

    confidences: list[Tensor]
    accuracies: list[Tensor]
    final_bandwidth: float | None = None

    def __init__(
        self,
        kernel_type: Literal["logit", "reflected"] = "logit",
        bandwidth: float | Literal["auto"] = "auto",
        eps: float = 0.001,
        mesh_pts: int = 200,
        refine_steps: int = 10,
        **kwargs,
    ):
        r"""Smooth Expected Calibration Error (SmECE).

        This metric implements the Kernel Density Estimation based ECE proposed by
        Błasiok & Nakkiran (2023). It addresses the limitations of the standard binned
        ECE — bin-edge effects, poor resolution for overconfident models — by replacing
        the histogram with a kernel density estimate of the residuals.

        Given top-class confidences :math:`\hat{p}_i \in [0, 1]` and accuracies
        :math:`a_i \in \{0, 1\}`, define the kernel-smoothed conditional gap

        .. math::
            r_h(t) = \frac{\sum_{i=1}^{N} K_h(t, \hat{p}_i) (\hat{p}_i - a_i)}
                          {\sum_{i=1}^{N} K_h(t, \hat{p}_i)},

        where :math:`K_h` is a kernel of bandwidth :math:`h`. The Smooth ECE is then

        .. math::
            \text{SmECE} = \int_0^1 |r_h(t)| \, \hat{f}(t) \, \mathrm{d}t,

        with :math:`\hat{f}(t) = \tfrac{1}{N}\sum_i K_h(t, \hat{p}_i)` the kernel
        density of confidences. The bandwidth :math:`h` can be fixed or selected
        adaptively via a fixed-point binary search.

        Args:
            kernel_type: The kernel to use. Choose between:
            - ``'logit'``: Applies a Gaussian kernel in log-odds space. This
                effectively uses an adaptive bandwidth that is narrower near 1.0,
                making it ideal for modern overconfident models. (Default)
            - ``'reflected'``: Applies a Gaussian kernel in probability space
                with reflections at 0 and 1 to prevent boundary bias.

                Note that relplot's original implementation uses ``'reflected'`` by default.
            bandwidth: The kernel bandwidth :math:`h`. If set to
                ``'auto'``, it uses a fixed-point binary search to find a bandwidth
                consistent with the error level. Defaults to ``'auto'``.
            eps: The tolerance for the binary search when
                bandwidth is ``'auto'``. Defaults to ``0.001``.
            mesh_pts: The base number of points for the grid
                discretization. The actual number may be higher depending on the
                bandwidth. Defaults to ``200``.
            refine_steps: Number of binary search iterations for
                the ``'auto'`` bandwidth. Defaults to ``10``.
            **kwargs: Additional arguments for the :class:`torchmetrics.Metric` base.

        Note:
            In the multiclass case, this metric evaluates the calibration of the
            maximum probability (top-label calibration). In the binary case, it
            evaluates the calibration of the predicted class (i.e., using
            :math:`\max(p, 1-p)`).

        Note:
            This implementation has been tested on a use case and provides the same values
            as relplot's original implementation (to 6 significant figures).

        References:
            - Błasiok, J. & Nakkiran, P. Smooth ECE: Principled Reliability
              Diagrams via Kernel Smoothing. ICLR 2024.
        """
        super().__init__(**kwargs)
        if kernel_type not in ["logit", "reflected"]:
            raise ValueError(f"kernel_type must be 'logit' or 'reflected'. Got {kernel_type}.")
        if not isinstance(bandwidth, float) and bandwidth != "auto":
            raise ValueError(f"Invalid bandwidth: {bandwidth}.")

        self.kernel_type = kernel_type
        self.bandwidth = bandwidth
        self.eps = eps
        self.mesh_pts = mesh_pts
        self.refine_steps = refine_steps

        self.add_state("confidences", default=[], dist_reduce_fx="cat")
        self.add_state("accuracies", default=[], dist_reduce_fx="cat")

    def update(self, preds: Tensor, target: Tensor) -> None:  # pyrefly: ignore[bad-override]
        """Update the state with predictions and targets.

        Args:
            preds: Predictions from the model.
                - Multiclass: Shape ``(N, C)`` (logits or probabilities).
                - Binary: Shape ``(N,)`` or ``(N, 1)`` (logits or probabilities).

            target: Ground truth labels.
                - Multiclass: Shape ``(N,)`` containing class indices.
                - Binary: Shape ``(N,)`` containing 0 or 1.
        """
        if preds.ndim == 1 or (preds.ndim == 2 and preds.shape[1] == 1):
            preds = preds.view(-1)
            target = target.view(-1)

            if preds.max() > 1.0 or preds.min() < 0.0:  # coverage: ignore
                logging.warning("Smooth ECE: the inputs are not probabilities, applying sigmoid.")
                probs = torch.sigmoid(preds)
            else:
                probs = preds

            conf = torch.where(probs >= 0.5, probs, 1.0 - probs)
            pred_labels = (probs >= 0.5).long()
            acc = (pred_labels == target).float()
        else:
            if preds.max() > 1.0 or preds.min() < 0.0:  # coverage: ignore
                logging.warning("Smooth ECE: the inputs are not probabilities, applying softmax.")
                preds = torch.softmax(preds, dim=-1)
            conf, pred_labels = torch.max(preds, dim=-1)
            acc = (pred_labels == target).view(-1).float()

        self.confidences.append(conf)
        self.accuracies.append(acc)

    def _kernel_and_grid(
        self, conf: Tensor, bandwidth: float
    ) -> tuple[LogitGaussianKernel | ReflectedGaussianKernel, Tensor]:
        """Use the same smoothing grid for the metric and the reliability diagram."""
        num_smooth_points = max(int(10 / bandwidth), self.mesh_pts)
        t = torch.linspace(0, 1, num_smooth_points, device=conf.device)
        if self.kernel_type == "logit":
            return LogitGaussianKernel(bandwidth), t
        return ReflectedGaussianKernel(bandwidth), t

    def _compute_smooth_ece(self, conf: Tensor, acc: Tensor, bandwidth: float) -> Tensor:
        kernel, t = self._kernel_and_grid(conf, bandwidth)
        residuals = conf - acc
        ys, dens = kernel.smooth(conf, residuals, t)
        ys, dens = ys.float(), dens.float()

        valid_mask = dens > 1e-8
        rs = torch.zeros_like(ys)
        rs[valid_mask] = torch.abs(ys[valid_mask])
        return torch.sum(rs * dens) / (dens.sum() + 1e-8)

    def _search_bandwidth(self, conf: Tensor, acc: Tensor) -> float:
        def check_smooth_ece(alpha: float) -> bool:
            if alpha < self.eps:  # coverage: ignore
                return True
            return alpha < self.eps or alpha < self._compute_smooth_ece(conf, acc, alpha).item()

        start, end = 1.0, 0.0
        if check_smooth_ece(start):  # coverage: ignore
            return start

        for _ in range(self.refine_steps):
            midpoint = (start + end) / 2.0
            if check_smooth_ece(midpoint):
                end = midpoint
            else:
                start = midpoint
        return start

    def _resolve_bandwidth(self, conf: Tensor, acc: Tensor) -> float:
        """Select the bandwidth for the current observations."""
        if isinstance(self.bandwidth, float):
            return self.bandwidth
        return self._search_bandwidth(conf, acc)

    def compute(self) -> Tensor:
        """Compute the Smooth ECE based on the accumulated state.

        Returns:
            Tensor: The scalar SmECE value.
        """
        conf = dim_zero_cat(self.confidences).detach()
        acc = dim_zero_cat(self.accuracies).detach()

        self.final_bandwidth = self._resolve_bandwidth(conf, acc)
        logging.info("Selected bandwidth: %s", self.final_bandwidth)
        return self._compute_smooth_ece(conf, acc, self.final_bandwidth)

    def plot(self, title: str = "Smoothed Reliability Diagram") -> _PLOT_OUT_TYPE:
        """Plot smoothed accuracy and confidence density with the metric's bandwidth.

        Following Appendix A of Błasiok & Nakkiran (2024), the curve smooths the
        observed outcomes directly. It is hidden where the confidence density
        falls below 1% of its peak to avoid extrapolating into sparse regions.

        Args:
            title: Title of the reliability diagram.

        Returns:
            The figure and the two axes for accuracy and confidence density.
        """
        if len(self.confidences) == 0:
            raise ValueError("Call update() with predictions and targets before plotting.")

        conf = dim_zero_cat(self.confidences).detach().float()
        acc = dim_zero_cat(self.accuracies).detach()
        kernel, t = self._kernel_and_grid(conf, self._resolve_bandwidth(conf, acc))
        # A fixed density offset would create artificial peaks near the logit boundaries.
        accuracy, density = kernel.smooth(conf, acc, t, eps=torch.finfo(conf.dtype).tiny)
        accuracy = accuracy.masked_fill(density < 0.01 * density.max(), torch.nan)
        x = t * 100
        density = density / torch.trapezoid(density, x)
        x, accuracy, density = x.cpu().numpy(), accuracy.cpu().numpy(), density.cpu().numpy()

        fig, axes = plt.subplots(
            2,
            1,
            sharex=True,
            figsize=(6, 7),
            gridspec_kw={"height_ratios": [4, 1]},
            layout="constrained",
        )
        top, bottom = axes
        # A narrow kernel can leave a single supported point in a confidence region.
        top.plot(x, accuracy * 100, ".-", markersize=4, zorder=3, label="Smoothed accuracy")
        top.plot([0, 100], [0, 100], "--", color="gray", label="Perfect calibration")
        top.set(title=title, ylabel="Success Rate (%)", xlim=(0, 100), ylim=(0, 100))
        top.legend(loc="upper left")
        bottom.plot(x, density)
        bottom.fill_between(x, density, alpha=0.2)
        bottom.set(xlabel="Top-class Confidence (%)", ylabel="Density", ylim=(0, None))
        return fig, axes
