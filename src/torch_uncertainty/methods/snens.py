from collections.abc import Callable, Iterable
from fnmatch import fnmatch

import torch
import torch.nn.functional as F
from einops import repeat
from torch import Tensor, nn
from torch.nn.modules.batchnorm import _BatchNorm, _NormBase
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler


class _SigNorm(nn.Module):
    def __init__(self, norm: nn.Module) -> None:
        """A modulation layer: a normalization layer with the scale ``sigmoid(gamma)`` and no shift.

        Only ``gamma`` (``weight``) is learned. The frozen constants ``k`` and ``beta`` (``bias``)
        are 1 and 0, unless the layer converts a pretrained one, see :class:`SNEns`.

        Args:
            norm: The normalization layer to convert. It must have a learnable scale.
        """
        super().__init__()
        scale = norm.weight.detach()
        shift = norm.bias.detach() if norm.bias is not None else torch.zeros_like(scale)
        if _is_untrained(norm):
            scale = torch.full_like(scale, 0.5)
        k = max(1.0, scale.abs().max().item() / 0.95)
        self.weight = nn.Parameter((scale.clamp(min=1e-3) / k).logit())
        self.register_buffer("k", torch.tensor(k, dtype=scale.dtype, device=scale.device))
        self.register_buffer("bias", shift.clone())

    def importance(self) -> Tensor:
        return self.weight.sigmoid()

    def scale(self) -> Tensor:
        return self.k * self.importance()


class _SigBN(_SigNorm):
    def __init__(self, bn: _BatchNorm) -> None:
        """:class:`_SigNorm` for BatchNorm. It keeps the running statistics of the original layer."""
        super().__init__(bn)
        # holds the running statistics; its forward is not used, see forward below
        self.norm = type(bn)(
            bn.num_features,
            bn.eps,
            bn.momentum,
            affine=False,
            track_running_stats=bn.track_running_stats,
            device=bn.weight.device,
            dtype=bn.weight.dtype,
        )
        self.norm.load_state_dict(bn.state_dict(), strict=False)

    def forward(self, x: Tensor) -> Tensor:
        n = self.norm  # the running statistics are updated as in torch's BatchNorm
        momentum = n.momentum
        if n.training and n.track_running_stats:
            n.num_batches_tracked.add_(1)
            momentum = momentum if momentum is not None else 1.0 / n.num_batches_tracked.item()
        stats = (
            (n.running_mean, n.running_var)
            if not n.training or n.track_running_stats
            else (None, None)
        )
        return F.batch_norm(
            x,
            *stats,
            self.scale(),
            self.bias,
            n.training or n.running_mean is None,
            momentum or 0.0,
            n.eps,
        )


class _SigLN(_SigNorm):
    def __init__(self, ln: nn.LayerNorm) -> None:
        """:class:`_SigNorm` for LayerNorm."""
        super().__init__(ln)
        self.normalized_shape, self.eps = ln.normalized_shape, ln.eps

    def forward(self, x: Tensor) -> Tensor:
        return F.layer_norm(x, self.normalized_shape, self.scale(), self.bias, self.eps)


class _Members(nn.ModuleList):
    """One module per member. The input holds the members' batches one after the other,
    ``(m b) ...``, and each member's module is applied to its own batch.
    """

    def forward(self, x: Tensor) -> Tensor:
        return torch.cat([m(c) for m, c in zip(self, x.chunk(len(self)), strict=True)])


class _TSNorm(_Members):
    def __init__(self, sig_norm: type[_SigNorm], norm: nn.Module, num_estimators: int) -> None:
        """One :class:`_SigNorm` per member."""
        super().__init__([sig_norm(norm) for _ in range(num_estimators)])


_SIG_NORMS = {
    nn.BatchNorm1d: _SigBN,
    nn.BatchNorm2d: _SigBN,
    nn.BatchNorm3d: _SigBN,
    nn.LayerNorm: _SigLN,
}


def _is_untrained(norm: nn.Module) -> bool:
    """Whether the scale is the same on every channel and the shift is 0, as after a default or a
    zero initialization.
    """
    weight, bias = norm.weight, norm.bias
    return bool((weight == weight.flatten()[0]).all()) and (bias is None or not bias.any())


def _snens_checks(core_model: nn.Module, num_estimators: int) -> None:
    """Refuse what SNEns cannot convert, before :attr:`core_model` is changed."""
    if num_estimators <= 0:
        raise ValueError(f"`num_estimators` must be greater than 0. Got {num_estimators}.")
    if not any(isinstance(m, nn.Linear) for m in core_model.modules()):
        raise ValueError("SNEns needs the model's head to be an `nn.Linear`.")
    found = False
    for m in core_model.modules():
        if type(m) in _SIG_NORMS:
            if m.weight is None:
                raise ValueError("SNEns needs normalization layers with a learnable scale.")
            found = True
        elif isinstance(m, _BatchNorm) or (
            isinstance(m, _NormBase | nn.GroupNorm | nn.LayerNorm) and m.weight is not None
        ):
            # a BatchNorm subclass may normalize differently (e.g. SyncBatchNorm), and any other
            # norm with a scale would stay shared by the members
            raise ValueError(
                f"SNEns supports BatchNorm1d/2d/3d and LayerNorm, not {type(m).__name__}."
            )
    if not found:
        raise ValueError("SNEns found no BatchNorm or LayerNorm layer in the model.")


def _replace_norms(module: nn.Module, num_estimators: int) -> None:
    for name, child in module.named_children():
        if type(child) in _SIG_NORMS:
            norms = _TSNorm(_SIG_NORMS[type(child)], child, num_estimators)
            if _is_untrained(child):  # trained from scratch: the members start apart
                for norm in norms:
                    nn.init.normal_(norm.weight)
            setattr(module, name, norms)
        elif not isinstance(child, _Members):
            _replace_norms(child, num_estimators)


class SNEns(nn.Module):
    def __init__(self, core_model: nn.Module, num_estimators: int) -> None:
        r"""SNEns: an ensemble whose members share every weight except their normalization layers
        and their heads.

        SNEns turns the BatchNorm and LayerNorm layers of :attr:`core_model` into modulation
        layers, one per member. A member's layer drops the shift and bounds the scale with a
        sigmoid: it computes :math:`\sigma(\gamma) \, \hat{x}`, where :math:`\hat{x}` is the
        normalized input and only :math:`\gamma` is learned. :math:`\sigma(\gamma)` is the
        importance of each channel for the member, see :meth:`importance`. The members share
        every channel and differ only in how they weight them. The regulariser of
        :class:`SNEnsLoss` controls how much the members' importances differ, through its
        temperature. The scales train with a higher learning rate and no weight decay, see
        :class:`SNEnsRecipe`.

        The method is meant to be trained from scratch. Each member's :math:`\gamma` is then drawn
        from :math:`\mathcal{N}(0, 1)`, so the members start apart. A layer counts as untrained
        when its scale is the same on every channel and its shift is 0, as after a default or a
        zero initialization.

        Converting a pretrained model is an addition to the method. A pretrained layer has a shift
        and scales outside :math:`(0, 1)`. To keep its function, the conversion reintroduces both
        as frozen constants, and the layer computes :math:`k \, \sigma(\gamma) \, \hat{x} + \beta`.
        For the pretrained scale :math:`s` and shift :math:`b`,
        :math:`k = \max(1, \max|s| / 0.95)`, :math:`\gamma = \mathrm{logit}(s / k)` and
        :math:`\beta = b`, so all members start equal. Every scale above ``1e-3`` is reproduced. A
        smaller or negative one becomes ``1e-3``. An untrained layer gets :math:`k = 1` and
        :math:`\beta = 0`.

        The last registered ``nn.Linear`` becomes one head per member: a modulation layer
        (BatchNorm1d) with :math:`\gamma = 0`, followed by a new linear layer. The heads start from
        scratch, so a converted model keeps the function of its backbone but not its predictions,
        and needs fine-tuning. The wrapped model starts in the training mode of :attr:`core_model`.

        Args:
            core_model: The model to wrap. It is changed in place.
            num_estimators: Number of ensemble members.

        Raises:
            ValueError: If :attr:`num_estimators` is not positive, or if :attr:`core_model` has no
                ``nn.Linear``, no BatchNorm or LayerNorm, a BatchNorm or LayerNorm without a
                learnable scale, or another normalization layer with a learnable scale, such as
                GroupNorm or SyncBatchNorm. :attr:`core_model` is then left unchanged.

        Note:
            The input is repeated for every member, and the output holds the members' logits one
            after the other, ``(m b) c``. For training with
            :class:`~torch_uncertainty.routines.ClassificationRoutine`, set
            ``format_batch_fn=RepeatTarget(num_repeats=num_estimators)`` and ``is_ensemble=True``.

        Warning:
            Every normalization layer splits its input into the members' batches along the first
            dimension, so the model must be batch first. BatchNorm statistics are not synchronized
            across devices.

        Example:
            Training from scratch, with the paper's recipe for ResNet-18 on CIFAR-10:

            >>> model = SNEns(resnet(in_channels=3, num_classes=10, arch=18, style="cifar"), 4)
            >>> routine = ClassificationRoutine(
            ...     model,
            ...     num_classes=10,
            ...     loss=SNEnsLoss(tau=0.1, reg_weight=1e-2, reg_on=["layer*.bn2"]),
            ...     is_ensemble=True,
            ...     format_batch_fn=RepeatTarget(num_repeats=4),
            ...     optim_recipe=SNEnsRecipe(
            ...         partial(torch.optim.SGD, lr=0.05, momentum=0.9, weight_decay=5e-4),
            ...         partial(torch.optim.lr_scheduler.MultiStepLR, milestones=[25, 50]),
            ...     ),
            ... )

            Fine-tuning a trained model: load its weights, then wrap it. The paper fine-tunes for
            25 epochs with ``SNEnsLoss(tau=0.1, reg_weight=1e-4, reg_on=["layer*.bn2"])`` and
            ``SNEnsRecipe(partial(torch.optim.Adam, lr=1e-3, weight_decay=1e-4),
            partial(torch.optim.lr_scheduler.CosineAnnealingLR, T_max=25))``.

            >>> core_model = resnet(in_channels=3, num_classes=10, arch=18, style="cifar")
            >>> core_model.load_state_dict(torch.load("single.pt"))
            >>> model = SNEns(core_model, num_estimators=4)

        Reference:
            Suteu & Serban. Controllable Diversity in Normalization-Based Implicit Ensembles via
            Softmax-Temperature Modulation. TMLR 2026. https://openreview.net/forum?id=Jk5B1JFrPK.

            Its Appendix A.5 gives the settings for other models, such as the layers that
            ``reg_on`` should select. Its repository, https://github.com/xapharius/TSsNorm, holds
            the hyperparameters of every CNN experiment of the paper.
        """
        super().__init__()
        _snens_checks(core_model, num_estimators)
        training = core_model.training
        self.core_model, self.num_estimators = core_model, num_estimators
        self._make_heads()
        _replace_norms(core_model, num_estimators)
        self.norms = [m for m in core_model.modules() if isinstance(m, _TSNorm)]
        self.train(training)

    def _make_heads(self) -> None:
        name = next(
            n
            for n, m in reversed(list(self.core_model.named_modules()))
            if isinstance(m, nn.Linear)
        )
        parent, _, attr = name.rpartition(".")
        old = self.core_model.get_submodule(name)
        factory = {"device": old.weight.device, "dtype": old.weight.dtype}
        heads = _Members(
            nn.Sequential(
                _SigBN(nn.BatchNorm1d(old.in_features, **factory)),
                nn.Linear(old.in_features, old.out_features, old.bias is not None, **factory),
            )
            for _ in range(self.num_estimators)
        )
        setattr(self.core_model.get_submodule(parent), attr, heads)

    def forward(self, x: Tensor) -> Tensor:
        return self.core_model(repeat(x, "b ... -> (m b) ...", m=self.num_estimators))

    def scalers(self) -> list[nn.Parameter]:
        """The members' scale logits in the backbone, the parameters of :class:`SNEnsRecipe`'s
        second group. The heads' norms are not included.
        """
        return [p for norms in self.norms for p in norms.parameters()]

    def importance(self) -> Tensor:
        """The importance of every backbone channel for every member, a ``[members, channels]``
        tensor. The layers are concatenated, so a similarity between two rows weighs each layer by
        its width. The paper's similarity averages over the layers instead.
        """
        return torch.stack(
            [
                torch.cat([norms[i].importance().flatten() for norms in self.norms])
                for i in range(self.num_estimators)
            ]
        ).detach()


def snens(core_model: nn.Module, num_estimators: int) -> SNEns:
    """SNEns wrapper for a model.

    Args:
        core_model: The model to wrap. It is changed in place.
        num_estimators: Number of ensemble members.

    Returns:
        SNEns: SNEns wrapper for the :attr:`core_model`.
    """
    return SNEns(core_model, num_estimators)


class SNEnsLoss(nn.Module):
    def __init__(
        self,
        inner_loss: nn.Module | None = None,
        tau: float = 0.1,
        reg_weight: float = 1e-2,
        reg_on: list[str] | None = None,
        model: SNEns | None = None,
    ) -> None:
        r"""The loss of SNEns: the inner loss plus a diversity regulariser.

        The regulariser is

        .. math::
            R = \sum_{l, c} \sum_m \log \mathrm{softmax}_m\left(\sigma(\gamma_{l, m, c}) / \tau\right)

        over the regularised layers :math:`l`, their channels :math:`c` and the members :math:`m`.
        Minimising it moves each channel's importance towards the members that already lead on it.
        A low :attr:`tau` drives each channel towards one member, a high one lets the members share
        it.

        Args:
            inner_loss: The loss on the members' logits. Defaults to ``nn.CrossEntropyLoss()``.
            tau: Temperature of the softmax. Defaults to ``0.1``.
            reg_weight: Weight of the regulariser. Defaults to ``1e-2``, the paper's value for
                training from scratch. The paper fine-tunes with ``1e-4``.
            reg_on: Name patterns of the regularised norms in the wrapped model, such as
                ``["layer*.bn2"]``. ``None`` regularises every backbone norm. Defaults to ``None``.
            model: The :class:`SNEns` model. The classification routine sets it. Defaults to
                ``None``.

        Raises:
            ValueError: If :attr:`tau` is not positive or :attr:`reg_weight` is negative.

        Note:
            :math:`R` is at most :math:`-C M \log M` for :math:`C` regularised channels and
            :math:`M` members, its value when all members are equal. The loss, which the routine
            logs as the training loss, is therefore usually negative.
        """
        super().__init__()
        if tau <= 0:
            raise ValueError(f"`tau` must be greater than 0. Got {tau}.")
        if reg_weight < 0:
            raise ValueError(f"`reg_weight` must be non-negative. Got {reg_weight}.")
        self.inner_loss = inner_loss if inner_loss is not None else nn.CrossEntropyLoss()
        self.tau, self.reg_weight, self.reg_on = tau, reg_weight, reg_on
        self.norms = None
        if model is not None:
            self.set_model(model)

    def set_model(self, model: SNEns) -> None:
        """Find the regularised norms of :attr:`model`.

        Args:
            model: The :class:`SNEns` model.

        Raises:
            TypeError: If :attr:`model` is not an :class:`SNEns`.
            ValueError: If no norm of :attr:`model` matches ``reg_on``.
        """
        if not isinstance(model, SNEns):
            raise TypeError(f"SNEnsLoss needs an SNEns model. Got {type(model).__name__}.")
        self.norms = [
            m
            for name, m in model.core_model.named_modules()
            if isinstance(m, _TSNorm)
            and (self.reg_on is None or any(fnmatch(name, p) for p in self.reg_on))
        ]
        if not self.norms:
            raise ValueError(f"No normalization layer matches `reg_on`={self.reg_on}.")

    def regularizer(self) -> Tensor:
        """The regulariser :math:`R` at the current scales.

        Raises:
            RuntimeError: If no model was set.
        """
        if self.norms is None:
            raise RuntimeError("SNEnsLoss has no model. Pass one, or call set_model.")
        return sum(
            F.log_softmax(torch.stack([n.importance() for n in norms]) / self.tau, dim=0).sum()
            for norms in self.norms
        )

    def forward(self, logits: Tensor, targets: Tensor) -> Tensor:
        """The inner loss plus :attr:`reg_weight` times the regulariser.

        Args:
            logits: The members' logits, ``(m b) c``.
            targets: The repeated targets, ``(m b)``.
        """
        return self.inner_loss(logits, targets) + self.reg_weight * self.regularizer()


class SNEnsRecipe:
    def __init__(
        self,
        optimizer: Callable[[Iterable], Optimizer],
        lr_scheduler: Callable[[Optimizer], LRScheduler] | None = None,
        lr_mul: float = 100.0,
    ) -> None:
        """The optimization recipe of SNEns: one optimizer with two parameter groups.

        The scales of the backbone norms (:meth:`SNEns.scalers`) train at :attr:`lr_mul` times the
        learning rate and without weight decay. Everything else, the heads included, follows
        :attr:`optimizer`. Pass the recipe as ``optim_recipe`` to the routine.

        Args:
            optimizer: Builds the optimizer from the parameter groups, e.g.
                ``partial(torch.optim.SGD, lr=0.05, momentum=0.9, weight_decay=5e-4)``.
            lr_scheduler: Builds the scheduler from the optimizer. Defaults to ``None``.
            lr_mul: Learning-rate multiplier of the scales. Defaults to ``100``.

        Raises:
            ValueError: If :attr:`lr_mul` is not positive.

        Warning:
            In a config file, set the recipe under ``routine.optim_recipe`` and leave out the
            top-level ``optimizer`` and ``lr_scheduler``. With those, Lightning's CLI replaces the
            recipe and trains a single parameter group. Override the learning rate with
            ``--routine.optim_recipe.init_args.optimizer.init_args.lr``. A scheduler that sets
            absolute learning rates, such as ``OneCycleLR`` with a single ``max_lr``, also undoes
            :attr:`lr_mul`. Give it one value per group.
        """
        if lr_mul <= 0:
            raise ValueError(f"`lr_mul` must be greater than 0. Got {lr_mul}.")
        self.optimizer, self.lr_scheduler, self.lr_mul = optimizer, lr_scheduler, lr_mul

    def __call__(self, model: SNEns) -> Optimizer | dict:
        """Build the optimizer, and the scheduler if one is given, for :attr:`model`.

        Args:
            model: The :class:`SNEns` model.

        Returns:
            Optimizer | dict: The optimizer, or a dict with the optimizer and the scheduler.

        Raises:
            TypeError: If :attr:`model` is not an :class:`SNEns`.
        """
        if not isinstance(model, SNEns):
            raise TypeError(f"SNEnsRecipe needs an SNEns model. Got {type(model).__name__}.")
        scalers = {id(p) for p in model.scalers()}
        optimizer = self.optimizer(
            [
                {"params": [p for p in model.parameters() if id(p) not in scalers]},
                {"params": model.scalers(), "weight_decay": 0.0},
            ]
        )
        group = optimizer.param_groups[1]
        group["lr"] = group["lr"] * self.lr_mul  # a new value: a tensor lr is shared by the groups
        if self.lr_scheduler is None:
            return optimizer
        return {"optimizer": optimizer, "lr_scheduler": self.lr_scheduler(optimizer)}
