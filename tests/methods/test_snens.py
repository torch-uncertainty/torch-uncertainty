import math
from copy import deepcopy
from functools import partial
from pathlib import Path

import pytest
import torch
from torch import nn

from tests._dummies import DummyClassificationDataModule
from torch_uncertainty import TUTrainer
from torch_uncertainty.methods import SNEns, SNEnsLoss, SNEnsRecipe, snens
from torch_uncertainty.methods.snens import _Members, _SigBN, _SigLN, _TSNorm
from torch_uncertainty.routines import ClassificationRoutine
from torch_uncertainty.transforms import RepeatTarget


class _DummyModel(nn.Module):
    def __init__(
        self, norm: type[nn.Module] = nn.BatchNorm2d, in_channels: int = 3, num_classes: int = 5
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, 4, 3)
        self.bn = norm(4)
        self.ln = nn.LayerNorm(4)
        self.fc = nn.Linear(4, num_classes)

    def feats(self, x):
        return self.ln(self.bn(self.conv(x)).mean((2, 3)))

    def forward(self, x):
        return self.fc(self.feats(x))


def _trained(norm: nn.Module, scale=(2.0, 0.5, -0.3, 1e-4)) -> nn.Module:
    """Give a norm trained-looking values: by default scales above 1, below 0 and tiny."""
    norm.weight.data = torch.tensor(scale)
    if norm.bias is not None:
        norm.bias.data = torch.tensor([0.1, -0.2, 0.3, 0.0])
    return norm


def _member(model: SNEns, i: int) -> nn.Module:
    """Member ``i`` of ``model`` alone: every per-member module replaced by its ``i``-th entry."""
    core = deepcopy(model.core_model)
    for name, module in list(core.named_modules()):
        if isinstance(module, _Members):
            parent, _, attr = name.rpartition(".")
            setattr(core.get_submodule(parent), attr, module[i])
    return core


@pytest.fixture
def img_input() -> torch.Tensor:
    return torch.rand((6, 3, 5, 5))


class TestSNEns:
    def test_wrap(self) -> None:
        model = snens(_DummyModel(), num_estimators=3)
        assert isinstance(model, SNEns)
        assert isinstance(model.core_model.bn, _TSNorm)
        assert isinstance(model.core_model.ln, _TSNorm)
        assert all(isinstance(n, _SigBN) for n in model.core_model.bn)
        assert all(isinstance(n, _SigLN) for n in model.core_model.ln)
        assert len(model.norms) == 2
        heads = model.core_model.fc
        assert isinstance(heads, _Members)
        assert len(heads) == 3
        assert all(isinstance(h[0], _SigBN) and isinstance(h[1], nn.Linear) for h in heads)
        # untrained norms: members drawn apart, no shift, k = 1; heads' norms at gamma = 0
        bn = model.core_model.bn
        assert not torch.equal(bn[0].weight, bn[1].weight)
        assert all(n.k == 1 and not n.bias.any() for n in bn)
        assert all(not h[0].weight.any() for h in heads)
        assert len(model.scalers()) == 6
        # a zero-initialized norm is untrained too
        core_model = _DummyModel()
        nn.init.zeros_(core_model.bn.weight)
        bn = SNEns(core_model, num_estimators=2).core_model.bn
        assert not torch.equal(bn[0].weight, bn[1].weight)
        # the wrapped model starts in the mode of the core model
        model = SNEns(_DummyModel().eval(), num_estimators=2)
        assert not any(m.training for m in model.modules())

    def test_forward(self, img_input) -> None:
        model = SNEns(_DummyModel(), num_estimators=3)
        for training in (True, False):
            model.train(training)
            members = [_member(model, i) for i in range(3)]
            logits = model(img_input)
            assert logits.shape == (18, 5)
            for chunk, member in zip(logits.chunk(3), members, strict=True):
                torch.testing.assert_close(chunk, member(img_input))
        assert model.importance().shape == (3, 8)

    def test_conversion(self, img_input) -> None:
        model = _DummyModel().eval()
        _trained(model.bn)
        _trained(model.ln)
        model.bn.running_mean.uniform_()
        model.bn.running_var.uniform_(0.5, 2)
        bn, ln = _SigBN(model.bn).eval(), _SigLN(model.ln)
        assert bn.k.item() == pytest.approx(2.0 / 0.95)
        assert torch.equal(bn.norm.running_mean, model.bn.running_mean)
        x = model.conv(img_input)
        kept = torch.tensor([True, True, False, False])  # negative and tiny scales are not kept
        torch.testing.assert_close(bn(x)[:, kept], model.bn(x)[:, kept])
        x = torch.rand(6, 4)
        torch.testing.assert_close(ln(x)[:, kept], model.ln(x)[:, kept])
        # with all scales kept, the backbone keeps its function and the members start equal
        _trained(model.bn, (2.0, 0.5, 0.3, 1.2))
        _trained(model.ln, (0.9, 0.1, 1.5, 0.4))
        feats = model.feats(img_input)
        wrapped = SNEns(model, num_estimators=2)
        torch.testing.assert_close(
            wrapped.core_model.feats(img_input.repeat(2, 1, 1, 1)), feats.repeat(2, 1)
        )

    @pytest.mark.parametrize("kwargs", [{}, {"track_running_stats": False}, {"momentum": None}])
    def test_bn_variants(self, kwargs) -> None:
        bn = _trained(nn.BatchNorm2d(4, **kwargs), (2.0, 0.5, 0.3, 1.2))
        sig_bn = _SigBN(bn)
        for training in (True, True, False):
            bn.train(training)
            sig_bn.train(training)
            x = torch.rand(6, 4, 3, 3)
            torch.testing.assert_close(sig_bn(x), bn(x))
        if bn.track_running_stats:
            torch.testing.assert_close(sig_bn.norm.running_mean, bn.running_mean)
            assert sig_bn.norm.num_batches_tracked == bn.num_batches_tracked
        assert not _SigLN(nn.LayerNorm(4, bias=False)).bias.any()

    def test_state_dict(self, img_input) -> None:
        core_model = _DummyModel()
        _trained(core_model.bn)
        model = SNEns(core_model, num_estimators=3)
        model(img_input)  # update the running statistics
        model.eval()
        loaded = SNEns(_DummyModel(), num_estimators=3).eval()
        loaded.load_state_dict(model.state_dict())
        torch.testing.assert_close(loaded(img_input), model(img_input))

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="greater than 0"):
            SNEns(_DummyModel(), 0)
        with pytest.raises(ValueError, match="Linear"):
            SNEns(nn.Sequential(nn.Conv2d(3, 4, 3), nn.BatchNorm2d(4)), 2)
        with pytest.raises(ValueError, match="no BatchNorm"):
            SNEns(nn.Sequential(nn.Linear(4, 4)), 2)
        with pytest.raises(ValueError, match="learnable scale"):
            SNEns(_DummyModel(partial(nn.BatchNorm2d, affine=False)), 2)
        for norm, name in [
            (nn.SyncBatchNorm, "SyncBatchNorm"),
            (partial(nn.GroupNorm, 2), "GroupNorm"),
            (partial(nn.InstanceNorm2d, affine=True), "InstanceNorm2d"),
        ]:
            core_model = _DummyModel(norm)
            with pytest.raises(ValueError, match=f"not {name}"):
                SNEns(core_model, 2)
            assert type(core_model.fc) is nn.Linear  # left unchanged
            assert type(core_model.ln) is nn.LayerNorm
        # a norm without parameters that works per sample can be shared
        SNEns(_DummyModel(nn.InstanceNorm2d), 2)


class TestSNEnsLoss:
    def test_main(self, img_input) -> None:
        model = SNEns(_DummyModel(), num_estimators=3)
        loss = SNEnsLoss(tau=0.1, reg_weight=0.5, reg_on=["bn"], model=model)
        assert loss.norms == [model.core_model.bn]
        logits, targets = model(img_input), torch.randint(0, 5, (18,))
        value = loss(logits, targets)
        expected = nn.functional.cross_entropy(logits, targets) + 0.5 * loss.regularizer()
        torch.testing.assert_close(value, expected)
        assert len(SNEnsLoss(model=model).norms) == 2
        # equal members: R = -C M log M, at its maximum
        bn = model.core_model.bn
        with torch.no_grad():
            for norm in bn:
                norm.weight.zero_()
        assert loss.regularizer().item() == pytest.approx(-4 * 3 * math.log(3))
        # descent raises the leading member and lowers the last one
        with torch.no_grad():
            for i, norm in enumerate(bn):
                norm.weight.fill_(float(i))
        grads = torch.autograd.grad(loss.regularizer(), [n.weight for n in bn])
        assert (grads[2] < 0).all()
        assert (grads[0] > 0).all()

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="`tau`"):
            SNEnsLoss(tau=0)
        with pytest.raises(ValueError, match="`reg_weight`"):
            SNEnsLoss(reg_weight=-1)
        with pytest.raises(RuntimeError, match="no model"):
            SNEnsLoss().regularizer()
        with pytest.raises(TypeError, match="SNEns model"):
            SNEnsLoss().set_model(_DummyModel())
        with pytest.raises(ValueError, match="matches"):
            SNEnsLoss(reg_on=["nothing"], model=SNEns(_DummyModel(), 2))


class TestSNEnsRecipe:
    def test_main(self) -> None:
        model = SNEns(_DummyModel(), num_estimators=3)
        sgd = partial(torch.optim.SGD, lr=0.1, momentum=0.9, weight_decay=5e-4)
        optimizer = SNEnsRecipe(sgd)(model)
        rest, scales = optimizer.param_groups
        assert (rest["lr"], rest["weight_decay"]) == (0.1, 5e-4)
        assert (scales["lr"], scales["weight_decay"]) == (pytest.approx(10.0), 0.0)
        assert len(scales["params"]) == len(model.scalers())
        assert len(rest["params"]) + len(scales["params"]) == len(list(model.parameters()))
        recipe = SNEnsRecipe(sgd, partial(torch.optim.lr_scheduler.StepLR, step_size=1), lr_mul=10)
        out = recipe(model)
        assert out["optimizer"].param_groups[1]["lr"] == pytest.approx(1.0)
        assert isinstance(out["lr_scheduler"], torch.optim.lr_scheduler.StepLR)
        # a tensor learning rate is shared by the groups, and only the scales' one is multiplied
        optimizer = SNEnsRecipe(partial(torch.optim.SGD, lr=torch.tensor(0.1)))(model)
        assert [float(g["lr"]) for g in optimizer.param_groups] == pytest.approx([0.1, 10.0])

    def test_errors(self) -> None:
        with pytest.raises(ValueError, match="`lr_mul`"):
            SNEnsRecipe(torch.optim.SGD, lr_mul=0)
        with pytest.raises(TypeError, match="SNEns model"):
            SNEnsRecipe(torch.optim.SGD)(_DummyModel())

    def test_routine(self) -> None:
        trainer = TUTrainer(
            accelerator="cpu",
            max_epochs=1,
            limit_train_batches=1,
            limit_val_batches=1,
            limit_test_batches=1,
            enable_checkpointing=False,
            logger=False,
        )
        dm = DummyClassificationDataModule(
            root=Path(), batch_size=16, num_classes=2, num_images=100, eval_ood=True
        )
        core_model = _DummyModel(in_channels=dm.num_channels, num_classes=dm.num_classes)
        model = SNEns(core_model, num_estimators=2)
        loss = SNEnsLoss()
        routine = ClassificationRoutine(
            model,
            num_classes=dm.num_classes,
            loss=loss,
            is_ensemble=True,
            format_batch_fn=RepeatTarget(2),
            optim_recipe=SNEnsRecipe(partial(torch.optim.SGD, lr=0.1)),
            eval_ood=True,
        )
        assert loss.norms is not None
        scales = [p.clone() for p in model.scalers()]
        trainer.fit(routine, dm)
        trainer.test(routine, dm)
        assert all(not torch.equal(p, q) for p, q in zip(model.scalers(), scales, strict=True))
