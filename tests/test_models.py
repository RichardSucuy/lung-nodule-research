"""Pruebas unitarias en CPU para `lung_nodule.models` y `lung_nodule.losses` (Sub-hito 6.2)."""

from __future__ import annotations

import pytest
import torch
import torch.nn as nn

from lung_nodule.losses import (
    compute_m1_loss,
    compute_m2_loss,
    soft_dice_loss_positives_only,
)
from lung_nodule.models import (
    LungNoduleUNet3D,
    count_trainable_parameters,
    enable_mc_dropout,
)

TINY_CHANNELS = (8, 16, 32, 64)


def test_m1_and_m2_output_shapes_and_parameter_counts() -> None:
    """Valida shapes exactos para M1 (1 canal) y M2 (5 canales) en cubos (2, C, 64, 64, 64)."""
    m1 = LungNoduleUNet3D(mode="m1", channels=TINY_CHANNELS, dropout_p=0.0)
    m2 = LungNoduleUNet3D(mode="m2", channels=TINY_CHANNELS, dropout_p=0.2)

    x1 = torch.randn(2, 1, 64, 64, 64)
    x2 = torch.randn(2, 5, 64, 64, 64)

    out1 = m1(x1)
    out2 = m2(x2)

    assert out1.seg_logits.shape == (2, 1, 64, 64, 64)
    assert out1.cls_logits is None
    assert out2.seg_logits.shape == (2, 1, 64, 64, 64)
    assert out2.cls_logits is not None
    assert out2.cls_logits.shape == (2,)
    assert count_trainable_parameters(m1) > 0
    assert count_trainable_parameters(m2) > count_trainable_parameters(m1)


@pytest.mark.parametrize(
    "labels_list",
    [
        [1.0, 0.0],  # batch mixto
        [1.0, 1.0],  # 100 % positivos
        [0.0, 0.0],  # 100 % negativos
    ],
)
def test_losses_are_finite_in_all_batch_compositions(labels_list: list[float]) -> None:
    """Verifica pérdidas finitas sin NaN/Inf en batches mixtos, 100% positivos y 100% negativos."""
    seg_logits = torch.randn(2, 1, 16, 16, 16, requires_grad=True)
    cls_logits = torch.randn(2, requires_grad=True)
    labels = torch.tensor(labels_list, dtype=torch.float32)

    target_mask = torch.zeros(2, 1, 16, 16, 16, dtype=torch.float32)
    for i, lbl in enumerate(labels_list):
        if lbl == 1.0:
            target_mask[i, 0, 4:12, 4:12, 4:12] = 0.75

    dice_only = soft_dice_loss_positives_only(seg_logits, target_mask, labels)
    if sum(labels_list) == 0.0:
        assert float(dice_only.item()) == 0.0

    loss_m1 = compute_m1_loss(seg_logits, target_mask, labels)
    loss_m2 = compute_m2_loss(seg_logits, cls_logits, target_mask, labels, lambda_cls=0.5)

    for loss_obj in (loss_m1, loss_m2):
        assert torch.isfinite(loss_obj.total)
        assert torch.isfinite(loss_obj.soft_dice)
        assert torch.isfinite(loss_obj.bce_voxel)
        assert torch.isfinite(loss_obj.bce_cls)


def test_backward_produces_nonzero_gradients_m1_and_m2() -> None:
    """Verifica backward() y gradientes no nulos en todos los bloques clave de M1 y M2."""
    m1 = LungNoduleUNet3D(mode="m1", channels=TINY_CHANNELS, dropout_p=0.0)
    m2 = LungNoduleUNet3D(mode="m2", channels=TINY_CHANNELS, dropout_p=0.2)

    x1 = torch.randn(2, 1, 32, 32, 32)
    x2 = torch.randn(2, 5, 32, 32, 32)
    mask = torch.zeros(2, 1, 32, 32, 32)
    mask[0, 0, 10:20, 10:20, 10:20] = 1.0
    labels = torch.tensor([1.0, 0.0], dtype=torch.float32)

    out1 = m1(x1)
    loss1 = compute_m1_loss(out1.seg_logits, mask, labels)
    loss1.total.backward()
    assert m1.enc1.conv1.weight.grad is not None
    assert float(m1.enc1.conv1.weight.grad.abs().sum().item()) > 0.0
    assert m1.seg_head.weight.grad is not None
    assert float(m1.seg_head.weight.grad.abs().sum().item()) > 0.0

    out2 = m2(x2)
    assert out2.cls_logits is not None
    loss2 = compute_m2_loss(out2.seg_logits, out2.cls_logits, mask, labels, lambda_cls=0.5)
    loss2.total.backward()
    assert m2.enc1.conv1.weight.grad is not None
    assert float(m2.enc1.conv1.weight.grad.abs().sum().item()) > 0.0
    assert m2.cls_head is not None
    cls_linear = m2.cls_head[-1]
    assert isinstance(cls_linear, nn.Linear)
    assert cls_linear.weight.grad is not None
    assert float(cls_linear.weight.grad.abs().sum().item()) > 0.0


def test_enable_mc_dropout_stochasticity_and_instancenorm_eval() -> None:
    """Con enable_mc_dropout, dos pasadas difieren mientras InstanceNorm3d permanece en eval()."""
    torch.manual_seed(42)
    model = LungNoduleUNet3D(mode="m2", channels=TINY_CHANNELS, dropout_p=0.3)
    enable_mc_dropout(model)

    for module in model.modules():
        if isinstance(module, nn.Dropout3d):
            assert module.training is True
        elif isinstance(module, nn.InstanceNorm3d):
            assert module.training is False

    x = torch.randn(2, 5, 32, 32, 32)
    with torch.no_grad():
        out_a = model(x).seg_logits
        out_b = model(x).seg_logits

    assert not torch.allclose(out_a, out_b)


def test_m1_cls_shapes_and_finite_loss() -> None:
    """Verifica control de ablación m1_cls: 1 canal CT + cls_head + pérdida finita y gradientes."""
    model = LungNoduleUNet3D(mode="m1_cls", channels=TINY_CHANNELS, dropout_p=0.2)
    assert model.in_channels == 1

    x = torch.randn(2, 1, 32, 32, 32)
    mask = torch.zeros(2, 1, 32, 32, 32)
    mask[0, 0, 10:20, 10:20, 10:20] = 0.75
    labels = torch.tensor([1.0, 0.0], dtype=torch.float32)

    out = model(x)
    assert out.seg_logits.shape == (2, 1, 32, 32, 32)
    assert out.cls_logits is not None
    assert out.cls_logits.shape == (2,)

    loss = compute_m2_loss(out.seg_logits, out.cls_logits, mask, labels, lambda_cls=0.5)
    assert torch.isfinite(loss.total)
    loss.total.backward()
    assert model.enc1.conv1.weight.grad is not None
    assert float(model.enc1.conv1.weight.grad.abs().sum().item()) > 0.0


def test_m2_late_shapes_gradients_and_seg_isolation() -> None:
    """Verifica m2_late: 5 canales, aislamiento de seg_logits frente a anatomía y gradientes."""
    model = LungNoduleUNet3D(mode="m2_late", channels=TINY_CHANNELS, dropout_p=0.0)
    assert model.in_channels == 5
    assert model.anatomy_branch is not None

    x_a = torch.randn(2, 5, 32, 32, 32)
    x_b = x_a.clone()
    x_b[:, 1:] = torch.randn_like(x_b[:, 1:])  # Cambiar solo canales anatómicos

    model.eval()
    with torch.no_grad():
        out_a = model(x_a)
        out_b = model(x_b)
    # La segmentación de m2_late NO depende de los canales anatómicos (fusión tardía pura)
    assert torch.allclose(out_a.seg_logits, out_b.seg_logits, atol=1e-6)
    assert out_a.cls_logits is not None and out_b.cls_logits is not None
    assert not torch.allclose(out_a.cls_logits, out_b.cls_logits)

    model.train()
    mask = torch.zeros(2, 1, 32, 32, 32)
    mask[0, 0, 10:20, 10:20, 10:20] = 0.75
    labels = torch.tensor([1.0, 0.0], dtype=torch.float32)

    out = model(x_a)
    assert out.seg_logits.shape == (2, 1, 32, 32, 32)
    assert out.cls_logits is not None
    assert out.cls_logits.shape == (2,)

    loss = compute_m2_loss(out.seg_logits, out.cls_logits, mask, labels, lambda_cls=0.5)
    assert torch.isfinite(loss.total)
    loss.total.backward()

    assert model.enc1.conv1.weight.grad is not None
    assert float(model.enc1.conv1.weight.grad.abs().sum().item()) > 0.0
    first_anat_conv = model.anatomy_branch[0]
    assert isinstance(first_anat_conv, nn.Conv3d)
    assert first_anat_conv.weight.grad is not None
    assert float(first_anat_conv.weight.grad.abs().sum().item()) > 0.0
