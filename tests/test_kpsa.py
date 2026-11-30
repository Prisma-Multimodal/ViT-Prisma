import pytest
import torch

from vit_prisma.configs.HookedViTConfig import HookedViTConfig
from vit_prisma.models.base_vit import HookedViT
from vit_prisma.prisma_tools.kpsa import (
    KPSA,
    logit_margin,
    mlp_neuron_sensitivity,
    topk_energy_capture,
)

torch.manual_seed(0)
cfg = HookedViTConfig(
    n_layers=2,
    d_head=8,
    d_model=16,
    d_mlp=12,
    n_heads=2,
    image_size=32,
    patch_size=8,
    n_classes=5,
    return_type="class_logits",
)
model = HookedViT(cfg).eval()
images = torch.rand(6, 3, 32, 32)


def per_image_energy(image):
    """Reference: squared parameter gradients of each neuron from an ordinary backward pass."""
    model.zero_grad(set_to_none=True)
    logit_margin(model(image[None])).sum().backward()
    rows = []
    for block in model.blocks:
        mlp = block.mlp
        rows.append(mlp.W_in.grad.square().sum(0) + mlp.b_in.grad.square() + mlp.W_out.grad.square().sum(1))
    model.zero_grad(set_to_none=True)
    return torch.stack(rows)


def test_batched_energy_matches_per_image_gradients():
    batched = mlp_neuron_sensitivity(model, images)
    assert batched.shape == (6, cfg.n_layers, cfg.d_mlp)
    for i in range(len(images)):
        torch.testing.assert_close(batched[i], per_image_energy(images[i]), rtol=1e-4, atol=1e-10)


def test_energy_leaves_no_hooks_or_grads():
    mlp_neuron_sensitivity(model, images)
    assert all(len(hp.fwd_hooks) == 0 for hp in model.hook_dict.values())
    assert all(len(block.mlp._forward_hooks) == 0 for block in model.blocks)
    assert all(p.grad is None for p in model.parameters())


@pytest.mark.parametrize("kernel", ["landmark", "exact"])
def test_atlas_profiles(kernel):
    atlas = KPSA(model, kernel=kernel, n_prototypes=4).fit(images, batch_size=4)
    profile = atlas.sensitivity(images[:3])
    assert profile.shape == (3, cfg.n_layers, cfg.d_mlp)
    assert torch.all(profile >= 0)
    torch.testing.assert_close(profile.flatten(1).sum(1), torch.ones(3))
    scores, layers, neurons = atlas.top_neurons(images[:3], k=5)
    assert scores.shape == layers.shape == neurons.shape == (3, 5)
    assert torch.all(layers < cfg.n_layers) and torch.all(neurons < cfg.d_mlp)


def test_exact_kernel_with_small_bandwidth_returns_the_source_profile():
    atlas = KPSA(model, kernel="exact", bandwidth=1e-3).fit(images)
    exact = mlp_neuron_sensitivity(model, images)
    exact = exact / exact.flatten(1).sum(1)[:, None, None]
    torch.testing.assert_close(atlas.sensitivity(images), exact, rtol=1e-4, atol=1e-8)
    assert torch.allclose(topk_energy_capture(atlas.sensitivity(images), exact, k=3), torch.ones(6))


def test_custom_metric_and_query_fn():
    def query_fn(x):
        return torch.nn.functional.normalize(x.mean((2, 3)), dim=-1)

    def log_prob(logits, labels):
        return logits.log_softmax(-1)[:, 0]

    atlas = KPSA(model, query_fn=query_fn, metric=log_prob, n_prototypes=3).fit(images)
    assert atlas.sensitivity(images).shape == (6, cfg.n_layers, cfg.d_mlp)


def test_state_dict_round_trip():
    atlas = KPSA(model, n_prototypes=4).fit(images)
    restored = KPSA(model).load_state_dict(atlas.state_dict())
    torch.testing.assert_close(restored.sensitivity(images), atlas.sensitivity(images))
