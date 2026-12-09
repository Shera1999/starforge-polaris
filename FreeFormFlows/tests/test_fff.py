import numpy as np
import torch

from data import split_indices
from loss import fff_loss
from model import ConditionalFreeFormFlow
from scaling import StandardScaler


def test_scaler_roundtrip():
    rng = np.random.default_rng(3)
    x = rng.normal(size=(20, 4)) * [1, 2, 3, 4] + 5
    scaler = StandardScaler().fit(x)
    assert np.allclose(scaler.inverse_transform(scaler.transform(x)), x)


def test_split_is_disjoint_and_reproducible():
    one = split_indices(100, 10, 20, 42)
    two = split_indices(100, 10, 20, 42)
    assert all(np.array_equal(one[k], two[k]) for k in one)
    assert len(np.unique(np.concatenate(list(one.values())))) == 100


def test_loss_backpropagates_to_both_maps():
    torch.manual_seed(4)
    model = ConditionalFreeFormFlow(4, 3, width=16, condition_width=8, blocks=2)
    x, y = torch.randn(8, 4), torch.randn(8, 3)
    metrics = fff_loss(model, x, y, beta=10.0, hutchinson_samples=1)
    metrics["loss"].backward()
    assert torch.isfinite(metrics["loss"])
    assert all(p.grad is not None and torch.isfinite(p.grad).all()
               for p in model.parameters() if p.requires_grad)


def test_sampling_shape():
    model = ConditionalFreeFormFlow(5, 2, width=16, condition_width=8, blocks=1)
    assert model.sample(torch.randn(2), 7).shape == (7, 5)
    assert model.sample(torch.randn(3, 2), 7).shape == (21, 5)



def test_affine_flow_cycle_and_energy_gradients():
    from loss import energy_score

    torch.manual_seed(9)
    model = ConditionalFreeFormFlow(4, 3, width=16, condition_width=8,
                                    blocks=1, residual_init=True, conditional_affine=True)
    torch.nn.init.normal_(model.affine[-1].weight, std=0.2)
    x, y = torch.randn(12, 4), torch.randn(12, 3)
    torch.testing.assert_close(model.decode(model.encode(x, y), y), x)
    loss = fff_loss(model, x, y, beta=4)["loss"] + energy_score(model, x, y)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_standardized_spectral_ratios_keep_original_observations():
    model = ConditionalFreeFormFlow(
        4, 3, width=16, condition_width=8, blocks=1, residual_init=True,
        conditional_affine=True, spectral_scales=[1, 2, 3], ratio_scales=[2, 4])
    y = torch.tensor([[2., 3., 4.]])
    expected = torch.tensor([[2., 3., 4., 2., 1.5]])
    torch.testing.assert_close(model.condition_features(y), expected)
    x = torch.randn(1, 4)
    torch.testing.assert_close(model.decode(model.encode(x, y), y), x)
    assert model.sample(y, 5).shape == (5, 4)


def test_sky_context_uses_center_and_neighbor_contrasts():
    model = ConditionalFreeFormFlow(4, 3, width=16, condition_width=8,
                                    blocks=1, sky_context=True)
    pixels = torch.zeros(1, 9, 3)
    pixels[:, 0] = 2
    pixels[:, 1:5] = 3
    pixels[:, 5:] = 1
    expected = torch.tensor([[2., 2., 2., 0., 0., 0., 1., 1., 1.]])
    torch.testing.assert_close(model.condition_features(pixels.flatten(1)), expected)
    assert model.sample(pixels.flatten(1), 3).shape == (3, 4)


def test_multiscale_apertures_and_raw_patch_sampling():
    model = ConditionalFreeFormFlow(4, 3, width=16, condition_width=8,
                                    blocks=1, sky_context=True, multiscale_sky=True)
    big = torch.randn(2, 9, 9, 3)
    full = model.pack_sky_patch(big)
    for size, rings in [(3, 1), (5, 2), (9, 3)]:
        r = size // 2
        crop = big[:, 4-r:5+r, 4-r:5+r]
        packed = model.pack_sky_patch(crop)
        end = (1 + 2*rings) * 3
        torch.testing.assert_close(packed[:, :end], full[:, :end])
        assert torch.count_nonzero(packed[:, end:-3]) == 0
        assert packed[0, -3:].tolist() == [float(i < rings) for i in range(3)]
        torch.testing.assert_close(model.sample(crop, 2, torch.Generator().manual_seed(1)),
                                   model.sample(packed, 2, torch.Generator().manual_seed(1)))


def test_depth_aperture_weights_respect_crop_and_layer():
    model = ConditionalFreeFormFlow(8, 3, width=16, condition_width=8, blocks=1,
                                    conditional_affine=True, multiscale_sky=True,
                                    profile_length=4, aperture_gate="depth")
    with torch.no_grad():
        model.aperture_logits[0, 0] = 2
        model.aperture_logits[1:, 2] = 2
        torch.nn.init.normal_(model.affine[-1].weight, std=.1)
    patch = torch.randn(2, 9, 9, 3)
    full = model.pack_sky_patch(patch)
    cropped = model.pack_sky_patch(patch[:, 3:6, 3:6])
    full_loc, _ = model.location_scale(full)
    small_loc, _ = model.location_scale(cropped)
    torch.testing.assert_close(full_loc[:, [0,4]], small_loc[:, [0,4]])
    assert not torch.allclose(full_loc[:, 1], small_loc[:, 1])
    assert model.sample(patch, 3).shape == (6,8)


def test_residual_block_window_routing():
    settings = dict(x_dim=4, y_dim=3, width=12, condition_width=8, blocks=2,
                    multiscale_sky=True, conditional_affine=True)
    model = ConditionalFreeFormFlow(**settings, block_windows=[3, 9])
    patch = torch.randn(3, 9, 9, 3)
    packed = model.pack_sky_patch(patch)
    routed = model.block_conditions(packed)
    torch.testing.assert_close(routed[:, 0], model.pack_sky_patch(patch[:, 3:6, 3:6]))
    torch.testing.assert_close(routed[:, 1], packed)
    plain = ConditionalFreeFormFlow(**settings)
    plain.load_state_dict(model.state_dict())
    model.block_windows = [9, 9]
    z = torch.randn(3, 4)
    torch.testing.assert_close(model.decode(z, packed), plain.decode(z, packed))
    torch.testing.assert_close(model.encode(z, packed), plain.encode(z, packed))
