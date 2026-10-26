import pytest
import torch

from dynaproto.modules import decoders


@pytest.mark.parametrize("eval_upscale", [False, True])
def test_mlp_decoder(eval_upscale):
    inp_dim, outp_dim, n_patches, n_slots = 5, 8, 4, 3
    output_size = (8, 8) if eval_upscale else None
    decoder = decoders.MLPDecoder(
        inp_dim=inp_dim,
        outp_dim=outp_dim,
        hidden_dims=[10],
        n_patches=n_patches,
        eval_output_size=output_size,
    )
    if eval_upscale:
        decoder.eval()
    with torch.no_grad():
        output = decoder(torch.randn(1, n_slots, inp_dim))
    expected_patches = 64 if eval_upscale else n_patches
    assert output["reconstruction"].shape == (1, expected_patches, outp_dim)
    assert output["masks"].shape == (1, n_slots, expected_patches)
    assert output["masks"].min() >= 0 and output["masks"].max() <= 1
