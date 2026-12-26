"""Use a conditional VAE with an explicit research objective."""
import torch
from torch import nn
from zae_engine.models import VAE
from zae_engine.nn_night.blocks import UNetBlock


def main():
    torch.manual_seed(17)
    torch.set_num_threads(1)
    # For four stages and 32 x 32 input, the final encoder feature is 32 x 2 x 2.
    model = VAE(
        block=UNetBlock, ch_in=1, ch_out=1, width=4, layers=[1, 1, 1, 1],
        encoder_output_shape=[32, 2, 2], condition_dim=2, latent_dim=8,
    )
    images = torch.rand(2, 1, 32, 32)
    condition = torch.eye(2)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    before = model.fc_mu.weight.detach().clone()
    optimizer.zero_grad()
    reconstruction, mu, logvar = model(images, condition)
    assert reconstruction.shape == images.shape and mu.shape == logvar.shape == (2, 8)
    reconstruction_loss = nn.functional.mse_loss(reconstruction, images)
    kl = -0.5 * (1 + logvar - mu.square() - logvar.exp()).sum(1).mean()
    loss = reconstruction_loss + 0.01 * kl
    assert loss.isfinite() and kl >= 0
    loss.backward()
    assert model.fc_mu.weight.grad is not None and model.fc_mu.weight.grad.isfinite().all()
    optimizer.step()
    assert not torch.equal(before, model.fc_mu.weight)
    try:
        model(images)
    except ValueError as error:
        assert "Condition tensor" in str(error)
    else:
        raise AssertionError("A conditional VAE must reject a missing condition.")
    print("Conditional VAE passed:", tuple(reconstruction.shape), tuple(mu.shape))


if __name__ == "__main__":
    main()
