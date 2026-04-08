import torch
import torch.nn as nn
import torch.optim as optim
from torchvision.utils import save_image
import os

def train_gan(generator, discriminator, dataloader, optimizer_g, optimizer_d, latent_dim, num_epochs, device="cpu"):
    generator.to(device)
    discriminator.to(device)

    criterion = nn.BCEWithLogitsLoss()

    fixed_noise = torch.randn(64, latent_dim, 1, 1, device=device)

    for epoch in range(num_epochs):
        for i, (imgs, _) in enumerate(dataloader):
            real_imgs = imgs.to(device)
            batch_size = real_imgs.size(0)

            # Train Discriminator
            optimizer_d.zero_grad()

            # Real images
            real_labels = torch.full((batch_size,), 1.0, dtype=torch.float, device=device)
            output = discriminator(real_imgs)
            err_d_real = criterion(output, real_labels)
            err_d_real.backward()

            # Fake images
            noise = torch.randn(batch_size, latent_dim, 1, 1, device=device)
            fake_imgs = generator(noise)
            fake_labels = torch.full((batch_size,), 0.0, dtype=torch.float, device=device)
            output = discriminator(fake_imgs.detach())
            err_d_fake = criterion(output, fake_labels)
            err_d_fake.backward()

            err_d = err_d_real + err_d_fake
            optimizer_d.step()

            # Train Generator
            optimizer_g.zero_grad()
            real_labels.fill_(1.0) # Generator wants discriminator to think fakes are real
            output = discriminator(fake_imgs)
            err_g = criterion(output, real_labels)
            err_g.backward()
            optimizer_g.step()

            if i % 50 == 0:
                print(f"Epoch [{epoch}/{num_epochs}] Batch [{i}/{len(dataloader)}] D_loss: {err_d.item():.4f} G_loss: {err_g.item():.4f}")

        # Save generated images for inspection
        if (epoch + 1) % 5 == 0:
            with torch.no_grad():
                fake = generator(fixed_noise).detach().cpu()
            os.makedirs("results", exist_ok=True)
            save_image(fake, f"results/fake_samples_epoch_{epoch+1:03d}.png", normalize=True)
