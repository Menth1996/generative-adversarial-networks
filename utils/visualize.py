import matplotlib.pyplot as plt
import numpy as np
import torchvision.utils as vutils

def show_generated_images(image_tensor, title="Generated Images"):
    plt.figure(figsize=(8, 8))
    plt.axis("off")
    plt.title(title)
    plt.imshow(np.transpose(vutils.make_grid(image_tensor, padding=2, normalize=True).cpu(), (1, 2, 0)))
    plt.show()

def plot_losses(g_losses, d_losses, title="Generator and Discriminator Loss During Training"):
    plt.figure(figsize=(10, 5))
    plt.title(title)
    plt.plot(g_losses, label="G")
    plt.plot(d_losses, label="D")
    plt.xlabel("Iterations")
    plt.ylabel("Loss")
    plt.legend()
    plt.show()
