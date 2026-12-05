import torch


def freq_reconstruct(img, high_ratio: float = 1.5, low_ratio: float = 1.0):
    fft = torch.fft.fft2(img, dim=(-2, -1))
    fshift = torch.fft.fftshift(fft, dim=(-2, -1))

    batch_size, hidden_dim, height, width = fshift.shape

    y, x = torch.meshgrid(
        torch.linspace(-0.5, 0.5, height, device=img.device),
        torch.linspace(-0.5, 0.5, width, device=img.device),
        indexing="ij"
    )
    radius = (x ** 2 + y ** 2).sqrt()

    high_pass = 1- torch.exp(-(radius ** 2) / (2 * (0.5 ** 2)))
    low_pass = torch.exp(-(radius ** 2) / (2 * (0.5 ** 2)))
    
    hshift, lshift = high_pass * fshift, low_pass * fshift
    hshift, lshift = hshift * high_ratio, lshift * low_ratio
    
    fshift = hshift + lshift
    fft = torch.fft.ifftshift(fshift, dim=(-2, -1))
    img = torch.fft.ifft2(fft, dim=(-2, -1)).real
    return img
