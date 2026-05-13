import torch

def gaussian_kernel(A: torch.Tensor, B: torch.Tensor, sigma: float = 1) -> torch.Tensor:
    """
    Computes the Gaussian kernel between two sets of points.

    The Gaussian kernel is a popular kernel function used in machine learning and statistics.
    It measures the similarity between two points in a high-dimensional space.

    Parameters:
    - A (torch.Tensor): A tensor of shape (n, d) representing n points in d-dimensional space.
    - B (torch.Tensor): A tensor of shape (m, d) representing m points in d-dimensional space.
    - sigma (float, optional): The standard deviation of the Gaussian kernel. Default is 1.0.

    Returns:
    - torch.Tensor: A tensor of shape (n, m) representing the Gaussian kernel values between points in A and B.
    """
    diff = A.unsqueeze(1) - B.unsqueeze(0)
    return torch.exp(-sigma * torch.norm(diff, dim=2) ** 2)

def laplace_kernel(A: torch.Tensor, B: torch.Tensor, sigma: float = 1) -> torch.Tensor:
    """
    Computes the Laplace kernel between two sets of points.

    The Laplace kernel is a similarity measure derived from the Laplace distribution.
    It is closely related to the Gaussian kernel but uses the L1 norm instead of the L2 norm.

    Parameters:
    - A (torch.Tensor): A tensor of shape (n, d) representing n points in d-dimensional space.
    - B (torch.Tensor): A tensor of shape (m, d) representing m points in d-dimensional space.
    - sigma (float, optional): The scale parameter of the Laplace kernel. Default is 1.0.

    Returns:
    - torch.Tensor: A tensor of shape (n, m) representing the Laplace kernel values between points in A and B.
    """
    diff = A.unsqueeze(1) - B.unsqueeze(0)
    return torch.exp(-sigma * torch.norm(diff, dim=2, p=1))