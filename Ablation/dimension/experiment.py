"""
experiment.py — all core logic for the manifold dimension ablation study.

Data-generating process
-----------------------
1. Draw latent    z  ~  N(0, I_{d_int})
2. Embed          X  =  z @ A^T  in R^{d_raw}
   where A in R^{d_raw x d_int} has orthonormal columns (Gaussian QR, fixed seed).
3. Generate       Y  =  g(X)
   For settings 1-8, g only reads specific hardcoded columns of X.
   For settings 9-10, g uses all d_raw columns of X.

Settings
--------
  Setting 1  (d_int=5): Y = X[:,0]^2 + exp((X[:,1]+X[:,2])/3) + sin(X[:,3]*X[:,4]) + N(0,1)
  Setting 2  (d_int=5): Y = N( X[:,0]^2 + exp(X[:,1]+X[:,2]/3) + X[:,3] - X[:,4],
                                0.5*(1+X[:,1]^2+X[:,4]^2) )
  Setting 3  (d_int=5): Y = lognormal mixture * (5 + X[:,0]^2/3 + X[:,1]/2 + X[:,2]/2 + X[:,3] + X[:,4])
  Setting 4  (d_int=1): Y = ±X[:,0] + 0.25*N(0,1)
  Setting 5  (d_int=2): Y = bimodal mix of  t ± N(0,1)  where t = 1+X[:,0]+0.5*X[:,1]
  Setting 6  (d_int=5): Y = lognormal mixture * (5 + (X[:,0]^2+X[:,1]^2+X[:,2]^2)/3 + X[:,3] + X[:,4])
  Setting 7  (d_int=2): Y = X[:,0] + X[:,1] + N(0,1)
  Setting 8  (d_int=2): Y = exp(X[:,0]) + sin(X[:,1]) + N(0,1)
  Setting 9  (d_int=5): Y = sum(X) / sqrt(d_raw) + N(0,1)
  Setting 10 (d_int=5): Y = exp(sum(X[:, :d_raw//2])/sqrt(d_raw))
                           + sin(sum(X[:, d_raw//2:])/sqrt(d_raw)) + N(0,1)
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from tqdm import tqdm
from scipy.stats import ks_2samp


# ── intrinsic dimensions by setting ──────────────────────────────────────────

INTRINSIC_DIMS: dict[str, int] = {
    "Setting 1":  5,
    "Setting 2":  5,
    "Setting 3":  5,
    "Setting 4":  1,
    "Setting 5":  2,
    "Setting 6":  5,
    "Setting 7":  2,
    "Setting 8":  2,
    "Setting 9":  5,
    "Setting 10": 5,
}


# ── data generation ──────────────────────────────────────────────────────────

def datagenerate(simulation_setting: str, data_X: torch.Tensor) -> torch.Tensor:
    """
    Generate Y from X.
    Settings 1-8 use hardcoded column indices of X.
    Settings 9-10 use all columns of X (d_raw determines the sum range).
    Returns Tensor of shape (n, 1).
    """
    n = data_X.shape[0]
    dev = data_X.device

    if simulation_setting == "Setting 1":
        data_Y = (
            data_X[:, 0] ** 2
            + torch.exp((data_X[:, 1] + data_X[:, 2]) / 3)
            + torch.sin(data_X[:, 3] * data_X[:, 4])
            + torch.randn(n, device=dev)
        )
    elif simulation_setting == "Setting 2":
        mean = (
            data_X[:, 0] ** 2
            + torch.exp(data_X[:, 1] + data_X[:, 2] / 3)
            + data_X[:, 3]
            - data_X[:, 4]
        )
        std = 0.5 * (1 + data_X[:, 1] ** 2 + data_X[:, 4] ** 2)
        data_Y = mean + std * torch.randn(n, device=dev)
    elif simulation_setting == "Setting 3":
        base = (
            5
            + data_X[:, 0] ** 2 / 3
            + data_X[:, 1] / 2
            + data_X[:, 2] / 2
            + data_X[:, 3]
            + data_X[:, 4]
        )
        noise = torch.randn(n, device=dev) + torch.where(
            torch.rand(n, device=dev) < 0.5, -2.0, 2.0
        )
        data_Y = base * torch.exp(0.5 * noise)
    elif simulation_setting == "Setting 4":
        data_Y = (
            torch.where(torch.rand(n, device=dev) < 0.5, -data_X[:, 0], data_X[:, 0])
            + 0.25 * torch.randn(n, device=dev)
        )
    elif simulation_setting == "Setting 5":
        t = 1 + data_X[:, 0] + 0.5 * data_X[:, 1]
        mask = torch.rand(n, device=dev) < (2 / 3)
        data_Y = torch.where(
            mask,
            t + torch.randn(n, device=dev),
            -(t + 0.5 * torch.randn(n, device=dev)),
        )
    elif simulation_setting == "Setting 6":
        base = (
            5
            + (data_X[:, 0] ** 2 + data_X[:, 1] ** 2 + data_X[:, 2] ** 2) / 3
            + data_X[:, 3]
            + data_X[:, 4]
        )
        noise = torch.randn(n, device=dev) + torch.where(
            torch.rand(n, device=dev) < 0.5, -2.0, 2.0
        )
        data_Y = base * torch.exp(0.5 * noise)
    elif simulation_setting == "Setting 7":
        data_Y = data_X[:, 0] + data_X[:, 1] + torch.randn(n, device=dev)
    elif simulation_setting == "Setting 8":
        data_Y = (
            torch.exp(data_X[:, 0])
            + torch.sin(data_X[:, 1])
            + torch.randn(n, device=dev)
        )
    elif simulation_setting == "Setting 9":
        d = data_X.shape[1]
        data_Y = data_X.sum(dim=1) / d ** 0.5 + torch.randn(n, device=dev)
    elif simulation_setting == "Setting 10":
        d = data_X.shape[1]
        half = d // 2
        data_Y = (
            torch.exp(data_X[:, :half].sum(dim=1) / d ** 0.5)
            + torch.sin(data_X[:, half:].sum(dim=1) / d ** 0.5)
            + torch.randn(n, device=dev)
        )
    else:
        raise ValueError(f"Unknown simulation_setting: {simulation_setting!r}")

    return data_Y.unsqueeze(1)


def embedding_matrix(d_raw: int, d_int: int, seed: int = 0) -> torch.Tensor:
    """Return A in R^{d_raw x d_int} with orthonormal columns (thin QR of Gaussian)."""
    gen = torch.Generator()
    gen.manual_seed(seed)
    G = torch.randn(max(d_raw, d_int), d_int, generator=gen)
    if d_raw >= d_int:
        Q, _ = torch.linalg.qr(G)
        return Q[:d_raw, :]
    else:
        G = G[:d_raw, :]
        return G / G.norm(dim=0, keepdim=True).clamp(min=1e-8)


def generate_manifold_data(
    simulation_setting: str,
    d_raw: int,
    d_int: int,
    n: int,
    device: torch.device,
    A: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Return (X, Y) where X = z @ A^T in R^{d_raw} and Y = g(X).
    z ~ N(0, I_{d_int}), A in R^{d_raw x d_int} is the embedding matrix.
    """
    z = torch.randn(n, d_int)              # CPU — controlled by torch.manual_seed
    X = z @ A.cpu().T                      # (n, d_raw) on CPU
    Y = datagenerate(simulation_setting, X)  # all noise draws on CPU
    return X.to(device), Y.to(device)


# ── model ─────────────────────────────────────────────────────────────────────

def _init_weights(m):
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
        if m.bias is not None:
            nn.init.constant_(m.bias, 0)


class GenerativeNet(nn.Module):
    """Two hidden layers with Tanh activations."""
    def __init__(self, input_size: int, hidden_size: int, output_size: int):
        super().__init__()
        self.main = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, hidden_size),
            nn.Tanh(),
            nn.Linear(hidden_size, output_size),
        )
        self.apply(_init_weights)

    def forward(self, x):
        return self.main(x)


# ── kernels ───────────────────────────────────────────────────────────────────

def gaussian_kernel(A: torch.Tensor, B: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    a_sq = torch.sum(A ** 2, dim=1).unsqueeze(1)
    b_sq = torch.sum(B ** 2, dim=1).unsqueeze(0)
    dist_sq = a_sq + b_sq - 2 * torch.matmul(A, B.t())
    return torch.exp(-sigma * dist_sq)


def laplace_kernel(A: torch.Tensor, B: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    # Manual L1 distance — avoids torch.cdist which lacks MPS backward support.
    l1_dist = (A.unsqueeze(1) - B.unsqueeze(0)).abs().sum(dim=-1)
    return torch.exp(-sigma * l1_dist)


def imq_kernel(A: torch.Tensor, B: torch.Tensor, sigma: float = 1.0) -> torch.Tensor:
    """Inverse multi-quadric: 1 / sqrt(1 + sigma * ||a - b||^2)."""
    a_sq = torch.sum(A ** 2, dim=1).unsqueeze(1)
    b_sq = torch.sum(B ** 2, dim=1).unsqueeze(0)
    dist_sq = a_sq + b_sq - 2 * torch.matmul(A, B.t())
    return 1.0 / torch.sqrt(1.0 + sigma * dist_sq)


KERNELS = {
    "gaussian": gaussian_kernel,
    "laplace":  laplace_kernel,
    "imq":      imq_kernel,
}


# ── metrics ───────────────────────────────────────────────────────────────────

def ks_statistic(s1: torch.Tensor, s2: torch.Tensor) -> float:
    """Two-sample KS statistic via scipy.stats.ks_2samp."""
    return ks_2samp(
        s1.view(-1).cpu().numpy(),
        s2.view(-1).cpu().numpy(),
    ).statistic


# ── training ──────────────────────────────────────────────────────────────────

def get_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def ecmmd(
    Z: torch.Tensor,
    Y: torch.Tensor,
    X: torch.Tensor,
    neighbors: int,
    kernel,
    sigma: float = 1.0,
) -> torch.Tensor:
    """Empirical Conditional MMD loss."""
    dist_X = torch.cdist(X, X)
    _, indices = torch.topk(dist_X, k=neighbors + 1, largest=False)
    indices = indices[:, 1:]   # exclude self

    kZZ = kernel(Z, Z, sigma=sigma)
    kYY = kernel(Y, Y, sigma=sigma)
    kZY = kernel(Z, Y, sigma=sigma)
    H = kZZ + kYY - 2 * kZY
    return torch.mean(torch.gather(H, 1, indices))


def train_model(
    model: nn.Module,
    data_X: torch.Tensor,
    data_Y: torch.Tensor,
    val_X: torch.Tensor,
    val_Y: torch.Tensor,
    eta_dimension: int,
    kernel,
    kernel_bandwidth: float,
    num_neighbors: int,
    batch_size: int,
    optimizer: torch.optim.Optimizer,
    epochs: int,
    lr_scheduler_step_size: int,
    lr_scheduler_gamma: float,
    tqdm_desc: str = "",
) -> nn.Module:
    """Train model in-place and return it."""
    device = next(model.parameters()).device
    data_X, data_Y = data_X.to(device), data_Y.to(device)
    val_X,  val_Y  = val_X.to(device),  val_Y.to(device)

    scaler = torch.amp.GradScaler("cuda") if device.type == "cuda" else None
    scheduler = torch.optim.lr_scheduler.StepLR(
        optimizer, step_size=lr_scheduler_step_size, gamma=lr_scheduler_gamma
    )
    loader = DataLoader(TensorDataset(data_X, data_Y), batch_size=batch_size, shuffle=True)

    pbar = tqdm(range(epochs), desc=tqdm_desc, leave=False, dynamic_ncols=True, position=0)
    for epoch in pbar:
        model.train()
        for b_X, b_Y in loader:
            eta = torch.randn(b_X.shape[0], eta_dimension, device=device)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", enabled=(scaler is not None)):
                Z = model(torch.cat([b_X, eta], dim=1))
                loss = ecmmd(Z, b_Y, b_X, num_neighbors, kernel, sigma=kernel_bandwidth) ** 2
            if scaler:
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                optimizer.step()
        scheduler.step()

        if (epoch + 1) % 500 == 0 or epoch == 0:
            model.eval()
            with torch.inference_mode():
                v_eta = torch.randn(val_X.shape[0], eta_dimension, device=device)
                zv = model(torch.cat([val_X, v_eta], dim=1))
                vl = ecmmd(zv, val_Y, val_X, num_neighbors, kernel, sigma=kernel_bandwidth) ** 2
                pbar.write(f"  [{tqdm_desc}] epoch {epoch + 1:>5}  val-loss {vl.item():.6f}")

    return model


# ── worker function (top-level for multiprocessing) ───────────────────────────

def run_single_experiment(
    d_raw: int,
    simulation_setting: str,
    d_int: int,
    kernel_name: str,
    num_neighbors: int,
    kernel_bandwidth: float,
    z_fixed_vals: list,
    eta_dimension: int,
    n_samp_train: int,
    n_samp_validation: int,
    n_samp_eval_dist: int,
    learning_rate: float,
    lr_step_size: int,
    epochs: int,
    gamma: float,
    hidden_size: int,
    batch_size: int,
    rep: int = 0,
    seed: int = 0,
) -> dict:
    """
    Train one generative model and evaluate KS at each z_fixed_val.
    Designed to be called via multiprocessing.Pool.
    Returns a dict with all condition keys + KS values.
    """
    import sys, os
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

    torch.manual_seed(seed)
    device = get_device()

    # Fixed embedding matrix (same seed across all d_raw values)
    A = embedding_matrix(d_raw, d_int, seed=0).to(device)

    model = GenerativeNet(d_raw + eta_dimension, hidden_size, 1).to(device)
    optimizer = optim.AdamW(model.parameters(), lr=learning_rate)

    train_X, train_Y = generate_manifold_data(
        simulation_setting, d_raw, d_int, n_samp_train, device, A
    )

    val_X, val_Y = generate_manifold_data(
        simulation_setting, d_raw, d_int, n_samp_validation, device, A
    )

    kernel = KERNELS[kernel_name]
    desc = f"k={kernel_name[:3]},nb={num_neighbors},bw={kernel_bandwidth},d={d_raw},r={rep}"

    model = train_model(
        model=model,
        data_X=train_X,
        data_Y=train_Y,
        val_X=val_X,
        val_Y=val_Y,
        eta_dimension=eta_dimension,
        kernel=kernel,
        kernel_bandwidth=kernel_bandwidth,
        num_neighbors=num_neighbors,
        batch_size=batch_size,
        optimizer=optimizer,
        epochs=epochs,
        lr_scheduler_step_size=lr_step_size,
        lr_scheduler_gamma=gamma,
        tqdm_desc=desc,
    )

    # Evaluate conditional mean MSE and conditional SD MSE at each fixed latent point
    model.eval()
    mean_mse_per_point = {}
    sd_mse_per_point   = {}
    with torch.inference_mode():
        for zval in z_fixed_vals:
            # Build the fixed evaluation point in X-space (full d_raw vector)
            z_fixed     = torch.full((1, d_int), zval, device=device)
            x_fixed     = z_fixed @ A.T                          # (1, d_raw)
            x_fixed_rep = x_fixed.repeat(n_samp_eval_dist, 1)   # (n_eval, d_raw)

            # Y is generated from the full x_fixed_rep (same as training)
            true_samples = datagenerate(simulation_setting, x_fixed_rep).squeeze()

            eta         = torch.randn(n_samp_eval_dist, eta_dimension, device=device)
            gen_samples = model(torch.cat([x_fixed_rep, eta], dim=1)).squeeze()

            mean_mse_per_point[zval] = (true_samples.mean() - gen_samples.mean()).item() ** 2
            sd_mse_per_point[zval]   = (true_samples.std()  - gen_samples.std()).item()  ** 2

    mean_str = ", ".join(f"z={z}: {v:.4f}" for z, v in mean_mse_per_point.items())
    sd_str   = ", ".join(f"z={z}: {v:.4f}" for z, v in sd_mse_per_point.items())
    print(f"[done] {desc} — mean MSE: {mean_str} | SD MSE: {sd_str}", flush=True)

    result = {
        "d_int":            d_int,
        "d_raw":            d_raw,
        "kernel":           kernel_name,
        "num_neighbors":    num_neighbors,
        "kernel_bandwidth": kernel_bandwidth,
        "rep":              rep,
    }
    for zval in z_fixed_vals:
        result[f"mean_mse_z{zval}"] = mean_mse_per_point[zval]
        result[f"sd_mse_z{zval}"]   = sd_mse_per_point[zval]
    return result
