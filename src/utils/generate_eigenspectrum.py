"""
Torch-based eigen-spectrum generator
===================================
Same logic as before, but **everything now runs on PyTorch tensors** –
no NumPy required.  Edit the constants below and run::
    python eigen_spectrum_generator.py
A file ``spectra.pt`` will be written in the current directory.
Each row is a *unit-normalised* (λ₁ = 1) positive, descending vector of
length ``DIM``.
Requires **PyTorch ≥ 1.9** for the SobolEngine.
Install with::
    pip install torch --extra-index-url https://download.pytorch.org/whl/cpu
Load later via::
    import torch
    spectra = torch.load("spectra.pt")   # shape (N_SAMPLES, DIM)
"""
import math
from pathlib import Path
import random
import torch
from tqdm.auto import tqdm

###############################################################################
# USER-EDITABLE CONSTANTS #####################################################
###############################################################################
DIM         = 100
N_SAMPLES   = 24
# --- slow-decay knobs --------------------------------------------------------
KAPPA_MAX   = 1e4
SPIKE_GAP_MAX = 10.0    # spike eigenvalues sit 1-10x below the bulk; kappa
                        # inflates by exactly this factor, so it is the only
                        # knob needed. Try 100 if 10 proves too mild.
                        
SPIKE_MODES = ("gap", "cluster")   # how a spiked spectrum is altered; see
                                    # _add_low_spikes and _add_low_cluster
ETA_MIN     = 2.0
ETA_MAX     = 4.0
ALPHA_MIN   = 0.0
ALPHA_MAX   = 0.25
# ---------------------------------------------------------------------------
SCALE_MIN   = 1e-2
SCALE_MAX   = 1e2
SEED        = 42
OUTFILE     = "spectra.pt"
# --- Filtering criteria ------------------------------------------------------
MIN_SECOND_EIGENVALUE = 0.95
MAX_SECOND_EIGENVALUE = 0.999999
###############################################################################
# Global RNG
torch.manual_seed(SEED)
GEN = torch.Generator().manual_seed(SEED)
###############################################################################
# Sobol hyper-sampling ########################################################
###############################################################################
_SOBOL_ENGINE = torch.quasirandom.SobolEngine(dimension=5, scramble=True, seed=SEED)

def sobol_hyper_samples(n: int, engine=None) -> torch.Tensor:
    s = (engine or _SOBOL_ENGINE).draw(n)
    log_s_min = math.log10(SCALE_MIN)
    log_s_max = math.log10(SCALE_MAX)
    scale  = torch.pow(10.0, log_s_min + (log_s_max - log_s_min) * s[:, 0])
    kappa  = 1 + (KAPPA_MAX - 1) * s[:, 1]
    alpha  = ALPHA_MIN + (ALPHA_MAX - ALPHA_MIN) * s[:, 2]
    gamma  = s[:, 3]
    eta    = ETA_MIN + (ETA_MAX - ETA_MIN) * s[:, 4]
    return torch.column_stack((scale, kappa, alpha, gamma, eta)).to(torch.float64)
###############################################################################
# Spectrum factory ############################################################
###############################################################################
def make_spectrum(d: int, scale: float, kappa: float, alpha: float, gamma: float, eta: float) -> torch.Tensor:
    """Generate one positive, descending eigen-spectrum of length *d*."""
    idx = torch.arange(d, dtype=torch.float64)
    # (1) base blend shape
    flat  = torch.ones(d, dtype=torch.float64)
    expo  = torch.exp(-idx)
    power = 1.0 / torch.pow(1.0 + idx, 2)
    base  = (1.0 - alpha) * flat + alpha * (0.6 * expo + 0.4 * power)
    base  = base / base[0]
    # (2) impose condition number with concavity
    frac = torch.pow(idx / (d - 1.0), eta)
    base = base * torch.exp(-math.log(kappa) * frac)
    # (3) local irregularity
    if gamma > 0.0:
        jitter = torch.exp(gamma * torch.normal(0.0, 0.2, size=(d,), generator=GEN, dtype=torch.float64))
        base   = base * jitter / jitter.max()
    # (4) scale so that trace = scale*d
    spec = scale * base / base.sum() * d
    spec = torch.sort(spec, descending=True).values.to(torch.float32)
    return spec

def _drop_random_entries(tensor: torch.Tensor, num_to_drop: int) -> torch.Tensor:
    """Return a 1D tensor with ``num_to_drop`` randomly selected entries removed."""
    if tensor.ndim != 1:
        raise ValueError("_drop_random_entries expects a 1D tensor.")
    if num_to_drop < 0 or num_to_drop > tensor.numel():
        raise ValueError("num_to_drop must be between 0 and the tensor length.")
    if num_to_drop == 0:
        return tensor
    if num_to_drop == tensor.numel():
        return tensor[:0]

    keep_indices = torch.randperm(
        tensor.numel(), generator=GEN, device=tensor.device
    )[num_to_drop:]
    keep_indices, _ = torch.sort(keep_indices)
    return tensor[keep_indices]


def _add_low_spikes(spec: torch.Tensor) -> torch.Tensor:
    """Detach a few of the smallest eigenvalues from the bulk.

    make_spectrum produces smooth decays, so a model trained on them has never
    seen an isolated outlier. Real SPD systems routinely have a handful of
    eigenvalues well below the rest, and those dominate CG's convergence. What
    is added here is a *gap*, not merely a larger condition number -- the
    generator already spans kappa up to 1e4 through its own parameter, and a
    smooth spectrum of high kappa is not the case in question.

    The spike is placed at the bottom deliberately. It leaves the two largest
    entries untouched, so the spec[1] acceptance filter in the callers still
    applies unchanged. A spike at the top would make spec[0] an outlier,
    collapse spec[1] below the filter's floor, and be rejected on every
    attempt -- the generation loop would never terminate.

    `spec` must be sorted descending.
    """
    n_spike = int(torch.randint(1, 5, (1,), generator=GEN).item())
    n_spike = min(n_spike, spec.numel() - 3)
    if n_spike < 1:
        return spec
    # Only the smallest entries move, so kappa is inflated by exactly `gap` --
    # bounding the gap bounds the conditioning inflation by construction. A
    # first attempt allowed gaps up to 1000, which pushed kappa past 1e9 at
    # dim 2000: the objective was inf from step 0 and the preconditioner was
    # indefinite on 16% of samples. For reference, the unspiked distribution
    # has a largest adjacent ratio of 1.4 median and 1.9 max, so anything above
    # about 3 is already a clear outlier.
    u = torch.rand(1, generator=GEN).item()
    gap = 1.0 + (SPIKE_GAP_MAX - 1.0) * u      # uniform over [1, SPIKE_GAP_MAX]
    spec = spec.clone()
    spec[-n_spike:] = spec[-n_spike:] / gap
    return spec


def _add_low_cluster(spec: torch.Tensor) -> torch.Tensor:
    """Bend the smallest eigenvalues down into a cluster that stays attached to the bulk.

    The "gap" mode above detaches one to four eigenvalues from the bulk, which
    gives isolated outliers: the case CG handles best, since it removes an
    isolated eigenvalue in about one iteration. In Krylov terms a cluster of
    small eigenvalues is several of them close to one another, and training
    only on either a smooth bulk or a well separated group risks overfitting to
    both extremes (worklist item A). This produces the case in between.

    A window of the m smallest eigenvalues, m between 10 and 30, is multiplied
    by a profile that is 1 where the window meets the bulk and levels off at a
    floor r below it:
        f(j) = r + (1 - r) g(j),
        g(j) = (1 - w) (1 + j)^(-p) + w exp(-j / tau),   j = 0 .. m-1,
    with j counted from the bulk. g, a polynomial plus an exponential, sets how
    fast the descent happens; the floor is what makes a cluster, because once g
    has decayed the remaining eigenvalues all sit just above r times the bulk's
    bottom, close to one another. Without the floor the profile only steepens
    the tail. Drawing w, p and tau per spectrum gives a family of shapes rather
    than one (w = 0, p = 1 is the division by 1, 2, 3, ... proposed at the
    meeting, held at the floor).

    The floor is r = 1 / depth, with depth uniform over [1, SPIKE_GAP_MAX], so
    kappa inflates by at most the same factor as in the gap mode: the two modes
    spend the same conditioning budget and differ only in how the small
    eigenvalues are arranged. An unbounded profile would reach the float32
    limit that made the first spike attempt fail. p is kept at or below 1.5 and
    tau at or above 1.5 so the first step of the descent stays below a factor 3,
    which is where panel (d) of tools/plot_training_spectra.py starts calling a
    step a gap.

    Every multiplier is at most 1 and they decrease along the window, so the
    order is preserved and the two largest entries, which the callers' spec[1]
    filter reads, are untouched (m is capped at a fifth of the dimension).

    `spec` must be sorted descending.
    """
    d = spec.numel()
    m = int(torch.randint(10, 31, (1,), generator=GEN).item())
    m = min(m, d // 5)
    if m < 3:
        return spec
    depth = 1.0 + (SPIKE_GAP_MAX - 1.0) * torch.rand(1, generator=GEN).item()
    w = torch.rand(1, generator=GEN).item()                   # weight of the exponential
    p = 0.5 + 1.0 * torch.rand(1, generator=GEN).item()       # polynomial rate, 0.5 to 1.5
    tau = 1.5 + 3.5 * torch.rand(1, generator=GEN).item()     # exponential scale, 1.5 to 5 eigenvalues
    j = torch.arange(m, dtype=torch.float64)
    g = (1.0 - w) * torch.pow(1.0 + j, -p) + w * torch.exp(-j / tau)
    floor = 1.0 / depth
    profile = floor + (1.0 - floor) * g
    spec = spec.clone()
    spec[-m:] = spec[-m:] * profile.to(spec.dtype)
    return spec



###############################################################################
# Dataset generation ##########################################################
###############################################################################

def generate_linsolve(num_batches, batch_size, dim, device='cpu', shift_ratio=0.0, dtype=torch.float32, spd=True, spike_ratio=0.0, spike_mode='gap', max_kappa=None) -> torch.Tensor:
    if spike_mode not in SPIKE_MODES:
        raise ValueError("spike_mode must be one of %s, got %r" % (SPIKE_MODES, spike_mode))
    num_samples = num_batches * batch_size
    dataset = torch.empty((num_samples, dim), device=device, dtype=dtype)
    tries = 0
    total_samples = 0
    shift_prob = shift_ratio
    while total_samples < num_samples:
        tries += 1
        hypers = sobol_hyper_samples(1)
        s, k, a, g, e = hypers[0].tolist()
        prob = torch.rand(1, generator=GEN).item()
        exp = 1.5 * torch.rand(1, generator=GEN).item()+2*(dim/2000)
        k = k * 10 ** exp / 50
        min_second_eig = MIN_SECOND_EIGENVALUE
        max_second_eig = MAX_SECOND_EIGENVALUE
        spec = make_spectrum(dim, s, k, a, g, e)
        if not spd:
            signs = torch.bernoulli(torch.full((dim,), 0.5), generator=GEN).to(device) * 2 - 1
            spec = spec * signs
        # 3. Normalize by Spectral Radius (Max Magnitude)
        # We divide by the largest absolute value so the range is [-1, 1]
        max_mag = torch.max(torch.abs(spec))
        spec = spec / max_mag
        spec, _ = torch.sort(spec, descending=True)
        # Optional random flip for diversity
        if prob < shift_prob:
            prob2 = torch.rand(1, generator=GEN).item()
            spec = torch.ones_like(spec) - spec / (1.0001 + 0.1 * prob2)
            spec, _ = torch.sort(spec, descending=True)
            spike_prob = torch.rand(1, generator=GEN).item()
            # if spike_prob < 0.2:
            #     spike_idx = torch.randint(1, 5, (1,)).item()
            #     spec[3: -spike_idx] = spec[3]
        prob2 = torch.rand(1, generator=GEN).item()
        if prob2 < 0.25:
            # random number between 3 to 10
            rand_int = torch.randint(3, 11, (1,), generator=GEN)
            prob3 = torch.rand(1, generator=GEN).item()
            spec[-rand_int:] = spec[-rand_int:] + prob3 * spec[-rand_int:]
        # After the block above, which pulls the smallest entries up. The spike
        # pushes them back down and must win, so it goes last.
        if spike_ratio > 0.0 and torch.rand(1, generator=GEN).item() < spike_ratio:
            spec = _add_low_spikes(spec) if spike_mode == 'gap' else _add_low_cluster(spec)
        spec = torch.sort(spec, descending=True).values
        spec = spec / spec[0]
        # spec = spec / (1.0001 + 0.1 * torch.rand(1, generator=GEN).item())
        # max_kappa keeps only spectra of condition number below it, by the same rejection; None changes nothing
        if spec[1] >= min_second_eig and spec[1] <= max_second_eig and (max_kappa is None or spec[0] < max_kappa * spec[-1]):
            dataset[total_samples] = spec
            total_samples += 1
    print(f"Collected {num_samples} valid spectra after {tries} attempts.")
    dataset = dataset.view(num_batches, batch_size, dim)
    return dataset

def generate_eigs(num_batches, batch_size, dim, device='cpu', shift_ratio=0.0, dtype=torch.float32, spd=True) -> torch.Tensor:
    num_samples = num_batches * batch_size
    dataset = torch.empty((num_samples, dim), device=device, dtype=dtype)
    tries = 0
    total_samples = 0
    
    shift_prob = shift_ratio
    while total_samples < num_samples:
        tries += 1
        hypers = sobol_hyper_samples(1)
        s, k, a, g, e = hypers[0].tolist()
        prob = torch.rand(1, generator=GEN).item()
        if prob < 0:
            k = k * 100
            min_second_eig = 1 - (1 - MIN_SECOND_EIGENVALUE) * 0.2
            max_second_eig = 1 - (1 - MAX_SECOND_EIGENVALUE) * 0.2
        else:
            min_second_eig = MIN_SECOND_EIGENVALUE
            max_second_eig = MAX_SECOND_EIGENVALUE
            
        spec = make_spectrum(dim, s, k, a, g, e)
        
        if not spd:
            signs = torch.bernoulli(torch.full((dim,), 0.5), generator=GEN).to(device) * 2 - 1
            spec = spec * signs

        # 3. Normalize by Spectral Radius (Max Magnitude)
        # We divide by the largest absolute value so the range is [-1, 1]
        max_mag = torch.max(torch.abs(spec))
        spec = spec / max_mag
        spec, _ = torch.sort(spec, descending=True)
    
        # Optional random flip for diversity
        if prob < shift_prob:
            prob2 = torch.rand(1, generator=GEN).item()
            spec = torch.ones_like(spec) - spec / (1.0001 + 0.1 * prob2)
            spec, _ = torch.sort(spec, descending=True)
            spike_prob = torch.rand(1, generator=GEN).item()
            # if spike_prob < 0.2:
            #     spike_idx = torch.randint(1, 5, (1,)).item()
            #     spec[3: -spike_idx] = spec[3]
        prob2 = torch.rand(1, generator=GEN).item()
        if prob2 < 0.25:
            # random number between 3 to 10
            rand_int = torch.randint(3, 11, (1,), generator=GEN)
            prob3 = torch.rand(1, generator=GEN).item()
            spec[-rand_int:] = spec[-rand_int:] + prob3 * spec[-rand_int:]
        
        spec = torch.sort(spec, descending=True).values
        spec = spec / spec[0]
        # spec = spec / (1.0001 + 0.1 * torch.rand(1, generator=GEN).item())

        if spec[1] >= min_second_eig and spec[1] <= max_second_eig:
            dataset[total_samples] = spec
            total_samples += 1
    print(f":heavy_check_mark: Collected {num_samples} valid spectra after {tries} attempts.")
    dataset = dataset.view(num_batches, batch_size, dim)
    return dataset