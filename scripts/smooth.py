"""
Smooth trend along the stream: local quadratic regression with a Gaussian kernel.

At each point x0 we fit y = a + b(x - x0) + c(x - x0)^2 with weights exp(-(x - x0)^2 / 2h^2)
and keep a. Using a quadratic rather than a line stops a wide kernel from cutting corners on a
curved track. Outliers are clipped at 3 sigma (sigma from the MAD) and the fit is redone.

h sets the smoothing scale. For h = 15 deg, a wiggle of wavelength 20 deg survives untouched,
40 deg loses 23% and 60 deg loses 65% (transfer function (1 + (kh)^2/2) exp(-(kh)^2/2)).
"""
import numpy as np

BANDWIDTH = 15.0  # deg


def local_quadratic(x, y, x0, h):
    """Kernel-weighted quadratic fit, evaluated at every point in x0.

    For each evaluation point x0_i we fit a parabola to all the data,
        y ~ a + b dx + c dx^2,   dx = x - x0_i,
    weighting each star by w = exp(-dx^2 / 2h^2), so only stars within a few h of x0_i matter.
    The smooth value at x0_i is the intercept a (the parabola evaluated at dx = 0).

    Minimising sum w (y - a - b dx - c dx^2)^2 gives the 3x3 normal equations
        [s0 s1 s2] [a]   [t0]
        [s1 s2 s3] [b] = [t1]
        [s2 s3 s4] [c]   [t2]
    with s_k = sum w dx^k and t_k = sum w dx^k y. We build and solve one such system per x0_i,
    all at once.

    Parameters
    ----------
    x, y : (N,) arrays
        Data, e.g. phi1 [deg] and a velocity or proper motion.
    x0 : (M,) array
        Points where the smooth curve is evaluated (a fine grid in phi1).
    h : float
        Kernel width, same units as x. Sets the smoothing scale.

    Returns
    -------
    (M,) array
        The smooth curve at x0.
    """
    dx = x[None, :] - x0[:, None]           # (M, N): offset of every star from every grid point
    w = np.exp(-0.5 * (dx / h) ** 2)        # (M, N): Gaussian weights

    # weighted sums s_k (k = 0..4) and t_k (k = 0..2), each an (M,) array over grid points
    s = [np.sum(w * dx**k, axis=1) for k in range(5)]
    t = [np.sum(w * dx**k * y, axis=1) for k in range(3)]

    # normal-equation matrices, built as (3, 3, M) and reordered to (M, 3, 3) for a batched solve
    A = np.array([[s[0], s[1], s[2]],
                  [s[1], s[2], s[3]],
                  [s[2], s[3], s[4]]]).transpose(2, 0, 1)
    b = np.array(t).T[..., None]            # (M, 3, 1) right-hand sides

    # solve all M systems; keep a (the first coefficient) for each grid point
    return np.linalg.solve(A, b)[:, 0, 0]


def robust_smooth(x, y, h=BANDWIDTH, nsig=3, niter=5, ngrid=400):
    """Smooth trend of y(x) with iterative sigma clipping.

    1. Evaluate local_quadratic on a fine grid of ngrid points spanning the data.
    2. Interpolate it to every star and compute residuals.
    3. Estimate the scatter robustly, sigma = 1.4826 * MAD (equals the standard deviation for
       Gaussian data, but is not pulled by outliers), and drop stars with |residual| > nsig sigma.
    4. Repeat niter times (each pass refits with only the kept stars), then fit once more.

    Parameters
    ----------
    x, y : (N,) arrays
        Data, e.g. phi1 [deg] and a velocity or proper motion.
    h : float
        Kernel width (smoothing scale), same units as x.
    nsig : float
        Clipping threshold in units of sigma.
    niter : int
        Number of clip-and-refit passes.
    ngrid : int
        Number of grid points the curve is evaluated on before interpolating.

    Returns
    -------
    callable
        f(xx): the smooth curve at any xx, by linear interpolation of the grid. Residuals are
        y - f(x). Clipped stars are only excluded from the fit; f can be evaluated anywhere.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    grid = np.linspace(x.min(), x.max(), ngrid)

    keep = np.ones(len(x), bool)            # start with every star
    for _ in range(niter):
        trend = local_quadratic(x[keep], y[keep], grid, h)
        resid = y - np.interp(x, grid, trend)                      # residuals of ALL stars
        mad = np.median(np.abs(resid[keep] - np.median(resid[keep])))
        keep = np.abs(resid) < nsig * 1.4826 * mad                 # clipped stars can come back

    trend = local_quadratic(x[keep], y[keep], grid, h)             # final fit with the kept stars
    return lambda xx: np.interp(xx, grid, trend)



