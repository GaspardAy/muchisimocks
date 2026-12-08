"""
Plot/notebook helpers for muchisimocks inference.

This module centralizes "tag construction" logic so notebooks can stay small.
It is designed to work with the current codebase where noise parameters live
inside the bias parameter dataframe (no separate Anoise tag needed).
"""

from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Union

import numpy as np
from pathlib import Path

import data_loader
import paths
import utils_inference

param_label_dict = {'omega_cold': r'$\Omega_\mathrm{cold}$',
                'sigma8_cold': r'$\sigma_{8}$',
                'sigma_8': r'$\sigma_{8}$',
                'hubble': r'$h$',
                'h': r'$h$',
                'ns': r'$n_\mathrm{s}$',
                'n_s': r'$n_\mathrm{s}$',
                'omega_baryon': r'$\Omega_\mathrm{b}$',
                'omega_m': r'$\Omega_\mathrm{m}$',
                'b1': r'$b_1$',
                'b2': r'$b_2$',
                'bs2': r'$b_{s^2}$',
                'bl': r'$b_{\Delta}$',
                'An_gaussian': r'$A_\mathrm{noise}$',
                'An_homog': r'$A_\mathrm{noise}^{\mathrm{homog}}$',
                'An_b1': r'$A_\mathrm{noise}^{b_1}$',
                'An_b2': r'$A_\mathrm{noise}^{b_2}$',
                'An_bs2': r'$A_\mathrm{noise}^{bs_2}$',
                'An_bl': r'$A_\mathrm{noise}^{\Delta}$',
                'An2_homog': r'$A_{\mathrm{noise}^{2}}^{\mathrm{homog}}$',
                'An2_bl': r'$A_{\mathrm{noise}^{2}}^{\Delta}$',
                'sigma8xb1': r'$\sigma_8 \times b_1$',
                'sigma8_cold_x_b1': r'$\sigma_8 b_1$',
                'sigma8_cold_x_An_b1': r'$\sigma_8 A_\mathrm{noise}^{b_1}$',
                'sigma8_cold_x_bl': r'$\sigma_8 b_{\Delta}$',
                'sigma8_cold_x_An_bl': r'$\sigma_8 A_\mathrm{noise}^{\Delta}$',
                'sigma8_cold_sq_x_b2': r'$\sigma_8^2 b_2$',
                'sigma8_cold_sq_x_bs2': r'$\sigma_8^2 b_{s^2}$',
                'sigma8_cold_sq_x_An_b2': r'$\sigma_8^2 A_\mathrm{noise}^{b_2}$',
                'sigma8_cold_sq_x_An_bs2': r'$\sigma_8^2 A_\mathrm{noise}^{bs_2}$',
                }

color_dict_methods = {'mn': 'blue', 'sbi': 'green', 'emcee': 'purple', 'dynesty': 'red'}
label_dict_methods = {'mn': 'Moment Network', 'sbi': 'SBI', 'emcee': 'MCMC (emcee)', 'dynesty': 'MCMC (dynesty)', 'fisher': 'Fisher'}
labels_pnn = ['$1 1$', '$1 \\delta$', '$1 \\delta^2$', '$1 s^2$', '$ 1 \\nabla^2\\delta$', '$\\delta \\delta$', '$\\delta \\delta^2$', '$\\delta s^2$', '$\\delta \\nabla^2\\delta$', '$\\delta^2 \\delta^2$', '$\\delta^2 s^2$', '$\\delta^2 \\nabla^2\\delta$', '$s^2 s^2$', '$s^2 \\nabla^2\\delta$', '$\\nabla^2\\delta \\nabla^2\\delta$']
labels_statistics = {'pk': '$P_\\mathrm{gg}(k)$', 'pkl2': '$P_\\mathrm{gg}(k)^2$', 'pkl4': '$P_\\mathrm{gg}(k)^4$', 'bispec': '$B(k_1,k_2,k_3)$', 'pgm': '$P_\\mathrm{gm}(k)$'}
color_dict_statistics = {('pk',): '#54afd6', ('pkl2',): "#155b79", ('pkl4',): "#062e79", ('bispec',): '#e14e4e', ('pgm',): '#d18b13', ('pk', 'bispec'): '#b0198f', ('pk', 'pgm'): '#327a3c', ('pk', 'bispec', 'pgm'): '#5e2e1f'}
labels_biasparams = {
    '_biaszen_p4_n10000': r'1x $\{b\}$ per cosmo',
    '_biaszen_p4_n50000': r'5x $\{b\}$ per cosmo',
    '_biaszen_p4_n100000': r'10x $\{b\}$ per cosmo',
    '_biaszen_p4_n200000': r'20x $\{b\}$ per cosmo',
}

def get_mask_label(tags_mask):
    if not tags_mask:
        return ''

    labels = []
    for mask_part in tags_mask.split('_'):
        if not mask_part:
            continue
        if mask_part.startswith('kb'):
            kmax = float(mask_part.split('kb')[1])
            labels.append(rf'$k_\text{{max}}^\text{{bispec}}={kmax}$')
        elif mask_part.startswith('kpgm'):
            kmax = float(mask_part.split('kpgm')[1])
            labels.append(rf'$k_\text{{max}}^\text{{pgm}}={kmax}$')
        elif mask_part.startswith('kp'):
            kmax = float(mask_part.split('kp')[1])
            labels.append(rf'$k_\text{{max}}^\text{{pk}}={kmax}$')

    return ', '.join(labels)


def get_stat_label(statistics):
    labels = [labels_statistics[stat] for stat in statistics]
    return ' + '.join(labels)


def get_stat_colors(statistics_arr):
    colors = []
    for statistics in statistics_arr:
        key = tuple(statistics)
        colors.append(color_dict_statistics.get(key, '#808080'))
    return colors


def _ensure_list(x: Union[str, Sequence[str], None], n: int) -> List[Optional[str]]:
    """Normalize `x` to a list of length `n`."""
    if x is None:
        return [None] * n
    if isinstance(x, str):
        return [x] * n
    x_list = list(x)
    if len(x_list) != n:
        raise ValueError(f"Expected length {n}, got {len(x_list)}.")
    return x_list


def get_param_names_key():
    """
    Shared parameter-name lists used for 1D coverage plots.

    Returns
    -------
    (param_names_key, param_names_key_rp)
        - `param_names_key`: unreparameterized names
        - `param_names_key_rp`: reparameterized names (sigma8*bias combinations)
    """
    param_names_key = ["omega_cold", "sigma8_cold", "b1"]
    param_names_key_fog = ["omega_cold", "sigma8_cold", "b1", "f_sat", "lambda_fog"]
    param_names_key_rp = ["omega_cold", "sigma8_cold", "sigma8_cold_x_b1"]
    return param_names_key, param_names_key_fog, param_names_key_rp


def get_param_names_key_plot():
    """
    Parameter names for 1D coverage histograms / comparison plots.

    Includes unreparameterized cosmology and ``b1``, plus the NPE training
    coordinate ``sigma8_cold_x_b1`` (σ₈×b₁) appended after unreparameterization.
    """
    param_names_key, _ = get_param_names_key()
    return param_names_key + ["sigma8_cold_x_b1"]


def append_sigma8_cold_x_b1(theta, param_names, covs=None):
    """
    Append ``sigma8_cold_x_b1`` = σ₈×b₁ when both factors are already present.

    Parameters
    ----------
    theta : array, shape (..., n_params) or (..., n_samples, n_params)
    param_names : sequence of str
    covs : optional array, shape (..., n_samples, n_params, n_params)

    Returns
    -------
    theta_out, param_names_out, covs_out
    """
    names = [str(n) for n in param_names]
    if "sigma8_cold_x_b1" in names:
        covs_out = None if covs is None else np.asarray(covs, dtype=float)
        return np.asarray(theta, dtype=float), names, covs_out
    if "sigma8_cold" not in names or "b1" not in names:
        raise ValueError(
            "append_sigma8_cold_x_b1 requires sigma8_cold and b1 in param_names"
        )

    theta = np.asarray(theta, dtype=float)
    i_s8 = names.index("sigma8_cold")
    i_b1 = names.index("b1")
    prod = theta[..., i_s8] * theta[..., i_b1]
    theta_out = np.concatenate([theta, prod[..., np.newaxis]], axis=-1)
    names_out = names + ["sigma8_cold_x_b1"]

    if covs is None:
        return theta_out, names_out, None

    covs = np.asarray(covs, dtype=float)
    if covs.ndim < 3:
        raise ValueError("covs must have shape (..., n_samples, n_params, n_params)")
    n = covs.shape[-1]
    n_samp = covs.shape[-3]
    lead_shape = covs.shape[:-3]
    cov_out = np.zeros((*lead_shape, n_samp, n + 1, n + 1), dtype=float)
    cov_out[..., :n, :n] = covs

    s8 = theta[..., i_s8]
    b1 = theta[..., i_b1]
    var_prod = (
        b1**2 * covs[..., :, i_s8, i_s8]
        + s8**2 * covs[..., :, i_b1, i_b1]
        + 2.0 * s8 * b1 * covs[..., :, i_s8, i_b1]
    )
    cov_out[..., :, n, n] = var_prod
    return theta_out, names_out, cov_out


def setup_inference_tags(
    data_mode: str,
    tag_params: str,
    tag_biasparams: str,
    statistics_arr: Sequence[Sequence[str]],
    bx: int,
    tag_noise: Optional[str] = None,
    tag_reparam: str = "_rp",
    n_train: int = 10000,
    tags_mask: Optional[Sequence[str]] = None,
):
    """
    Construct SBI inference tags for the given statistics and training setup.

    ``tags_mask`` is one joined mask suffix per row of ``statistics_arr`` (same
    string that ``generate_train_config`` inserts after ``tag_stats``: join the
    per-statistic YAML list with ``"".join(tags_mask)``).

    Returns
    -------
    tags_inf, labels, colors, tag_stats_arr
    """
    tag_stats_arr = [f"_{'_'.join(statistics)}" for statistics in statistics_arr]

    if tags_mask is None:
        tags_mask = [""] * len(tag_stats_arr)
    if len(tags_mask) != len(tag_stats_arr):
        raise ValueError("tags_mask must be the same length as statistics_arr.")

    tag_num = f"_bx{bx}_ntrain{n_train}"

    tags_inf = []
    for i, tag_stats in enumerate(tag_stats_arr):
        # tag_stats already includes the leading underscore.
        if tag_noise is None:
            tags_inf.append(
                f"_{data_mode}{tag_stats}{tags_mask[i]}{tag_params}{tag_biasparams}{tag_reparam}{tag_num}"
            )
        else:
            tags_inf.append(
                f"_{data_mode}{tag_stats}{tags_mask[i]}{tag_params}{tag_biasparams}{tag_noise}{tag_reparam}{tag_num}"
            )

    labels = [get_stat_label(stat) for stat in statistics_arr]
    colors = get_stat_colors(statistics_arr)

    return tags_inf, labels, colors, tag_stats_arr


def load_training_params(
    tag_params: str,
    tag_biasparams: str,
    bx: Optional[int] = None,
):
    """
    Load training set parameters and determine which parameters vary.

    Noise parameters are included inside the bias parameter dataframe in the
    current codebase, so we return only:
      - cosmo_param_names_vary
      - bias_param_names_vary
      - param_names_vary = cosmo + bias
    """
    (
        params_df,
        _param_dict_fixed,
        biasparams_df,
        _biasparams_dict_fixed,
        _random_ints,
        _random_ints_bias,
    ) = data_loader.load_params(tag_params, tag_biasparams, bx=bx)

    cosmo_param_names_vary: List[str] = []
    bias_param_names_vary: List[str] = []

    if params_df is not None:
        cosmo_param_names_vary = list(params_df.columns.tolist())

    if biasparams_df is not None:
        # Filter out nested-bias metadata columns (but keep actual physics params,
        # including additive/multiplicative noise parameters, which now live here).
        nested_meta_cols = getattr(data_loader, "NESTED_META_COLS", ["idx_cosmo", "nest_layer"])
        bias_param_names_vary = [c for c in biasparams_df.columns.tolist() if c not in nested_meta_cols]
        if len(bias_param_names_vary) == 0:
            bias_param_names_vary = [
                c
                for c in biasparams_df.columns.tolist()
                if c not in ("idx_cosmo", "nest_layer")
            ]

    param_names_vary = cosmo_param_names_vary + bias_param_names_vary
    return cosmo_param_names_vary, bias_param_names_vary, param_names_vary


def setup_test_tags(
    data_mode: str,
    tag_params_test: str,
    tags_biasparams_test: Union[str, Sequence[str]],
    tag_stats_arr: Sequence[str],
    n_test_eval: Optional[int] = None,
    tag_datagen_test: str = "",
    tags_mask_test: Optional[Sequence[str]] = None,
    tag_noise_test: Optional[str] = None,
):
    """
    Construct tag_test strings for SBI sample loading.

    ``tags_mask_test`` is one joined suffix per ``tag_stats_arr`` entry (same as
    ``generate_test_config``: ``tag_masks = "".join(tags_mask)``).

    Notes
    -----
    - `tag_noise_test` corresponds to the additive-noise portion of the tag.
    - Multiplicative noise parameters are expected to already be included in
      `tags_biasparams_test`.
    """
    n = len(tag_stats_arr)
    tags_biasparams_test_list = _ensure_list(tags_biasparams_test, n)

    if tags_mask_test is None:
        tags_mask_test = [""] * n
    if len(tags_mask_test) != n:
        raise ValueError("tags_mask_test must have the same length as tag_stats_arr.")

    noise_tag = "" if tag_noise_test is None else tag_noise_test

    tags_data_test = []
    for i in range(n):
        base = f"_{data_mode}{tag_stats_arr[i]}{tags_mask_test[i]}{tag_params_test}{tags_biasparams_test_list[i]}{noise_tag}{tag_datagen_test}"
        if n_test_eval is not None:
            base = f"{base}_neval{n_test_eval}"
        tags_data_test.append(base)
    return tags_data_test


def setup_shame_mock_test_tags(
    tag_stats_arr: Sequence[str],
    tag_mock: str = "_nbar0.00022",
    data_mode_test: str = "shame",
    data_mode: Optional[str] = None,
    tags_mask: Optional[Sequence[str]] = None,
):
    """
    Construct OOD SHAMe test tags used for SBI sample loading.

    ``tags_mask`` is one joined suffix per ``tag_stats_arr`` entry (same mask
    segment as in ``generate_test_config_ood`` / ``submit_inf_test.sh``).

    Accepts `data_mode` as an alias for `data_mode_test` for notebook
    compatibility.
    """
    if data_mode is not None:
        data_mode_test = data_mode
    n = len(tag_stats_arr)
    if tags_mask is None:
        tags_mask = [""] * n
    if len(tags_mask) != n:
        raise ValueError("tags_mask must be the same length as tag_stats_arr.")
    return [f"_{data_mode_test}{tag_stats_arr[i]}{tags_mask[i]}{tag_mock}" for i in range(n)]


def _covs_pred_to_per_sample(
    cov_raw: np.ndarray,
    n_samples: int,
    P: int,
    tag_inf: str,
) -> np.ndarray:
    """
    Covariances from ``get_moments_test_sbi`` are either pooled ``(P, P)`` or
    per-test ``(n_samples, P, P)``. Grid plotting needs the latter.
    """
    c = np.asarray(cov_raw)
    if c.size == 0:
        return np.full((n_samples, P, P), np.nan, dtype=float)
    if c.ndim == 2:
        if c.shape != (P, P):
            raise ValueError(
                f"Covariance shape {c.shape} != ({P}, {P}) for param_names_show; "
                f"tag_inf={tag_inf!r}"
            )
        return np.broadcast_to(c, (n_samples, P, P)).copy()
    if c.ndim == 3:
        if c.shape[1:] != (P, P):
            raise ValueError(
                f"Per-sample covariance {c.shape} incompatible with P={P}; tag_inf={tag_inf!r}"
            )
        if c.shape[0] != n_samples:
            raise ValueError(
                f"Covariance n_samples {c.shape[0]} != {n_samples} from theta/pred; "
                f"tag_inf={tag_inf!r}"
            )
        return c.copy()
    raise ValueError(f"Unexpected covariance ndim {c.ndim} shape {c.shape}; tag_inf={tag_inf!r}")


def load_test_predictions(
    tags_inf: Sequence[str],
    tags_data_test: Sequence[str],
    tag_params_test: str,
    tags_biasparams_test: Union[str, Sequence[str]],
    cosmo_param_names_vary: Sequence[str],
    bias_param_names_vary: Sequence[str],
    param_names_vary: Sequence[str],
    tag_reparam: str = "_rp",
    n_test_eval: Optional[int] = None,
    param_names_show: Optional[Sequence[str]] = None,
):
    """
    Load SBI predicted moments and the corresponding true parameter values.

    This mirrors the older notebook logic, but uses the updated API
    (no tag_Anoise, and noise parameters are part of bias parameters).

    Returned ``covs_pred_arr`` has shape ``(n_chains, n_samples, P, P)`` with
    ``P = len(param_names_show)``, suitable for ``plot_comp_mean_subplots_grid``
    (pooled ``(P, P)`` covariances are broadcast to every test row).
    """
    n = len(tags_inf)
    tags_biasparams_test_list = _ensure_list(tags_biasparams_test, n)

    if param_names_show is None:
        _theta0, _cov0, param_names = utils_inference.get_moments_test_sbi(tags_inf[0], tag_test=tags_data_test[0])
        param_names_show = list(param_names)

    theta_true_arr, theta_pred_arr, vars_pred_arr, covs_pred_arr = [], [], [], []

    for i in range(n):
        _theta_test_pred, _covs_test_pred, param_names_chain = utils_inference.get_moments_test_sbi(
            tags_inf[i], tag_test=tags_data_test[i], param_names=param_names_show
        )

        theta_test = data_loader.load_theta_test(
            tag_params_test,
            tags_biasparams_test_list[i],
            cosmo_param_names_vary=list(cosmo_param_names_vary),
            bias_param_names_vary=list(bias_param_names_vary),
        )

        # Ensure shape is [n_samples, n_params] for downstream indexing.
        if theta_test.ndim == 1:
            n_samples = n_test_eval if n_test_eval is not None else _theta_test_pred.shape[0]
            theta_test = np.tile(theta_test, (n_samples, 1))
            _theta_test_pred = _theta_test_pred[:n_samples]
            if _covs_test_pred.ndim == 3:
                _covs_test_pred = _covs_test_pred[:n_samples]
        elif n_test_eval is not None:
            theta_test = theta_test[:n_test_eval]
            _theta_test_pred = _theta_test_pred[:n_test_eval]
            if _covs_test_pred.ndim == 3:
                _covs_test_pred = _covs_test_pred[:n_test_eval]

        if tag_reparam:
            theta_test, param_names_test_reparam = utils_inference.reparameterize_theta(theta_test, list(param_names_vary))
        else:
            param_names_test_reparam = list(param_names_vary)

        # Extract only the parameters we want to show.
        theta_true_inf, theta_pred_inf, vars_pred_inf = [], [], []
        for pn in param_names_show:
            if pn in param_names_chain:
                idx = list(param_names_chain).index(pn)
                theta_pred_inf.append(_theta_test_pred[:, idx])

                if _covs_test_pred.ndim == 2:
                    vars_pred_inf.append(np.full(theta_test.shape[0], _covs_test_pred[idx, idx]))
                else:
                    vars_pred_inf.append(_covs_test_pred[:, idx, idx])

                if pn in param_names_test_reparam:
                    idx_test = list(param_names_test_reparam).index(pn)
                    theta_true_inf.append(theta_test[:, idx_test])
                else:
                    theta_true_inf.append(np.full(theta_test.shape[0], np.nan))
            else:
                theta_true_inf.append(np.full(theta_test.shape[0], np.nan))
                theta_pred_inf.append(np.full(theta_test.shape[0], np.nan))
                vars_pred_inf.append(np.full(theta_test.shape[0], np.nan))

        theta_true_arr.append(np.array(theta_true_inf).T)
        theta_pred_arr.append(np.array(theta_pred_inf).T)
        vars_pred_arr.append(np.array(vars_pred_inf).T)
        P = len(param_names_show)
        n_samples = theta_test.shape[0]
        covs_pred_arr.append(
            _covs_pred_to_per_sample(_covs_test_pred, n_samples, P, tags_inf[i])
        )

    cov_shapes = {tuple(a.shape) for a in covs_pred_arr}
    if len(cov_shapes) > 1:
        raise ValueError(
            "load_test_predictions: per-chain (n_samples, P, P) cov shapes differ — "
            f"cannot stack for grid plots: {sorted(cov_shapes)}"
        )
    covs_stacked = np.stack(covs_pred_arr, axis=0)

    return (
        np.array(theta_true_arr),
        np.array(theta_pred_arr),
        np.array(vars_pred_arr),
        covs_stacked,
        list(param_names_show),
    )


def _sbi_samples_pred_path(tag_inf: str, tag_test: str) -> Path:
    """Path to finalized test predictions (`samples_test*_pred.npy`) that loaders use."""
    dir_sbi = paths.DIR_RESULTS / "results_sbi" / f"sbi{tag_inf}"
    return dir_sbi / f"samples_test{tag_test}_pred.npy"


def sbi_samples_exist(tag_inf: str, tag_test: str) -> bool:
    """Whether finalized SBI posterior samples for this tag_test exist on disk."""
    return _sbi_samples_pred_path(tag_inf, tag_test).exists()


def filter_available_chains(
    tags_inf: Sequence[str],
    tags_test: Sequence[str],
    inf_methods: Sequence[str],
    labels: Sequence[str],
    colors: Sequence[str],
):
    """Filter to only those (tag_inf, tag_test) pairs that exist on disk."""
    keep = [sbi_samples_exist(ti, tt) for ti, tt in zip(tags_inf, tags_test)]
    if not any(keep):
        return [], [], [], [], []
    tags_inf_kept = [t for t, k in zip(tags_inf, keep) if k]
    tags_test_kept = [t for t, k in zip(tags_test, keep) if k]
    inf_methods_kept = [m for m, k in zip(inf_methods, keep) if k]
    labels_kept = [l for l, k in zip(labels, keep) if k]
    colors_kept = [c for c, k in zip(colors, keep) if k]
    return tags_inf_kept, tags_test_kept, inf_methods_kept, labels_kept, colors_kept

