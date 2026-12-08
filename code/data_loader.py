"""Load mock/emu statistics, parameters, and train/val/test splits for muchisimocks."""
import numpy as np
import os
import pandas as pd
from pathlib import Path
import re

import paths
import utils_model
import utils_inference

NESTED_META_COLS = ['idx_cosmo', 'nest_layer']


def _default_dir_params(dir_params):
    if dir_params is None:
        return str(paths.PROJECT_ROOT / "data" / "params")
    return dir_params


def _default_masks_dir():
    return str(paths.PROJECT_ROOT / "data" / "masks")


def _is_nested_bias(biasparams_df):
    """Check if bias params DataFrame has nested metadata columns."""
    return biasparams_df is not None and 'idx_cosmo' in biasparams_df.columns


def _get_bias_param_cols(biasparams_df):
    """Get only the parameter columns (excluding metadata)."""
    return [c for c in biasparams_df.columns if c not in NESTED_META_COLS]


def load_data(data_mode, statistics, tag_params, tag_biasparams,
              tag_noise=None,
              tags_mask=None,
              kwargs={}, bx=None, n_cosmo_max=None, cosmo_indices=None):
    
    k, y, y_err = [], [], []
    if tags_mask is None:
        tags_mask = [''] * len(statistics)
    if len(tags_mask) != len(statistics):
        raise ValueError(f"Expected tags_mask length {len(statistics)}, got {len(tags_mask)}.")

    for i_stat, statistic in enumerate(statistics):
        # idxs_params should be the same for all so will just grab last one
        if data_mode == 'muchisimocks':
            k_i, y_i, y_err_i, idxs_params = load_data_muchisimocks(statistic,
                                            tag_params, tag_biasparams, 
                                            tag_noise=tag_noise,
                                            bx=bx, n_cosmo_max=n_cosmo_max,
                                            cosmo_indices=cosmo_indices,
                                            **kwargs)
        else:
            raise ValueError(f"Data mode {data_mode} not recognized!")
        print(f"Loaded {statistic} data with shape {y_i.shape}")
        k_i, y_i, y_err_i = mask_data(statistic, tags_mask[i_stat], k_i, y_i, y_err_i)
        print(k_i.shape, y_i.shape, y_err_i.shape)

        k.append(k_i)
        y.append(y_i)
        y_err.append(y_err_i)    

    params_df, param_dict_fixed, biasparams_df, biasparams_dict_fixed, random_ints, random_ints_bias = load_params(tag_params, tag_biasparams, bx=bx)
    return k, y, y_err, idxs_params, params_df, param_dict_fixed, biasparams_df, biasparams_dict_fixed, random_ints, random_ints_bias


def load_data_ood(data_mode, statistics, tag_mock, tags_mask=None, kwargs=None):
    """Load OOD data (e.g. shame) for given statistics and tag_mock; tags_mask controls bin masking."""
    if kwargs is None:
        kwargs = {}
    if tags_mask is None:
        tags_mask = [''] * len(statistics)
    if len(tags_mask) != len(statistics):
        raise ValueError(f"Expected tags_mask length {len(statistics)}, got {len(tags_mask)}.")

    k, y, y_err = [], [], []
    for i_stat, statistic in enumerate(statistics):
        # idxs_params should be the same for all so will just grab last one
        if data_mode == 'shame':
            k_i, y_i, y_err_i = load_data_shame(statistic, tag_mock, **kwargs)
        else:
            raise ValueError(f"Data mode {data_mode} not recognized!")
        print(f"Loaded {statistic} data with shape {y_i.shape}")
        k_i, y_i, y_err_i = mask_data(statistic, tags_mask[i_stat], k_i, y_i, y_err_i)

        k.append(k_i)
        y.append(y_i)
        y_err.append(y_err_i)    

    return k, y, y_err


def load_data_shame(statistic, tag_mock):
    stat_name = statistic
    if statistic in ('pkl2', 'pkl4'):
        stat_name = 'pk'
    dir_statistics = f'../data/data_shame/data{tag_mock}/{stat_name}s'
    fn_statistics = f'{dir_statistics}/{stat_name}.npy'
    if not os.path.exists(fn_statistics):
        raise ValueError(f"File {fn_statistics} does not exist!")
    if statistic == 'pk':
        k, stat, error, pk_obj = load_pk(fn_statistics)
    elif statistic == 'pkl2':
        k, stat, error, pk_obj = load_pkl2(fn_statistics)
    elif statistic == 'pkl4':
        k, stat, error, pk_obj = load_pkl4(fn_statistics)
    elif statistic == 'pgm':
        # Keep branch separate in case pk vs pgm file format diverges; pgm currently uses pk key.
        k, stat, error, pk_obj = load_pk(fn_statistics)
    elif statistic == 'bispec':
        k, stat, error, bispec_obj = load_bispec(fn_statistics)
    else:
        raise ValueError(f"Statistic {statistic} not recognized / computed for this dataset (shame, {tag_mock})!")
    print(f"Loaded {statistic} with shape {stat.shape}")
    return k, stat, error


def get_idxs_params(tag_params, tag_biasparams, modecosmo='lh'):
    """
    For each cosmological parameter index, get the corresponding bias parameter indices.
    Returns a list of (idx_mock, idx_bias, idx_noise) tuples.

    NOTE: idx_noise is kept for backward-shape compatibility even though noise parameters
    are now stored inside the bias parameter dataframe.
    """
    params_df, param_dict_fixed = load_cosmo_params(tag_params)
    biasparams_df, biasparams_dict_fixed = load_bias_params(tag_biasparams)
    
    n_cosmo_params = len(params_df)

    idxs_params = []
    for idx_mock in params_df.index:
        # In the new design, noise parameters live inside the bias dataframe.
        # We still output idx_noise to preserve the existing index tuple shape.
        idx_noise = idx_mock
        if modecosmo == 'lh':
            if biasparams_df is None:
                idx_bias = 0
                idxs_params.append((idx_mock, idx_bias, idx_noise))
            elif _is_nested_bias(biasparams_df):
                bias_rows = biasparams_df[biasparams_df['idx_cosmo'] == idx_mock]
                for idx_bias in bias_rows.index:
                    idxs_params.append((idx_mock, idx_bias, idx_noise))
            else:
                idx_bias = idx_mock
                idxs_params.append((idx_mock, idx_bias, idx_noise))
        elif modecosmo == 'fisher':
            if biasparams_df is None:
                idx_bias = 0
                idxs_params.append((idx_mock, idx_bias, idx_noise))
            else:
                if params_df.iloc[idx_mock]['param_shifted'] == 'fiducial':
                    for idx_bias in biasparams_df.index:
                        idxs_params.append((idx_mock, idx_bias, idx_noise))
                else:
                    fiducial_bias_idxs = np.where(biasparams_df['param_shifted'] == 'fiducial')[0]
                    for idx_bias in fiducial_bias_idxs:
                        idxs_params.append((idx_mock, idx_bias, idx_noise))
        else:
            raise ValueError(f"Unknown modecosmo: {modecosmo}")
    return idxs_params


def get_bias_indices_for_idx(idx_mock, modecosmo='lh', params_df=None, biasparams_df=None):
    """
    Get the bias parameter indices corresponding to a power spectrum index.
    
    For LH:
    - nested bias: select rows with idx_cosmo == idx_mock
    - simple (non-nested) LH: assume 1-to-1 mapping (idx_bias == idx_mock)
    For Fisher:
    Get so only one param is shifted each time
    
    Returns:
        list: List of bias parameter indices.
    """
    
    if modecosmo=='lh':
        if biasparams_df is None:
            return [0]
        if _is_nested_bias(biasparams_df):
            return biasparams_df[biasparams_df['idx_cosmo'] == idx_mock].index.tolist()
        # Simple (non-nested) LH: 1-to-1 mapping between cosmology and bias row.
        return [idx_mock]
    elif modecosmo=='fisher':
        assert params_df is not None and biasparams_df is not None, "params_df and biasparams_df must be provided"
        if params_df.iloc[idx_mock]['param_shifted']=='fiducial':
            idxs_bias = biasparams_df.index
        else:
            idxs_bias = np.where(biasparams_df['param_shifted']=='fiducial')[0]        
    return idxs_bias


def _validate_tag_mask(statistic: str, tag_mask: str) -> None:
    """
    Validate that `tag_mask` is either "" (no masking) or one of the supported
    kmax/bin-selection tokens for the given statistic.

    This prevents accidentally applying bispectrum/k tokens to pgm (or vice-versa)
    and silently returning an "all bins" mask.
    """
    if not isinstance(tag_mask, str):
        raise TypeError(f"tag_mask must be a string (or empty string). Got {type(tag_mask)}")

    tag_mask = tag_mask.strip()
    if tag_mask == "":
        return

    # Supported mask tokens:
    # - pk:    'kmaxpk' or 'kp'
    # - bispec:'kmaxbispec' or 'kb'
    # - pgm:   'kmaxpgm' or 'kpgm'
    allowed = None
    if statistic in ("pk", "pklin"):
        allowed = r"^_?(?:kmaxpk|kp)(\d+(?:\.\d+)?)$"
    elif statistic == "bispec":
        allowed = r"^_?(?:kmaxbispec|kb)(\d+(?:\.\d+)?)$"
    elif statistic == "pgm":
        allowed = r"^_?(?:kmaxpgm|kpgm)(\d+(?:\.\d+)?)$"
    else:
        # mask_data() prints and falls back for unknown statistics; keep behavior.
        return

    if allowed is None or re.fullmatch(allowed, tag_mask) is None:
        raise ValueError(
            f"Invalid tags_mask token {tag_mask!r} for statistic {statistic!r}. "
            f"Allowed: {allowed!r} (or '' for no mask)."
        )


def mask_data(statistic, tag_mask, k, y, y_err):
    if isinstance(tag_mask, str):
        tag_mask = tag_mask.strip()
    _validate_tag_mask(statistic, tag_mask)

    if statistic in ('pk', 'pklin'):
        mask = get_Pk_mask(tag_mask=tag_mask, k=k)
    elif statistic == 'pkl2':
        mask = get_Pkl2_mask(tag_mask=tag_mask, k=k)
    elif statistic == 'pkl4':
        mask = get_Pkl4_mask(tag_mask=tag_mask, k=k)
    elif statistic == 'pgm':
        mask = get_Pgm_mask(tag_mask=tag_mask, k=k)
    elif statistic == 'bispec':
        mask = get_bispec_mask(tag_mask=tag_mask, k=k, bispec=y)
    else:
        print("No mask for this statistic, using all data")
        mask = [True]*y.shape[-1]
        mask = np.array(mask)
    print(f"Masked {np.sum(~np.array(mask).astype(bool))} out of {len(mask)} bins")
    mask = mask.astype(bool)
    if k.ndim == 1:
        k_masked = k[mask]
    elif k.ndim == 2:
        k_masked = k[:,mask]
    else:
        raise ValueError(f"Unexpected k shape: {k.shape}")
    print(y.shape[-1], mask.shape, mask.shape[-1])
    if y.shape[-1] != mask.shape[-1]:
        mask_y = np.concatenate([mask, mask])
    else:
        mask_y=mask

    if y.ndim == 1:
        return k_masked, y[mask_y], y_err[mask]
    elif y.ndim == 2:
        return k_masked, y[:,mask_y], y_err[:,mask]
    else:
        raise ValueError(f"Unexpected y shape: {y.shape}")


# TODO make mask saving more robust
# used to both remove nonpositive data, and to select certain k_bins
def _build_pk_mask(tag_mask, k_arr):
    mask = np.ones(k_arr.shape[-1], dtype=bool)
    if 'kmaxpk' in tag_mask or 'kp' in tag_mask:
        match = re.search(r'(?:kmaxpk|kp)([\d.]+)', tag_mask)
        if match:
            kmax = float(match.group(1))
            if k_arr.ndim == 1:
                mask = mask & (k_arr < kmax)
            elif k_arr.ndim == 2:
                mask = mask & np.all(k_arr < kmax, axis=0)
            else:
                raise ValueError(f"Unexpected k shape for pk masking: {k_arr.shape}")
        else:
            raise ValueError(f"Could not extract kmax value from tag_mask: {tag_mask}")
    return mask


def get_Pk_mask(tag_mask='', k=None):
    dir_masks = _default_masks_dir()
    # Mask depends only on the intended bin selection (tag_mask), not on data values.
    fn_mask = f'{dir_masks}/mask_pk{tag_mask}.txt'
    n_bins = None if k is None else np.asarray(k).shape[-1]
    if os.path.exists(fn_mask):
        mask = np.loadtxt(fn_mask, dtype=bool)
        # Stale/empty mask files (e.g. from concurrent first writes) must not zero out P(k).
        if mask.size == 0 or (n_bins is not None and mask.size != n_bins):
            if k is None:
                raise ValueError(
                    f"Invalid mask file {fn_mask} (size={mask.size}); pass k to regenerate."
                )
            print(
                f"Regenerating pk mask {fn_mask} "
                f"(loaded size={mask.size}, expected {n_bins})"
            )
            mask = _build_pk_mask(tag_mask, np.asarray(k))
            os.makedirs(dir_masks, exist_ok=True)
            np.savetxt(fn_mask, mask.astype(int), fmt='%i')
        return mask

    assert k is not None, "must pass k, if mask doesn't yet exist!"
    k_arr = np.asarray(k)
    mask = _build_pk_mask(tag_mask, k_arr)
    os.makedirs(dir_masks, exist_ok=True)
    np.savetxt(fn_mask, mask.astype(int), fmt='%i')
    return mask

def get_Pkl2_mask(tag_mask='', k=None):
    dir_masks = _default_masks_dir()
    fn_mask = f'{dir_masks}/mask_pkl2{tag_mask}.txt'
    if os.path.exists(fn_mask):
        return np.loadtxt(fn_mask, dtype=bool)
    else:
        assert k is not None, "must pass either Pk or k, if mask doesn't yet exist!"
        k_arr = np.asarray(k)
        mask = np.ones(k_arr.shape[-1], dtype=bool)
        # Apply kmax cutoff if specified
        if 'kmaxpkl2' in tag_mask or 'kpkl2' in tag_mask:
            match = re.search(r'(?:kmaxpkl2|kpkl2)([\d.]+)', tag_mask)
            if match:
                kmax = float(match.group(1))
                if k_arr.ndim == 1:
                    mask = mask & (k_arr < kmax)
                elif k_arr.ndim == 2:
                    mask = mask & np.all(k_arr < kmax, axis=0)
                else:
                    raise ValueError(f"Unexpected k shape for pkl2 masking: {k_arr.shape}")
            else:
                raise ValueError(f"Could not extract kmax value from tag_mask: {tag_mask}")

        np.savetxt(fn_mask, mask.astype(int), fmt='%i')
    return mask

def get_Pkl4_mask(tag_mask='', k=None):
    dir_masks = _default_masks_dir()
    fn_mask = f'{dir_masks}/mask_pkl4{tag_mask}.txt'
    if os.path.exists(fn_mask):
        return np.loadtxt(fn_mask, dtype=bool)
    else:
        assert k is not None, "must pass either Pk or k, if mask doesn't yet exist!"
        k_arr = np.asarray(k)
        mask = np.ones(k_arr.shape[-1], dtype=bool)
        # Apply kmax cutoff if specified
        if 'kmaxpkl4' in tag_mask or 'kpkl4' in tag_mask:
            match = re.search(r'(?:kmaxpkl4|kpkl4)([\d.]+)', tag_mask)
            if match:
                kmax = float(match.group(1))
                if k_arr.ndim == 1:
                    mask = mask & (k_arr < kmax)
                elif k_arr.ndim == 2:
                    mask = mask & np.all(k_arr < kmax, axis=0)
                else:
                    raise ValueError(f"Unexpected k shape for pkl4 masking: {k_arr.shape}")
            else:
                raise ValueError(f"Could not extract kmax value from tag_mask: {tag_mask}")

        np.savetxt(fn_mask, mask.astype(int), fmt='%i')
    return mask


def get_Pgm_mask(tag_mask='', k=None):
    dir_masks = _default_masks_dir()
    fn_mask = f'{dir_masks}/mask_pgm{tag_mask}.txt'
    if os.path.exists(fn_mask):
        return np.loadtxt(fn_mask, dtype=bool)
    else:
        assert k is not None, "must pass either Pk or k, if mask doesn't yet exist!"
        k_arr = np.asarray(k)
        mask = np.ones(k_arr.shape[-1], dtype=bool)
        # Apply kmax cutoff if specified
        if 'kmaxpgm' in tag_mask or 'kpgm' in tag_mask:
            match = re.search(r'(?:kmaxpgm|kpgm)([\d.]+)', tag_mask)
            if match:
                kmax = float(match.group(1))
                if k_arr.ndim == 1:
                    mask = mask & (k_arr < kmax)
                elif k_arr.ndim == 2:
                    mask = mask & np.all(k_arr < kmax, axis=0)
                else:
                    raise ValueError(f"Unexpected k shape for pgm masking: {k_arr.shape}")
            else:
                raise ValueError(f"Could not extract kmax value from tag_mask: {tag_mask}")

        np.savetxt(fn_mask, mask.astype(int), fmt='%i')
    return mask



def get_bispec_mask(tag_mask='', k=None, bispec=None):
    dir_masks = _default_masks_dir()
    fn_mask = f'{dir_masks}/mask_bispec{tag_mask}.txt'
    if os.path.exists(fn_mask):
        return np.loadtxt(fn_mask, dtype=bool)
    else:
        if 'kmaxbispec' in tag_mask or 'kb' in tag_mask:
            match = re.search(r'(?:kmaxbispec|kb)([\d.]+)', tag_mask)
            if match:
                kmax = float(match.group(1))
            else:
                raise ValueError(f"Could not extract kmax value from tag_mask: {tag_mask}")
            mask = np.all(np.array(k).T<kmax, axis=1)
        else:
            assert k is not None, "must pass k, if mask doesn't yet exist!"
            if bispec is not None:
                mask = np.ones(np.asarray(bispec).shape[-1], dtype=int)
            else:
                k_arr = np.asarray(k)
                mask = np.ones(k_arr.shape[-1] if k_arr.ndim > 1 else k_arr.shape[0], dtype=int)
        np.savetxt(fn_mask, mask.astype(int), fmt='%i')
    return mask


def load_params(tag_params=None, tag_biasparams=None,
                dir_params=None, bx=None):
    if dir_params is None:
        dir_params = str(paths.PROJECT_ROOT / "data" / "params")

    if tag_params is None:
        params_df = None
        param_dict_fixed = {}
        random_ints = None
    else:        
        params_df, param_dict_fixed = load_cosmo_params(tag_params, dir_params=dir_params)
        fn_randints = f'{dir_params}/randints{tag_params}.npy'
        random_ints = np.load(fn_randints, allow_pickle=True) if os.path.exists(fn_randints) else None

    if tag_biasparams is None:
        biasparams_df = None
        biasparams_dict_fixed = {}
        random_ints_bias = None
    else:
        biasparams_df, biasparams_dict_fixed = load_bias_params(tag_biasparams, dir_params=dir_params, bx=bx)
        fn_randints_bias = f'{dir_params}/randints{tag_biasparams}.npy'
        random_ints_bias = np.load(fn_randints_bias, allow_pickle=True) if os.path.exists(fn_randints_bias) else None
    return params_df, param_dict_fixed, biasparams_df, biasparams_dict_fixed, random_ints, random_ints_bias
    
    
def _tag_mock_shame_for_bias(tag_mock):
    """Map phase-specific data tags to the base mock tag in bias_dict_shame."""
    for suffix in ('_phase0', '_phasepi'):
        if tag_mock.endswith(suffix):
            return tag_mock[: -len(suffix)]
    return tag_mock


def load_params_ood(data_mode, tag_mock, dir_params=None):
    if data_mode == 'shame':
        # needed this line bc was getting error message
        #import bacco
        cosmo_mock = utils_model.get_cosmo(utils_model.cosmo_dict_shame)

        param_dict = {}
        for k, v in cosmo_mock.pars.items():
            kname = k
            if k=='sigma8':
                kname = 'sigma8_cold'
            param_dict[kname] = v

        tag_mock_bias = _tag_mock_shame_for_bias(tag_mock)
        if tag_mock_bias not in utils_model.bias_dict_shame:
            raise ValueError(
                f"tag_mock {tag_mock!r} not recognized for shame OOD data "
                f"(bias lookup tag {tag_mock_bias!r})!"
            )
        param_dict.update(utils_model.bias_dict_shame[tag_mock_bias])
        return param_dict
    else:
        raise ValueError(f"Data mode {data_mode} not recognized!")
   
    
def load_cosmo_params(tag_params, dir_params=None):
    dir_params = _default_dir_params(dir_params)
    if tag_params is None:
        return None, {}
    # TODO this is so messy! figure out what to do about lh prefix
    if 'fisher' in tag_params:
        fn_params = f'{dir_params}/params{tag_params}.txt'
    else:
        fn_params = f'{dir_params}/params_lh{tag_params}.txt'
    fn_params_fixed = f'{dir_params}/params_fixed{tag_params}.txt'

    if not os.path.exists(fn_params):
        if os.path.exists(fn_params_fixed):
            param_dict_fixed = pd.read_csv(fn_params_fixed).iloc[0].to_dict()
            return None, param_dict_fixed
        raise FileNotFoundError(
            f"Missing cosmology params file for tag_params={tag_params}. "
            f"Expected: {fn_params}"
        )
    params_df = pd.read_csv(fn_params, index_col=0)

    param_dict_fixed = (
        pd.read_csv(fn_params_fixed).iloc[0].to_dict() 
        if os.path.exists(fn_params_fixed)
        else {}
    )
    return params_df, param_dict_fixed
    
    
def load_bias_params(tag_biasparams, dir_params=None, bx=None):
    dir_params = _default_dir_params(dir_params)
    if tag_biasparams is None:
        return None, {}
    if 'fisher' in tag_biasparams:
        fn_biasparams = f'{dir_params}/params{tag_biasparams}.txt'
    else:
        fn_biasparams = f'{dir_params}/params_lh{tag_biasparams}.txt'
    fn_biasparams_fixed = f'{dir_params}/params_fixed{tag_biasparams}.txt'
    # Some workflows only provide the "fixed" bias params (single row),
    # e.g. SHAME fixed bias on all cosmologies, without the full LH table.
    # In that case, allow falling back to params_fixed{tag_biasparams}.txt.
    if not os.path.exists(fn_biasparams):
        if os.path.exists(fn_biasparams_fixed):
            biasparams_dict_fixed = pd.read_csv(fn_biasparams_fixed).iloc[0].to_dict()
            return None, biasparams_dict_fixed
        raise FileNotFoundError(
            f"Missing bias params file for tag_biasparams={tag_biasparams}. "
            f"Expected: {fn_biasparams}"
        )

    biasparams_df = pd.read_csv(fn_biasparams, index_col=0)
    biasparams_dict_fixed = (
        pd.read_csv(fn_biasparams_fixed).iloc[0].to_dict()
        if os.path.exists(fn_biasparams_fixed)
        else {}
    )
    # For nested bias params, filter by nesting level if requested.
    # Original index is preserved so stat filenames still match.
    if (biasparams_df is not None and bx is not None
            and 'nest_layer' in biasparams_df.columns):
        nest_level = utils_model.n_factor_to_nest_level[bx]
        biasparams_df = biasparams_df[biasparams_df['nest_layer'] <= nest_level].copy()
    return biasparams_df, biasparams_dict_fixed

    
def param_dfs_to_theta(idxs_params, params_df, biasparams_df, n_rlzs_per_cosmo=1):
    """
    Convert parameter DataFrames to a theta array that can be used for inference.
    Handles cases where params_df, biasparams_df, and Anoise_df have different lengths.
    
    Args:
        idxs_params: List of tuples containing parameter indices
        params_df (pd.DataFrame): DataFrame containing cosmological parameters
        biasparams_df (pd.DataFrame): DataFrame containing bias parameters
        Anoise_df (pd.DataFrame): DataFrame containing noise parameters
        n_rlzs_per_cosmo (int): Number of realizations per cosmology
        
    Returns:
        tuple: (theta, param_names)
            - theta: 2D numpy array of parameter values
            - param_names: List of parameter names corresponding to columns in theta
    """
    assert params_df is not None or biasparams_df is not None, "At least one of params_df or biasparams_df must be specified"
    param_names = []

    # Base cases: only one DataFrame provided
    if params_df is None:
        bias_param_cols = _get_bias_param_cols(biasparams_df)
        param_names.extend(bias_param_cols)
        theta_bias_orig = np.array([biasparams_df.loc[idx_bias, bias_param_cols].values for _, idx_bias, _ in idxs_params])
        theta_bias = utils_inference.repeat_arr_rlzs(theta_bias_orig, n_rlzs=n_rlzs_per_cosmo)
        return theta_bias, param_names
    if biasparams_df is None:
        param_names.extend(params_df.columns.tolist())
        theta_cosmo_orig = np.array([params_df.loc[idx_mock].values for idx_mock, _, _ in idxs_params])
        theta_cosmo = utils_inference.repeat_arr_rlzs(theta_cosmo_orig, n_rlzs=n_rlzs_per_cosmo)
        return theta_cosmo, param_names

    # Add parameter names from all DataFrames
    param_names.extend(params_df.columns.tolist())
    bias_param_cols = _get_bias_param_cols(biasparams_df)
    param_names.extend(bias_param_cols)

    theta = []
    for idx_mock, idx_bias, _ in idxs_params:
        cosmo_params = params_df.loc[idx_mock].values
        bias_params = biasparams_df.loc[idx_bias, bias_param_cols].values
        theta.append(np.concatenate([cosmo_params, bias_params]))
    theta = np.array(theta)
    
    # TODO test/check this part! not using bc haven't been using emulated set
    # Apply realization repetition if needed
    if n_rlzs_per_cosmo > 1:
        theta = utils_inference.repeat_arr_rlzs(theta, n_rlzs=n_rlzs_per_cosmo)
    
    return theta, param_names
    
    
    
def load_theta_test(tag_params_test, tag_biasparams_test,
                    cosmo_param_names_vary=None, bias_param_names_vary=None,
                    n_rlzs_per_cosmo=1):
    # in theory could make this load whichever of the params want, variable or fixed,
    # but for now we want either completely fixed or completely varied, so this is fine
    # TODO NOW i think we might need to handle this case
    
    # get parameter files
    params_df_test, param_dict_fixed_test, biasparams_df_test, biasparams_dict_fixed_test, _, _ = load_params(tag_params_test, tag_biasparams_test)

    # load test data
    if 'p0' in tag_params_test and 'p0' in tag_biasparams_test:
        msg = "If all fixed parameters in test set, need to specify which parameters to provide"
        assert cosmo_param_names_vary is not None and bias_param_names_vary is not None, msg
        # if both tests sets are entirely fixed, our theta is just the fixed data, repeated for each observation
        # Be robust if train/test parameter sets differ (e.g. noise params present in
        # training bias tags but absent from fixed OOD bias params).
        theta_test = [
            param_dict_fixed_test[pname] if pname in param_dict_fixed_test else np.nan
            for pname in cosmo_param_names_vary
        ]
        theta_test.extend([
            biasparams_dict_fixed_test[pname] if pname in biasparams_dict_fixed_test else np.nan
            for pname in bias_param_names_vary
        ])
    else:
        # for when have a LH of varied bias parameters
        idxs_params = get_idxs_params(tag_params_test, tag_biasparams_test)
        theta_test, _ = param_dfs_to_theta(idxs_params, params_df_test, biasparams_df_test, n_rlzs_per_cosmo=n_rlzs_per_cosmo)
        
    return np.array(theta_test)
    

def load_theta_ood(data_mode, tag_mock,
                   cosmo_param_names_vary=None, bias_param_names_vary=None):
    param_dict = load_params_ood(data_mode, tag_mock)
    theta_test = [param_dict[pname] if pname in param_dict else np.nan for pname in cosmo_param_names_vary]
    theta_test.extend([param_dict[pname] if pname in param_dict else np.nan for pname in bias_param_names_vary])
    return np.array(theta_test)

    

def get_param_names(tag_params=None, tag_biasparams=None, dir_params=None):
    """
    Gets parameter names given tag_params and tag_biasparams.

    Args:
        tag_params (str): Tag for cosmological parameters.
        tag_biasparams (str): Tag for bias parameters.
        tag_Anoise (str): Tag for noise parameters.
        dir_params (str): Directory where parameter files are located.

    Returns:
        list: A list of parameter names.
    """
    dir_params = _default_dir_params(dir_params)

    param_names = []

    if tag_params is not None:
        if 'fisher' in tag_params:
            fn_params = f'{dir_params}/params{tag_params}.txt'
        else:
            fn_params = f'{dir_params}/params_lh{tag_params}.txt'
        if os.path.exists(fn_params):
            params_df = pd.read_csv(fn_params, index_col=0)
            param_names.extend(params_df.columns.tolist())

    if tag_biasparams is not None:
        fn_biasparams = f'{dir_params}/params_lh{tag_biasparams}.txt'
        if os.path.exists(fn_biasparams):
            biasparams_df = pd.read_csv(fn_biasparams, index_col=0)
            param_names.extend(_get_bias_param_cols(biasparams_df))
        else:
            raise FileNotFoundError(
                f"Missing bias params file for tag_biasparams={tag_biasparams}. "
                f"Expected: {fn_biasparams}"
            )

    return param_names


def get_dir_statistics(statistic, tag_params, tag_biasparams, tag_noise=None):
    if statistic=='pkl2' or statistic=='pkl4':
        statistic = 'pk'
    tag_mocks = ''.join([t for t in [tag_params, tag_biasparams, tag_noise] if t is not None])
    dir_statistics = paths.statistics_dir(statistic, tag_mocks)
    return str(dir_statistics)


# def get_fns_statistic(statistic, idx_mock, tag_params, tag_biasparams, tag_noise, tag_Anoise,
#                        params_df, biasparams_df):
    
#     dir_statistics = get_dir_statistics(statistic, tag_params, tag_biasparams, tag_noise, tag_Anoise)
#     Path.mkdir(Path(dir_statistics), parents=True, exist_ok=True)
    
#     fns_statistics = []
#     # check whether will need precompute later, or can just define in this func
    
#     # deal with noise-only case
#     # compute the statistic of only the noise field!
## updated version by claude, incl helper functions below here
def load_data_muchisimocks(statistic, tag_params, tag_biasparams, 
                           tag_noise=None, tag_Anoise=None,
                           tag_datagen='',
                           mode_precomputed=None, return_pk_objs=False,
                           bx=None, n_cosmo_max=None, cosmo_indices=None):
    
    # Determine directories and file structure
    dir_statistics = get_dir_statistics(statistic, tag_params, tag_biasparams,
                                        tag_noise=tag_noise)
    print(f"dir_statistics: {dir_statistics}")
    stat_name = statistic
    if statistic in ('pkl2', 'pkl4'):
        stat_name = 'pk'

    # Load parameter dataframes early so we can decide whether PNN fallback is valid.
    params_df, param_dict_fixed = load_cosmo_params(tag_params)
    biasparams_df, biasparams_dict_fixed = load_bias_params(tag_biasparams, bx=bx)

    # PNN fallback is only safe for the noiseless/bias-only case.
    # `An_gaussian` is compatible (scalar additive noise); multiplicative noise params are not.
    # Some bias-tag modes may not have a biasparams dataframe loaded; treat that as "no Anoise-mult cols".
    if biasparams_df is None:
        has_anoisemult_params = False
    else:
        has_anoisemult_params = any(
            col in biasparams_df.columns for col in utils_model.noiseparam_names_ordered
        )

    if os.path.exists(dir_statistics):
        mode_precomputed = True
    else:
        # Only fall back to PNN in a truly noiseless/bias-only case.
        can_fallback_to_pnn = (tag_noise is None and tag_Anoise is None and not has_anoisemult_params)
        if statistic in ('pk', 'pklin', 'pgm') and can_fallback_to_pnn:
            stat_name = 'pnn'
            dir_statistics = get_dir_statistics(stat_name, tag_params, None)
            mode_precomputed = False
        else:
            reason_bits = []
            if tag_noise is not None:
                reason_bits.append("tag_noise is set")
            if tag_Anoise is not None:
                reason_bits.append("tag_Anoise is set")
            if has_anoisemult_params and biasparams_df is not None:
                present = [c for c in utils_model.noiseparam_names_ordered if c in biasparams_df.columns]
                reason_bits.append(f"bias params include multiplicative noise columns {present}")
            reason = "; ".join(reason_bits) if reason_bits else "unknown reason"
            raise FileNotFoundError(
                f"Precomputed statistics not found at {dir_statistics}. "
                f"Refusing to fall back to PNN because: {reason}. "
                "Generate the precomputed PKs there first."
            )

    print(f"Loading muchisimocks data from {dir_statistics}")    

    # Noise parameters now live inside the biasparams dataframe.
    Anoise_df, Anoise_dict_fixed = None, {}

    # Find available cosmologies
    idxs_LH = _get_available_cosmologies(dir_statistics, stat_name)
    print(f"Found {len(idxs_LH)} diff cosmo {stat_name}s in {dir_statistics}")
    assert len(idxs_LH) > 0, f"No {stat_name}s found in {dir_statistics}!"
    if cosmo_indices is not None:
        want = set(int(i) for i in np.asarray(cosmo_indices).ravel())
        idxs_LH = [i for i in idxs_LH if int(i) in want]
        print(f"Filtered to {len(idxs_LH)} cosmologies (cosmo_indices)")
    elif n_cosmo_max is not None and len(idxs_LH) > n_cosmo_max:
        rng = np.random.default_rng(seed=42)
        idxs_LH = np.sort(rng.choice(idxs_LH, size=n_cosmo_max, replace=False))
        print(f"Subsampled to {len(idxs_LH)} cosmologies (n_cosmo_max={n_cosmo_max})")
    # Initialize output arrays
    stat_arr, error_arr, idxs_params = [], [], []
    k = None  # Will be set from first successful cosmology
    if return_pk_objs:
        pk_obj_arr = []

    # Main processing loop - cleaner structure
    for idx_LH in idxs_LH:
        if idx_LH%100==0:
            print(f"idx_LH={idx_LH}")
        cosmology_results = _process_single_cosmology(
            idx_LH, statistic, stat_name, mode_precomputed, dir_statistics,
            params_df, biasparams_df, biasparams_dict_fixed,
            Anoise_df, Anoise_dict_fixed,
            tag_biasparams, tag_noise, tag_Anoise, return_pk_objs
        )
        
        if cosmology_results is None:
            continue
            
        # Unpack results and extend arrays
        cosmo_k, cosmo_stats, cosmo_errors, cosmo_idxs, cosmo_objs = cosmology_results
        
        # Set k from first successful cosmology (should be same for all)
        if k is None:
            k = cosmo_k
        stat_arr.extend(cosmo_stats)
        error_arr.extend(cosmo_errors)
        idxs_params.extend(cosmo_idxs)
        
        if return_pk_objs:
            pk_obj_arr.extend(cosmo_objs)
            
        # print("BREAKING AFTER IDXLH1 TO TEST")
        # break

    stat_arr = np.array(stat_arr)
    error_arr = np.array(error_arr)
    idxs_params = np.array(idxs_params)
        
    if return_pk_objs:
        return k, stat_arr, error_arr, idxs_params, pk_obj_arr
    else:
        return k, stat_arr, error_arr, idxs_params


def _get_available_cosmologies(dir_statistics, stat_name):
    """Extract cosmology indices from available files."""
    idxs_LH = [int(re.search(fr'{stat_name}_(\d+)[^/]*\.npy', file_name).group(1))
               for file_name in os.listdir(dir_statistics) 
               if re.search(fr'{stat_name}_(\d+)[^/]*\.npy', file_name)]
    return np.sort(np.array(list(set(idxs_LH))))


def _process_single_cosmology(idx_LH, statistic, stat_name, mode_precomputed, dir_statistics,
                             params_df, biasparams_df, biasparams_dict_fixed,
                             Anoise_df, Anoise_dict_fixed,
                             tag_biasparams, tag_noise, tag_Anoise, return_pk_objs):
    """Process data for a single cosmology, handling all bias parameter variations."""
    
    if mode_precomputed:
        return _process_precomputed_cosmology(
            idx_LH, statistic, dir_statistics, params_df, biasparams_df,
            tag_biasparams, tag_noise, tag_Anoise, return_pk_objs
        )
    else:
        return _process_pnn_cosmology(
            idx_LH, statistic, stat_name, dir_statistics,
            params_df, biasparams_df, biasparams_dict_fixed,
            Anoise_df, Anoise_dict_fixed,
            tag_noise, tag_Anoise, return_pk_objs
        )


def _process_precomputed_cosmology(idx_LH, statistic, dir_statistics,
                                  params_df, biasparams_df, tag_biasparams,
                                  tag_noise, tag_Anoise, return_pk_objs):
    """Handle precomputed pk/bispec files - original logic."""
    
    # Get filenames and indices using existing logic
    _, fns_statistics, idxs_bias, idxs_noise = get_fns_statistic_precomputed(
        statistic, idx_LH, dir_statistics,
        params_df, biasparams_df, tag_biasparams,
        tag_noise, tag_Anoise
    )
    
    stats, errors, indices, objs = [], [], [], []
    k = None
    
    for i, fn_stat in enumerate(fns_statistics):
        if not os.path.exists(fn_stat):
            #print(f"WARNING: Missing {fn_stat}, skipping")
            #continue
            raise FileNotFoundError(f"Statistic file {fn_stat} not found!")
            
        idx_bias = idxs_bias[i] if idxs_bias is not None else None
        idx_noise = idxs_noise[i] if idxs_noise is not None else None
        
        # Load precomputed data
        if statistic == 'pk':
            k_loaded, stat, error, pk_obj = load_pk(fn_stat)
            if k is None:
                k = k_loaded
            if return_pk_objs:
                objs.append(pk_obj)
        if statistic == 'pkl2':
            k_loaded, stat, error, pk_obj = load_pkl2(fn_stat)
            if k is None:
                k = k_loaded
            if return_pk_objs:
                objs.append(pk_obj)
        if statistic == 'pkl4':
            k_loaded, stat, error, pk_obj = load_pkl4(fn_stat)
            if k is None:
                k = k_loaded
            if return_pk_objs:
                objs.append(pk_obj)
        elif statistic == 'pgm':
            k_loaded, stat, error, pgm_obj = load_pgm(fn_stat)
            if k is None:
                k = k_loaded
            if return_pk_objs:
                objs.append(pgm_obj)
        elif statistic == 'bispec':
            k_loaded, stat, error, bispec_obj = load_bispec(fn_stat, n_grid=128)
            if k is None:
                k = k_loaded
            if return_pk_objs:
                objs.append(bispec_obj)
        
        stats.append(stat)
        errors.append(error)
        indices.append((idx_LH, idx_bias, idx_noise))
    
    return k, stats, errors, indices, objs


def load_pk(fn_stat):
    pk_obj = np.load(fn_stat, allow_pickle=True).item()
    if pk_obj['pk_l2'][0]!=0. and False:
        k, stat, error = pk_obj['k'], np.concatenate([pk_obj['pk'], pk_obj['pk_l2']]), pk_obj['pk_gaussian_error']
    else:
        k, stat, error = pk_obj['k'], pk_obj['pk'], pk_obj['pk_gaussian_error']
    return k, stat, error, pk_obj

def load_pkl2(fn_stat):
    pkl2_obj = np.load(fn_stat, allow_pickle=True).item()
    k, stat, error = pkl2_obj['k'], pkl2_obj['pk_l2'], pkl2_obj['pk_gaussian_error']
    return k, stat, error, pkl2_obj

def load_pkl4(fn_stat):
    pkl4_obj = np.load(fn_stat, allow_pickle=True).item()
    k, stat, error = pkl4_obj['k'], pkl4_obj['pk_l4'], pkl4_obj['pk_gaussian_error']
    return k, stat, error, pkl4_obj


def load_bispec(fn_stat, n_grid=None):
    # n_grid used for normalization        
    bispec_obj = np.load(fn_stat, allow_pickle=True).item()
    if 'n_grid' in bispec_obj:
        n_grid_loaded = bispec_obj['n_grid']
        if n_grid is None:
            n_grid = n_grid_loaded
        elif n_grid != n_grid_loaded:
            raise ValueError(f"WARNING: n_grid mismatch in bispec file {fn_stat} (expected {n_grid}, got {n_grid_loaded})")
    else:
        assert n_grid is not None, "n_grid must be provided (or in bispec_obj) if not in bispec file"

    norm = n_grid**3
    k = bispec_obj['k123']
    stat = norm**3 * bispec_obj['weight'] * bispec_obj['bispectrum']['b0']
    error = np.zeros_like(stat)
    return k, stat, error, bispec_obj


def load_pgm(fn_stat):
    pgm_obj = np.load(fn_stat, allow_pickle=True).item()
    # Some precomputed "pgm" files actually store the cross-spectrum under
    # the legacy "pk" keys (see pgms_mlib/*noise* directories).
    if 'pgm' in pgm_obj and 'pgm_gaussian_error' in pgm_obj:
        k, stat, error = (
            pgm_obj['k'],
            pgm_obj['pgm'],
            pgm_obj['pgm_gaussian_error'],
        )
    else:
        k, stat, error = (
            pgm_obj['k'],
            pgm_obj['pk'],
            pgm_obj['pk_gaussian_error'],
        )
    if pgm_obj['pk_l2'][0] != 0.:
        stat = np.concatenate([stat, pgm_obj['pk_l2']])
    return k, stat, error, pgm_obj


def _process_pnn_cosmology(idx_LH, statistic, stat_name, dir_statistics,
                          params_df, biasparams_df, biasparams_dict_fixed,
                          Anoise_df, Anoise_dict_fixed,
                          tag_noise, tag_Anoise, return_pk_objs):
    """Handle pnn files with bias parameter variations - the problematic case."""
    
    # Load the single pnn file for this cosmology
    fn_pnn = f"{dir_statistics}/{stat_name}_{idx_LH}.npy"
    if not os.path.exists(fn_pnn):
        #print(f"WARNING: Missing {fn_pnn}, skipping cosmology")
        #return None
        raise FileNotFoundError(f"PNN file {fn_pnn} not found!")
    
    pnn_obj = np.load(fn_pnn, allow_pickle=True)
    k = pnn_obj[0]['k']
    
    # Determine which bias parameters to use
    idxs_bias = _get_bias_indices_for_cosmology(idx_LH, params_df, biasparams_df)
    
    stats, errors, indices, objs = [], [], [], []
    
    # Process each bias parameter combination
    for idx_bias in idxs_bias:
        # Get bias parameters
        if biasparams_df is not None:
            bias_params_dict = biasparams_df.loc[idx_bias].to_dict()
        else:
            bias_params_dict = {}
        bias_params_dict.update(biasparams_dict_fixed)
        bias_params = [bias_params_dict[bpn] for bpn in utils_model.biasparam_names_ordered]
        
        # Convert pnn to pk or pgm
        if statistic == 'pk':
            stat = utils_model.pnn_to_pk(pnn_obj, bias_params, pk_type='pk')
        elif statistic == 'pklin':
            stat = utils_model.pnn_to_pk(pnn_obj, bias_params, pk_type='pk_theory_lin')
        elif statistic == 'pgm':
            stat = utils_model.pnn_to_pgm(pnn_obj, bias_params, pk_type='pk')
        else:
            raise ValueError(f"Statistic {statistic} not supported for pnn mode")
        
        # Handle noise if specified
        if tag_noise is not None:
            stat = _add_noise_to_statistic(
                stat, idx_LH, idx_bias, tag_noise,
                biasparams_df, biasparams_dict_fixed
            )
        
        # Determine noise index - always use idx_LH
        idx_noise = idx_LH
            
        stats.append(stat)
        errors.append(np.zeros_like(stat))
        indices.append((idx_LH, idx_bias, idx_noise))
        
        if return_pk_objs:
            if statistic == 'pgm':
                pgm_obj = {'k': k, 'pgm': stat, 'pgm_gaussian_error': np.zeros_like(stat)}
                objs.append(pgm_obj)
            else:
                objs.append(pnn_obj)
    
    return k, stats, errors, indices, objs


def _get_bias_indices_for_cosmology(idx_LH, params_df, biasparams_df):
    """Get the appropriate bias parameter indices for a given cosmology."""
    
    if biasparams_df is None:
        return [0]  # Default case - single bias parameter set
    
    # Check if this is a Fisher matrix case
    if params_df is not None and 'param_shifted' in params_df.columns:
        # Fisher case
        if params_df.iloc[idx_LH]['param_shifted'] == 'fiducial':
            return biasparams_df.index.tolist()
        else:
            return np.where(biasparams_df['param_shifted'] == 'fiducial')[0].tolist()
    else:
        # Latin Hypercube case
        if _is_nested_bias(biasparams_df):
            return biasparams_df[biasparams_df['idx_cosmo'] == idx_LH].index.tolist()
        # Simple (non-nested) LH: assume 1-to-1 mapping between cosmology and bias row.
        return [idx_LH]


def _add_noise_to_statistic(stat, idx_LH, idx_bias, tag_noise,
                           biasparams_df, biasparams_dict_fixed):
    """Add noise to a statistic if noise parameters are specified (PNN mode only).
    For precomputed bias+noise PKs, load from pks_mlib/pks_{params}_{biasparams}_noise_{noise};
    this function is not used in that case."""
    dir_noise = get_dir_statistics('pk', None, None, tag_noise=tag_noise)
    fn_noise = f'{dir_noise}/pk_n{idx_LH}.npy'
    if not os.path.exists(fn_noise):
        raise FileNotFoundError(f"Noise file {fn_noise} not found!")
    pk_obj_noise = np.load(fn_noise, allow_pickle=True).item()
    stat_noise = pk_obj_noise['pk']

    A_noise_dict = {}
    if biasparams_dict_fixed:
        A_noise_dict.update(biasparams_dict_fixed)
    if biasparams_df is not None:
        A_noise_dict.update(biasparams_df.loc[idx_bias].to_dict())
    if 'An_gaussian' not in A_noise_dict:
        raise KeyError("Expected 'An_gaussian' in bias params for noise application.")
    return stat + A_noise_dict['An_gaussian'] * stat_noise


def get_fns_statistic_precomputed(statistic, idx_mock, dir_statistics,
                                 params_df, biasparams_df, tag_biasparams,
                                 tag_noise, tag_Anoise):
    """
    Get filenames for precomputed statistics (pk, bispec).
    This is the cleaned-up version of the original get_fns_statistic logic.
    """
    if statistic in ('pkl2', 'pkl4'):
        statistic = 'pk'
    fns_statistics = []
    
    # For precomputed data, files already exist with bias parameters applied
    if biasparams_df is not None and 'p0' not in tag_biasparams:
        # Varied bias parameters case
        if _is_nested_bias(biasparams_df):
            idxs_bias = biasparams_df[biasparams_df['idx_cosmo'] == idx_mock].index.tolist()
        elif 'fisher' in str(biasparams_df.index[0]):  # Quick fisher check
            idxs_bias = get_bias_indices_for_idx(idx_mock, modecosmo='fisher',
                                               params_df=params_df, biasparams_df=biasparams_df)
        else:
            # Simple (non-nested) LH: assume 1-to-1 mapping between cosmology and bias row.
            idxs_bias = [idx_mock]
        
        # Generate filenames for each bias parameter
        idxs_noise = [idx_mock] * len(idxs_bias)  # Align with cosmology
        for idx_bias, idx_noise in zip(idxs_bias, idxs_noise):
            if tag_Anoise is not None and 'p0' not in tag_Anoise:
                fn_stat = f'{dir_statistics}/{statistic}_{idx_mock}_b{idx_bias}_n{idx_noise}.npy'
            else:
                fn_stat = f'{dir_statistics}/{statistic}_{idx_mock}_b{idx_bias}.npy'
            fns_statistics.append(fn_stat)
    else:
        # Fixed bias parameters or no bias parameters
        idxs_bias = [0]  # Single bias parameter set
        # if we're using noise at all, we'll want idx_noise set; 
        # even if fixed A_noise, we'll be using the set of noise fields also indexed by idx_noise
        # (if tag_Anoise is not None, tag_noise is also not None)
        if tag_noise is not None:
            # Need idx_noise to let downstream load the correct noise_field_n{idx_noise}.npy
            idx_noise = idx_mock
            idxs_noise = [idx_noise]
        else:
            idxs_noise = None
            idx_noise = None

        # Filename convention (n index) is still controlled by the legacy tag_Anoise flag.
        if tag_Anoise is not None:
            fn_stat = f'{dir_statistics}/{statistic}_{idx_mock}_n{idx_noise}.npy'
        else:
            fn_stat = f'{dir_statistics}/{statistic}_{idx_mock}.npy'
        fns_statistics.append(fn_stat)
    
    return dir_statistics, fns_statistics, idxs_bias, idxs_noise


def get_fns_statistic_noise_only(statistic, idx_mock, tag_noise):
    """
    Handle the special case of noise-only statistics.
    Separated out for clarity.
    """
    dir_statistics = get_dir_statistics(statistic, None, None, tag_noise=tag_noise)
    fn_statistic = f'{dir_statistics}/{statistic}_n{idx_mock}.npy'
    return dir_statistics, [fn_statistic], None, [idx_mock]


# Optional: Clean wrapper that chooses the right approach
def get_fns_statistic(statistic, idx_mock, tag_params, tag_biasparams, 
                     tag_noise, tag_Anoise, params_df, biasparams_df):
    """
    Simplified wrapper that routes to the appropriate function.
    Only use this for precomputed data or noise-only cases.
    """
    
    # Noise-only case
    if tag_params is None and tag_noise is not None:
        return get_fns_statistic_noise_only(statistic, idx_mock, tag_noise)
    
    # Precomputed case
    dir_statistics = get_dir_statistics(
        statistic, tag_params, tag_biasparams, tag_noise=tag_noise
    )
    dir_statistics, fns_statistics, idxs_bias, idxs_noise = get_fns_statistic_precomputed(statistic, idx_mock, dir_statistics,
                                        params_df, biasparams_df, tag_biasparams,
                                        tag_noise, tag_Anoise)
    return dir_statistics, fns_statistics, idxs_bias, idxs_noise