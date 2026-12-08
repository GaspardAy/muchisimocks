"""Generate Latin-hypercube and nested-LH parameter files for cosmo, bias, or noise."""
import numpy as np
import os
import pandas as pd
from pathlib import Path
import time

from scipy.stats import qmc

import data_loader
import paths
import utils_model
import utils_inference


PARAM_NAMES_ORDERED = {
    "cosmo": ['omega_cold', 'sigma8_cold', 'hubble', 'omega_baryon', 'ns', 'neutrino_mass', 'w0', 'wa'],
    "bias": utils_model.biasparam_names_ordered,
    "fog": ['f_sat', 'lambda_fog'],
    # Noise amplitude parameter sets (two “options”, treated like distinct parameter sets)
    "Anoisegaussian": ["An_gaussian"],
    "Anoisemult": utils_model.noiseparam_names_ordered,
    "Anoisemultm2p3": utils_model.noiseparam_names_ordered_m2p3,
}

BOUNDS = {
    # bounds from baccoemu for biased tracers (private version)
    # https://baccoemu.readthedocs.io/en/latest/#parameter-space
    "cosmo": {
        'omega_cold'     :  [0.23, 0.4],
        'omega_baryon'   :  [0.04, 0.06],
        'sigma8_cold'    :  [0.65, 0.9],  # public emulator only goes down to 0.73, but private down to 0.65
        'ns'             :  [0.92, 1.01],
        'hubble'         :  [0.6, 0.8],
        'neutrino_mass'  :  [0.0, 0.4],
        'w0'             :  [-1.15, -0.85],
        'wa'             :  [-0.3, 0.3],
    },
    "bias": {
        'b1'  :  [-1.0, 3.0],  # upped b1 max from 2 to 3
        'b2'  :  [-2.0, 2.0],
        'bs2' :  [-2.0, 2.0],
        'bl'  :  [-10.0, 10.0],
    },
    "fog": {
        'f_sat' : [0.0, 1.0],
        'lambda_fog' : [0.1, 0.5],
    },
    "Anoisegaussian": {
        "An_gaussian": [0.0, 2.0],
    },
    "Anoisemult": {
        'An_homog':  [-3.0, 3.0],
        'An_b1'   :  [-3.0, 3.0],
        'An_b2'   :  [-2.0, 2.0],
        'An_bs2'  :  [-5.0, 5.0],
        'An_bl'   :  [-10.0, 10.0],
    },
    "Anoisemultm2p3": {
        'An_homog'  :  [-3.0, 3.0],
        'An2_homog' :  [-1.0, 1.0],
        'An2_bl'    :  [-20.0, 20.0],
    },
}


def get_param_set_key(bounds_type: str, anoise_option: str | None = None) -> str:
    """Return internal key for PARAM_NAMES_ORDERED/BOUNDS, including Anoise option handling."""
    if bounds_type in ("cosmo", "bias"):
        return bounds_type
    if bounds_type == "Anoise":
        if anoise_option is None:
            raise ValueError('anoise_option must be provided for bounds_type="Anoise"')
        if anoise_option not in ("An", "Anmult", "Anmultm2p3"):
            raise ValueError(f'Unknown anoise_option "{anoise_option}" (expected "An", "Anmult", or "Anmultm2p3")')
        return {
            "An": "Anoisegaussian",
            "Anmult": "Anoisemult",
            "Anmultm2p3": "Anoisemultm2p3",
        }[anoise_option]
    if bounds_type == "biasnoise":
        if anoise_option is None:
            raise ValueError('anoise_option must be provided for bounds_type="biasnoise"')
        return f"biasnoise_{anoise_option}"
    raise ValueError('bounds_type must be "cosmo", "bias", "Anoise", or "biasnoise"')


def get_bounds(bounds_type: str, anoise_option: str | None = None) -> dict:
    """Return bounds_dict for a given bounds_type (and Anoise option where needed)."""
    if bounds_type in ("cosmo", "bias", "fog"):
        return BOUNDS[bounds_type]
    if bounds_type == "Anoise":
        return BOUNDS[get_param_set_key("Anoise", anoise_option)]
    if bounds_type == "biasnoise":
        # Concatenate bias + Anoise bounds
        b = BOUNDS["bias"].copy()
        b.update(BOUNDS[get_param_set_key("Anoise", anoise_option)])
        return b
    if bounds_type == "biasfognoise":
        # Concatenate bias + fog + Anoise bounds
        b = BOUNDS["bias"].copy()
        b.update(BOUNDS["fog"])
        b.update(BOUNDS[get_param_set_key("Anoise", anoise_option)])
        return b
    raise ValueError('bounds_type must be "cosmo", "bias", "Anoise", or "biasnoise"')


def get_param_names_ordered(bounds_type: str, anoise_option: str | None = None) -> list[str]:
    """Return ordered parameter names for a given bounds_type (and Anoise option where needed)."""
    if bounds_type in ("cosmo", "bias"):
        return list(PARAM_NAMES_ORDERED[bounds_type])
    if bounds_type == "Anoise":
        return list(PARAM_NAMES_ORDERED[get_param_set_key("Anoise", anoise_option)])
    if bounds_type == "biasnoise":
        return list(PARAM_NAMES_ORDERED["bias"]) + list(PARAM_NAMES_ORDERED[get_param_set_key("Anoise", anoise_option)])
    if bounds_type == "biasfognoise":
        return list(PARAM_NAMES_ORDERED["bias"]) + list(PARAM_NAMES_ORDERED["fog"]) + list(PARAM_NAMES_ORDERED[get_param_set_key("Anoise", anoise_option)])
    raise ValueError('bounds_type must be "cosmo", "bias", "Anoise", or "biasnoise"')


def get_shame_bias_fiducial(tag_mock: str = "_nbar0.00022") -> dict:
    """Return the four SHAMe bias parameters (truth) via data_loader.load_params_ood."""
    param_dict = data_loader.load_params_ood("shame", tag_mock)
    return {pn: param_dict[pn] for pn in utils_model.biasparam_names_ordered}


# Keys in PARAM_SETS_* entries that are registry-only (not passed to generators).
PARAM_SET_REGISTRY_KEYS = frozenset({"_authored", "source"})


def param_set_tag(cfg: dict) -> str:
    """Tag suffix used in filenames, e.g. ``_biasshame_noisem2best_p0_n1``."""
    return f"{cfg['tag_bounds']}_p{cfg['n_params_vary']}_n{cfg['n_samples']}"


def param_set_run_kwargs(cfg: dict) -> dict:
    """Strip registry metadata before calling ``generate_params_LH``."""
    return {k: v for k, v in cfg.items() if k not in PARAM_SET_REGISTRY_KEYS}


def write_authored_params_fixed(
    tag_params: str,
    fiducial_dict: dict,
    param_names: list[str] | None = None,
    dir_params: Path | str | None = None,
) -> Path:
    """Write ``params_fixed{tag_params}.txt`` from a notebook (single-row param set)."""
    dir_params = Path(dir_params or paths.PROJECT_ROOT / "data" / "params")
    dir_params.mkdir(parents=True, exist_ok=True)
    names = list(param_names or fiducial_dict.keys())
    path = dir_params / f"params_fixed{tag_params}.txt"
    save_fixed_params(names, str(path), fiducial_dict)
    return path


# Named parameter sets for reproducible Latin-hypercube runs.
PARAM_SETS_LH = {
    # Main cosmology LH
    "cosmo_p5_n10000": dict(
        bounds_type="cosmo",
        n_params_vary=5,
        n_samples=10_000,
        tag_bounds="",
        fiducial_dict=utils_model.cosmo_dict_quijote,
        seed=42,
    ),
    # Test cosmology LH over "coverage" bounds
    "cosmo_coverage_p5_n1000": dict(
        bounds_type="cosmo",
        n_params_vary=5,
        n_samples=1_000,
        tag_bounds="_coverage",
        fiducial_dict=utils_model.cosmo_dict_quijote,
        seed=42,
    ),
    # Test cosmology LH at fixed shame cosmology
    "cosmo_shame_p5_n1000": dict(
        bounds_type="cosmo",
        n_params_vary=5,
        n_samples=1_000,
        tag_bounds="_shame",
        fiducial_dict=utils_model.cosmo_dict_shame,
        seed=42,
    ),
    # Bias SHAMe, single fixed point
    "bias_shame_p0_n1": dict(
        bounds_type="bias",
        n_params_vary=0,
        n_samples=1,
        tag_bounds="_biasshame",
        fiducial_dict=utils_model.bias_dict_shame["_nbar0.00022"],
        seed=42,
    ),
    # Bias SHAMe, bl=0, single fixed point 
    "bias_shamebl0_p0_n1": dict(
        bounds_type="bias",
        n_params_vary=0,
        n_samples=1,
        tag_bounds="_biasshamebl0",
        fiducial_dict=utils_model.bias_dict_shame["_nbar0.00022_bl0"],
        seed=42,
    ),
    # Bias coverage test set
    "biascoverage_p4_n1000": dict(
        bounds_type="bias",
        n_params_vary=4,
        n_samples=1000,
        tag_bounds="_biascoverage",
        fiducial_dict=None,
        seed=53,
    ),
    # Bias+noisecoverage test set
    "biasnoisecoverage_p9_n1000": dict(
        bounds_type="biasnoise",
        anoise_option="Anmult",
        n_params_vary=9,
        n_samples=1000,
        tag_bounds="_biasnoisecoverage",
        fiducial_dict=None,
        seed=54,
    ),
    # Bias+fog+noisecoverage test set
    "biasfognoisecoverage_p11_n1000": dict(
        bounds_type="biasfognoise",
        anoise_option="Anmult",
        n_params_vary=11,
        n_samples=1000,
        tag_bounds="_biasfognoisecoverage",
        fiducial_dict=None,
        seed=154,
    ),
    # Bias + second-order noise (m2p3) coverage test set: 4 bias + 3 noise = 7 params
    "biasnoisem2coverage_p7_n1000": dict(
        bounds_type="biasnoise",
        anoise_option="Anmultm2p3",
        n_params_vary=7,
        n_samples=1000,
        tag_bounds="_biasnoisem2coverage",
        fiducial_dict=None,
        seed=57,
    ),
    # SHAMe truth bias (fixed) + LH over 5 multiplicative Anoise parameters
    "bias_shame_noise_p5_n1000": dict(
        bounds_type="Anoise",
        anoise_option="Anmult",
        n_params_vary=5,
        n_samples=1000,
        tag_bounds="_bias_shame_noise",
        fiducial_dict=get_shame_bias_fiducial("_nbar0.00022"),
        seed=55,
    ),
    # SHAMe truth bias (fixed) + LH over 3 second-order multiplicative Anoise params
    # (An_homog, An2_homog, An2_bl)
    "bias_shame_noisem2_p3_n1000": dict(
        bounds_type="Anoise",
        anoise_option="Anmultm2p3",
        n_params_vary=3,
        n_samples=1000,
        tag_bounds="_bias_shame_noisem2",
        fiducial_dict=get_shame_bias_fiducial("_nbar0.00022"),
        seed=56,
    ),
    # Notebook-authored: params_fixed written by 2026-06-03_shame_noise_params.ipynb (do not generate).
    "biasshame_noisem2best_p0_n1": dict(
        bounds_type="biasnoise",
        anoise_option="Anmultm2p3",
        n_params_vary=0,
        n_samples=1,
        tag_bounds="_biasshame_noisem2best",
        seed=56,
        _authored=True,
        source="notebooks/2026-06-03_shame_noise_params.ipynb",
    ),
    "biasshame_noisebest_p0_n1": dict(
        bounds_type="biasnoise",
        anoise_option="Anmult",
        n_params_vary=0,
        n_samples=1,
        tag_bounds="_biasshame_noisebest",
        seed=55,
        _authored=True,
        source="notebooks/2026-06-03_shame_noise_params.ipynb",
        fiducial_dict={
            'b1': 0.47410742,
            'b2': 0.12701492,
            'bs2': -0.33881766,
            'bl': -0.82443643,
            'An_homog': 2.346482608623328,
            'An_b1': -1.3433619456637138,
            'An_b2': -0.226130277108882,
            'An_bs2': 0.5266325796844749,
            'An_bl': 1.6813773681515105}
    ),
}

# Named parameter sets for nested LH bias runs.
PARAM_SETS_NESTED = {
    "biasnest_p4_n320000": dict(
        bounds_type="bias",
        n_cosmo=10_000,
        n_factors=utils_model.n_factor_arr,  # [1,2,4,8,16,32]
        n_params_vary=4,
        tag_bounds="_biasnest",
        fiducial_dict=None,
        seed=42,
    ),
    # Bias+noise nested LH (bias + Anmult), 9 total parameters
    "biasnoisenest_p9_n320000": dict(
        bounds_type="biasnoise",
        anoise_option="Anmult",
        n_cosmo=10_000,
        n_factors=utils_model.n_factor_arr,  # [1,2,4,8,16,32]
        n_params_vary=9,
        tag_bounds="_biasnoisenest",
        fiducial_dict=None,
        seed=64,
    ),
    # Bias + m2p3 noise nested LH: 4 bias + 3 Anoise = 7 parameters
    "biasnoisem2nest_p7_n320000": dict(
        bounds_type="biasnoise",
        anoise_option="Anmultm2p3",
        n_cosmo=10_000,
        n_factors=utils_model.n_factor_arr,  # [1,2,4,8,16,32]
        n_params_vary=7,
        tag_bounds="_biasnoisem2nest",
        fiducial_dict=None,
        seed=65,
    ),
    # Bias+fog+noise nested LH (bias + FoG params + Anmult), 11 total parameters
    "biasfognoisenest_p11_n320000": dict(
        bounds_type="biasfognoise",
        anoise_option="Anmult",
        n_cosmo=10_000,
        n_factors=utils_model.n_factor_arr,  # [1,2,4,8,16,32]
        n_params_vary=11,
        tag_bounds="_biasfognoisenest",
        fiducial_dict=None,
        seed=66,
    ),
}

# Named parameter sets for Fisher grids.
PARAM_SETS_FISHER = {
    # Bias Fisher grid around fiducial biaszen
    "fisher_biaszen_p4": dict(
        bounds_type="bias",
        n_params_vary=4,
        tag_bounds="_biaszen",
        fiducial_dict={"b1": 1.0, "b2": 0.0, "bs2": 0.0, "bl": 0.0},
        delta_fracextent=0.05,
        n_deltas_per_side=2,
        overwrite=False,
    ),
    # Example: cosmology Fisher grid around quijote fiducial
    "fisher_quijote_p5": dict(
        bounds_type="cosmo",
        n_params_vary=5,
        tag_bounds="_quijote",
        fiducial_dict=utils_model.cosmo_dict_quijote,
        delta_fracextent=0.05,
        n_deltas_per_side=2,
        overwrite=False,
    ),
}


def main():
    # Select which LH parameter set to generate.

    # Example for regular LH
    #param_set_name = "biasnoisecoverage_p9_n1000"
    #param_set_name = "bias_shame_noise_p5_n1000"
    param_set_name = "biasfognoisecoverage_p11_n1000"
    #param_set_name = "bias_shame_noisebest_p0_n1"
    #param_set_name = "bias_shame_noisem2_p3_n1000"
    #param_set_name = "cosmo_coverage_p5_n1000"
    param_set_cfg = PARAM_SETS_LH[param_set_name]
    generate_params_LH(**param_set_run_kwargs(param_set_cfg))

    # Example for nested LH:
    # nested_name = "biasnest_p4_n320000"
    # nested_cfg = PARAM_SETS_NESTED[nested_name]
    # generate_params_nested_LH(**nested_cfg)

    # Example for Fisher grid:
    # fisher_name = "fisher_biaszen_p4"
    # fisher_cfg = PARAM_SETS_FISHER[fisher_name]
    # generate_params_fisher(**fisher_cfg)

    #Bias+noise nested LH (bias + Anmult), 9 total parameters
    # biasnoisenest_name = "biasnoisenest_p9_n320000"
    # biasnoisenest_cfg = PARAM_SETS_NESTED[biasnoisenest_name]
    # generate_params_nested_LH(**biasnoisenest_cfg)

    #Bias+fog+noise nested LH (bias + FoG params + Anmult), 11 total parameters
    #biasfognoisenest_name = "biasfognoisenest_p11_n320000"
    #biasfognoisenest_cfg = PARAM_SETS_NESTED[biasfognoisenest_name]
    #generate_params_nested_LH(**biasfognoisenest_cfg)

    # Bias + m2p3 noise nested LH, 7 total parameters
    #biasnoisenestm2_name = "biasnoisem2nest_p7_n320000"
    #biasnoisenestm2_cfg = PARAM_SETS_NESTED[biasnoisenestm2_name]
    #generate_params_nested_LH(**biasnoisenestm2_cfg)

    #1st test
    #param_set_name = "cosmo_p5_n10000"
    #param_set_cfg = PARAM_SETS_LH[param_set_name]
    #generate_params_LH(**param_set_cfg)


def generate_params_LH(
    bounds_type: str,
    n_params_vary: int,
    n_samples: int,
    tag_bounds: str,
    fiducial_dict: dict | None = None,
    seed: int = 0,
    anoise_option: str | None = None,
    overwrite: bool = False,
    **_registry,
):
    """Generate LH (and fixed) param files for a given configuration."""
    if _registry.pop("_authored", False):
        raise ValueError(
            "Notebook-authored param set; write params_fixed via "
            "write_authored_params_fixed() instead of generate_params_LH."
        )
    _registry.pop("source", None)
    if _registry:
        raise TypeError(f"Unexpected registry keys: {set(_registry)}")
    bounds_dict = get_bounds(bounds_type, anoise_option=anoise_option)
    param_names_ordered = get_param_names_ordered(bounds_type, anoise_option=anoise_option)
    # deterministic selection for reproducibility
    param_names_vary = param_names_ordered[:n_params_vary]
    
    tag_params = f'{tag_bounds}_p{len(param_names_vary)}_n{n_samples}'
    dir_params = '../data/params'
    fn_params = f'{dir_params}/params_lh{tag_params}.txt'
    fn_params_fixed = f'{dir_params}/params_fixed{tag_params}.txt'
    Path.mkdir(Path(dir_params), parents=True, exist_ok=True)
    
    if os.path.isfile(fn_params) and not overwrite:
        print(f'Found existing LH params: {fn_params}; stopping!')
        return
    
    if os.path.isfile(fn_params_fixed) and not overwrite:
        print(f'Found existing fixed params: {fn_params_fixed}; stopping!')
        return
    
    if len(param_names_vary) > 0:
        generate_LH(param_names_vary, bounds_dict, 
                    n_samples, fn_params, seed=seed)
        fn_rands = f'{dir_params}/randints{tag_params}.npy'
        utils_inference.generate_randints(n_samples, fn_rands)
        
    param_names_fixed = [pn for pn in param_names_ordered if pn not in param_names_vary]
    # e.g. SHAMe bias fixed alongside Anoise LH (bounds_type="Anoise")
    if fiducial_dict:
        param_names_fixed.extend(
            pn for pn in fiducial_dict
            if pn not in param_names_vary and pn not in param_names_fixed
        )
    if len(param_names_fixed) > 0:
        save_fixed_params(param_names_fixed, fn_params_fixed, fiducial_dict)
    

def generate_params_nested_LH(
    bounds_type: str,
    n_cosmo: int,
    n_factors,
    n_params_vary: int,
    tag_bounds: str,
    fiducial_dict: dict | None,
    seed: int,
    anoise_option: str | None = None,
    overwrite: bool = False,
):
    """Generate nested LH bias params for a configurable design."""
    n_factors = np.array(n_factors)
    m_layers = list(n_cosmo * n_factors)

    param_names_ordered = get_param_names_ordered(bounds_type, anoise_option=anoise_option)
    param_names_vary = param_names_ordered[:n_params_vary]
    bounds_dict = get_bounds(bounds_type, anoise_option=anoise_option)
    
    n_total = m_layers[-1]
    tag_params = f'{tag_bounds}_p{n_params_vary}_n{n_total}'
    dir_params = '../data/params'
    fn_params = f'{dir_params}/params_lh{tag_params}.txt'
    fn_params_fixed = f'{dir_params}/params_fixed{tag_params}.txt'
    Path.mkdir(Path(dir_params), parents=True, exist_ok=True)

    if os.path.isfile(fn_params) and not overwrite:
        print(f'Found existing nested LH params: {fn_params}; stopping!')
        return
    
    if os.path.isfile(fn_params_fixed) and not overwrite:
        print(f'Found existing fixed params: {fn_params_fixed}; stopping!')
        return

    generate_nested_LH(param_names_vary, bounds_dict, m_layers, fn_params, seed=seed)
    fn_rands = f'{dir_params}/randints{tag_params}.npy'
    utils_inference.generate_randints(n_total, fn_rands)
        
    param_names_fixed = [pn for pn in param_names_ordered if pn not in param_names_vary]
    if len(param_names_fixed) > 0:
        if fiducial_dict is None:
            raise ValueError(
                "fiducial_dict must be provided when there are fixed parameters to write "
                f"(fixed={param_names_fixed})"
            )
        save_fixed_params(param_names_fixed, fn_params_fixed, fiducial_dict)
        


# TODO update with Anoise?? not sure if want to
def generate_params_fisher(
    bounds_type: str,
    n_params_vary: int,
    tag_bounds: str,
    fiducial_dict: dict,
    delta_fracextent: float,
    n_deltas_per_side: int,
    anoise_option: str | None = None,
    overwrite: bool = False,
):
    """Generate a Fisher grid (fiducial + one-at-a-time parameter shifts)."""
    # for now choosing to not put pN in tag, bc usually will want to vary all of that set
    tag_params = '_fisher' + tag_bounds
    
    dir_params = '../data/params'
    fn_params = f'{dir_params}/params{tag_params}.txt'
    if os.path.isfile(fn_params) and not overwrite:
        print(f'Found existing params file: {fn_params}; stopping!')
        return
    
    bounds_dict = get_bounds(bounds_type, anoise_option=anoise_option)
    if bounds_type == 'cosmo':
        # for now we will always select the varying params in this order, for easy reproducibility
        param_names_vary = utils_model.cosmo_param_names_ordered[:n_params_vary]
        param_names_ordered = get_param_names_ordered("cosmo")
    elif bounds_type == 'bias':
        param_names_vary = utils_model.biasparam_names_ordered[:n_params_vary]
        param_names_ordered = get_param_names_ordered("bias")
    else:
        raise ValueError("bounds_type must be 'cosmo' or 'bias'")
    
    ### Fisher deltas - changing one param at a time
    # Compute deltas: 5% of the extent of each parameter
    delta_units = []
    for pn in param_names_vary:
        extent = bounds_dict[pn][1] - bounds_dict[pn][0]
        delta_units.append(delta_fracextent * extent)
    delta_units = np.array(delta_units)
    
    # Prepare DataFrame
    rows = []
    
    # Fiducial cosmology
    # need float here bc in case the fiducial bias params are given as ints
    theta_fiducial = np.array([float(fiducial_dict[pn]) for pn in param_names_vary])
    # Add the fiducial to dataset
    row_fid = {p: v for p, v in zip(param_names_vary, theta_fiducial)}
    row_fid['param_shifted'] = 'fiducial'
    row_fid['n_deltas'] = 0
    rows.append(row_fid)
    
    # now add the deltas
    n_delta_arr = list(range(-n_deltas_per_side, 0)) + list(range(1, n_deltas_per_side+1))
    
    for i, pn in enumerate(param_names_vary):
        #for n_delta, delta in zip([0.5, 1.0], [0.5*deltas[i], deltas[i]]):
        for n_deltas in n_delta_arr:
            delta = n_deltas * delta_units[i]
            theta = theta_fiducial.copy()
            theta[i] += delta
            row = {p: v for p, v in zip(param_names_vary, theta)}
            row['param_shifted'] = pn
            row['n_deltas'] = n_deltas
            rows.append(row)
    
    df = pd.DataFrame(rows)
    
    #### Save
    Path(dir_params).mkdir(parents=True, exist_ok=True)
    df.to_csv(fn_params)
    print(f'Saved Fisher parameter grid to {fn_params}')    

    ### now generate and save fixed params
    fn_params_fixed = f'{dir_params}/params_fixed{tag_params}.txt'
    if os.path.isfile(fn_params_fixed) and not overwrite:
        print(f'Found existing fixed params: {fn_params_fixed}; stopping!')
        return
        
    param_names_fixed = [pn for pn in param_names_ordered if pn not in param_names_vary]
    if len(param_names_fixed) > 0:
        save_fixed_params(param_names_fixed, fn_params_fixed, fiducial_dict)


def generate_LH(param_names_vary, bounds_dict, n_samples, fn_params, seed=42):
    """Sample Latin hypercube and save CSV to fn_params."""
    print(param_names_vary)

    n_params = len(param_names_vary)
    # using an old version of scipy for pytorch compatibility, and it takes seed not rng
    sampler = qmc.LatinHypercube(d=n_params, seed=seed)
    # sample has shape (n_samples, n_params)
    sample = sampler.random(n=n_samples)
    # think it's fine to use same seed here
    rng = np.random.default_rng(seed)
    # default axis=0 which is shuffling in samples, as we want
    rng.shuffle(sample) # to ensure a random order (output is semi-random but not guaranteed)

    l_bounds = [bounds_dict[pn][0] for pn in param_names_vary]
    u_bounds = [bounds_dict[pn][1] for pn in param_names_vary]
    sample_scaled = qmc.scale(sample, l_bounds, u_bounds)

    param_df = pd.DataFrame()
    for param_name in param_names_vary:
        param_df[param_name] = sample_scaled[:,param_names_vary.index(param_name)]
    param_df.to_csv(fn_params)
    print(f'Saved LH to {fn_params}')


def generate_nested_LH(param_names_vary, bounds_dict, m_layers, fn_params, seed=42):
    """Generate a nested Latin hypercube design and save as a single file.
    
    Saves one CSV with columns for each bias param plus metadata columns
    ``idx_cosmo`` (which cosmology each row is assigned to) and ``nest_layer``
    (which nesting level the row was introduced in). Rows are in natural
    gethypercube order (first N rows = layer for N), with rows shuffled
    within each chunk of n_cosmo to break any ordering artifacts.
    """
    k = len(param_names_vary)
    n_cosmo = m_layers[0]
    n_total = m_layers[-1]
    max_factor = n_total // n_cosmo

    print(f'Generating nested LHD: k={k}, m_layers={m_layers}')
    t0 = time.time()
    import gethypercube

    layers = gethypercube.nested_lhd(k=k, m_layers=m_layers, seed=17,
                                     scramble=True, optimization=None)
    t1 = time.time()
    print(f'  nested_lhd: {t1 - t0:.2f}s')

    l_bounds = [bounds_dict[pn][0] for pn in param_names_vary]
    u_bounds = [bounds_dict[pn][1] for pn in param_names_vary]
    layers_phys = gethypercube.scale_LH(layers, l_bounds, u_bounds)
    full_design = layers_phys[-1]
    t2 = time.time()
    print(f'  scale_LH: {t2 - t1:.2f}s')

    # Shuffle rows within each chunk of n_cosmo to break ordering artifacts
    # from the LH construction, while preserving nesting (point sets unchanged)
    rng = np.random.default_rng(seed)
    for chunk in range(max_factor):
        start = chunk * n_cosmo
        end = start + n_cosmo
        perm = rng.permutation(n_cosmo)
        full_design[start:end] = full_design[start:end][perm]
    t3 = time.time()
    print(f'  per-chunk shuffle ({max_factor} chunks): {t3 - t2:.2f}s')

    # idx_cosmo: row i within each chunk maps to cosmo i
    idx_cosmo = np.tile(np.arange(n_cosmo), max_factor)

    # nest_layer: which nesting level each row was first introduced in
    n_factors = [m // n_cosmo for m in m_layers]
    nest_layer = np.empty(n_total, dtype=int)
    prev_factor = 0
    for factor in n_factors:
        nest_layer[prev_factor * n_cosmo : factor * n_cosmo] = utils_model.n_factor_to_nest_level[factor]
        prev_factor = factor

    param_df = pd.DataFrame(full_design, columns=param_names_vary)
    param_df['idx_cosmo'] = idx_cosmo
    param_df['nest_layer'] = nest_layer
    t4 = time.time()
    print(f'  build metadata + DataFrame: {t4 - t3:.2f}s')

    param_df.to_csv(fn_params)
    t5 = time.time()
    print(f'  save CSV: {t5 - t4:.2f}s')
    print(f'  TOTAL: {t5 - t0:.2f}s')
    print(f'Saved nested LH ({n_total} rows, {len(m_layers)} layers) to {fn_params}')


def save_fixed_params(param_names_fixed, fn_params_fixed, fiducial_dict):
    """Write single-row CSV of fixed parameters from fiducial_dict."""
    param_df_fixed = pd.DataFrame()    
    for param_name in param_names_fixed:
        param_df_fixed[param_name] = [fiducial_dict[param_name]]
    param_df_fixed.to_csv(fn_params_fixed, index=False)
    print(f'Saved fixed params to {fn_params_fixed}')




if __name__ == '__main__':
    main()