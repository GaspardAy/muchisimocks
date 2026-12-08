import os
import numpy as np
import itertools
import time
import argparse
from pathlib import Path

import bacco
#import PolyBin3D as pb

import paths
import data_loader
import utils_model

"""
This script computes statistics (e.g., PNN or bispectrum) for mock data.

Some example commands:
python compute_statistics.py --statistic bispec --idx_mock_start 0 --idx_mock_end 1 --tag_params _quijote_p0_n1000 --tag_biasparams _b1000_p0_n1
python compute_statistics.py --statistic pk --idx_mock_start 0 --idx_mock_end 1 --tag_params _p5_n10000 --tag_biasparams _biasnoisenest_p9_n320000 --tag_noise _noise_unit_p5_n10000
"""


def main():
    #run_loop()
    parse_args()
    

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--statistic', type=str,
                        help='statistic ("pnn" or "bispec")')
    parser.add_argument('--tag_params', type=str, default=None,
                        help='Tag for parameter set')
    parser.add_argument('--tag_biasparams', type=str, default=None,
                        help='Tag for bias parameter set')
    parser.add_argument('--tag_noise', type=str, default=None,
                        help='Tag for noise fields')
    parser.add_argument('--zspace', action='store_true', 
                        help='Use z-space fields (default: real-space fields)')
    parser.add_argument('--save_fields', action='store_true', 
                        help='Save the tracer fields (default: False)')
    parser.add_argument('--idx_mock_start', type=int,
                        help='Index of the LH realization to start')
    parser.add_argument('--idx_mock_end', type=int,
                        help='Index of the LH realization to end')
    parser.add_argument('--n_threads', type=int, default=4,
                        help='Number of threads for calculation')
    parser.add_argument('--overwrite', action='store_true', default=False,
                        help='Overwrite existing files')
    parser.add_argument('--force_noiseless', action='store_true', default=False,
                        help='Force noiseless computation (for testing)')
    args = parser.parse_args()

    statistic = args.statistic
    tag_params = args.tag_params
    tag_biasparams = args.tag_biasparams
    tag_noise = args.tag_noise
    zspace = args.zspace
    n_threads = args.n_threads
    overwrite = args.overwrite
    force_noiseless = args.force_noiseless
    save_fields = args.save_fields
    stats_supported = ['pnn', 'pk', 'pklin', 'bispec', 'pgm']
    assert statistic in stats_supported, f"statistic {statistic} not recognized, should be one of {stats_supported}"
    if statistic == 'pnn':
        assert tag_biasparams is None, "you shouldn't be providing tag_biasparams for pnn, it's only computed for the cosmologies! bias param computation is done at dataloading time"
    
    if statistic == 'bispec':
        #magic
        box_size = 1000.0
        n_grid = 128
        base = setup_bispec(box_size, n_grid, n_threads)
    else:
        base = None
        
    print(args.idx_mock_start, args.idx_mock_end)
    for idx_mock in range(args.idx_mock_start, args.idx_mock_end):
        #print(idx_mock)
        run(statistic, idx_mock,
            tag_params=tag_params, tag_biasparams=tag_biasparams,
            tag_noise=tag_noise,
            zspace=zspace,
            force_noiseless=force_noiseless,
            n_threads=n_threads, overwrite=overwrite, 
            base_bispec=base, save_fields=save_fields)
        # try:
        #     run(statistic, idx_mock,
        #     tag_params=tag_params, tag_biasparams=tag_biasparams,
        #     tag_noise=tag_noise, tag_Anoise=tag_Anoise,
        #     n_threads=n_threads, overwrite=overwrite, 
        #     base_bispec=base)
        # except Exception as e:
        #     print(f"Failed to compute statistic for idx_mock={idx_mock}: {e}")
        #     print("Continuing to next index...")
        #     continue
        
        

def run_loop():
    ## main training set
    #n_mocks = 10000
    #tag_params = f'_p5_n{n_mocks}'    
    #tag_biasparams = '_biaszen_p4_n10000'

    ## fixed cosmo test set
    # n_mocks = 1000
    # tag_params = f'_quijote_p0_n{n_mocks}'
    # tag_biasparams = '_b1000_p0_n1' # for pnn, don't need biasparams
    # #tag_biasparams = None # for pnn, don't need biasparams
    # tag_noise = '_noise_quijote_p0_n1000'
    # tag_Anoise = '_An1_p0_n1'
    ## variable cosmo test set
    #n_mocks = 1000
    #tag_params = f'_test_p5_n{n_mocks}'

    ## fisher
    #tag_params = '_fisher_quijote'
    #tag_biasparams = None # for pnn, don't need biasparams
    #tag_biasparams = '_fisher_biaszen'
    #n_mocks = 21 #magic, i just know this number for fisher; TODO read it in
    
    ## noise only
    n_mocks = 1000
    tag_params = None # for noise-only, no params
    tag_biasparams = None # for noise-only, no bias params
    tag_noise = '_noise_quijote_p0_n1000'
    tag_Anoise = None  # deprecated; noise parameters now live inside tag_biasparams
    
    overwrite = False
    n_threads = 1

    box_size = 1000.0
    n_grid = 128
    
    #statistic = 'pnn'
    #statistic = 'pklin'
    #statistic = 'bispec'
    statistic = 'pk'
    if statistic == 'bispec':
        base = setup_bispec(box_size, n_grid, n_threads)
    else:
        base = None

    idxs_LH = [0]
    #idxs_LH = np.arange(n_mocks) 
    for idx_mock in idxs_LH:
        run(statistic, idx_mock, 
            tag_params=tag_params,
            tag_biasparams=tag_biasparams,
            tag_noise=tag_noise,
            base_bispec=base,
            n_threads=n_threads, overwrite=overwrite, 
            )    
    

def setup_bispec(box_size, n_grid, n_threads):
    """Build PolyBin3D bispectrum estimator (FFTW backend). Used by bispec statistic and downstream code."""
    import PolyBin3D as pb
    start = time.time()
    print('n_grid:', n_grid, flush=True)
    base = pb.PolyBin3D([box_size, box_size, box_size], n_grid, 
                    #boxcenter=[0,0,0], # center of the simulation volume
                    #pixel_window='interlaced-tsc', # pixel window function
                    backend='fftw', # backend for performing FFTs ('fftw' for cpu, 'jax' for gpu)
                    nthreads=n_threads, # number of CPUs for performing FFTs (only applies to 'fftw' backend)
                    sightline='global', # line-of-sight [global = z-axis, local = relative to pair]
                    )
    end = time.time()
    print(f"PolyBin3D setup time: {end-start:.2f} s", flush=True)
    return base
    
    
def run(statistic, idx_mock,
        zspace=False,
        tag_params=None, tag_biasparams=None, tag_noise=None,
        force_noiseless=False, base_bispec=None, n_threads=1, overwrite=False, save_fields=None):
    """Compute one statistic (pnn, pk, pklin, bispec, pgm) for a single idx_mock and save to disk."""
    print(f"Starting muchisimocks {statistic} computation for idx_mock={idx_mock}", flush=True)

    params_df, param_dict_fixed, biasparams_df, biasparams_dict_fixed, _, _ = \
        data_loader.load_params(tag_params, tag_biasparams)

    # Guardrail: if bias params include noise amplitude parameters, we must be given noise fields.
    # Noise amplitudes now live in tag_biasparams, but the noise *fields* still come from tag_noise.
    noise_param_names = ['An_gaussian'] + list(utils_model.noiseparam_names_ordered)
    has_noise_params = any(
        (biasparams_dict_fixed is not None and n in biasparams_dict_fixed)
        or (biasparams_df is not None and n in biasparams_df.columns)
        for n in noise_param_names
    )
    if has_noise_params and tag_noise is None:
        raise ValueError(
            "Bias parameters include noise amplitude parameter(s) "
            f"({[n for n in noise_param_names if ((biasparams_dict_fixed is not None and n in biasparams_dict_fixed) or (biasparams_df is not None and n in biasparams_df.columns))]}), "
            "but no --tag_noise was provided. This would silently compute noiseless statistics. "
            "Provide --tag_noise pointing to the noise fields for this dataset."
        )
    if tag_noise is not None:
        has_anoise_gaussian = (
            (biasparams_dict_fixed is not None and 'An_gaussian' in biasparams_dict_fixed)
            or (biasparams_df is not None and 'An_gaussian' in biasparams_df.columns)
        )
        has_anoise_mult = any(
            (biasparams_dict_fixed is not None and n in biasparams_dict_fixed)
            or (biasparams_df is not None and n in biasparams_df.columns)
            for n in utils_model.noiseparam_names_ordered
        )
        # Enforce consistent convention for which noise fields are used.
        # - multiplicative noise amplitudes => unit-variance noise fields (tag contains 'unit')
        # - Gaussian/additive amplitude    => non-unit noise fields (tag does NOT contain 'unit')
        tag_noise_has_unit = ('unit' in tag_noise)
        if has_anoise_mult and not tag_noise_has_unit:
            raise ValueError(
                "Multiplicative noise parameters were provided in tag_biasparams "
                f"({utils_model.noiseparam_names_ordered}), but tag_noise='{tag_noise}' does not include 'unit'. "
                "Use a unit-variance noise fields tag (e.g. '_noise_unit...')."
            )
        if has_anoise_gaussian and tag_noise_has_unit:
            raise ValueError(
                "Gaussian/additive noise parameter 'An_gaussian' was provided in tag_biasparams, "
                f"but tag_noise='{tag_noise}' includes 'unit'. "
                "Use a non-unit noise fields tag (e.g. '_noise...') for the Gaussian/additive model."
            )

    if tag_params is not None:  
        if 'p0' in tag_params or 'fisher' in tag_params:
            subdir_prefix = 'mock'
        else:
            subdir_prefix = 'LH'
        # this would only not be true in the case of noise-only computation
        dir_mocks = paths.mocks_lib_dir(tag_params)
        if zspace:
            print("Using z-space fields for computation")
            if tag_biasparams is not None and 'fog' not in tag_biasparams:
                print("Warning: Using z-space fields but not including FoG")
            fn_fields = f'{dir_mocks}/{subdir_prefix}{idx_mock}/bias_fields_eul_zspace_deconvolved_{idx_mock}.npy'
        else:
            print("Using real-space fields for computation")
            fn_fields = f'{dir_mocks}/{subdir_prefix}{idx_mock}/bias_fields_eul_deconvolved_{idx_mock}.npy'

        # get cosmology (need for all but bispec, just get here)
        param_dict = param_dict_fixed.copy()
        if params_df is not None:
            param_dict.update(params_df.loc[idx_mock].to_dict())
        print(param_dict, flush=True)
        cosmo = utils_model.get_cosmo(param_dict)
    else:
        # noise-only computation, no fields to load
        fn_fields = None
        # pk needs a cosmo object, but in noise case we dont have a cosmo...
        # docs say can pass None but it breaks things
        # TODO this will be an issue for future tests!
        # for now we'll load a fiducial
        cosmo = utils_model.get_cosmo(utils_model.cosmo_dict_quijote)
    
    # Use the shared data_loader functions for consistent logic
    # Special handling for pnn - it only needs one file per cosmology regardless of bias parameters
    if statistic == 'pnn':
        dir_statistics = data_loader.get_dir_statistics('pnn', tag_params, None)
        fn_statistic = f'{dir_statistics}/pnn_{idx_mock}.npy'
        fns_statistics_all = [fn_statistic]
        idxs_bias = [None]
        idxs_noise = [None]
    else:
        # For other statistics, use the shared function
        dir_statistics, fns_statistics_all, idxs_bias, idxs_noise = data_loader.get_fns_statistic(
            statistic, idx_mock, tag_params, tag_biasparams, tag_noise, None,
            params_df, biasparams_df
        )
        
    # Create directory if it doesn't exist
    os.makedirs(dir_statistics, exist_ok=True)
    
    # Filter out files that already exist (unless overwriting)
    files_to_compute = []
    idxs_bias_to_compute = []
    idxs_noise_to_compute = []
    
    for i, fn_stat in enumerate(fns_statistics_all):
        if os.path.exists(fn_stat) and not overwrite:
            print(f"Statistic {fn_stat} exists and overwrite={overwrite}, not recomputing")
        else:
            files_to_compute.append(fn_stat)
            if idxs_bias is not None:
                idxs_bias_to_compute.append(idxs_bias[i])
            else:
                idxs_bias_to_compute.append(None)
            if idxs_noise is not None:
                idxs_noise_to_compute.append(idxs_noise[i])
            else:
                idxs_noise_to_compute.append(None)
    
    if len(files_to_compute) == 0:
        print(f"No statistics to compute for idx_mock={idx_mock}, exiting")
        return

    start_tot = time.time()
    box_size = 1000.0
    n_grid_orig = 512 # we just know this from how we created the fields

    # Main computation loop
    for i, fn_statistic in enumerate(files_to_compute):
        
        try: 
            print(f"Computing {statistic} for idx_mock={idx_mock}, fn_statistic={fn_statistic}", flush=True)
            
            idx_bias = idxs_bias_to_compute[i]
            idx_noise = idxs_noise_to_compute[i]

            if statistic == 'pnn':
                start = time.time()
                
                bias_terms_eul = get_bias_fields(fn_fields)
                power_all_terms = compute_pnn_from_bias_fields(bias_terms_eul, cosmo, box_size, n_grid_orig,
                                                        n_threads=n_threads, fn_stat=fn_statistic)
                end = time.time()
                print(f"Computed {statistic} for idx_mock={idx_mock} ({fn_statistic}) in time {end-start:.2f} s", flush=True)
                
            elif statistic == 'pk':
                start = time.time()

                tracer_field = make_tracer_field(fn_fields, idx_bias, idx_noise, tag_noise, zspace, biasparams_df,
                                        biasparams_dict_fixed,
                                        n_grid_orig, force_noiseless=force_noiseless)
                if i==16 and save_fields is not None:
                    compute_pk(tracer_field, cosmo, box_size,
                                        n_threads=n_threads, fn_stat=fn_statistic, save_fields=save_fields)
                    print(f"Saved tracer field for idx_mock={idx_mock} ({fn_statistic})", flush=True)
                else:
                    compute_pk(tracer_field, cosmo, box_size,
                                        n_threads=n_threads, fn_stat=fn_statistic)
                end = time.time()
                print(f"Computed {statistic} for idx_mock={idx_mock} ({fn_statistic}) in time {end-start:.2f} s", flush=True)

            elif statistic == 'pklin':
                # note: doesn't use the muchisimocks data! just takes the seed and 
                # makes a linear sim w bacco, then computes its pk
                start = time.time()
                compute_pk_linear(idx_mock, cosmo, box_size, n_grid_orig,
                                        n_threads=n_threads, fn_stat=fn_statistic)
                end = time.time()
                print(f"Computed {statistic} for idx_mock={idx_mock} ({fn_statistic}) in time {end-start:.2f} s", flush=True)

            elif statistic == 'pgm':
                start = time.time()

                tracer_field = make_tracer_field(fn_fields, idx_bias, idx_noise, tag_noise, zspace, biasparams_df,
                                        biasparams_dict_fixed,
                                        n_grid_orig)
                bias_terms_eul = get_bias_fields(fn_fields)
                # Get the second bias field (index 1)
                matter_density_field = bias_terms_eul[1]
                # normalize the matter density field by n_grid_orig**3 for muchisimocks
                matter_density_field_norm = matter_density_field/n_grid_orig**3
                compute_pgm(tracer_field, matter_density_field_norm, cosmo, box_size,
                                        n_threads=n_threads, fn_stat=fn_statistic)
                end = time.time()
                print(f"Computed {statistic} for idx_mock={idx_mock} ({fn_statistic}) in time {end-start:.2f} s", flush=True)

            elif statistic == 'bispec':
                                
                start = time.time()

                assert base_bispec is not None, "base_bispec must be provided for bispectrum computation"
                tracer_field = make_tracer_field(fn_fields, idx_bias, idx_noise, tag_noise, zspace, biasparams_df,
                                        biasparams_dict_fixed,
                                        n_grid_orig)
                compute_bispectrum(base_bispec, tracer_field, fn_stat=fn_statistic)
            
                end = time.time()
                print(f"Computed {statistic} for idx_mock={idx_mock}, idx_bias={idx_bias} ({fn_statistic}) in time {end-start:.2f} s", flush=True)
        except Exception as e:
            raise e
            #print(f"Failed to compute {statistic} for idx_mock={idx_mock}, fn_statistic={fn_statistic}: {e}")
            #print("cleaning up and continuing to next statistic...")
            #Path(fn_statistic).unlink(missing_ok=True)
            #continue
            
    end_tot = time.time()
    print(f"Total time to compute {statistic}(s) for idx_mock={idx_mock} in time {end_tot-start_tot:.2f} s", flush=True)


def get_bias_fields(fn_fields):
    # Load the bias fields from the file
    print("Getting bias fields")
    print(fn_fields)
    try:
        bias_terms_eul = np.load(fn_fields)
        print(bias_terms_eul.shape)
    except FileNotFoundError:
        print(f"File {fn_fields} not found, exiting")
        return None

    return bias_terms_eul


def make_tracer_field(fn_fields, idx_bias, idx_noise, tag_noise, zspace, biasparams_df, biasparams_dict_fixed,
                      n_grid_orig, force_noiseless=False):
    
    print("make_tracer_field")
    print(fn_fields)
    print(idx_bias, idx_noise)
    print(tag_noise)
    
    if tag_noise is not None:
        # Check if idx_noise is None when we need it
        if idx_noise is None:
            raise ValueError(f"idx_noise is None but tag_noise='{tag_noise}' was provided. "
                           f"This suggests a mismatch in the logic for determining noise indices.")
        
        # get noise field
        if zspace:
            fn_noise = str(paths.noise_fields_zspace_dir(tag_noise) / f'noise_field_n{idx_noise}.npy')
        else:
            fn_noise = str(paths.noise_fields_dir(tag_noise) / f'noise_field_n{idx_noise}.npy')
        if not os.path.exists(fn_noise):
            raise ValueError(f"Noise field {fn_noise} does not exist!")
        print(f"Loading noise field from {fn_noise}")
        noise_field = np.load(fn_noise)

        # Noise amplitude is now sourced from tag_biasparams.
        A_noise_dict = biasparams_dict_fixed.copy() if biasparams_dict_fixed else {}
        if biasparams_df is not None and idx_bias is not None:
            A_noise_dict.update(biasparams_df.loc[idx_bias].to_dict())
        
        if 'An_gaussian' in A_noise_dict:
            A_noise = A_noise_dict['An_gaussian']
            noise_model = 'additive'
        elif all(npm in A_noise_dict for npm in utils_model.noiseparam_names_ordered_m2p3) \
                and not any(npm in A_noise_dict for npm in ('An_b1', 'An_b2', 'An_bs2', 'An_bl')):
            # Second-order multiplicative noise: An_homog/An2_homog/An2_bl
            A_noise = [A_noise_dict[npm] for npm in utils_model.noiseparam_names_ordered_m2p3]
            noise_model = 'multiplicative_m2p3'
        else:
            # Multiplicative noise: An_homog/An_b1/...
            missing = [npm for npm in utils_model.noiseparam_names_ordered if npm not in A_noise_dict]
            if missing:
                raise KeyError(
                    "Missing multiplicative noise parameters in tag_biasparams: "
                    f"{missing}. Expected one of 'An_gaussian', {utils_model.noiseparam_names_ordered}, "
                    f"or {utils_model.noiseparam_names_ordered_m2p3}."
                )
            A_noise = [A_noise_dict[npm] for npm in utils_model.noiseparam_names_ordered]
            noise_model = 'multiplicative'
    else:
        noise_field = None
        A_noise = None
        noise_model = 'multiplicative'
    if force_noiseless:
        print("Forcing noiseless computation (ignoring noise fields and amplitudes)")
        noise_field = None
        A_noise = None
        noise_model = 'multiplicative'

    if fn_fields is not None:
        # load eulerian bias fields
        bias_terms_eul = get_bias_fields(fn_fields)
        # get bias vector
        biasparam_dict = biasparams_dict_fixed.copy()
        if biasparams_df is not None:
            biasparam_dict.update(biasparams_df.loc[idx_bias].to_dict())
        if 'f_sat' in biasparam_dict:
            bias_vector = [biasparam_dict[name] for name in utils_model.biasparam_names_ordered_fog]
        else:
            bias_vector = [biasparam_dict[name] for name in utils_model.biasparam_names_ordered]
        # make tracer field
        tracer_field = utils_model.get_tracer_field(bias_terms_eul, bias_vector, n_grid_orig,
                                                noise_field=noise_field, A_noise=A_noise, noise_model=noise_model)
    else:
        # noise-only
        tracer_field = noise_field
        
    return tracer_field


def compute_pnn_from_bias_fields(bias_terms_eul, cosmo, box_size, n_grid_orig,
                        k_min=0.01, k_max=0.4, n_bins=32,
                        n_threads=1, fn_stat=None):

    print("Computing the 15 PNN cross power spectra")
    
    n_grid = bias_terms_eul.shape[-1]
    norm = n_grid_orig**3
    
    # need to do this to get bacco to do what we want, because of a bug in bacco bin computation
    # see notebooks/2026-02-25_pk_checks.ipynb for more details
    n_bins_pass = n_bins+1

    log_binning = True
    deposit_method = 'cic'
    interlacing = False
    correct_grid = False 
    deconvolve_grid = False
    normalise_grid = False

    args_power_grid = {
        # "grid1": None,
        # "grid2": None,
        "normalise_grid1": normalise_grid, #default: False
        "normalise_grid2": normalise_grid, #default: False
        "deconvolve_grid1": deconvolve_grid, #default: False
        "deconvolve_grid2": deconvolve_grid, #default: False
        "ngrid": n_grid,
        "box": box_size,
        "mass1": None,
        "mass2": None,
        "interlacing": interlacing, #default: True
        "deposit_method": deposit_method, #default: "tsc",
        "log_binning": log_binning,
        "kmin": k_min,
        "kmax": k_max,
        "nbins": n_bins_pass,
        "correct_grid": correct_grid,
        #"zspace": False,
        "cosmology": cosmo,
        "pmulti_interp": "polyfit",
        "nthreads": n_threads,
        "compute_correlation": False, #default: True
        "compute_power2d": True, #default: True
        "folds": 1,
        "totalmass1": None,
        "totalmass2": None,
        "jack_error": False,
        "n_jack": None
    }
    
    pknbody_dict = {
        'ngrid': n_grid,
        'min_k': k_min,
        'log_binning': log_binning,
        'log_binning_kmax': k_max,
        'log_binning_nbins': n_bins_pass,
        'interlacing': interlacing,
        'depmethod': deposit_method,
        'correct_grid': correct_grid,
        'folds': 1 #default
    }
    bacco.configuration.update({'number_of_threads': n_threads})
    bacco.configuration.update({'pknbody': pknbody_dict})
    bacco.configuration.update({'pk' : {'maxk' : k_max}})
    bacco.configuration.update({'scaling' : {'disp_ngrid' : n_grid}})

    prod = np.array(list(itertools.combinations_with_replacement(np.arange(len(bias_terms_eul)), r=2)))

    # In check_pnn.py, they use a linear theory power spectrum for correction
    n_grid = 512 # Assuming a default value, could be made a parameter
    #lt_k = np.logspace(np.log10(np.pi / box_size), np.log10(2 * np.pi / box_size * n_grid), num=100)
    #pk_lpt = bacco.utils.compute_pt_15_basis_terms(cosmo, expfactor=cosmo.expfactor, wavemode=lt_k)

    power_all_terms = []
    for ii in range(0, len(prod)):
        print(f"Computing cross-spectrum {ii+1} of {len(prod)}", flush=True)
        # if ii in [1, 5, 9, 12]:
        #     pk_lt = {'k': lt_k, 'pk': pk_lpt[0][ii], 'pk_nlin': pk_lpt[0][ii], 'pk_lt_log': True}
        # elif ii in [2, 3, 4, 7, 8, 11, 13]:
        #     pk_lt = {'k': lt_k, 'pk': pk_lpt[0][ii], 'pk_nlin': pk_lpt[0][ii], 'pk_lt_log': False}
        # else:
        #     pk_lt = None
        #args_power_grid_ii['correct_grid'] = False if ii == 11 else True
        
        # passing pk_lt doesn't seem to be doing anything
        # using correct_grid=False always now bc that's what was doing for pk; that way it matches

        power_term = bacco.statistics.compute_crossspectrum_twogrids(grid1=bias_terms_eul[prod[ii, 0]]/norm,
                                                        grid2=bias_terms_eul[prod[ii, 1]]/norm,
                                                        #pk_lt = pk_lt,
                                                        #**args_power_grid_ii
                                                        **args_power_grid)
        
        # remove the last bin of all the arrays in the power_term, because of the dummy bin issue in bacco
        power_term_corr = power_term.copy()
        for key in power_term:
            if (type(power_term[key])==np.ndarray or type(power_term[key])==list) and len(power_term[key])==len(power_term['k']):
                power_term_corr[key] = power_term[key][:-1]
        
        power_all_terms.append(power_term_corr)

    if fn_stat is not None:
        Path.absolute(Path(fn_stat).parent).mkdir(parents=True, exist_ok=True)
        np.save(fn_stat, power_all_terms)
        
    return power_all_terms


def compute_pk(tracer_field, cosmo, box_size,
               k_min=0.01, k_max=0.4, n_bins=32,
               log_binning=True,
               normalise_grid=False, deconvolve_grid=False,
               interlacing=False, deposit_method='cic',
               correct_grid=False, save_fields=False,
               n_threads=8, fn_stat=None):
    
    # NOTE by default assumes tracer field is already normalized!
    if save_fields:
        fn_field_save = '/dipc/aymerichg/muchisimocks/data/tracer_field_zspace.npy'
        np.save(fn_field_save, tracer_field)
        print(f"Saved tracer field to {fn_field_save}", flush=True)
    # n_grid has to match the tracer field size for this compuation!
    n_grid = tracer_field.shape[-1]
    print("Computing pk, using n_grid = ", n_grid, flush=True)

    # defaults from bacco.statistics.compute_crossspectrum_twogrids
    # unless passed or otherwise denoted
    args_power_grid = {
        # "grid1": None,
        # "grid2": None,
        "normalise_grid1": normalise_grid, #default: False
        "normalise_grid2": normalise_grid, #default: False
        "deconvolve_grid1": deconvolve_grid, #default: False
        "deconvolve_grid2": deconvolve_grid, #default: False
        "ngrid": n_grid,
        "box": box_size,
        "mass1": None,
        "mass2": None,
        "interlacing": interlacing, #default: True
        "deposit_method": deposit_method, #default: "tsc",
        "log_binning": log_binning,
        "pk_lt": None,
        "kmin": k_min,
        "kmax": k_max,
        "nbins": n_bins, #n_bins_pass,
        "correct_grid": correct_grid,
        "zspace": True,
        "cosmology": cosmo,
        "pmulti_interp": "polyfit",
        "nthreads": n_threads,
        "compute_correlation": False, #default: True
        "compute_power2d": True, #default: True
        "folds": 1,
        "totalmass1": None,
        "totalmass2": None,
        "jack_error": False,
        "n_jack": None
    }
    bacco.configuration.update({'number_of_threads': n_threads})

    pk_obj_full = bacco.statistics.compute_crossspectrum_twogrids(
                        grid1=tracer_field,
                        grid2=tracer_field,
                        **args_power_grid)

    pk_obj = {key: pk_obj_full[key] for key in ['k', 'pk', 'pk_l1', 'pk_l2', 'pk_l4', 'pk_gaussian_error']}
    
    if fn_stat is not None:
        Path.absolute(Path(fn_stat).parent).mkdir(parents=True, exist_ok=True)
        np.save(fn_stat, pk_obj)
        
    return pk_obj


def compute_pk_linear(seed, cosmo, box_size, n_grid_orig,
                        n_threads=1, fn_stat=None):
    
    expfactor = 1.0
    print("Generating ZA sim", flush=True)
    sim, disp_field = bacco.utils.create_lpt_simulation(cosmo, box_size, Nmesh=n_grid_orig, Seed=seed,
                                                        FixedInitialAmplitude=False, InitialPhase=0, 
                                                        expfactor=expfactor, LPT_order=1, order_by_order=None,
                                                        phase_type=1, ngenic_phases=True, return_disp=True, 
                                                        sphere_mode=0)
    field_lin = sim.linear_field[0]
    pk_obj = compute_pk(field_lin, cosmo, box_size, n_threads=n_threads, fn_stat=fn_stat)
        
    return pk_obj


def compute_pgm(tracer_field, matter_density_field, cosmo, box_size,
                k_min=0.01, k_max=0.4, n_bins=32,
               log_binning=True,
               normalise_grid=False, deconvolve_grid=False,
               interlacing=False, deposit_method='cic',
               correct_grid=False,
               n_threads=8, fn_stat=None):
    
    # make sure to pre-normalize the matter density field!
    # for muchisimocks, divide by n_grid_orig**3; for SHAMe, divide by np.sum(matter_density_field) (??)

    # n_grid has to match the tracer field size for this computation!
    n_grid = tracer_field.shape[-1]
    print("Computing pgm, using n_grid = ", n_grid, flush=True)

    # need to do this to get bacco to do what we want, because of a bug in bacco bin computation
    # see notebooks/2026-02-25_pk_checks.ipynb for more details
    #n_bins_pass = n_bins+1

    # defaults from bacco.statistics.compute_crossspectrum_twogrids
    # unless passed or otherwise denoted
    args_power_grid = {
        # "grid1": None,
        # "grid2": None,
        "normalise_grid1": normalise_grid, #default: False
        "normalise_grid2": normalise_grid, #default: False
        "deconvolve_grid1": deconvolve_grid, #default: False
        "deconvolve_grid2": deconvolve_grid, #default: False
        "ngrid": n_grid,
        "box": box_size,
        "mass1": None,
        "mass2": None,
        "interlacing": interlacing, #default: True
        "deposit_method": deposit_method, #default: "tsc",
        "log_binning": log_binning,
        "pk_lt": None,
        "kmin": k_min,
        "kmax": k_max,
        "nbins": n_bins,
        "correct_grid": correct_grid,
        "zspace": False,
        "cosmology": cosmo,
        "pmulti_interp": "polyfit",
        "nthreads": n_threads,
        "compute_correlation": False, #default: True
        "compute_power2d": True, #default: True
        "folds": 1,
        "totalmass1": None,
        "totalmass2": None,
        "jack_error": False,
        "n_jack": None
    }

    bacco.configuration.update({'number_of_threads': n_threads})

    pgm_obj_full = bacco.statistics.compute_crossspectrum_twogrids(
                        grid1=tracer_field,
                        grid2=matter_density_field,
                        **args_power_grid)
    pgm_obj = {key: pgm_obj_full[key] for key in ['k', 'pk', 'pk_l1', 'pk_l2', 'pk_l4', 'pk_gaussian_error']}

    if fn_stat is not None:
        Path.absolute(Path(fn_stat).parent).mkdir(parents=True, exist_ok=True)
        np.save(fn_stat, pgm_obj)
        
    return pgm_obj


def compute_bispectrum(base, tracer_field, k_min=0.01, k_max=0.4, n_bins=12, fn_stat=None):

    k_edges = np.linspace(k_min, k_max, n_bins+1)
    k_edges_squeeze = k_edges.copy()
    lmax = 2 #was 1
    
    # Load the bispectrum class
    import PolyBin3D as pb
    bspec = pb.BSpec(base, 
                    k_edges, # one-dimensional bin edges
                    applySinv = None, # weighting function [only needed for unwindowed estimators]
                    mask = None, # real-space mask
                    lmax = lmax, # maximum Legendre multipole
                    k_bins_squeeze = k_edges_squeeze, # squeezed bins
                    include_partial_triangles = False, # whether to include bins whose centers do not satisfy triangle conditions
                    )
    
    bk_corr = bspec.Bk_ideal(tracer_field, discreteness_correction=True)

    if fn_stat is not None:
        save_bispectrum(fn_stat, bspec, bk_corr)
            
    return bspec, bk_corr


def save_bispectrum(fn_stat, bspec, bk_corr, n_grid=None):
    k123 = bspec.get_ks()
    weight = k123.prod(axis=0)
    bispec_results_dict = {
        'k123': k123,
        'bispectrum': bk_corr,
        'weight': weight,
    }
    if n_grid is not None:
        bispec_results_dict['n_grid'] = n_grid
    Path.absolute(Path(fn_stat).parent).mkdir(parents=True, exist_ok=True)
    np.save(fn_stat, bispec_results_dict)
    return


if __name__ == '__main__':
    main()