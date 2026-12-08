"""
Process SHAMe catalogs for comparison with muchisimocks data.

This script processes galaxy catalogs from SHAMe mocks and computes
power spectra and bispectra for comparison with muchisimocks training/test data.
"""

import h5py
import numpy as np
from pathlib import Path
import pyfftw

import bacco
import bacco.bias.probabilistic as pb

import sys
# sys.path.append('/dipc/kstoreyf/muchisimocks/code')  # Check that it works without this (e.g. PYTHONPATH or install)
import utils_model
import compute_statistics as cs



def main():
    #run_density_to_mesh()
    run_tracer()


def run_density_to_mesh():
    '''
    Process matter density field to mesh. (Do once per simulation, on the server with the sims.)
    '''
    data_mode = 'shame'
    box_size_mock = 1024.0
    cosmo = utils_model.get_cosmo(utils_model.cosmo_dict_shame)

    dir_sim0 = '/cosmos_storage/simulations/BaccoSims/Rings/N3072_L1024/Planck_N3072_L1024.0_output/0.00'
    fn_dens0_mesh = f'../data/data_{data_mode}/dens_mesh_phase0.npy'
    process_sim_to_mesh(dir_sim0, box_size_mock, n_grid_target=128, n_grid_orig=512, box_size_muchisimocks=1000.0, 
                        cosmo=cosmo, fn_dens_mesh=fn_dens0_mesh, overwrite=True)

    dir_simpi = '/cosmos_storage/simulations/BaccoSims/Rings/N3072_L1024/Planck_N3072_L1024.0_output/3.14'
    fn_denspi_mesh = f'../data/data_{data_mode}/dens_mesh_phasepi.npy'
    process_sim_to_mesh(dir_simpi, box_size_mock, n_grid_target=128, n_grid_orig=512, box_size_muchisimocks=1000.0, 
                        cosmo=cosmo, fn_dens_mesh=fn_denspi_mesh, overwrite=True)

def run_tracer():  
    """
    Main function to process SHAMe catalog and compare with muchisimocks data.
    """
    # Configuration
    #tag_mock = '_nbar0.00011'  
    tag_mock = '_nbar0.00022'  
    #tag_mock = '_nbar0.00054'  
    #tag_mock = '_An1_deconvolve'
    #tag_mock = '_An1_orig'
    if tag_mock=='_An1' or tag_mock=='_An1_deconvolve':
        dir_cat = '../data/shame_catalogues_to_share/kate'
        fn_cat0 = f'{dir_cat}/kate_sham_catalogue_a1.0_par_b_Planck_N3072_L1024_0.00_0.00022.h5' #_An1
        fn_catpi = f'{dir_cat}/kate_sham_catalogue_a1.0_par_b_Planck_N3072_L1024_3.14_0.00022.h5'
    elif tag_mock=='_An1_orig':
        dir_cat = '../data/shame_catalogues_to_share' 
        fn_cat0 = f'{dir_cat}/kate_sham_catalogue_a1.0_par_b_Planck_N3072_L1024_0.00.h5' #'_An1_orig
        fn_catpi = f'{dir_cat}/kate_sham_catalogue_a1.0_par_b_Planck_N3072_L1024_3.14.h5'
    elif tag_mock.startswith('_nbar'):
        nbar = tag_mock.split('nbar')[-1]
        #dir_cat = '../data/shame_catalogues_to_share/kate' #hyperion
        dir_cat = '/cosmos_storage/data_sharing/shame_catalogues_to_share/kate' #atlas
        fn_cat0 = f'{dir_cat}/kate_sham_catalogue_a1.0_par_b_Planck_N3072_L1024_0.00_{nbar}.h5'
        fn_catpi = f'{dir_cat}/kate_sham_catalogue_a1.0_par_b_Planck_N3072_L1024_3.14_{nbar}.h5'
    else:
        raise ValueError(f"tag_mock {tag_mock} not recognized!")
    
    data_mode = 'shame'
    #statistics = ['pk', 'pgm', 'bispec']
    #statistics = ['pgm']
    statistics = ['bispec']
    overwrite = True  # Whether to overwrite existing computed statistics
    
    save_indiv_phases = True  # Whether to save individual phase statistics
    
    # Grid and box parameters
    box_size_mock = 1024.0
    box_size_muchisimocks = 1000.0
    n_grid_orig = 512

    print("=== Processing SHAMe Catalog ===")
    
    # Process catalog to tracer_field field
    fn_cat0_mesh = f'../data/data_{data_mode}/data{tag_mock}/tracer_field_phase0.npy'
    tracer_field_0, tracer_field_0_zspace, n_grid_mock_0 = process_catalog_to_mesh(
        fn_cat0, box_size_mock, fn_cat_mesh=fn_cat0_mesh, overwrite=overwrite
    )
    fn_catpi_mesh = f'../data/data_{data_mode}/data{tag_mock}/tracer_field_phasepi.npy'
    tracer_field_pi, tracer_field_pi_zspace, n_grid_mock_pi = process_catalog_to_mesh(
        fn_catpi, box_size_mock, fn_cat_mesh=fn_catpi_mesh, overwrite=overwrite
    )
    
    # ok to assume we know cosmo bc just use for periodic box correction
    cosmo = utils_model.get_cosmo(utils_model.cosmo_dict_shame)
    #cosmo = None #feel like should be assuming i don't know cosmo?

    for statistic in statistics:
        dir_statistics = f'../data/data_{data_mode}/data{tag_mock}/{statistic}s'
        dir_statistics_phase0 = f'../data/data_{data_mode}/data{tag_mock}_phase0/{statistic}s'
        dir_statistics_phasepi = f'../data/data_{data_mode}/data{tag_mock}_phasepi/{statistic}s'
        fn_stat = f'{dir_statistics}/{statistic}.npy'
        if not overwrite and Path(fn_stat).exists():
            print(f"Statistic {statistic} already computed at {fn_stat}, skipping")
            continue
        
        if statistic=='pk':
            print("\n=== Computing Power Spectrum ===")
            pk_0 = compute_pk(tracer_field_0, box_size_mock, cosmo=cosmo)
            pk_pi = compute_pk(tracer_field_pi, box_size_mock, cosmo=cosmo)
            pk_0_zspace = compute_pk(tracer_field_0_zspace, box_size_mock, cosmo=cosmo)
            pk_pi_zspace = compute_pk(tracer_field_pi_zspace, box_size_mock, cosmo=cosmo)
            if save_indiv_phases:
                fn_stat_0 = f'{dir_statistics_phase0}/{statistic}.npy'
                fn_stat_pi = f'{dir_statistics_phasepi}/{statistic}.npy'
                fn_stat_0_zspace = f'{dir_statistics_phase0}/{statistic}_zspace.npy'
                fn_stat_pi_zspace = f'{dir_statistics_phasepi}/{statistic}_zspace.npy'
                Path.absolute(Path(fn_stat_0).parent).mkdir(parents=True, exist_ok=True)
                np.save(fn_stat_0, pk_0)
                print(f"Power spectrum for phase 0 saved to {fn_stat_0}")
                Path.absolute(Path(fn_stat_pi).parent).mkdir(parents=True, exist_ok=True)
                np.save(fn_stat_pi, pk_pi)
                print(f"Power spectrum for phase pi saved to {fn_stat_pi}")
                Path.absolute(Path(fn_stat_0_zspace).parent).mkdir(parents=True, exist_ok=True)
                np.save(fn_stat_0_zspace, pk_0_zspace)
                print(f"Power spectrum for phase 0 in redshift space saved to {fn_stat_0_zspace}")
                Path.absolute(Path(fn_stat_pi_zspace).parent).mkdir(parents=True, exist_ok=True)
                np.save(fn_stat_pi_zspace, pk_pi_zspace)
                print(f"Power spectrum for phase pi in redshift space saved to {fn_stat_pi_zspace}")
            pk_mean = {} #for now ignoring any other entries in the dict, haven't been using
            pk_mean['k'] = pk_0['k'] 
            pk_mean['pk'] = 0.5 * (pk_0['pk'] + pk_pi['pk'])
            pk_mean['pk_gaussian_error'] = 0.5 * (pk_0['pk_gaussian_error'] + pk_pi['pk_gaussian_error']) #??
            Path.absolute(Path(fn_stat).parent).mkdir(parents=True, exist_ok=True)
            np.save(fn_stat, pk_mean)
            print(f"Power spectrum saved to {fn_stat}")
            pk_mean_zspace = {} #for now ignoring any other entries in the dict, haven't been using
            pk_mean_zspace['k'] = pk_0_zspace['k']
            pk_mean_zspace['pk'] = 0.5 * (pk_0_zspace['pk'] + pk_pi_zspace['pk'])
            pk_mean_zspace['pk_l1'] = 0.5 * (pk_0_zspace['pk_l1'] + pk_pi_zspace['pk_l1'])
            pk_mean_zspace['pk_l2'] = 0.5 * (pk_0_zspace['pk_l2'] + pk_pi_zspace['pk_l2'])
            pk_mean_zspace['pk_l4'] = 0.5 * (pk_0_zspace['pk_l4'] + pk_pi_zspace['pk_l4'])
            pk_mean_zspace['pk_gaussian_error'] = 0.5 * (pk_0_zspace['pk_gaussian_error'] + pk_pi_zspace['pk_gaussian_error']) #??
            fn_stat_zspace = f'{dir_statistics}/{statistic}_zspace.npy'
            Path.absolute(Path(fn_stat_zspace).parent).mkdir(parents=True, exist_ok=True)
            np.save(fn_stat_zspace, pk_mean_zspace)
            print(f"Power spectrum in redshift space saved to {fn_stat_zspace}")
        
        elif statistic=='bispec':
            print("\n=== Computing Bispectrum ===")
            bspec_0, bk_corr_0 = compute_bispectrum(
                tracer_field_0, box_size_mock, n_grid_mock_0)
            bspec_pi, bk_corr_pi = compute_bispectrum(
               tracer_field_pi, box_size_mock, n_grid_mock_pi)
            bspec_0_zspace, bk_corr_0_zspace = compute_bispectrum(
                tracer_field_0_zspace, box_size_mock, n_grid_mock_0)
            bspec_pi_zspace, bk_corr_pi_zspace = compute_bispectrum(
                tracer_field_pi_zspace, box_size_mock, n_grid_mock_pi)
            if save_indiv_phases:
                fn_stat_0 = f'{dir_statistics_phase0}/{statistic}.npy'
                fn_stat_pi = f'{dir_statistics_phasepi}/{statistic}.npy'
                Path.absolute(Path(fn_stat_0).parent).mkdir(parents=True, exist_ok=True)
                cs.save_bispectrum(fn_stat_0, bspec_0, bk_corr_0, n_grid=n_grid_mock_0)
                print(f"Bispectrum for phase 0 saved to {fn_stat_0}")
                Path.absolute(Path(fn_stat_pi).parent).mkdir(parents=True, exist_ok=True)
                cs.save_bispectrum(fn_stat_pi, bspec_pi, bk_corr_pi, n_grid=n_grid_mock_pi)
                print(f"Bispectrum for phase pi saved to {fn_stat_pi}")
                fn_stat_0_zspace = f'{dir_statistics_phase0}/{statistic}_zspace.npy'
                fn_stat_pi_zspace = f'{dir_statistics_phasepi}/{statistic}_zspace.npy'
                Path.absolute(Path(fn_stat_0_zspace).parent).mkdir(parents=True, exist_ok=True)
                cs.save_bispectrum(fn_stat_0_zspace, bspec_0_zspace, bk_corr_0_zspace, n_grid=n_grid_mock_0)
                print(f"Bispectrum for phase 0 in redshift space saved to {fn_stat_0_zspace}")
                Path.absolute(Path(fn_stat_pi_zspace).parent).mkdir(parents=True, exist_ok=True)
                cs.save_bispectrum(fn_stat_pi_zspace, bspec_pi_zspace, bk_corr_pi_zspace, n_grid=n_grid_mock_pi)
                print(f"Bispectrum for phase pi in redshift space saved to {fn_stat_pi_zspace}")
            bspec_mean = bspec_0  # Both should have same k-bins
            bk_corr_mean = {} #for now ignoring any other entries in the dict, haven't been using
            bk_corr_mean['b0'] = 0.5 * (bk_corr_0['b0'] + bk_corr_pi['b0'])
            cs.save_bispectrum(fn_stat, bspec_mean, bk_corr_mean, n_grid=n_grid_mock_0)
            print(f"Bispectrum saved to {fn_stat}")
            bspec_mean_zspace = bspec_0_zspace  # Both should have same k-bins
            bk_corr_mean_zspace = {} #for now ignoring any other entries in the dict, haven't been using
            bk_corr_mean_zspace['b0'] = 0.5 * (bk_corr_0_zspace['b0'] + bk_corr_pi_zspace['b0'])
            cs.save_bispectrum(fn_stat.replace('.npy', '_zspace.npy'), bspec_mean_zspace, bk_corr_mean_zspace, n_grid=n_grid_mock_0)
            print(f"Bispectrum in redshift space saved to {fn_stat.replace('.npy', '_zspace.npy')}")

        elif statistic=='pgm':
            print("\n=== Computing P_gm ===")
            dens_field_0 = np.load(f'../data/data_{data_mode}/dens_mesh_phase0.npy')
            dens_field_pi = np.load(f'../data/data_{data_mode}/dens_mesh_phasepi.npy')
            n_grid_mock_orig = round_to_nearest_even(box_size_mock / (box_size_muchisimocks/n_grid_orig))
            pgm_0 = compute_pgm(tracer_field_0, dens_field_0, box_size_mock, n_grid_mock_orig, cosmo=cosmo)
            pgm_pi = compute_pgm(tracer_field_pi, dens_field_pi, box_size_mock, n_grid_mock_orig, cosmo=cosmo)
            if save_indiv_phases:
                fn_stat_0 = f'{dir_statistics_phase0}/{statistic}.npy'
                fn_stat_pi = f'{dir_statistics_phasepi}/{statistic}.npy'
                Path.absolute(Path(fn_stat_0).parent).mkdir(parents=True, exist_ok=True)
                np.save(fn_stat_0, pgm_0)
                print(f"PGM for phase 0 saved to {fn_stat_0}")
                Path.absolute(Path(fn_stat_pi).parent).mkdir(parents=True, exist_ok=True)
                np.save(fn_stat_pi, pgm_pi)
                print(f"PGM for phase pi saved to {fn_stat_pi}")
            pgm_mean = {} #for now ignoring any other entries in the dict, haven't been using
            pgm_mean['k'] = pgm_0['k']
            pgm_mean['pk'] = 0.5 * (pgm_0['pk'] + pgm_pi['pk'])
            pgm_mean['pk_gaussian_error'] = 0.5 * (pgm_0['pk_gaussian_error'] + pgm_pi['pk_gaussian_error']) #??
            Path.absolute(Path(fn_stat).parent).mkdir(parents=True, exist_ok=True)
            np.save(fn_stat, pgm_mean)
            print(f"P_gm saved to {fn_stat}")
        else:
            raise ValueError(f"Statistic {statistic} not recognized!")
        
    print(f"Finished processing SHAMe catalog {fn_cat0} (and its pi partner)")
    

def round_to_nearest_even(x):
    """Round a number to the nearest even integer (needed for FFTs)."""
    return int(round(x / 2) * 2)


def process_catalog_to_mesh(fn_cat, box_size_mock, fn_cat_mesh=None, 
                            n_grid_target=128, n_grid_orig=512, box_size_muchisimocks=1000.0, 
                            cosmo=None,
                            overwrite=False):
    """
    Process a catalog file to create density mesh and tracer_field field.
    
    Parameters:
    -----------
    fn_cat : str
        Path to the catalog HDF5 file
    fn_cat_mesh : str
        Path to save the intermediate mesh file
    n_grid_target : int, optional
        Target grid size for the final mesh (default: 128)
    box_size_mock : float, optional
        Box size of the mock catalog in Mpc/h (default: 1024.0)
    box_size_muchisimocks : float, optional
        Box size used in muchisimocks in Mpc/h (default: 1000.0)
        
    Returns:
    --------
    overdensity : ndarray
        overdensity field normalized for comparison
    n_grid_mock : int
        Grid size of the overdensity field
    """
    if not overwrite and fn_cat_mesh is not None and Path(fn_cat_mesh).exists():
        tracer_field = np.load(fn_cat_mesh, allow_pickle=True)
        n_grid_mock = tracer_field.shape[0]
        print(f"Loaded precomputed tracer field from {fn_cat_mesh}, with n_grid_mock={n_grid_mock}")
        return tracer_field, n_grid_mock

    # Load catalog
    # arrays: ['gal_central', 'gal_ids', 'gal_mbid', 'gal_mstar', 'gal_pos', 'gal_vel', 'parent_index', 'parent_m200']
    with h5py.File(fn_cat, 'r') as cat:
        positions = cat['gal_pos'][:]
        n_galaxies = len(positions)
        velocities = cat['gal_vel'][:]
        
    print(f"Loaded catalog with {n_galaxies} galaxies")
    print(f"Box size appears to be: {positions.max(axis=0)} Mpc/h")
    
    cosmo = utils_model.get_cosmo(utils_model.cosmo_dict_shame)

    print(f"Using cosmology: {cosmo}")
    
    # Calculate grid sizes
    n_grid_orig_mock = round_to_nearest_even(box_size_mock / (box_size_muchisimocks/n_grid_orig))
    n_grid_mock = round_to_nearest_even(box_size_mock / (box_size_muchisimocks/n_grid_target))
    
    print(f"Resampling to {n_grid_orig_mock}^3 / {n_grid_mock}^3 grid (from {n_grid_orig}^3/{n_grid_target}^3 original grid)")
    
    # Create high-resolution mesh
    cat_mesh_ngorig = bacco.statistics.compute_mesh(
        ngrid=n_grid_orig_mock, 
        box=box_size_mock, 
        pos=positions, 
        vel=None, 
        mass=None,
        interlacing=False, 
        deposit_method='cic',
        zspace=False, 
        cosmology=cosmo
    )
    print(f"High-res mesh shape: {cat_mesh_ngorig.shape}")

    cat_mesh_ngorig_zspace = bacco.statistics.compute_mesh(
        ngrid=n_grid_orig_mock, 
        box=box_size_mock, 
        pos=positions, 
        vel=velocities, 
        mass=None,
        interlacing=False, 
        deposit_method='cic',
        zspace=True, 
        cosmology=cosmo
    )
    
    # Remove high-k modes to downsample
    cat_field_kcut = utils_model.remove_highk_modes(cat_mesh_ngorig[0], box_size_mock=box_size_mock, n_grid_target=n_grid_mock)
    cat_field_kcut_zspace = utils_model.remove_highk_modes(cat_mesh_ngorig_zspace[0], box_size_mock=box_size_mock, n_grid_target=n_grid_mock)
    # tested in data_creation_pipeline that doing kcut then deconvolve is basically equivalent to deconvolve then kcut,
    # and much faster
    cat_field_kcut_deconvolved = pb.convolve_linear_interpolation_kernel(cat_field_kcut, 
                                                                        npix=n_grid_orig_mock, mode="deconvolve")
    cat_field_kcut_deconvolved_zspace = pb.convolve_linear_interpolation_kernel(cat_field_kcut_zspace,
                                                                        npix=n_grid_orig_mock, mode="deconvolve")
    # Convert to tracer_field
    cat_overdensity = (cat_field_kcut_deconvolved - np.mean(cat_field_kcut_deconvolved))/np.mean(cat_field_kcut_deconvolved)
    cat_overdensity /= n_grid_mock**3 
    
    cat_overdensity_zspace = (cat_field_kcut_deconvolved_zspace - np.mean(cat_field_kcut_deconvolved_zspace))/np.mean(cat_field_kcut_deconvolved_zspace)
    cat_overdensity_zspace /= n_grid_mock**3 

    if fn_cat_mesh is not None:
        Path.absolute(Path(fn_cat_mesh).parent).mkdir(parents=True, exist_ok=True)
        print(f"Saving mesh to {fn_cat_mesh}")
        np.save(fn_cat_mesh, cat_overdensity)
        print(f"Saving redshift-space mesh to {fn_cat_mesh.replace('.npy', '_zspace.npy')}")
        np.save(fn_cat_mesh.replace('.npy', '_zspace.npy'), cat_overdensity_zspace)

    return cat_overdensity, cat_overdensity_zspace, n_grid_mock


def process_sim_to_mesh(dir_sim, box_size_mock, fn_dens_mesh=None, 
                        n_grid_target=128, n_grid_orig=512, box_size_muchisimocks=1000.0, 
                        cosmo=None, overwrite=False):
    """
    Process a matter density field to create density mesh and tracer_field field.
    
    Parameters:
    -----------
    box_size_mock : float, optional
        Box size of the mock catalog in Mpc/h (default: 1024.0)
    n_grid_orig : int, optional
        Original grid size for the matter density field (default: 512)
    n_grid_target : int, optional
        Target grid size for the final mesh (default: 128)
    box_size_muchisimocks : float, optional
        Box size used in muchisimocks in Mpc/h (default: 1000.0)
    """
    print("BEWARE need to run on atlas, where bacco sim is!")
    snapnum = 49 #z=0, i believe
    halo_file = f"groups_{snapnum:03}/fof_subhalo_history_tab_orph_wweight_{snapnum:03}"
    sim = bacco.Simulation(basedir=dir_sim, 
                        halo_file=halo_file,
                        )
    assert sim.header['BoxSize'] == box_size_mock, f"Box size mismatch: {sim.BoxSize} != {box_size_mock}"
    
    # Calculate grid sizes
    n_grid_orig_mock = round_to_nearest_even(box_size_mock / (box_size_muchisimocks/n_grid_orig))
    n_grid_mock = round_to_nearest_even(box_size_mock / (box_size_muchisimocks/n_grid_target))
    
    print(f"Resampling to {n_grid_orig_mock}^3 / {n_grid_mock}^3 grid (from {n_grid_orig}^3/{n_grid_target}^3 original grid)")
    
    dens_field_ngorig = bacco.statistics.compute_mesh(ngrid=n_grid_orig_mock, box=box_size_mock, 
                                    pos=sim.sdm['pos'], 
                                    deposit_method='cic', 
                                    interlacing=False,
                                    cosmology=sim.Cosmology
                                    )
    
    # Remove high-k modes to downsample
    dens_field_kcut = utils_model.remove_highk_modes(dens_field_ngorig[0], box_size_mock=box_size_mock, n_grid_target=n_grid_mock)
    
    # tested in data_creation_pipeline that doing kcut then deconvolve is basically equivalent to deconvolve then kcut,
    # and much faster
    dens_field_kcut_deconvolved = pb.convolve_linear_interpolation_kernel(dens_field_kcut, 
                                                                        npix=n_grid_orig_mock, mode="deconvolve")
    
    if fn_dens_mesh is not None:
        Path.absolute(Path(fn_dens_mesh).parent).mkdir(parents=True, exist_ok=True)
        print(f"Saving mesh to {fn_dens_mesh}")
        np.save(fn_dens_mesh, dens_field_kcut_deconvolved)

    return dens_field_kcut_deconvolved, n_grid_mock


def compute_pk(tracer_field, box_size_mock, cosmo=None, fn_stat=None,):
    if cosmo is None:
        print("No cosmology provided, using Quijote cosmology for p(k) calc")
        cosmo = utils_model.get_cosmo(utils_model.cosmo_dict_quijote)
        print(f"Using cosmology: {cosmo}")
    pk_obj = cs.compute_pk(tracer_field, cosmo, box_size_mock, fn_stat=fn_stat)
    return pk_obj


def compute_bispectrum(tracer_field, box_size_mock, n_grid, fn_stat=None, n_threads=8):
    base = cs.setup_bispec(box_size_mock, n_grid, n_threads=n_threads)
    bspec, bk_corr = cs.compute_bispectrum(base, tracer_field, fn_stat=fn_stat)
    return bspec, bk_corr



def compute_pgm(tracer_field, matter_density_field, box_size_mock, n_grid_mock_orig, cosmo=None, fn_stat=None):
    if cosmo is None:
        print("No cosmology provided, using Quijote cosmology for p(k) calc")
        cosmo = utils_model.get_cosmo(utils_model.cosmo_dict_quijote)
        print(f"Using cosmology: {cosmo}")
    matter_density_field_norm = matter_density_field/np.sum(matter_density_field)
    pgm_obj = cs.compute_pgm(tracer_field, matter_density_field_norm, cosmo, box_size_mock, fn_stat=fn_stat)
    return pgm_obj


if __name__ == "__main__":
    main()