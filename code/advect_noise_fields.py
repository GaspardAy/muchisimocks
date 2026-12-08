import numpy as np
from pathlib import Path
from tqdm import tqdm
import re
import bacco
import utils_model
import paths
import argparse
import pandas as pd

def main():
    
    argparser = argparse.ArgumentParser()
    argparser.add_argument('--idx_mock_start', type=int)
    argparser.add_argument('--idx_mock_end', type=int, nargs='?', default=None)  
    argparser.add_argument('--modecosmo', action='store', choices=['lh', 'fixed', 'fisher'], default='lh')
    argparser.add_argument('--tag_params', action='store')
    args = argparser.parse_args()

    idx_mock_start = args.idx_mock_start
    idx_mock_end = args.idx_mock_end
    tag_params = args.tag_params
    modecosmo = args.modecosmo
    if idx_mock_end is None:
        idx_mock_end = args.idx_mock_start + 1

    if modecosmo == 'lh':
        assert tag_params is not None, "for modecosmo=lh, must provide tag_params"
        subdir_prefix='LH'
    elif modecosmo == 'fixed':
        subdir_prefix='mock'
    # main for fisher: tag_params = f'_fisher_quijote'
    elif modecosmo == 'fisher':
        assert tag_params is not None, "for modecosmo=fisher, must provide tag_params"
        subdir_prefix='mock'

    tag_noise = f'_noise_unit{tag_params}'
    
    dir_mocks = paths.mocks_lib_dir(tag_params)
    #dir_mocks = paths.params_dir()

    pattern = r'n(\d+)'
    match = re.search(pattern, tag_noise)

    if match:
        n_fields = int(match.group(1))
    else:
        raise ValueError(f"Pattern '{pattern}' not found in tag '{tag_noise}'")
     
    dir_noise = paths.noise_fields_dir(tag_noise)
    dir_noise_zspace = paths.noise_fields_dir(f"{tag_noise}_zspace")
    Path(dir_noise).mkdir(parents=True, exist_ok=True)
    Path(dir_noise_zspace).mkdir(parents=True, exist_ok=True)
    for idx_mock in range(idx_mock_start, idx_mock_end + 1):
        advect_noise_fields_rsd(dir_noise, dir_noise_zspace, idx_mock, dir_mocks, modecosmo, tag_params, subdir_prefix=subdir_prefix, overwrite=True)

def fv2bro(t_fv_field) :
    '''Returns back row ordered array (shape n_grid * n_grid * n_grid, 3) from front vector (shape 3, n_grid, n_grid, n_grid)'''
    return np.reshape(t_fv_field, (3, int(t_fv_field.size / 3))).T

def advect_noise_fields_rsd(
    dir_noise,
    dir_noise_zspace,
    idx_mock,
    dir_mocks,
    modecosmo,
    tag_params,
    subdir_prefix='LH',  # For LH mocks, the subdirectory prefix is 'LH_'
    overwrite=False,
):
    """Advect noise fields to redshift space using RSD."""

    fn_params = f'{dir_mocks}/params_{modecosmo}{tag_params}.txt'
    fn_params_fixed = f'{dir_mocks}/params_fixed{tag_params}.txt'
    
    param_dict_fixed = pd.read_csv(fn_params_fixed).loc[0].to_dict()
    print(f"Loaded in params from {fn_params_fixed}")
        
    if modecosmo == 'fixed':
        param_dict = param_dict_fixed
    else:
        params_df = pd.read_csv(fn_params)
        print(f"Loaded in params from {fn_params}")
        param_dict = params_df.loc[idx_mock].to_dict()
        param_dict.update(param_dict_fixed)
        
    print("param_dict:", param_dict, flush=True)  
    expfactor = 1.0
    cosmo = utils_model.get_cosmo(param_dict, a_scale=expfactor, sim_name='quijote')  
    dir_LH = f'{dir_mocks}/{subdir_prefix}{idx_mock}'
    fn_vel_kcut = f'{dir_LH}/pred_vel_kcut.npy'

    velocities = fv2bro(
        np.load(fn_vel_kcut)
    ).copy(order='C')
    velocities/=64 # Compensate for the normalization difference between FFT on 512^3 and 128^3 grids

    # Construct regular grid positions
    box_size = 1000.0
    n_grid = 128

    print("Generating grid", flush=True)
    positions = bacco.visualization.uniform_grid(npix=n_grid, L=box_size, ndim=3, bounds=False)
    positions=positions.reshape(-1, 3)
    print(f"Constructed regular grid positions with shape: {positions.shape}")

    # Advect positions to redshift space

    positions_zspace = bacco.statistics.apply_rsd_to_positions(
        positions.copy(),
        velocities,
        cosmo,
        box_size,
        zspace_axis=2
    )
    # print(velocities[:5])  # Print first 5 velocity vectors for verification
    # print(positions[:5])  # Print first 5 positions for verification    
    # print(positions_zspace[:5])  # Print first 5 redshift-space positions for verification
    #print(np.max(positions_zspace[:, 0]-positions[:, 0]))  # Print min and max of redshift-space positions for verification
    
    # Advect noise field

    fn_in = Path(dir_noise) / f'noise_field_n{idx_mock}.npy'
    fn_out = Path(dir_noise_zspace) / f'noise_field_n{idx_mock}.npy'

    if fn_out.exists() and not overwrite:
        print(f"File {fn_out} already exists. Skipping.")
        return

    print(f"Advecting noise field for mock {idx_mock}.")

    noise = np.load(fn_in)
    print(f"Loaded noise field from {fn_in} with shape: {noise.shape}")
    # Deposit noise values at their redshift-space positions.
    noise_zspace = bacco.statistics.compute_mesh(ngrid=n_grid, box=box_size, 
                                                 pos=positions_zspace, mass=noise.flatten(), 
                                                 deposit_method='cic', interlacing=False)
    noise_zspace = np.squeeze(noise_zspace)
    print(f"Advected noise field to redshift space with shape: {noise_zspace.shape}")
    print(f"Saving noise field to {fn_out}")
    np.save(fn_out, noise_zspace)

    print(f"Finished advecting noise fields for mock {idx_mock}.")

if __name__ == "__main__":
    main()