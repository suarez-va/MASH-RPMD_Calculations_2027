"""
Tully 1 (single avoided crossing) quantum-jump placement (QJP-Scan), classical (1 bead) MASH, Wigner-Init.
Every QJP-Scan/jump_*/ directory holds this same config except for `jump_index` (the production step
indices k at which the mapping variables jump, t = k*delt); jump_<n> has n jumps.  This one: 2 jumps,
at t = 2500 and 3000 a.u., bracketing the free-particle arrival at the crossing (|nucR_init| mass / P
= 2667 a.u. for P = 7.5).  The centroid is Wigner-sampled around (nucR_init, nucP_init), as
Momentum-Scan/Wigner-Init/MASH-Classical.  `nucP_init_scan` is a one-point list: the point lands in
nucP_7.5/shards/ (see ../../transmission_scan.py); more momenta can be added to the list later.

    python -m workflow.runner --config config.py                             # Local
    python -m workflow.slurm  --config config.py && sbatch submit_grid.sh    # HPC
    python ../../scan_transmission.py --ncores 10                            # analysis (C(t), M(t) + jump lines)
"""

CONFIG = {
    # ----------------------------------------------------------------- orchestration (workflow)
    'n_traj'      : 1000000,                    # local smoke test; ~1000000 on the HPC
    'base_seed'   : None,                       # int -> reproducible; None -> fresh OS entropy each trajectory
    'ncores'      : 10,                         # local cores for `python -m workflow.runner`
    'shard_size'  : 100,                        # trajectories per shards/shard_<s>.hdf (None -> one dir per trajectory)
    'shard_dir'   : 'shards',
    'system_file' : '../../transmission_scan.py',
    'grid_dir'    : 'traj_grid',

    'slurm': {
        'max_tasks'     : 250,
        'job_name'      : 'QJP',
        'time'          : '39:00:00',
        'cpus_per_task' : 10,
        'max_concurrent': None,
        'partition'     : None,
        'account'       : 'gts-jkretchmer3-chemx',
        'mem_per_cpu'   : '8GB',
        'python'        : 'python',
        'extra_directives': [],
        'extra_commands': [
            'eval "$(/storage/home/hcoda1/8/vsuarez6/r-jkretchmer3-0/MiniConda/bin/conda shell.bash hook)"',
            'conda activate map-rpmd'],
    },

    # ------------------------------------------------------------------ dynamics
    'nbds'              : 1,                     # number of ring-polymer beads
    'jump_index'        : [2900, 2950, 3000],          # THE ONLY LINE THAT CHANGES BETWEEN jump_*/ (step k -> t = k*delt)
    'jump_gap'          : None,                  # Egap trigger off (needs jump_index = [] anyway)
    'full_jump'         : True,

    # ----------------------------------------------------------------- Tully single avoided crossing (a.u.)
    # V11 = A*tanh(B*R),  V22 = -V11,  V12 = V21 = C*exp(-D*R^2)
    'nnuc'              : 1,
    'nstates'           : 2,
    'mass'              : [2000.0],              # mass
    'beta'              : 1.0,                   # inverse temperature (ring-polymer springs only)
    'A'                 : 0.01,
    'B'                 : 1.6,
    'C'                 : 0.005,
    'D'                 : 1.0,

    # ------------------------------------------------------------------ initial state
    'centroid_init'     : 'wigner',              # centroid ~ Wigner of the Gaussian wavepacket
    'sigma_init'        : 1.0,                   # wavepacket width (= DVR-Libra sigma): R ~ N(nucR_init, sigma), P ~ N(nucP_init, 1/(2 sigma))
    'nucR_init'         : -10.0,                 # start left of the crossing at R = 0
    'nucP_init_scan'    : [7.5],                 # single point
    'run_time_factor'   : 2.0,                  # as Momentum-Scan batch 2: 26667 steps at P = 7.5 (> last jump)

    # ------------------------------------------------------------------ integrator
    'delt'              : 1.0,
    'intype'            : 'spin_magnus_adaptive',
    'Nprint'            : 5,
}
