# HPC: Lawrencium (LBNL) via ssh

HPC resources on Lawrencium are available for heavy four-mode solves (large N2/N3/N4/nkeep,
hardness sweeps beyond regime d, cutoff ladders). Docs: https://scienceit-docs.lbl.gov

## Access (agent-compatible: SSH certificates)
- Login: `lrc-login.lbl.gov`, user `taersevim`. Normal auth is PIN+OTP, which the agent cannot enter.
- ControlMaster multiplexing does NOT work: the server refuses mux sessions with
  "Session open refused by peer".
- Supported passwordless method: a short-lived SSH certificate, valid 12 h. The user runs it
  locally, on the Mac:

  ```
  git clone https://github.com/lbnl-science-it/lrc-scripts.git
  cd lrc-scripts && ./request_cert.sh -p lrc      # asks for PIN+OTP once
  ```

  This writes `~/.ssh/ssh_certs/lrc_cert`. Add to `~/.ssh/config`:

  ```
  Host lrc-login
      HostName lrc-login.lbl.gov
      User taersevim
      IdentityFile ~/.ssh/ssh_certs/lrc_cert
      IdentitiesOnly yes
  Host lrc-xfer
      HostName lrc-xfer.lbl.gov
      User taersevim
      IdentityFile ~/.ssh/ssh_certs/lrc_cert
      IdentitiesOnly yes
  ```

  Check with `ssh -o BatchMode=yes lrc-login hostname`. When the cert expires, re-run `request_cert.sh`.
- Bulk transfer goes through the data-transfer node `lrc-xfer.lbl.gov`, not the login node.

## Accounts / partitions / QoS
- Find the accounts with `sacctmgr show association -p user=$USER`. Prefixes:
  - `pc_*`: PCA, free up to 500K SU/yr
  - `lr_*`: condo
  - `ac_*`: recharge

| partition | node | sharing | SU/core-h | QoS |
|---|---|---|---|---|
| lr4 | 24c / 64 GB | exclusive | free | lr_normal |
| lr6 | 32–40c / 96–192 GB | exclusive (whole node billed) | 0.75 | lr_normal |
| lr7 | 56c / 256–512 GB | shared | 1.0 | lr_normal |
| lr8 | 128c / 768 GB | shared | — | lr8_normal |
| lr_bigmem | 1.5 TB | — | 1.5 | lr_normal |

- QoS:
  - `lr_normal`: max 3 days.
  - `lr_debug`: 3 h, ≤4 nodes, for quick tests.
  - `lr_lowprio`: not for pc_ accounts.
- Peak memory after a job: `sacct -j <id> --format=JobID,MaxRSS,Elapsed`.

## Storage / software
- Home `/global/home/users/$USER` has a 30 GB quota. Use `$SCRATCH=/global/scratch/users/$USER`
  for code, envs and outputs (no backup; purged after 1 year without access).
- Python: `module load miniforge3/25.9.1`, conda-forge channel only (there is no anaconda module).
  Create the env once, inside a job or on an interactive node:
  `conda env create -p $SCRATCH/envs/gkp_qchard -f environment-portable.yml`.

- Env status (2026-11-30): `/global/scratch/users/taersevim/envs/gkp_qchard` is built from
  environment-portable.yml (numpy 2.2.6, scipy 1.13.1, qutip 5.2.2, scqubits 4.3.1) and verified:
  test job 28300732 reproduced the local fast p0 result exactly.
  - The first build ran past the 1 h lr_debug limit.
  - The final pip call finished installing and then sat idle on a socket, so I cancelled it.
  - Use the python binary by its full path (`$ENV/bin/python`) in jobs; no activate needed.
  - The first import takes ~40 s (cold pyc cache).

## Workflow
1. `rsync -az --exclude Figures --exclude .git --exclude fitting ./ lrc-xfer:/global/scratch/users/taersevim/2q_gridium/`
2. Create the env (above).
3. Submit the array job with `sbatch --account=<acct> ... Simulations/StateTracking/hpc/grid_quality_array.sbatch`.
4. `rsync -az lrc-xfer:/global/scratch/users/taersevim/2q_gridium/Figures/StateTracking/grid_quality/ Figures/StateTracking/grid_quality/`
   then run `python -m Simulations.StateTracking.grid_quality collect` locally.

## LBNL usage rules (must follow)
- **Filesystem:**
  - Never run a recursive traversal on `/`, `/global`, `/global/home/`, `/global/software`,
    `/global/scratch`, or any other shared directory.
  - Only use filesystem tools inside my own subdirectories
    (`/global/home/users/$USER/<dir>`, `/global/scratch/users/$USER/<dir>`).
  - Always bound traversals (`-maxdepth`, exact subpaths, no huge globs).
- **Software:** search with `module av` / `module spider`.
- **Quota:** home is 30 GB. Envs and large outputs go in scratch.
- **Compute:**
  - Never compute on login nodes.
  - Guard scripts with `[ -n "$SLURM_JOB_ID" ] || exit 1`.
- **Slurm:** at most 100 jobs per user (pending + running); array tasks count.
- **Docs:** https://scienceit-docs.lbl.gov (skills: https://github.com/lbnl-science-it/scienceit-docs/tree/main/skills).
