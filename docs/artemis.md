# Sussex Artemis deployment

This project's dedicated directory is `/mnt/lustre/users/engdes/jw840/vla-data-lab`. Its `.venv`, model cache, datasets and outputs are inside that directory. No existing Conda environment or shell startup file is edited. The Python 3.11 executable used to create the isolated virtual environment is `$HOME/.conda/envs/dl124/bin/python`.

Connect from Ubuntu/WSL with your usual command:

```bash
ssh -i ~/.ssh/id_rsa jw840@ood.artemis.hrc.sussex.ac.uk
cd /mnt/lustre/users/engdes/jw840/vla-data-lab
source scripts/environment.sh
```

The optional shared SSH session used during setup is:

```bash
ssh -i ~/.ssh/id_rsa -M -S ~/.ssh/vla-artemis.sock \
  -o ControlPersist=30m jw840@ood.artemis.hrc.sussex.ac.uk
```

Only authenticate in your terminal. This socket grants authenticated access to your existing session; close it when you no longer need shared access:

```bash
ssh -S ~/.ssh/vla-artemis.sock -O exit jw840@ood.artemis.hrc.sussex.ac.uk
```

## Job monitoring

```bash
squeue -u jw840
tail -f logs/smoke-JOBID.log
sacct -j JOBID --format=JobID,State,Elapsed,MaxRSS,ExitCode
```

The submitted scripts specify `gpu:A40:1`, one node, one task, and a bounded wall time. Set the account flag on `sbatch` if Artemis requires an account on a different project. The first smoke request is 30 minutes; full training requests 12 hours per array task and saves every 1,000 steps.

Lustre is working storage, not a substitute for a backup. Keep your final checkpoint, manifests, software freeze, results and selected videos with the portfolio archive according to your institution's storage policy.

The login shell currently prints errors for old `sge` and `easybuild/software` module entries. These were present before this project and are unrelated to the isolated environment; they have been left untouched.
