#!/bin/bash
# Slurm batch script for one LAMMPS run; submit.py sets the cwd to the run dir and exports LMP and DECK.
set -euo pipefail
: "${LMP:?LMP is required}" "${DECK:?DECK is required}"

module purge
module load aue/gcc/12.3.0 aue/openmpi/4.1.6-gcc-12.3.0

# Decks that read stock potential files (e.g. Cu_u3.eam) find them in the install's potentials directory.
export LAMMPS_POTENTIALS="${LAMMPS_POTENTIALS:-$(dirname "${LMP}")/../share/lammps/potentials}"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-1}"
export SRUN_CPUS_PER_TASK="${OMP_NUM_THREADS}"  # srun no longer inherits --cpus-per-task (Slurm >= 22.05)
omp_args=()
if [ "${OMP_NUM_THREADS}" -gt 1 ]; then
    omp_args=(-sf omp -pk omp "${OMP_NUM_THREADS}")
fi

{ env | grep '^SLURM_' | sort; module list 2>&1; } > run_metadata.txt

status=0
srun "${LMP}" ${omp_args[@]+"${omp_args[@]}"} -in "${DECK}" -log log.lammps || status=$?

# Reference per-job peak to check LDMS against (#53): each node's job cgroup, as "<host> <bytes>".
# The job cgroup is this step's cgroup path cut at job_<id>; cgroup v2 names the file memory.peak, v1 max_usage_in_bytes.
srun --ntasks-per-node=1 --cpus-per-task=1 bash -c '
    rel=$(awk -F: "/:memory:|^0::/ {print \$3; exit}" /proc/self/cgroup)
    job=${rel%%/job_${SLURM_JOB_ID}/*}/job_${SLURM_JOB_ID}
    for root in /sys/fs/cgroup/memory /sys/fs/cgroup; do
        for file in memory.peak memory.max_usage_in_bytes; do
            [ -r "${root}${job}/${file}" ] && { echo "$(hostname -s) $(cat "${root}${job}/${file}")"; exit; }
        done
    done
    echo "$(hostname -s) missing" ' > cgroup_peak.txt || true

exit "${status}"
