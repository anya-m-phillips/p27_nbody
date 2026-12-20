#!/bin/bash
#SBATCH --job-name=p27
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH -p test #conroy,itc_cluster,shared,sapphire
#SBATCH --output=/n/home02/amphillips/p27_nbody/logs/run.%j.out
#SBATCH --constraint="intel"

#--------------------------------------------------------------#
#  the pipeline up to the GMM tables:                          #
#    final_datasets.py -> pickles (holystore)                  #
#    gmm.py            -> data/gmm_tables/<case>.fits          #
#--------------------------------------------------------------#
# usage:  sbatch run.sh          (logs/ has to exist first: mkdir -p logs)
#    or:  bash run.sh            on an interactive compute node, NOT a login node.
# the #SBATCH lines above are ignored by bash. memory / time are rough guesses, not measured.

######################## options ########################
RUN_FINAL_DATASETS=false   # true: rebuild the pickles. false: fit whatever pickles are already there.
RUN_GMM=true              # true: refit the gmm.py tables.

### final_datasets.py: which pickles (any of: grid supplemental jarvis)
#   grid:         every orbit x rvir0 (hm); mock observations (catalog photometry + noise) for gd1 only
#   supplemental: simspect.supplemental_sims (gd1_2xbinaries, gd1_2xN_dense), noiseless products only
#   jarvis:       the real Jarvis+26 GD-1 table
DATASETS="grid supplemental jarvis"

### gmm.py: which cases (each one writes data/gmm_tables/<case>[_supplemental].fits)
GMM_NOISELESS=false        # noiseless_CoM (every grid orbit) + noiseless_binaries (grid gd1)
GMM_DESI=false             # desi_noise_CoM + desi_noise_binaries (grid gd1)
GMM_VIA=true             # via_noise_CoM + via_noise_binaries (grid gd1)
GMM_SUPPLEMENTAL=false     # noiseless_CoM_supplemental + noiseless_binaries_supplemental
GMM_JARVIS=false           # jarvis26 (the real data, same model)

MAKE_PLOTS=True           # gmm.py sanity plots, to $SANITY_PLOTS/<case>/
CONSTRAIN_WIDTHS=False    # KEEP SET TO FALSE; True: stage-2 SLSQP with the sigma-ratio constraint (case names get _constrained). 
#########################################################

if command -v module &> /dev/null; then   # same modules as the other slurm scripts (before set -u: module trips on unset vars)
    module purge
    module load python/3.12.5-fasrc01
    module load gsl/2.8-fasrc01 gcc/14.2.0-fasrc01
fi

set -euo pipefail   # stop at the first failure, so gmm.py never runs on half-rebuilt pickles

REPO=/n/home02/amphillips/p27_nbody
PY=$HOME/.conda/envs/petar_env/bin/python
PICKLES=/n/holystore01/LABS/itc_lab/Users/amphillips/p27_data_dicts       # final_datasets.py / gmm.py datapath
SANITY_PLOTS=/n/holystore01/LABS/itc_lab/Users/amphillips/p27_sanity_plots

cd "$REPO"
mkdir -p "$PICKLES"

[[ "$CONSTRAIN_WIDTHS" == "True" ]] && CSFX="_constrained" || CSFX=""

### one gmm.py case. args: noise (None/desi/via), include_binaries (True/False), supplemental (True/False), case dir
run_gmm () {
    local noise=$1 binaries=$2 supplemental=$3 case_dir=$4
    mkdir -p "$SANITY_PLOTS/$case_dir"
    echo "==== gmm.py: noise=$noise include_binaries=$binaries supplemental=$supplemental ($(date)) ===="
    "$PY" -u gmm.py --noise "$noise" --include-binaries "$binaries" --supplemental "$supplemental" \
        --constrain-widths "$CONSTRAIN_WIDTHS" --make-plots "$MAKE_PLOTS"
}

if [[ "$RUN_FINAL_DATASETS" == true ]]; then
    echo "==== final_datasets.py --which $DATASETS ($(date)) ===="
    "$PY" -u final_datasets.py --which $DATASETS
fi

if [[ "$RUN_GMM" == true ]]; then
    if [[ "$GMM_NOISELESS" == true ]]; then
        run_gmm None False False noiseless_CoM$CSFX
        run_gmm None True  False noiseless_binaries$CSFX
    fi
    if [[ "$GMM_DESI" == true ]]; then
        run_gmm desi False False desi_noise_CoM$CSFX
        run_gmm desi True  False desi_noise_binaries$CSFX
    fi
    if [[ "$GMM_VIA" == true ]]; then
        run_gmm via False False via_noise_CoM$CSFX
        run_gmm via True  False via_noise_binaries$CSFX
    fi
    if [[ "$GMM_SUPPLEMENTAL" == true ]]; then
        run_gmm None False True noiseless_CoM$CSFX
        run_gmm None True  True noiseless_binaries$CSFX
    fi
    if [[ "$GMM_JARVIS" == true ]]; then
        mkdir -p "$SANITY_PLOTS/jarvis26$CSFX"
        echo "==== gmm.py: jarvis26 ($(date)) ===="
        "$PY" -u gmm.py --jarvis-data True --noise None --include-binaries False \
            --constrain-widths "$CONSTRAIN_WIDTHS" --make-plots "$MAKE_PLOTS"
    fi
fi

echo "==== done ($(date)) ===="
