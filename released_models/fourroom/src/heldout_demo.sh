source ${LAPA_RELEASED_ROOT:?set LAPA_RELEASED_ROOT}/env.sh
set -e
HO=$AIL/demo_heldout
cd $REPO/scripts/data
[ -f $HO/fourroom_heldout_demo.h5 ] || $PY -u collect_fourroom_distractors.py --config-name fourroom_tp35_d1_val dataset_name=fourroom_heldout_demo cache_dir=$HO seed=777 num_traj=100 num_transitions=null
cd $REPO/h_jepa
CUDA_VISIBLE_DEVICES=4 $PY -u $AIL/src/demo_pairs.py --h5 $HO/fourroom_heldout_demo.h5 --model-seeds 42 43 44 --n 10000 --per-episode 100 --out $AIL/demo/heldout_{seed}.npz
