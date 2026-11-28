set -e
cd /content/nap-lm
echo "=== rung-1 tests"; python tests/test_identity.py 2>&1 | grep -v "Loading weights"; python tests/test_rung1.py 2>&1 | grep -v "Loading weights" | tail -3
for lr in 1e-2 3e-2 1e-1; do
  echo "=== train nap lr $lr"
  python experiments/rung2_train.py --arm nap --seed 0 --lr $lr --tokens 100000 --n-windows 8 --accum 4 --save-every 4 \
      --out results/rung2/train/lrcheck_nap_lr$lr 2>&1 | grep -v "Loading weights"
  echo "=== eval nap lr $lr"
  python experiments/rung2_eval.py prose --split dev --n-windows 8 --arms base,nap_gates \
      --nap results/rung2/train/lrcheck_nap_lr$lr/gates.pt --tag _lrcheck_lr$lr 2>&1 | grep -v "Loading weights"
done
