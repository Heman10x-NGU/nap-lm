set -e
cd /content/nap-lm
LR=$1
for arm in nap control; do
  echo "=== train $arm lr $LR"
  python experiments/rung2_train.py --arm $arm --seed 0 --lr $LR --tokens 1000000 --n-windows 8 --accum 4 \
      --save-every 10 --out results/rung2/train/${arm}_s0 2>&1 | grep -v "Loading weights"
done
echo "=== eval prose"
python experiments/rung2_eval.py prose --split dev --n-windows 8 --nap results/rung2/train/nap_s0/gates.pt \
    --control results/rung2/train/control_s0/gates.pt 2>&1 | grep -v "Loading weights"
echo "=== eval recall"
python experiments/rung2_eval.py recall --split dev --seed 1 --n 200 --nap results/rung2/train/nap_s0/gates.pt \
    --control results/rung2/train/control_s0/gates.pt 2>&1 | grep -v "Loading weights"
echo "=== curves"
python experiments/rung2_eval.py curve --log results/rung2/train/nap_s0/log.json results/rung2/train/control_s0/log.json
cd /content && tar czf /content/rung2_results.tgz nap-lm/results/rung2 nap-lm/results/dev/rung2
echo "=== packed"
