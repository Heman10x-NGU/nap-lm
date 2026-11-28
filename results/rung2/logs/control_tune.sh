set -e
cd /content/nap-lm
while pgrep -f "bash /content/main.sh" > /dev/null; do sleep 30; done
echo "=== main chain finished; control learning-rate check"
for lr in 1e-2 1e-3 1e-4; do
  echo "=== train control lr $lr"
  python experiments/rung2_train.py --arm control --seed 0 --lr $lr --tokens 100000 --n-windows 8 --accum 4 --save-every 4 \
      --out results/rung2/train/lrcheck_control_lr$lr 2>&1 | grep --line-buffered -v "Loading weights"
  echo "=== eval control lr $lr"
  python experiments/rung2_eval.py prose --split dev --n-windows 8 --arms base,control_gates \
      --control results/rung2/train/lrcheck_control_lr$lr/gates.pt --tag _lrcheck_control_lr$lr 2>&1 \
      | grep --line-buffered -v "Loading weights\|prose doc"
done
# same rule as the nap arm: lowest mean development prose loss of the trained gates
LR=$(python -c "
import json
d = {lr: json.load(open(f'results/dev/rung2/summary_lrcheck_control_lr{lr}.json'))['prose']['loss']['control_gates'] for lr in ('1e-2', '1e-3', '1e-4')}
print(min(d, key=d.get))")
echo "=== chosen control lr $LR"
python experiments/rung2_train.py --arm control --seed 0 --lr $LR --tokens 1000000 --n-windows 8 --accum 4 --save-every 10 \
    --out results/rung2/train/control_s0_lr$LR 2>&1 | grep --line-buffered -v "Loading weights"
echo "=== eval prose, tuned control"
python experiments/rung2_eval.py prose --split dev --n-windows 8 --arms base,control_gates \
    --control results/rung2/train/control_s0_lr$LR/gates.pt --tag _control_lr$LR 2>&1 | grep --line-buffered -v "Loading weights\|prose doc"
echo "=== eval recall, tuned control"
python experiments/rung2_eval.py recall --split dev --seed 1 --n 200 --arms base,control_gates \
    --control results/rung2/train/control_s0_lr$LR/gates.pt --tag _control_lr$LR 2>&1 | grep --line-buffered -v "Loading weights\|recall item"
python experiments/rung2_eval.py curve --log results/rung2/train/control_s0_lr$LR/log.json
cd /content && tar czf /content/rung2_results_all.tgz nap-lm/results/rung2 nap-lm/results/dev/rung2 logs
echo "=== packed all"
