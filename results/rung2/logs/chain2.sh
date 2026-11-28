cd /content/nap-lm
pack() { (cd /content && tar czf /content/stage_$1.tgz nap-lm/results/rung2 nap-lm/results/dev/rung2 logs 2>/dev/null); echo "=== packed stage $1"; }
F="grep --line-buffered -v Loading\|Warning\|Generating\|indexing"
echo "=== stage 1: tuned control, 1M tokens, lr 1e-3"
python experiments/rung2_train.py --arm control --seed 0 --lr 1e-3 --tokens 1000000 --n-windows 8 --accum 4 --save-every 10 \
    --out results/rung2/train/control_s0_lr1e-3 2>&1 | grep --line-buffered -v "Loading weights\|Generating"
pack 1
echo "=== stage 2: development evaluation of the tuned control"
python experiments/rung2_eval.py prose --split dev --n-windows 8 --arms base,control_gates \
    --control results/rung2/train/control_s0_lr1e-3/gates.pt --tag _control_lr1e-3 2>&1 | grep --line-buffered -v "Loading weights\|prose doc"
python experiments/rung2_eval.py recall --split dev --seed 1 --n 200 --arms base,control_gates \
    --control results/rung2/train/control_s0_lr1e-3/gates.pt --tag _control_lr1e-3 2>&1 | grep --line-buffered -v "Loading weights\|recall item\|Generating"
python experiments/rung2_eval.py curve --log results/rung2/train/control_s0_lr1e-3/log.json
pack 2
echo "=== stage 3: tests/test_gates.py (final code) and literal re-read of the trained gates"
python tests/test_gates.py > /content/logs/test_gates_final.log 2>&1; echo "test exit $?"
python /content/literal_trained.py results/dev/rung2/prose.jsonl nap_gates results/rung2/train/nap_s0/gates.pt \
    results/dev/rung2/prose_control_lr1e-3.jsonl control_gates results/rung2/train/control_s0_lr1e-3/gates.pt \
    2>&1 | grep --line-buffered -v "Loading weights\|Warning"
pack 3
echo "=== stage 4: control learning-rate check, re-run (files lost with the first VM)"
for lr in 1e-2 1e-3 1e-4; do
  python experiments/rung2_train.py --arm control --seed 0 --lr $lr --tokens 100000 --n-windows 8 --accum 4 --save-every 4 \
      --out results/rung2/train/lrcheck_control_lr$lr 2>&1 | grep --line-buffered -v "Loading weights"
  python experiments/rung2_eval.py prose --split dev --n-windows 8 --arms base,control_gates \
      --control results/rung2/train/lrcheck_control_lr$lr/gates.pt --tag _lrcheck_control_lr$lr 2>&1 \
      | grep --line-buffered -v "Loading weights\|prose doc\|^| 1\|^| 2\|^|---:\|^| layer"
done
pack 4
echo "=== all stages done"
