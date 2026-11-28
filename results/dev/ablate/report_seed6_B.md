400 development items, template B. base: log p -1.886, accuracy 48.8%

Change against base, nats (95% paired bootstrap). 'early' = asked-about fact in windows 0..4, 'late' = 5..7.

| config | every window: answer | 95% CI | margin | accuracy (pp) | early | late | one window (the fact's): answer | 95% CI |
|---|---:|---|---:|---:|---:|---:|---:|---|
| default | +0.0685 | [+0.025, +0.112] | -0.024 | +2.8 | +0.049 | +0.099 | +0.1039 | [+0.070, +0.139] |
| nap16-19 | +0.0114 | [-0.018, +0.041] | -0.004 | +2.5 | -0.017 | +0.057 | -0.0580 | [-0.083, -0.032] |
| nap16-19_K | +0.0109 | [-0.014, +0.036] | +0.010 | +1.8 | -0.015 | +0.051 | -0.1213 | [-0.146, -0.097] |
| nap14-17 | +0.0470 | [+0.011, +0.084] | +0.078 | +4.0 | -0.005 | +0.129 | +0.0218 | [-0.007, +0.051] |
| nap14-17_K | +0.0205 | [-0.009, +0.050] | +0.053 | +3.0 | -0.024 | +0.092 | -0.0486 | [-0.075, -0.022] |
| nap15-18 | +0.0532 | [+0.013, +0.093] | +0.060 | +3.2 | -0.023 | +0.174 | -0.0015 | [-0.031, +0.029] |
| nap14-17_random | -0.0297 | [-0.067, +0.007] | -0.034 | +2.2 | -0.049 | +0.000 | +0.0119 | [-0.016, +0.039] |
| nap14-17_renorm | -0.0101 | [-0.037, +0.016] | +0.002 | +0.5 | -0.009 | -0.012 | +0.0990 | [+0.077, +0.122] |
| nap14-17_rescale | -0.0250 | [-0.031, -0.019] | -0.016 | +0.5 | -0.023 | -0.029 | +0.0133 | [+0.008, +0.019] |

nap14-17 minus nap14-17_random, every window: +0.0767 [+0.024, +0.131]
nap14-17 minus nap14-17_random, the fact's window: +0.0100 [-0.032, +0.052]
nap14-17 minus nap14-17_renorm, every window: +0.0571 [+0.016, +0.099]
nap14-17 minus nap14-17_renorm, the fact's window: -0.0771 [-0.107, -0.047]
nap14-17 minus nap14-17_rescale, every window: +0.0720 [+0.034, +0.111]
nap14-17 minus nap14-17_rescale, the fact's window: +0.0085 [-0.021, +0.038]
nap14-17 minus nap16-19, every window: +0.0357 [+0.006, +0.065]
nap14-17 minus nap16-19, the fact's window: +0.0798 [+0.057, +0.103]
nap14-17 minus default, every window: -0.0215 [-0.063, +0.020]
nap14-17 minus default, the fact's window: -0.0820 [-0.117, -0.048]
nap14-17 minus nap14-17_K, every window: +0.0265 [+0.008, +0.045]
nap14-17 minus nap14-17_K, the fact's window: +0.0704 [+0.060, +0.081]
nap15-18 minus nap14-17, every window: +0.0062 [-0.017, +0.029]
nap15-18 minus nap14-17, the fact's window: -0.0234 [-0.039, -0.008]

Accuracy among the 20 words, change against base in points (95% paired bootstrap):
  default: every window +2.8 [+0.0, +5.5]   the fact's window +5.2 [+3.0, +7.8]
  nap16-19: every window +2.5 [+0.0, +5.0]   the fact's window -0.5 [-2.5, +1.5]
  nap16-19_K: every window +1.8 [-0.5, +4.0]   the fact's window -2.0 [-4.0, +0.0]
  nap14-17: every window +4.0 [+1.2, +6.8]   the fact's window +2.2 [+0.0, +4.8]
  nap14-17_K: every window +3.0 [+0.5, +5.8]   the fact's window +0.8 [-1.5, +3.0]
  nap15-18: every window +3.2 [+0.2, +6.2]   the fact's window +2.5 [+0.5, +4.8]
  nap14-17_random: every window +2.2 [-0.5, +5.0]   the fact's window +1.0 [-1.2, +3.2]
  nap14-17_renorm: every window +0.5 [-1.8, +2.8]   the fact's window +4.2 [+2.0, +6.5]
  nap14-17_rescale: every window +0.5 [-0.5, +1.5]   the fact's window +1.2 [+0.2, +2.5]
