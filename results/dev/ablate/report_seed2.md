400 development items. base: log p -1.516, accuracy 72.5%

Change against base, nats (95% paired bootstrap). 'early' = asked-about fact in windows 0..4, 'late' = 5..7.

| config | every window: answer | 95% CI | margin | accuracy (pp) | early | late | one window (the fact's): answer | 95% CI |
|---|---:|---|---:|---:|---:|---:|---:|---|
| default | -0.1616 | [-0.210, -0.115] | -0.377 | -2.5 | -0.060 | -0.323 | +0.0373 | [+0.003, +0.071] |
| K_only | -0.0142 | [-0.049, +0.019] | -0.089 | -0.5 | -0.013 | -0.016 | +0.0961 | [+0.063, +0.129] |
| indep_K | +0.0105 | [-0.025, +0.045] | -0.008 | +1.2 | -0.003 | +0.032 | +0.0961 | [+0.063, +0.129] |
| commit16-27 | -0.0235 | [-0.054, +0.006] | -0.042 | -0.2 | -0.033 | -0.008 | +0.0682 | [+0.040, +0.096] |
| nap16-19 | +0.0430 | [+0.011, +0.076] | -0.040 | +1.5 | +0.032 | +0.060 | +0.0730 | [+0.045, +0.102] |
| nap16-19_K | +0.0710 | [+0.040, +0.102] | -0.005 | +2.5 | +0.051 | +0.104 | +0.0430 | [+0.017, +0.070] |
| nap16-19_V | -0.0274 | [-0.038, -0.016] | -0.036 | +0.5 | -0.017 | -0.044 | +0.0312 | [+0.024, +0.039] |
| nap16-19_indep | +0.0556 | [+0.023, +0.089] | -0.022 | +1.8 | +0.040 | +0.081 | +0.0730 | [+0.045, +0.102] |
| nap14-17 | +0.0782 | [+0.043, +0.114] | +0.016 | +3.5 | +0.065 | +0.099 | +0.1716 | [+0.139, +0.204] |
| nap18-21 | -0.0217 | [-0.037, -0.006] | +0.005 | +1.5 | -0.031 | -0.007 | -0.0232 | [-0.037, -0.009] |
| K_commit16-27 | -0.0003 | [-0.028, +0.027] | -0.036 | +0.0 | -0.017 | +0.026 | +0.0694 | [+0.042, +0.097] |

nap14-17 minus nap16-19, every window: +0.0352 [+0.007, +0.063]
nap14-17 minus nap16-19, the fact's window: +0.0985 [+0.076, +0.122]
nap14-17 minus default, every window: +0.2398 [+0.189, +0.293]
nap14-17 minus default, the fact's window: +0.1343 [+0.098, +0.172]

Accuracy among the 20 words, change against base in points (95% paired bootstrap):
  default: every window -2.5 [-5.2, +0.2]   the fact's window +3.0 [+0.5, +5.8]
  K_only: every window -0.5 [-2.5, +1.5]   the fact's window +4.0 [+1.8, +6.5]
  indep_K: every window +1.2 [-0.8, +3.5]   the fact's window +4.0 [+1.8, +6.5]
  commit16-27: every window -0.2 [-2.0, +1.5]   the fact's window +3.2 [+1.0, +5.5]
  nap16-19: every window +1.5 [-0.8, +3.8]   the fact's window +3.5 [+1.2, +5.8]
  nap16-19_K: every window +2.5 [+0.2, +5.0]   the fact's window +1.8 [-0.5, +4.0]
  nap16-19_V: every window +0.5 [-0.5, +1.5]   the fact's window +1.5 [+0.5, +2.8]
  nap16-19_indep: every window +1.8 [-0.5, +4.0]   the fact's window +3.5 [+1.2, +5.8]
  nap14-17: every window +3.5 [+1.2, +6.0]   the fact's window +7.0 [+4.2, +10.0]
  nap18-21: every window +1.5 [+0.0, +3.0]   the fact's window +0.2 [-1.2, +2.0]
  K_commit16-27: every window +0.0 [-1.8, +1.8]   the fact's window +3.0 [+1.0, +5.2]
