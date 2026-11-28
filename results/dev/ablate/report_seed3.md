400 development items. base: log p -1.554, accuracy 73.8%

Change against base, nats (95% paired bootstrap). 'early' = asked-about fact in windows 0..4, 'late' = 5..7.

| config | every window: answer | 95% CI | margin | accuracy (pp) | early | late | one window (the fact's): answer | 95% CI |
|---|---:|---|---:|---:|---:|---:|---:|---|
| default | -0.0867 | [-0.131, -0.044] | -0.209 | -4.2 | +0.005 | -0.268 | +0.0776 | [+0.046, +0.110] |
| nap16-19 | +0.0666 | [+0.034, +0.100] | +0.023 | +3.0 | +0.060 | +0.079 | +0.0731 | [+0.041, +0.107] |
| nap16-19_K | +0.0963 | [+0.065, +0.129] | +0.065 | +3.0 | +0.091 | +0.107 | +0.0493 | [+0.019, +0.081] |
| nap14-17 | +0.1235 | [+0.087, +0.161] | +0.124 | +3.5 | +0.116 | +0.138 | +0.2001 | [+0.164, +0.237] |
| nap14-17_K | +0.1070 | [+0.076, +0.140] | +0.078 | +3.2 | +0.112 | +0.097 | +0.1639 | [+0.133, +0.197] |
| nap14-17_V | +0.0109 | [-0.005, +0.027] | +0.045 | +1.2 | +0.000 | +0.033 | +0.0238 | [+0.014, +0.034] |
| nap13-16 | -0.0068 | [-0.045, +0.032] | -0.040 | +0.5 | +0.056 | -0.131 | +0.1404 | [+0.104, +0.178] |
| nap15-18 | +0.1370 | [+0.101, +0.175] | +0.135 | +4.0 | +0.116 | +0.178 | +0.1870 | [+0.150, +0.227] |
| nap14-17_random | -0.0718 | [-0.110, -0.034] | -0.133 | -3.5 | -0.072 | -0.072 | -0.0097 | [-0.038, +0.019] |
| nap14-17_renorm | +0.0202 | [-0.008, +0.048] | +0.055 | +2.0 | +0.019 | +0.023 | +0.1016 | [+0.074, +0.130] |
| nap14-17_rescale | -0.0170 | [-0.022, -0.012] | -0.012 | -0.2 | -0.017 | -0.017 | +0.0179 | [+0.014, +0.022] |

nap14-17 minus nap14-17_random, every window: +0.1954 [+0.141, +0.252]
nap14-17 minus nap14-17_random, the fact's window: +0.2098 [+0.167, +0.253]
nap14-17 minus nap14-17_renorm, every window: +0.1033 [+0.061, +0.148]
nap14-17 minus nap14-17_renorm, the fact's window: +0.0985 [+0.058, +0.140]
nap14-17 minus nap14-17_rescale, every window: +0.1406 [+0.103, +0.179]
nap14-17 minus nap14-17_rescale, the fact's window: +0.1822 [+0.147, +0.219]
nap14-17 minus nap16-19, every window: +0.0569 [+0.030, +0.084]
nap14-17 minus nap16-19, the fact's window: +0.1271 [+0.103, +0.153]
nap14-17 minus default, every window: +0.2102 [+0.165, +0.258]
nap14-17 minus default, the fact's window: +0.1225 [+0.090, +0.157]

Accuracy among the 20 words, change against base in points (95% paired bootstrap):
  default: every window -4.2 [-7.5, -1.2]   the fact's window +1.2 [-1.0, +3.8]
  nap16-19: every window +3.0 [+0.8, +5.5]   the fact's window +2.5 [+0.2, +4.8]
  nap16-19_K: every window +3.0 [+0.5, +5.5]   the fact's window +1.2 [-0.8, +3.5]
  nap14-17: every window +3.5 [+1.0, +6.0]   the fact's window +6.2 [+4.0, +8.8]
  nap14-17_K: every window +3.2 [+0.8, +5.8]   the fact's window +4.8 [+2.5, +7.2]
  nap14-17_V: every window +1.2 [-0.8, +3.2]   the fact's window +0.8 [-0.5, +2.0]
  nap13-16: every window +0.5 [-2.5, +3.5]   the fact's window +4.2 [+2.0, +6.8]
  nap15-18: every window +4.0 [+1.5, +6.8]   the fact's window +7.0 [+4.5, +9.8]
  nap14-17_random: every window -3.5 [-6.2, -0.8]   the fact's window -2.8 [-5.5, -0.2]
  nap14-17_renorm: every window +2.0 [-0.5, +4.5]   the fact's window +4.0 [+1.8, +6.5]
  nap14-17_rescale: every window -0.2 [-1.2, +0.5]   the fact's window +1.0 [+0.2, +2.0]
