1000 held-out items, template A. base: log p -1.527, accuracy 73.7%

Change against base, nats (95% paired bootstrap). 'early' = asked-about fact in windows 0..4, 'late' = 5..7.

| config | every window: answer | 95% CI | margin | accuracy (pp) | early | late | one window (the fact's): answer | 95% CI |
|---|---:|---|---:|---:|---:|---:|---:|---|
| default | -0.1229 | [-0.151, -0.095] | -0.290 | -2.9 | -0.048 | -0.255 | +0.0770 | [+0.059, +0.096] |
| nap14-17 | +0.0896 | [+0.066, +0.113] | +0.076 | +1.1 | +0.078 | +0.110 | +0.1626 | [+0.141, +0.185] |
| nap15-18 | +0.0971 | [+0.075, +0.121] | +0.085 | +1.8 | +0.080 | +0.127 | +0.1513 | [+0.130, +0.174] |
| nap14-17_random | -0.0499 | [-0.076, -0.025] | -0.068 | -1.4 | -0.050 | -0.050 | -0.0125 | [-0.031, +0.006] |
| nap14-17_renorm | +0.0225 | [+0.004, +0.041] | +0.047 | +1.3 | +0.014 | +0.037 | +0.1322 | [+0.115, +0.150] |
| nap14-17_rescale | -0.0155 | [-0.019, -0.012] | -0.011 | -0.3 | -0.015 | -0.016 | +0.0215 | [+0.018, +0.024] |

nap14-17 minus nap14-17_random, every window: +0.1395 [+0.108, +0.172]
nap14-17 minus nap14-17_random, the fact's window: +0.1752 [+0.149, +0.203]
nap14-17 minus nap14-17_renorm, every window: +0.0670 [+0.041, +0.093]
nap14-17 minus nap14-17_renorm, the fact's window: +0.0304 [+0.010, +0.052]
nap14-17 minus nap14-17_rescale, every window: +0.1050 [+0.081, +0.130]
nap14-17 minus nap14-17_rescale, the fact's window: +0.1412 [+0.120, +0.163]
nap14-17 minus default, every window: +0.2125 [+0.181, +0.245]
nap14-17 minus default, the fact's window: +0.0857 [+0.066, +0.107]
nap15-18 minus nap14-17, every window: +0.0076 [-0.005, +0.020]
nap15-18 minus nap14-17, the fact's window: -0.0113 [-0.020, -0.003]

Accuracy among the 20 words, change against base in points (95% paired bootstrap):
  default: every window -2.9 [-4.4, -1.4]   the fact's window +1.6 [+0.4, +2.8]
  nap14-17: every window +1.1 [-0.4, +2.6]   the fact's window +4.1 [+2.8, +5.5]
  nap15-18: every window +1.8 [+0.4, +3.2]   the fact's window +4.4 [+3.0, +5.8]
  nap14-17_random: every window -1.4 [-3.0, +0.2]   the fact's window +0.5 [-0.8, +1.8]
  nap14-17_renorm: every window +1.3 [+0.0, +2.6]   the fact's window +3.3 [+2.0, +4.7]
  nap14-17_rescale: every window -0.3 [-0.8, +0.2]   the fact's window +0.5 [+0.0, +1.1]
