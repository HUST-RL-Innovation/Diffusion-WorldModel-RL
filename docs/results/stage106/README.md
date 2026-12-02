# Stage10.6 Walker2d harm predictor (negative)

Held-out seed prediction: train a linear model on two Walker2d seeds and test
on the third.

Features: score std, top1-top2 margin, score uncertainty, Q gap, action std.  
Label: K=32 selected return minus K=4 selected return (negative = K32 harm).

## Results

| test seed | AUC | accuracy | policy vs baseline | always K4 | always K32 |
|---:|---:|---:|---:|---:|---:|
| 43 | 0.458 | 0.500 | +18.322 | +17.812 | +13.504 |
| 44 | 0.451 | 0.583 | -10.179 | -9.951 | -14.458 |
| 45 | 0.506 | 0.444 | -16.744 | -16.089 | -20.424 |

## Conclusion

The current scalar features do not predict K32 harm (AUC ~0.45-0.51). The
predictive-rule route is not supported yet. This is a negative result and must
be reported honestly; do not claim a predictive diagnostic from these features.
