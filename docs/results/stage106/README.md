# Stage10.6 Walker2d harm predictor (negative)

Held-out seed prediction: train a linear model on two Walker2d seeds and test
on the third.

Features: score std, top1-top2 margin, score uncertainty, Q gap, action std.  
Label: K=32 selected return minus K=4 selected return (negative = K32 harm).

## Results

| test seed | AUC | accuracy | policy vs baseline | always K4 | always K32 |
|---:|---:|---:|---:|---:|---:|
| 43 | 0.517 | 0.611 | +16.381 | +11.348 | +17.200 |
| 44 | 0.338 | 0.417 | -9.423 | -9.891 | -10.755 |
| 45 | 0.409 | 0.417 | -15.990 | -16.639 | -21.874 |

## Conclusion

The scalar features do not predict K32 harm (AUC 0.34-0.52), and the rule does
not consistently beat always-K4. This is a negative result and must be reported
honestly; do not claim a predictive diagnostic from these features.
