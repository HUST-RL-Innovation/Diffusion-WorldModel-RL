# Stage8.7 state-adaptive K

Ensemble disagreement > threshold -> K=4, else K=32; alpha=0.5.

- dev best threshold 0.003: mean -233.5, mean K 25.1
- final threshold 0.003: g10 -393.4 (mean K 21.1), g12 -419.9 (mean K 19.7)

Adaptive K beats fixed K=20 at similar mean calls, but not fixed K=4 on nominal.
