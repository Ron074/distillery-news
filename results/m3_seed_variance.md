# M3 - seed variance

The reported student (seed 42) retrained at the identical config with seeds 43, 44, 45: same 26,976 training rows, same 8,591-headline test split (2019 onward), same 3 epochs. Only the random state changes (weight initialisation of the heads, batch order, dropout). Standard deviation is across seeds (n - 1).

| head | metric | seed 42 | seed 43 | seed 44 | seed 45 | mean | sd | range |
|---|---|---|---|---|---|---|---|---|
| `category` | accuracy | 0.8611 | 0.8581 | 0.8529 | 0.8593 | **0.8578** | 0.0035 | 0.0083 |
| `category` | macro-F1 | 0.8292 | 0.8252 | 0.8195 | 0.8299 | **0.8260** | 0.0048 | 0.0104 |
| `materiality` | accuracy | 0.8716 | 0.8802 | 0.8672 | 0.8779 | **0.8742** | 0.0059 | 0.0130 |
| `materiality` | macro-F1 | 0.7173 | 0.7440 | 0.7167 | 0.7292 | **0.7268** | 0.0128 | 0.0273 |
| `direction` | accuracy | 0.8497 | 0.8550 | 0.8476 | 0.8502 | **0.8506** | 0.0031 | 0.0073 |
| `direction` | macro-F1 | 0.8174 | 0.8232 | 0.8158 | 0.8189 | **0.8188** | 0.0032 | 0.0074 |
| `high` tier | recall | 0.7915 | 0.7234 | 0.7617 | 0.7234 | **0.7500** | 0.0330 | 0.0681 |
| `high` tier | precision | 0.3286 | 0.4096 | 0.3358 | 0.3640 | **0.3595** | 0.0367 | 0.0810 |

Category accuracy across seeds: mean 0.858, sd 0.004. The reported 0.861 is seed 42's value, +0.9 sd from the mean. With only 4 seeds the sd itself is rough; read it as the scale of run-to-run variation, not a precise figure.
