# What does an explanation cost?

**Question:** How does sampled Shapley error fall as you spend more model calls?

## Result

![result](figure.png)

| orders | model_rows | mean_abs_error |
|---|---|---|
| 5 | 55 | 1.2396 |
| 20 | 220 | 0.7615 |
| 80 | 880 | 0.3197 |
| 200 | 2200 | 0.2257 |

Error falls from 1.24 to 0.23 as sampling goes from 5 to 200 orders, at forty times the model calls.

## Run it

```bash
pip install -r requirements.txt
python -m unittest -v
python experiment.py
```

`notebook.ipynb` is the same thing as a self-contained Kaggle notebook. No downloads needed.

## Keep in mind

One row and one model. Timing is left out because it depends on the machine.

This is a small teaching study. The numbers describe this setup only, and an explanation of a
model is not evidence that a feature causes anything.
