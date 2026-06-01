# Logistic Regression (Rust)

A from-scratch **binary logistic regression** trained with **mini-batch
gradient descent** and optional **L2 regularisation**. Pure Rust —
**no external crates**.

The `sigmoid` and `log_sigmoid` helpers are written to be numerically
stable for any input magnitude.

## The math

The model outputs the probability of the positive class:

```
p_hat = sigmoid(X w + b)            where sigmoid(z) = 1 / (1 + exp(-z))
```

We minimise the regularised binary cross-entropy (a.k.a. log loss):

```
J(w, b) = -(1/n) * sum( y log p + (1-y) log(1-p) ) + alpha * (w . w)
```

Gradients on a mini-batch of size `m`:

```
dJ/dw = (1/m) * X^T (p_hat - y) + 2 alpha w
dJ/db = (1/m) * sum(p_hat - y)
```

The loss uses numerically stable log-sigmoid identities so gradients
are well defined for any z.

## Project layout

| File | Purpose |
|---|---|
| `Cargo.toml` | Crate manifest |
| `src/lib.rs` | `LogisticRegression`, metrics, data loader |
| `src/bin/demo.rs` | Trains on Breast Cancer and reports metrics |
| `tests/lib.rs` | 14 unit tests |
| `data/breast_cancer.csv` | 569 x 30 dataset (malignant=0, benign=1) |

## Quick start

```bash
cd logistic-regression/rust
cargo run --release --bin demo
```

Expected output:

```
Loaded 569 rows, 30 features. Class balance: 357 positive / 212 negative
alpha=   0: test acc = 0.9737  precision = 0.9844  recall = 0.9692  F1 = 0.9767  final loss = 0.0332
alpha=0.01: test acc = 0.9737  precision = 0.9844  recall = 0.9692  F1 = 0.9767  final loss = 0.0398
alpha= 0.1: test acc = 0.9912  precision = 0.9848  recall = 1.0000  F1 = 0.9924  final loss = 0.0630
```

## Run the tests

```bash
cargo test --release
```

The suite covers: sigmoid / log-sigmoid numerical stability, the
linearly-separable sanity case, monotonic probabilities, loss decrease,
L2 shrinking, no-intercept mode, threshold behaviour, and all metrics.

## Use it as a library

```rust
use logistic_regression::{LogisticRegression, standardize, train_test_split, accuracy};

let (x_tr, x_te, y_tr, y_te) = train_test_split(&x, &y, 0.2, 42);
let (x_tr_s, x_te_s, _, _) = standardize(&x_tr, &x_te);
let mut m = LogisticRegression::new(0.01, 0.5, 200, 32, true);
m.fit(&x_tr_s, &y_tr).unwrap();
let y_pred = m.predict(&x_te_s, 0.5);
println!("acc = {:.4}", accuracy(&y_te_i32, &y_pred));
```

## Notes

- The `losses` field records the per-epoch mean loss for convergence
  monitoring.
- The deterministic xorshift-based shuffle in `fit` keeps training
  reproducible.
- The deterministic Fisher–Yates split in `train_test_split` is seeded,
  so results are reproducible across runs but do **not** match Python's
  `random.Random` byte-for-byte.
