use logistic_regression::{
    accuracy, f1, load_breast_cancer, precision, recall, standardize, train_test_split,
    LogisticRegression,
};
use std::path::PathBuf;

fn main() -> Result<(), String> {
    let mut p = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    p.push("data");
    p.push("breast_cancer.csv");
    let (x, y) = load_breast_cancer(&p)?;
    let pos = y.iter().filter(|&&v| v == 1.0).count();
    println!("Loaded {} rows, {} features. Class balance: {} positive / {} negative",
        x.len(), x[0].len(), pos, y.len() - pos);

    let (x_tr, x_te, y_tr, y_te) = train_test_split(&x, &y, 0.2, 42);
    let (x_tr_s, x_te_s, _, _) = standardize(&x_tr, &x_te);

    for &alpha in &[0.0_f64, 0.01, 0.1] {
        let mut m = LogisticRegression::new(alpha, 0.5, 200, 32, true);
        m.fit(&x_tr_s, &y_tr)?;
        let yhat = m.predict(&x_te_s, 0.5);
        let y_te_i32: Vec<i32> = y_te.iter().map(|&v| v as i32).collect();
        println!(
            "alpha={:>4}: test acc = {:.4}  precision = {:.4}  recall = {:.4}  F1 = {:.4}  final loss = {:.4}",
            alpha,
            accuracy(&y_te_i32, &yhat),
            precision(&y_te_i32, &yhat),
            recall(&y_te_i32, &yhat),
            f1(&y_te_i32, &yhat),
            m.losses.last().copied().unwrap_or(0.0),
        );
    }
    Ok(())
}
