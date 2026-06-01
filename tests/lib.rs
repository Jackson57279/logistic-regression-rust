use logistic_regression::{
    accuracy, confusion_matrix, f1, log_sigmoid, precision, recall, sigmoid, standardize,
    train_test_split, LogisticRegression,
};

fn approx(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() < eps, "expected {} ~= {} (eps={})", a, b, eps);
}

#[test]
fn sigmoid_zero_is_half() { approx(sigmoid(0.0), 0.5, 1e-12); }
#[test]
fn sigmoid_symmetry() {
    for x in [-3.5, -1.0, 0.5, 10.0, -20.0] {
        approx(sigmoid(-x), 1.0 - sigmoid(x), 1e-12);
    }
}
#[test]
fn sigmoid_extremes() {
    approx(sigmoid(50.0), 1.0, 1e-12);
    approx(sigmoid(-50.0), 0.0, 1e-12);
}
#[test]
fn log_sigmoid_stable() {
    let v = log_sigmoid(-1000.0);
    assert!(v.is_finite());
    assert!(v < -500.0);
}

#[test]
fn confusion_counts() {
    let (tp, fp, fn_, tn) = confusion_matrix(&[1, 1, 0, 0], &[1, 0, 0, 1]);
    assert_eq!((tp, fp, fn_, tn), (1, 1, 1, 1));
}
#[test]
fn metrics_perfect() {
    let y = vec![0, 1, 0, 1, 1];
    approx(accuracy(&y, &y), 1.0, 1e-12);
    approx(precision(&y, &y), 1.0, 1e-12);
    approx(recall(&y, &y), 1.0, 1e-12);
    approx(f1(&y, &y), 1.0, 1e-12);
}

#[test]
fn split_sizes() {
    let x: Vec<Vec<f64>> = (0..100).map(|i| vec![i as f64]).collect();
    let y: Vec<f64> = (0..100).map(|i| (i % 2) as f64).collect();
    let (_xtr, xte, _ytr, yte) = train_test_split(&x, &y, 0.3, 7);
    assert_eq!(xte.len(), 30);
    assert_eq!(yte.len(), 30);
}

#[test]
fn standardize_uses_train_stats() {
    let x_tr: Vec<Vec<f64>> = vec![vec![1.0, 10.0], vec![3.0, 30.0], vec![5.0, 50.0]];
    let x_te: Vec<Vec<f64>> = vec![vec![2.0, 20.0], vec![4.0, 40.0]];
    let (xt, _xe, mean, std) = standardize(&x_tr, &x_te);
    for j in 0..2 {
        let m: f64 = xt.iter().map(|r| r[j]).sum::<f64>() / 3.0;
        approx(m, 0.0, 1e-8);
    }
    assert!(std.iter().all(|&v| v > 0.0));
    assert!((mean[0] - 3.0).abs() < 1e-12);
    assert!((mean[1] - 30.0).abs() < 1e-12);
}

#[test]
fn fits_linearly_separable() {
    let x: Vec<Vec<f64>> = vec![
        vec![-2.0, 0.0], vec![-1.0, 0.5], vec![1.0, -0.5], vec![2.0, 0.0],
        vec![-1.5, 0.2], vec![1.5, -0.2],
    ];
    let y = vec![0.0, 0.0, 1.0, 1.0, 0.0, 1.0];
    let mut m = LogisticRegression::new(0.0, 0.1, 2000, 0, true);
    m.fit(&x, &y).unwrap();
    let yhat = m.predict(&x, 0.5);
    assert_eq!(yhat, vec![0, 0, 1, 1, 0, 1]);
}

#[test]
fn proba_monotonic() {
    let x: Vec<Vec<f64>> = (0..10).map(|i| vec![i as f64]).collect();
    let y: Vec<f64> = x.iter().map(|r| if r[0] >= 5.0 { 1.0 } else { 0.0 }).collect();
    let mut m = LogisticRegression::new(0.0, 0.5, 500, 0, true);
    m.fit(&x, &y).unwrap();
    let probs = m.predict_proba(&[vec![0.5], vec![3.0], vec![5.0], vec![9.0]]);
    assert!(probs[0] < probs[1]);
    assert!(probs[1] < probs[2]);
    assert!(probs[2] < probs[3]);
}

#[test]
fn loss_decreases() {
    let x: Vec<Vec<f64>> = (-5..=5).map(|i| vec![i as f64]).collect();
    let y: Vec<f64> = x.iter().map(|r| if r[0] >= 0.0 { 1.0 } else { 0.0 }).collect();
    let mut m = LogisticRegression::new(0.0, 0.5, 300, 0, true);
    m.fit(&x, &y).unwrap();
    assert!(m.losses[0] > *m.losses.last().unwrap());
}

#[test]
fn l2_shrinks() {
    let x: Vec<Vec<f64>> = (0..20).map(|i| vec![i as f64, 0.5 * i as f64 + 0.1]).collect();
    let y: Vec<f64> = x.iter().map(|r| if r[0] > 9.0 { 1.0 } else { 0.0 }).collect();
    let mut no_reg = LogisticRegression::new(0.0, 0.1, 500, 16, true);
    no_reg.fit(&x, &y).unwrap();
    let mut with_reg = LogisticRegression::new(1.0, 0.1, 500, 16, true);
    with_reg.fit(&x, &y).unwrap();
    let no_norm: f64 = no_reg.weights[1..].iter().map(|w| w * w).sum();
    let reg_norm: f64 = with_reg.weights[1..].iter().map(|w| w * w).sum();
    assert!(reg_norm < no_norm);
}

#[test]
fn no_intercept_separable() {
    // y = 1 iff x1 + x2 > 0
    let x: Vec<Vec<f64>> = vec![
        vec![-1.0, 0.0], vec![0.0, -1.0], vec![1.0, 0.0], vec![0.0, 1.0],
    ];
    let y = vec![0.0, 0.0, 1.0, 1.0];
    let mut m = LogisticRegression::new(0.0, 0.3, 500, 0, false);
    m.fit(&x, &y).unwrap();
    let yhat = m.predict(&x, 0.5);
    assert_eq!(yhat, vec![0, 0, 1, 1]);
}

#[test]
#[should_panic]
fn predict_before_fit_panics() {
    let m = LogisticRegression::default();
    m.predict(&[vec![0.0]], 0.5);
}
