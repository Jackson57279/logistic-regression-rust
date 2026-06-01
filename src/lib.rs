//! From-scratch binary logistic regression with mini-batch GD and optional L2.
//! No external crates. See README.md for the full derivation.

use std::fs::File;
use std::io::{BufRead, BufReader};
use std::path::Path;

pub fn sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        let ez = (-z).exp();
        1.0 / (1.0 + ez)
    } else {
        let ez = z.exp();
        ez / (1.0 + ez)
    }
}

pub fn log_sigmoid(z: f64) -> f64 {
    if z >= 0.0 {
        -(1.0 + (-z).exp()).ln()
    } else {
        z - (1.0 + z.exp()).ln()
    }
}

/// Binary logistic regression with mini-batch gradient descent.
#[derive(Debug, Clone)]
pub struct LogisticRegression {
    pub alpha: f64,
    pub lr: f64,
    pub epochs: usize,
    pub batch_size: usize,
    pub fit_intercept: bool,
    pub weights: Vec<f64>,
    pub losses: Vec<f64>,
}

impl Default for LogisticRegression {
    fn default() -> Self {
        Self {
            alpha: 0.0,
            lr: 0.05,
            epochs: 200,
            batch_size: 32,
            fit_intercept: true,
            weights: Vec::new(),
            losses: Vec::new(),
        }
    }
}

impl LogisticRegression {
    pub fn new(alpha: f64, lr: f64, epochs: usize, batch_size: usize, fit_intercept: bool) -> Self {
        Self { alpha, lr, epochs, batch_size, fit_intercept, weights: Vec::new(), losses: Vec::new() }
    }

    pub fn fit(&mut self, x: &[Vec<f64>], y: &[f64]) -> Result<&mut Self, String> {
        let n = x.len();
        if n != y.len() { return Err(format!("x has {} rows, y has {}", n, y.len())); }
        if n == 0 { return Err("empty training data".into()); }
        let d_in = x[0].len();
        for row in x {
            if row.len() != d_in { return Err("inconsistent feature counts".into()); }
        }
        let z: Vec<Vec<f64>> = if self.fit_intercept {
            x.iter().map(|row| {
                let mut v = Vec::with_capacity(d_in + 1);
                v.push(1.0);
                v.extend_from_slice(row);
                v
            }).collect()
        } else {
            x.to_vec()
        };
        let d = z[0].len();
        self.weights = vec![0.0; d];
        self.losses.clear();
        let bs = if self.batch_size == 0 { n } else { self.batch_size };

        let mut rng_state: u64 = 0x9E3779B97F4A7C15;
        let mut order: Vec<usize> = (0..n).collect();
        for _epoch in 0..self.epochs {
            for i in (1..n).rev() {
                let mut sx = rng_state;
                sx ^= sx << 13; sx ^= sx >> 7; sx ^= sx << 17;
                rng_state = sx;
                let r = (sx as usize) % (i + 1);
                order.swap(i, r);
            }
            let mut epoch_loss = 0.0;
            let mut seen = 0usize;
            for chunk in order.chunks(bs) {
                let m = chunk.len();
                let mut grad = vec![0.0_f64; d];
                for &i in chunk {
                    let mut s = 0.0;
                    let zi = &z[i];
                    for j in 0..d { s += zi[j] * self.weights[j]; }
                    let p = sigmoid(s);
                    let diff = p - y[i];
                    for j in 0..d { grad[j] += diff * zi[j]; }
                    if y[i] == 1.0 { epoch_loss -= log_sigmoid(s); } else { epoch_loss -= log_sigmoid(-s); }
                    seen += 1;
                }
                for j in 0..d {
                    if self.fit_intercept && j == 0 { continue; }
                    grad[j] += 2.0 * self.alpha * self.weights[j];
                }
                for j in 0..d {
                    self.weights[j] -= self.lr * grad[j] / m as f64;
                }
            }
            self.losses.push(epoch_loss / seen as f64);
        }
        Ok(self)
    }

    pub fn scores(&self, x: &[Vec<f64>]) -> Vec<f64> {
        assert!(!self.weights.is_empty(), "model has not been fitted yet");
        let z: Vec<Vec<f64>> = if self.fit_intercept {
            x.iter().map(|row| {
                let mut v = Vec::with_capacity(self.weights.len());
                v.push(1.0);
                v.extend_from_slice(row);
                v
            }).collect()
        } else {
            x.to_vec()
        };
        z.iter().map(|zi| zi.iter().zip(self.weights.iter()).map(|(a, b)| a * b).sum()).collect()
    }

    pub fn predict_proba(&self, x: &[Vec<f64>]) -> Vec<f64> {
        self.scores(x).into_iter().map(sigmoid).collect()
    }

    pub fn predict(&self, x: &[Vec<f64>], threshold: f64) -> Vec<i32> {
        self.predict_proba(x).into_iter().map(|p| if p >= threshold { 1 } else { 0 }).collect()
    }
}

pub fn accuracy(y_true: &[i32], y_pred: &[i32]) -> f64 {
    let n = y_true.len() as f64;
    y_true.iter().zip(y_pred).filter(|(a, b)| a == b).count() as f64 / n
}

pub fn confusion_matrix(y_true: &[i32], y_pred: &[i32]) -> (usize, usize, usize, usize) {
    let (mut tp, mut fp, mut fn_, mut tn) = (0usize, 0usize, 0usize, 0usize);
    for (&t, &p) in y_true.iter().zip(y_pred.iter()) {
        match (t, p) {
            (1, 1) => tp += 1,
            (0, 1) => fp += 1,
            (1, 0) => fn_ += 1,
            (0, 0) => tn += 1,
            _ => {}
        }
    }
    (tp, fp, fn_, tn)
}

pub fn precision(y_true: &[i32], y_pred: &[i32]) -> f64 {
    let (tp, fp, _, _) = confusion_matrix(y_true, y_pred);
    if tp + fp == 0 { 0.0 } else { tp as f64 / (tp + fp) as f64 }
}
pub fn recall(y_true: &[i32], y_pred: &[i32]) -> f64 {
    let (tp, _, fn_, _) = confusion_matrix(y_true, y_pred);
    if tp + fn_ == 0 { 0.0 } else { tp as f64 / (tp + fn_) as f64 }
}
pub fn f1(y_true: &[i32], y_pred: &[i32]) -> f64 {
    let p = precision(y_true, y_pred);
    let r = recall(y_true, y_pred);
    if p + r == 0.0 { 0.0 } else { 2.0 * p * r / (p + r) }
}

pub fn load_breast_cancer<P: AsRef<Path>>(path: P) -> Result<(Vec<Vec<f64>>, Vec<f64>), String> {
    let f = File::open(path.as_ref()).map_err(|e| format!("open: {}", e))?;
    let rdr = BufReader::new(f);
    let mut x: Vec<Vec<f64>> = Vec::new();
    let mut y: Vec<f64> = Vec::new();
    for (lineno, line) in rdr.lines().enumerate() {
        let line = line.map_err(|e| format!("read line {}: {}", lineno, e))?;
        if lineno == 0 { continue; }
        let cells: Vec<&str> = line.split(',').collect();
        if cells.len() < 31 { continue; }
        let mut feats = Vec::with_capacity(30);
        let mut bad = false;
        for c in &cells[..30] {
            match c.trim().parse::<f64>() {
                Ok(v) => feats.push(v),
                Err(_) => { bad = true; break; }
            }
        }
        if bad { continue; }
        let target: f64 = match cells[30].trim().parse() {
            Ok(v) => v,
            Err(_) => continue,
        };
        x.push(feats);
        y.push(target);
    }
    Ok((x, y))
}

pub fn standardize(x_train: &[Vec<f64>], x_test: &[Vec<f64>])
    -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>)
{
    let n = x_train.len();
    let d = x_train[0].len();
    let mut mean = vec![0.0; d];
    for row in x_train { for (j, v) in row.iter().enumerate() { mean[j] += v; } }
    for v in mean.iter_mut() { *v /= n as f64; }
    let mut std = vec![0.0; d];
    for row in x_train { for (j, v) in row.iter().enumerate() {
        let diff = v - mean[j];
        std[j] += diff * diff;
    } }
    for v in std.iter_mut() { *v = if *v > 0.0 { (*v / n as f64).sqrt() } else { 1.0 }; }
    let norm = |row: &[f64]| -> Vec<f64> { (0..d).map(|j| (row[j] - mean[j]) / std[j]).collect() };
    let train = x_train.iter().map(|r| norm(r)).collect();
    let test = x_test.iter().map(|r| norm(r)).collect();
    (train, test, mean, std)
}

pub fn train_test_split(x: &[Vec<f64>], y: &[f64], test_size: f64, seed: u64)
    -> (Vec<Vec<f64>>, Vec<Vec<f64>>, Vec<f64>, Vec<f64>)
{
    assert_eq!(x.len(), y.len());
    let n = x.len();
    let mut idx: Vec<usize> = (0..n).collect();
    let mut state = seed.wrapping_add(1);
    for i in (1..n).rev() {
        state = state.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let r = ((state >> 33) as usize) % (i + 1);
        idx.swap(i, r);
    }
    let cut = ((n as f64) * (1.0 - test_size)).round() as usize;
    let (tr_idx, te_idx) = idx.split_at(cut);
    let tr_x = tr_idx.iter().map(|&i| x[i].clone()).collect();
    let te_x = te_idx.iter().map(|&i| x[i].clone()).collect();
    let tr_y = tr_idx.iter().map(|&i| y[i]).collect();
    let te_y = te_idx.iter().map(|&i| y[i]).collect();
    (tr_x, te_x, tr_y, te_y)
}
