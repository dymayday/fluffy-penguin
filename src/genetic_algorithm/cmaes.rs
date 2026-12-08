//! CMA-ES (Hansen 2016, "The CMA Evolution Strategy: A Tutorial"), as an ask/tell optimiser over
//! `f64` vectors. Lower values are better.

use nalgebra::{DMatrix, DVector};
use rand_distr::StandardNormal;
use rand::{Rng, RngExt};
use std::cmp::Ordering;
use std::collections::VecDeque;
use std::ops::Range;

/// Longest history the Stagnation rule looks at.
const MAX_HISTORY: usize = 20_000;

/// Consecutive falls of the smoothed step size σ̄ after which a rise makes a pruning attempt due
/// (Siebel, Bötel and Sommer 2009, §IV.B.1).
const PRUNE_FALLS: usize = 250;


/// σ̄'s smoothing factor: within the paper's [0.01, 0.025], smoother when the dimension is large.
fn gamma(n: usize) -> f64 {
    (1.0 / n as f64).clamp(0.01, 0.025)
}

/// Why a specimen's weight tuning ended.
///
/// This enum is marked `#[non_exhaustive]` because new stopping criteria may be added in future
/// minor releases.
#[non_exhaustive]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TuningStop {
    /// The distribution or a candidate stopped being finite; the last valid state was kept.
    Numerical,
    /// A whole step scored `-∞` (as fitness) or NaN.
    EmptyStep,
    /// The covariance matrix became too ill-conditioned (condition number above 1e14).
    ConditionCov,
    /// The scores stopped changing.
    TolFun,
    /// The step sizes became negligible.
    TolX,
    /// The scores stopped improving.
    Stagnation,
    /// The tuning-step cap was reached.
    Cap,
}


/// A pruning candidate: the coordinate to remove, the mean shifted so that it is exactly 0, and the
/// fresh decomposition of `C` it was chosen from (never the tuner's lazily refreshed `b`, `d`).
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct PruneCandidate {
    pub(crate) coordinate: usize,
    pub(crate) mean: DVector<f64>,
    pub(crate) b: DMatrix<f64>,
    pub(crate) d: DVector<f64>,
}


/// A proposed new distribution, committed only if it is entirely finite.
pub(crate) struct Proposal {
    pub(crate) mean: DVector<f64>,
    pub(crate) sigma: f64,
    pub(crate) ps: DVector<f64>,
    pub(crate) pc: DVector<f64>,
    pub(crate) c: DMatrix<f64>,
}


/// One CMA-ES run. Fields are crate-visible so pruning (project 3) can read and adjust the
/// distribution.
#[derive(Clone, Debug, PartialEq)]
pub(crate) struct Cmaes {
    pub(crate) n: usize,
    pub(crate) lambda: usize,
    pub(crate) mu: usize,
    pub(crate) weights: Vec<f64>,
    pub(crate) mueff: f64,
    pub(crate) cs: f64,
    pub(crate) ds: f64,
    pub(crate) cc: f64,
    pub(crate) c1: f64,
    pub(crate) cmu: f64,
    pub(crate) chi_n: f64,

    pub(crate) mean: DVector<f64>,
    pub(crate) sigma: f64,
    pub(crate) c: DMatrix<f64>,
    pub(crate) b: DMatrix<f64>,
    /// Square roots of the eigenvalues of `c`.
    pub(crate) d: DVector<f64>,
    pub(crate) ps: DVector<f64>,
    pub(crate) pc: DVector<f64>,

    /// Completed steps (g).
    pub(crate) steps: usize,
    /// Distribution updates (u); skipped steps don't count.
    pub(crate) updates: usize,
    /// `updates` at the last eigendecomposition.
    pub(crate) eigen_at: usize,
    pub(crate) stop: Option<TuningStop>,

    /// The smoothed step size σ̄ (pruning's convergence detector).
    pub(crate) sigma_bar: f64,
    /// Consecutive strict falls of σ̄.
    pub(crate) falls: usize,
    /// σ̄ rose after at least `PRUNE_FALLS` falls, and the attempt isn't used up yet.
    pub(crate) prune_due: bool,
    /// `updates` when the run started or at the last accepted removal.
    pub(crate) fresh_from: usize,

    /// The current step's values: `None` until told, or when told missing.
    pub(crate) values: Vec<Option<f64>>,
    /// The index `ask` hands out next.
    pub(crate) next: usize,

    z: Vec<DVector<f64>>,
    y: Vec<DVector<f64>>,
    told: Vec<bool>,
    told_count: usize,
    best_history: VecDeque<f64>,
    median_history: VecDeque<f64>,
    tol_x: f64,
}


impl Cmaes {
    /// A run around `mean` with `σ = 1` and `C = diag(stds²)`.
    pub(crate) fn new(mean: &[f64], stds: &[f64]) -> Self {
        assert!(!mean.is_empty() && mean.len() == stds.len(), "one step size per coordinate");
        let n = mean.len();
        let d = DVector::from_column_slice(stds);
        let tol_x = 1e-12 * stds.iter().cloned().fold(0.0, f64::max);
        let mut es = Cmaes {
            n,
            lambda: 0,
            mu: 0,
            weights: Vec::new(),
            mueff: 0.0,
            cs: 0.0,
            ds: 0.0,
            cc: 0.0,
            c1: 0.0,
            cmu: 0.0,
            chi_n: 0.0,
            mean: DVector::from_column_slice(mean),
            sigma: 1.0,
            c: DMatrix::from_diagonal(&d.map(|s| s * s)),
            b: DMatrix::identity(n, n),
            d,
            ps: DVector::zeros(n),
            pc: DVector::zeros(n),
            steps: 0,
            updates: 0,
            eigen_at: 0,
            stop: None,
            sigma_bar: 1.0,
            falls: 0,
            prune_due: false,
            fresh_from: 0,
            values: Vec::new(),
            next: 0,
            z: Vec::new(),
            y: Vec::new(),
            told: Vec::new(),
            told_count: 0,
            best_history: VecDeque::new(),
            median_history: VecDeque::new(),
            tol_x,
        };
        es.set_constants(n);
        es
    }


    /// The tutorial's default strategy parameters for dimension `n`.
    fn set_constants(&mut self, n: usize) {
        let nf = n as f64;
        let lambda = 4 + (3.0 * nf.ln()).floor() as usize;
        let mu = lambda / 2;
        let raw: Vec<f64> = (1..=mu).map(|i| ((lambda as f64 + 1.0) / 2.0).ln() - (i as f64).ln()).collect();
        let sum: f64 = raw.iter().sum();
        let weights: Vec<f64> = raw.iter().map(|w| w / sum).collect();
        let mueff = 1.0 / weights.iter().map(|w| w * w).sum::<f64>();
        let cs = (mueff + 2.0) / (nf + mueff + 5.0);
        let c1 = 2.0 / ((nf + 1.3).powi(2) + mueff);
        self.n = n;
        self.lambda = lambda;
        self.mu = mu;
        self.weights = weights;
        self.mueff = mueff;
        self.cs = cs;
        self.ds = 1.0 + 2.0 * (((mueff - 1.0) / (nf + 1.0)).sqrt() - 1.0).max(0.0) + cs;
        self.cc = (4.0 + mueff / nf) / (nf + 4.0 + 2.0 * mueff / nf);
        self.c1 = c1;
        self.cmu = (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((nf + 2.0).powi(2) + mueff));
        self.chi_n = nf.sqrt() * (1.0 - 1.0 / (4.0 * nf) + 1.0 / (21.0 * nf * nf));
    }


    /// The current step's next candidate `(k, x_k)`, drawing the step's `z` when it starts.
    /// `None` once a stopping rule has fired.
    pub(crate) fn ask<R: Rng>(&mut self, rng: &mut R) -> Option<(usize, DVector<f64>)> {
        if self.stop.is_some() {
            return None;
        }
        if self.z.is_empty() {
            let n = self.n;
            self.z = (0..self.lambda)
                .map(|_| DVector::from_iterator(n, (0..n).map(|_| rng.sample(StandardNormal))))
                .collect();
            self.y = vec![DVector::zeros(n); self.lambda];
            self.values = vec![None; self.lambda];
            self.told = vec![false; self.lambda];
            self.told_count = 0;
            self.next = 0;
            // A pruning attempt is due only at the step boundary where it fired.
            self.prune_due = false;
        }
        let k = self.next;
        debug_assert!(k < self.lambda, "every candidate of the step was handed out before being told");
        if k >= self.lambda {
            return None;
        }
        let y = &self.b * self.d.component_mul(&self.z[k]);
        let x = &self.mean + &y * self.sigma;
        if x.iter().any(|v| !v.is_finite()) {
            self.stop = Some(TuningStop::Numerical);
            return None;
        }
        self.y[k] = y;
        self.next += 1;
        Some((k, x))
    }


    /// Records candidate `k`'s value (lower is better; `None` is missing). The step's last value
    /// completes the step.
    pub(crate) fn tell(&mut self, k: usize, value: Option<f64>) {
        debug_assert!(k < self.next && !self.told[k], "candidate {} told twice or never handed out", k);
        if self.told[k] {
            return;
        }
        self.told[k] = true;
        self.told_count += 1;
        self.values[k] = value;
        if self.told_count == self.lambda {
            self.complete_step();
        }
    }


    fn complete_step(&mut self) {
        let present: Vec<f64> = self.values.iter().filter_map(|v| *v).collect();
        if let Some(&best) = present.iter().min_by(|a, b| a.partial_cmp(b).expect("no NaN")) {
            let median = median(&present);
            for (history, value) in [(&mut self.best_history, best), (&mut self.median_history, median)].iter_mut() {
                history.push_back(*value);
                if history.len() > MAX_HISTORY {
                    history.pop_front();
                }
            }
        }

        let empty = self.values.iter().all(|v| v.is_none_or(|v| v == f64::INFINITY));
        let mut condition = None;
        if empty {
            self.stop = Some(TuningStop::EmptyStep);
        } else if present.len() >= self.mu {
            let proposal = self.propose();
            match self.try_commit(proposal) {
                Ok(c) => {
                    condition = c;
                    self.track_trend();
                }
                Err(stop) => self.stop = Some(stop),
            }
        }
        self.steps += 1;
        self.z.clear();
        if self.stop.is_none() {
            self.stop = self.convergence_stop(condition, &present);
        }
    }


    /// After a committed update: σ̄ ← γ·σ + (1 − γ)·σ̄ (written so that σ = σ̄ leaves it exact). A rise
    /// after at least `PRUNE_FALLS` strict falls makes a pruning attempt due; anything but a fall resets
    /// the count.
    fn track_trend(&mut self) {
        let next = self.sigma_bar + gamma(self.n) * (self.sigma - self.sigma_bar);
        if next < self.sigma_bar {
            self.falls += 1;
        } else {
            if next > self.sigma_bar && self.falls >= PRUNE_FALLS {
                self.prune_due = true;
            }
            self.falls = 0;
        }
        self.sigma_bar = next;
    }


    /// At least TolFun's window `h = 10 + ⌈30n/λ⌉` of distribution updates since the run started or
    /// since the last accepted removal.
    pub(crate) fn fresh(&self) -> bool {
        self.updates.saturating_sub(self.fresh_from) >= self.history_window()
    }


    fn history_window(&self) -> usize {
        10 + (30.0 * self.n as f64 / self.lambda as f64).ceil() as usize
    }


    /// Whether a pruning attempt is due now: between steps, below the cap, and either trigger 1 fired
    /// or a convergence rule stopped the run with fresh evidence (for ConditionCov, `h` updates since
    /// the run started: its evidence is the refreshed covariance itself).
    pub(crate) fn attempt_due(&self, max_steps: usize) -> bool {
        if !self.z.is_empty() || self.steps >= max_steps {
            return false;
        }
        match self.stop {
            None => self.prune_due,
            Some(TuningStop::TolFun) | Some(TuningStop::TolX) | Some(TuningStop::Stagnation) => self.fresh(),
            Some(TuningStop::ConditionCov) => self.updates >= self.history_window(),
            Some(_) => false,
        }
    }


    /// Hansen 2016 B.3's ConditionCov, TolFun, TolX and Stagnation, in that order.
    fn convergence_stop(&self, condition: Option<f64>, latest: &[f64]) -> Option<TuningStop> {
        if condition.is_some_and(|c| c > 1e14) {
            return Some(TuningStop::ConditionCov);
        }

        let nf = self.n as f64;
        let h = self.history_window();
        if self.best_history.len() >= h {
            let recent = self.best_history.iter().skip(self.best_history.len() - h).chain(latest);
            let (lo, hi) = recent.fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)));
            let all_finite = self.best_history.iter().skip(self.best_history.len() - h).chain(latest).all(|v| v.is_finite());
            if all_finite && hi - lo < 1e-12 {
                return Some(TuningStop::TolFun);
            }
        }

        let tiny = |v: f64| self.sigma * v < self.tol_x;
        if (0..self.n).all(|i| tiny(self.c[(i, i)].sqrt()) && tiny(self.pc[i].abs())) {
            return Some(TuningStop::TolX);
        }

        let shortest = (120.0 + 30.0 * nf / self.lambda as f64).ceil() as usize;
        let window = ((0.2 * self.steps as f64).ceil() as usize).max(shortest).min(MAX_HISTORY);
        if self.best_history.len() >= window {
            let part = (0.3 * window as f64).ceil() as usize;
            let stagnant = |history: &VecDeque<f64>| {
                let last: Vec<f64> = history.iter().skip(history.len() - window).cloned().collect();
                median(&last[last.len() - part..]) >= median(&last[..part])
            };
            if stagnant(&self.best_history) && stagnant(&self.median_history) {
                return Some(TuningStop::Stagnation);
            }
        }
        None
    }


    /// The update of the tutorial, from the step's `μ` best candidates by `rank`.
    fn propose(&self) -> Proposal {
        let order = rank(&self.values);
        let mut yw = DVector::zeros(self.n);
        let mut zw = DVector::zeros(self.n);
        for (w, &k) in self.weights.iter().zip(&order) {
            yw += &self.y[k] * *w;
            zw += &self.z[k] * *w;
        }
        let mean = &self.mean + &yw * self.sigma;
        let ps = &self.ps * (1.0 - self.cs) + (&self.b * zw) * (self.cs * (2.0 - self.cs) * self.mueff).sqrt();
        let ps_norm = ps.norm();
        let sigma = self.sigma * ((self.cs / self.ds) * (ps_norm / self.chi_n - 1.0)).min(1.0).exp();
        let left = ps_norm / (1.0 - (1.0 - self.cs).powi(2 * (self.updates as i32 + 1))).sqrt();
        let hsig = if left < (1.4 + 2.0 / (self.n as f64 + 1.0)) * self.chi_n { 1.0 } else { 0.0 };
        let pc = &self.pc * (1.0 - self.cc) + &yw * (hsig * (self.cc * (2.0 - self.cc) * self.mueff).sqrt());
        let delta = (1.0 - hsig) * self.cc * (2.0 - self.cc);
        let mut c = &self.c * (1.0 + self.c1 * delta - self.c1 - self.cmu);
        c.ger(self.c1, &pc, &pc, 1.0);
        for (w, &k) in self.weights.iter().zip(&order) {
            c.ger(self.cmu * w, &self.y[k], &self.y[k], 1.0);
        }
        Proposal { mean, sigma, ps, pc, c }
    }


    /// Commits `p` if every entry is finite (and, on a refresh step, its eigendecomposition is
    /// valid). Returns the condition number after a refresh. On failure nothing changes.
    pub(crate) fn try_commit(&mut self, p: Proposal) -> Result<Option<f64>, TuningStop> {
        let finite = |v: &[f64]| v.iter().all(|x| x.is_finite());
        if !(finite(p.mean.as_slice()) && p.sigma.is_finite() && finite(p.ps.as_slice()) && finite(p.pc.as_slice())
            && finite(p.c.as_slice()))
        {
            return Err(TuningStop::Numerical);
        }
        let refresh_due = (self.updates + 1 - self.eigen_at) as f64 > 0.5 / (self.n as f64 * (self.c1 + self.cmu));
        let decomposed = if refresh_due { Some(decompose(&p.c, self.n)?) } else { None };
        self.mean = p.mean;
        self.sigma = p.sigma;
        self.ps = p.ps;
        self.pc = p.pc;
        self.updates += 1;
        match decomposed {
            Some((c, b, eigenvalues)) => {
                self.c = c;
                Ok(Some(self.install(b, &eigenvalues)))
            }
            None => {
                self.c = p.c;
                Ok(None)
            }
        }
    }


    /// The 2009 EANT2 pruning candidate (§IV.B.2): over prunable coordinates `i` and all principal axes
    /// `j` of a fresh decomposition of `C`, the shift `s_ij = −m_i/(b_ij·d_j)` with the smallest |s|
    /// (ties: lowest i, then lowest j), and the mean moved by `s·b_j·d_j` with coordinate `i` set to
    /// exactly 0. `None` if no pair qualifies or the shifted mean isn't finite (also as `f32`). Never
    /// changes the tuner.
    pub(crate) fn prune_candidate(&self, prunable: &[bool]) -> Option<PruneCandidate> {
        debug_assert_eq!(prunable.len(), self.n);
        let (_, b, eigenvalues) = decompose(&self.c, self.n).ok()?;
        let d = eigenvalues.map(f64::sqrt);
        let mut best: Option<(f64, usize, usize)> = None;
        for i in (0..self.n).filter(|&i| prunable[i]) {
            for j in 0..self.n {
                let s = -self.mean[i] / (b[(i, j)] * d[j]);
                if s.is_finite() && best.is_none_or(|(smallest, _, _)| s.abs() < smallest) {
                    best = Some((s.abs(), i, j));
                }
            }
        }
        let (_, i, j) = best?;
        let s = -self.mean[i] / (b[(i, j)] * d[j]);
        let mut mean = &self.mean + b.column(j) * (s * d[j]);
        mean[i] = 0.0;
        if mean.iter().all(|v| v.is_finite() && (*v as f32).is_finite()) {
            Some(PruneCandidate { coordinate: i, mean, b, d })
        } else {
            None
        }
    }


    /// Continues the run without the `removed` coordinates (an accepted prune), from the candidate's
    /// shifted mean. The covariance becomes the one conditioned on the removed weights being 0,
    /// `((C⁻¹)_KK)⁻¹`, computed through a thin SVD of the candidate's fresh factors. `p_σ` keeps its
    /// kept entries, `p_c` and the score histories restart, and the strategy parameters follow the new
    /// dimension; σ, σ̄ and the counters carry on. If the reduced distribution isn't valid, the run
    /// stops with `Numerical` and nothing else changes.
    pub(crate) fn remove(&mut self, removed: Range<usize>, candidate: &PruneCandidate) {
        debug_assert!(self.z.is_empty(), "removals happen between steps");
        debug_assert!(!removed.is_empty() && removed.end <= self.n && removed.len() < self.n);
        match reduce(&candidate.b, &candidate.d, &removed) {
            Some((c, b, d)) => {
                let kept = |v: &DVector<f64>| {
                    DVector::from_iterator(v.len() - removed.len(), (0..v.len()).filter(|k| !removed.contains(k)).map(|k| v[k]))
                };
                let k = self.n - removed.len();
                self.mean = kept(&candidate.mean);
                self.ps = kept(&self.ps);
                self.pc = DVector::zeros(k);
                self.c = c;
                self.b = b;
                self.d = d;
                self.eigen_at = self.updates;
                self.best_history.clear();
                self.median_history.clear();
                self.falls = 0;
                self.prune_due = false;
                self.fresh_from = self.updates;
                self.set_constants(k);
                self.stop = None;
            }
            None => self.stop = Some(TuningStop::Numerical),
        }
    }


    /// Decomposes the current `C` now, without counting as an update. Returns the condition
    /// number. On failure nothing changes.
    #[cfg(test)]
    pub(crate) fn refresh_eigen(&mut self) -> Result<f64, TuningStop> {
        let (c, b, eigenvalues) = decompose(&self.c, self.n)?;
        self.c = c;
        Ok(self.install(b, &eigenvalues))
    }


    fn install(&mut self, b: DMatrix<f64>, eigenvalues: &DVector<f64>) -> f64 {
        self.b = b;
        self.d = eigenvalues.map(f64::sqrt);
        self.eigen_at = self.updates;
        eigenvalues.max() / eigenvalues.min()
    }
}


type EigenDecomposition = (DMatrix<f64>, DMatrix<f64>, DVector<f64>);

/// `c` symmetrised (off-diagonal pairs averaged without overflow), its eigenvectors and its
/// eigenvalues, or `Numerical` if any of them isn't finite or an eigenvalue isn't positive.
fn decompose(c: &DMatrix<f64>, n: usize) -> Result<EigenDecomposition, TuningStop> {
    let sym = symmetrised(c);
    if sym.iter().any(|v| !v.is_finite()) {
        return Err(TuningStop::Numerical);
    }
    let eigen = sym.clone().try_symmetric_eigen(f64::EPSILON, 1000 * n).ok_or(TuningStop::Numerical)?;
    let valid = eigen.eigenvalues.iter().all(|v| v.is_finite() && *v > 0.0)
        && eigen.eigenvectors.iter().all(|v| v.is_finite());
    if valid {
        Ok((sym, eigen.eigenvectors, eigen.eigenvalues))
    } else {
        Err(TuningStop::Numerical)
    }
}


/// `c` with each off-diagonal pair averaged as `0.5·c_ij + 0.5·c_ji` (never `(c_ij + c_ji)/2`, which
/// can overflow).
fn symmetrised(c: &DMatrix<f64>) -> DMatrix<f64> {
    let mut sym = c.clone();
    for i in 0..c.nrows() {
        for j in (i + 1)..c.ncols() {
            let average = 0.5 * c[(i, j)] + 0.5 * c[(j, i)];
            sym[(i, j)] = average;
            sym[(j, i)] = average;
        }
    }
    sym
}


/// The covariance `C = B·D²·Bᵀ` conditioned on the `removed` coordinates being 0, `((C⁻¹)_KK)⁻¹`, as
/// `(C', B', D')`. With `D̃ = D/min(d)` and the thin SVD `B_K·D̃⁻¹ = U·Σ·Vᵀ`: `B' = U` and
/// `D' = min(d)·Σ⁻¹`, so the condition number involved is only `√κ(C)`. `None` unless every input and
/// output is finite and every `D'` is positive (the SVD is unordered, so it never sorts a NaN).
fn reduce(b: &DMatrix<f64>, d: &DVector<f64>, removed: &Range<usize>) -> Option<(DMatrix<f64>, DMatrix<f64>, DVector<f64>)> {
    let n = d.len();
    if !d.iter().all(|v| v.is_finite() && *v > 0.0) {
        return None;
    }
    let dmin = d.min();
    let kept: Vec<usize> = (0..n).filter(|k| !removed.contains(k)).collect();
    let a = DMatrix::from_fn(kept.len(), n, |r, j| b[(kept[r], j)] * (dmin / d[j]));
    if !a.iter().all(|v| v.is_finite()) {
        return None;
    }
    let svd = a.try_svd_unordered(true, false, f64::EPSILON, 1000 * n)?;
    let b_new = svd.u?;
    let d_new = svd.singular_values.map(|s| dmin / s);
    let c_new = symmetrised(&(&b_new * DMatrix::from_diagonal(&d_new.map(|v| v * v)) * b_new.transpose()));
    let finite = b_new.iter().chain(c_new.iter()).all(|v| v.is_finite());
    if finite && d_new.iter().all(|v| v.is_finite() && *v > 0.0) {
        Some((c_new, b_new, d_new))
    } else {
        None
    }
}


/// The `len/2` order statistic of non-NaN `values`, on a scratch copy (never an average, so
/// infinities can't make NaN).
fn median(values: &[f64]) -> f64 {
    let mut scratch = values.to_vec();
    let middle = scratch.len() / 2;
    *scratch.select_nth_unstable_by(middle, |a, b| a.partial_cmp(b).expect("no NaN")).1
}


/// Candidate indices, best first: `-∞`, finite ascending, `+∞`, then missing; ties keep order.
pub(crate) fn rank(values: &[Option<f64>]) -> Vec<usize> {
    let key = |v: &Option<f64>| match *v {
        None => (3, 0.0),
        Some(x) if x == f64::NEG_INFINITY => (0, 0.0),
        Some(x) if x == f64::INFINITY => (2, 0.0),
        Some(x) => (1, x),
    };
    let mut order: Vec<usize> = (0..values.len()).collect();
    order.sort_by(|&a, &b| {
        let (ka, kb) = (key(&values[a]), key(&values[b]));
        ka.0.cmp(&kb.0).then(ka.1.partial_cmp(&kb.1).unwrap_or(Ordering::Equal))
    });
    order
}


#[cfg(test)]
mod tests {
    use super::*;
    use nalgebra::{DMatrix, DVector};
    use rand_distr::StandardNormal;
    use rand::rngs::StdRng;
    use rand::{RngExt, SeedableRng};

    fn close(a: f64, b: f64, tol: f64) -> bool {
        (a - b).abs() <= tol * 1.0_f64.max(a.abs()).max(b.abs())
    }

    fn sphere(x: &DVector<f64>) -> f64 {
        x.iter().map(|v| v * v).sum()
    }

    /// Runs whole steps until `f < target` (returns the steps taken) or `max_steps` or a stop.
    fn minimise(es: &mut Cmaes, f: impl Fn(&DVector<f64>) -> f64, seed: u64, target: f64, max_steps: usize) -> Option<usize> {
        let mut rng = StdRng::seed_from_u64(seed);
        while es.steps < max_steps {
            for _ in 0..es.lambda {
                let (k, x) = es.ask(&mut rng)?;
                let value = f(&x);
                if value < target {
                    return Some(es.steps);
                }
                es.tell(k, Some(value));
            }
        }
        None
    }

    /// Asks a whole step's candidates, then tells `values` in order. Returns the candidates.
    fn step(es: &mut Cmaes, rng: &mut StdRng, values: &[Option<f64>]) -> Vec<DVector<f64>> {
        let xs: Vec<DVector<f64>> = (0..es.lambda).map(|_| es.ask(rng).expect("not stopped").1).collect();
        for (k, &v) in values.iter().enumerate() {
            es.tell(k, v);
        }
        xs
    }

    /// The distribution state, to compare before and after a step.
    #[allow(clippy::type_complexity)]
    fn state(es: &Cmaes) -> (DVector<f64>, f64, DVector<f64>, DVector<f64>, DMatrix<f64>, DMatrix<f64>, DVector<f64>, usize) {
        (es.mean.clone(), es.sigma, es.ps.clone(), es.pc.clone(), es.c.clone(), es.b.clone(), es.d.clone(), es.updates)
    }

    fn no_nan(es: &Cmaes) -> bool {
        let finite = |v: &[f64]| v.iter().all(|x| !x.is_nan());
        finite(es.mean.as_slice()) && !es.sigma.is_nan() && finite(es.ps.as_slice()) && finite(es.pc.as_slice())
            && finite(es.c.as_slice()) && finite(es.b.as_slice()) && finite(es.d.as_slice())
    }

    #[test]
    fn parameters_at_n10() {
        let es = Cmaes::new(&[0.0; 10], &[1.0; 10]);
        assert_eq!((es.lambda, es.mu), (10, 5));
        let w = [0.456273, 0.270753, 0.162231, 0.085234, 0.025510];
        for (a, b) in es.weights.iter().zip(&w) {
            assert!((a - b).abs() < 1e-6, "{} vs {}", a, b);
        }
        for &(a, b) in &[
            (es.mueff, 3.167299),
            (es.cs, 0.284429),
            (es.ds, 1.284429),
            (es.cc, 0.294990),
            (es.c1, 0.015284),
            (es.cmu, 0.020154),
            (es.chi_n, 3.084727),
        ] {
            assert!((a - b).abs() < 1e-6, "{} vs {}", a, b);
        }
    }

    /// A plain-loop CMA-ES step at n = 2 (no nalgebra), written from the tutorial's equations.
    struct Reference {
        m: [f64; 2],
        sigma: f64,
        ps: [f64; 2],
        pc: [f64; 2],
        c: [[f64; 2]; 2],
        b: [[f64; 2]; 2],
        d: [f64; 2],
        u: usize,
    }

    impl Reference {
        const N: f64 = 2.0;

        fn params() -> (usize, Vec<f64>, f64, f64, f64, f64, f64, f64, f64) {
            let lambda = 4 + (3.0 * Self::N.ln()).floor() as usize;
            let mu = lambda / 2;
            let raw: Vec<f64> = (1..=mu).map(|i| ((lambda as f64 + 1.0) / 2.0).ln() - (i as f64).ln()).collect();
            let sum: f64 = raw.iter().sum();
            let w: Vec<f64> = raw.iter().map(|x| x / sum).collect();
            let mueff = 1.0 / w.iter().map(|x| x * x).sum::<f64>();
            let n = Self::N;
            let cs = (mueff + 2.0) / (n + mueff + 5.0);
            let ds = 1.0 + 2.0 * (((mueff - 1.0) / (n + 1.0)).sqrt() - 1.0).max(0.0) + cs;
            let cc = (4.0 + mueff / n) / (n + 4.0 + 2.0 * mueff / n);
            let c1 = 2.0 / ((n + 1.3) * (n + 1.3) + mueff);
            let cmu = (1.0 - c1).min(2.0 * (mueff - 2.0 + 1.0 / mueff) / ((n + 2.0) * (n + 2.0) + mueff));
            let chi_n = n.sqrt() * (1.0 - 1.0 / (4.0 * n) + 1.0 / (21.0 * n * n));
            (lambda, w, mueff, cs, ds, cc, c1, cmu, chi_n)
        }

        fn sample(&self, z: &[f64; 2]) -> ([f64; 2], [f64; 2]) {
            let dz = [self.d[0] * z[0], self.d[1] * z[1]];
            let y = [
                self.b[0][0] * dz[0] + self.b[0][1] * dz[1],
                self.b[1][0] * dz[0] + self.b[1][1] * dz[1],
            ];
            ([self.m[0] + self.sigma * y[0], self.m[1] + self.sigma * y[1]], y)
        }

        fn update(&mut self, zs: &[[f64; 2]], ys: &[[f64; 2]], values: &[f64]) {
            let (_, w, mueff, cs, ds, cc, c1, cmu, chi_n) = Self::params();
            let mut order: Vec<usize> = (0..values.len()).collect();
            order.sort_by(|&a, &b| values[a].partial_cmp(&values[b]).unwrap());
            let (mut yw, mut zw) = ([0.0; 2], [0.0; 2]);
            for (i, &k) in order.iter().take(w.len()).enumerate() {
                for j in 0..2 {
                    yw[j] += w[i] * ys[k][j];
                    zw[j] += w[i] * zs[k][j];
                }
            }
            for j in 0..2 {
                self.m[j] += self.sigma * yw[j];
            }
            let bzw = [self.b[0][0] * zw[0] + self.b[0][1] * zw[1], self.b[1][0] * zw[0] + self.b[1][1] * zw[1]];
            let kps = (cs * (2.0 - cs) * mueff).sqrt();
            for j in 0..2 {
                self.ps[j] = (1.0 - cs) * self.ps[j] + kps * bzw[j];
            }
            let ps_norm = (self.ps[0] * self.ps[0] + self.ps[1] * self.ps[1]).sqrt();
            self.sigma *= ((cs / ds) * (ps_norm / chi_n - 1.0)).min(1.0).exp();
            let left = ps_norm / (1.0 - (1.0 - cs).powi(2 * (self.u as i32 + 1))).sqrt();
            let hsig = if left < (1.4 + 2.0 / (Self::N + 1.0)) * chi_n { 1.0 } else { 0.0 };
            let kpc = hsig * (cc * (2.0 - cc) * mueff).sqrt();
            for j in 0..2 {
                self.pc[j] = (1.0 - cc) * self.pc[j] + kpc * yw[j];
            }
            let delta = (1.0 - hsig) * cc * (2.0 - cc);
            let mut c = [[0.0; 2]; 2];
            for r in 0..2 {
                for s in 0..2 {
                    let mut rank_mu = 0.0;
                    for (i, &k) in order.iter().take(w.len()).enumerate() {
                        rank_mu += w[i] * ys[k][r] * ys[k][s];
                    }
                    c[r][s] = (1.0 + c1 * delta - c1 - cmu) * self.c[r][s] + c1 * self.pc[r] * self.pc[s] + cmu * rank_mu;
                }
            }
            self.c = c;
            self.u += 1;
        }
    }

    #[test]
    fn two_steps_match_reference() {
        let seed = 7;
        let mut es = Cmaes::new(&[0.5, -1.0], &[0.1, 2.0]);
        let mut reference = Reference {
            m: [0.5, -1.0],
            sigma: 1.0,
            ps: [0.0; 2],
            pc: [0.0; 2],
            c: [[0.01, 0.0], [0.0, 4.0]],
            b: [[1.0, 0.0], [0.0, 1.0]],
            d: [0.1, 2.0],
            u: 0,
        };
        let (lambda, ..) = Reference::params();
        assert_eq!(es.lambda, lambda);
        let mut rng = StdRng::seed_from_u64(seed);
        let mut ref_rng = StdRng::seed_from_u64(seed);
        let steps_values = [[3.0, 1.0, 4.0, 1.5, 5.0, 9.0], [2.0, 7.0, 1.0, 8.0, 2.5, 0.5]];

        for (step_index, values) in steps_values.iter().enumerate() {
            let zs: Vec<[f64; 2]> = (0..lambda)
                .map(|_| [ref_rng.sample(StandardNormal), ref_rng.sample(StandardNormal)])
                .collect();
            let mut ys = Vec::new();
            for (k, z) in zs.iter().enumerate() {
                let (x, y) = reference.sample(z);
                ys.push(y);
                let (core_k, core_x) = es.ask(&mut rng).expect("not stopped");
                assert_eq!(core_k, k);
                for j in 0..2 {
                    assert!(close(core_x[j], x[j], 1e-12), "step {} candidate {}: {} vs {}", step_index, k, core_x[j], x[j]);
                }
            }
            for (k, &v) in values.iter().enumerate() {
                es.tell(k, Some(v));
            }
            reference.update(&zs, &ys, values);

            for j in 0..2 {
                assert!(close(es.mean[j], reference.m[j], 1e-9), "mean");
                assert!(close(es.ps[j], reference.ps[j], 1e-9), "ps");
                assert!(close(es.pc[j], reference.pc[j], 1e-9), "pc");
                for k in 0..2 {
                    assert!(close(es.c[(j, k)], reference.c[j][k], 1e-9), "c");
                }
            }
            assert!(close(es.sigma, reference.sigma, 1e-9), "sigma");

            if step_index == 0 {
                assert_eq!(es.updates, 1);
                es.refresh_eigen().expect("valid covariance");
                assert_eq!(es.updates, 1, "a refresh doesn't count as an update");
                let d2 = DMatrix::from_diagonal(&es.d.map(|v| v * v));
                let rebuilt = &es.b * d2 * es.b.transpose();
                let identity = es.b.transpose() * &es.b;
                for j in 0..2 {
                    assert!(es.d[j] > 0.0);
                    for k in 0..2 {
                        assert!(close(rebuilt[(j, k)], es.c[(j, k)], 1e-9), "B·D²·Bᵀ ≈ C");
                        let expected = if j == k { 1.0 } else { 0.0 };
                        assert!((identity[(j, k)] - expected).abs() < 1e-9, "BᵀB ≈ I");
                    }
                }
                for j in 0..2 {
                    reference.d[j] = es.d[j];
                    for k in 0..2 {
                        reference.b[j][k] = es.b[(j, k)];
                    }
                }
            }
        }
    }

    #[test]
    fn lazy_refresh_schedule() {
        let mut es = Cmaes::new(&[1.0; 100], &[1.0; 100]);
        let threshold = 0.5 / (es.n as f64 * (es.c1 + es.cmu));
        let mut rng = StdRng::seed_from_u64(3);
        let mut last_refresh = 0;
        while es.updates < 20 {
            let before = (es.updates, es.b.clone(), es.d.clone(), es.eigen_at);
            for _ in 0..es.lambda {
                let (k, x) = es.ask(&mut rng).expect("not stopped");
                es.tell(k, Some(sphere(&x)));
            }
            assert_eq!(es.updates, before.0 + 1);
            if (es.updates - last_refresh) as f64 > threshold {
                assert_eq!(es.eigen_at, es.updates, "refresh due at update {}", es.updates);
                last_refresh = es.updates;
            } else {
                assert_eq!(es.eigen_at, before.3, "no refresh at update {}", es.updates);
                assert_eq!(es.b, before.1);
                assert_eq!(es.d, before.2);
            }
        }
        assert_eq!(last_refresh, 14, "refreshes at updates 7 and 14");
    }

    #[test]
    fn rank_order_is_total_and_stable() {
        let inf = f64::INFINITY;
        let values = [None, Some(inf), Some(1.0), Some(-inf), Some(0.0), Some(1.0)];
        assert_eq!(rank(&values), vec![3, 4, 2, 5, 1, 0]);
    }

    #[test]
    fn sphere_converges() {
        let mut es = Cmaes::new(&[1.0; 10], &[1.0; 10]);
        assert!(minimise(&mut es, sphere, 1, 1e-10, 350).is_some(), "stopped at {:?} after {} steps", es.stop, es.steps);
    }

    #[test]
    fn shifted_sphere_converges() {
        let mut es = Cmaes::new(&[1.0; 10], &[1.0; 10]);
        let shifted = |x: &DVector<f64>| 1000.0 + sphere(x);
        assert!(minimise(&mut es, shifted, 1, 1000.0 + 1e-8, 350).is_some(), "stopped at {:?} after {} steps", es.stop, es.steps);
    }

    #[test]
    fn step_size_grows() {
        let mut es = Cmaes::new(&[100.0; 10], &[1e-3; 10]);
        assert!(minimise(&mut es, sphere, 1, 1e-8, 550).is_some(), "stopped at {:?} after {} steps", es.stop, es.steps);
    }

    #[test]
    fn rotated_ellipsoid_converges() {
        let n = 10;
        let mut rng = StdRng::seed_from_u64(11);
        let q = DMatrix::<f64>::from_fn(n, n, |_, _| rng.sample(StandardNormal)).qr().q();
        let ellipsoid = move |x: &DVector<f64>| {
            let qx = &q * x;
            (0..n).map(|i| 10f64.powf(6.0 * i as f64 / (n - 1) as f64) * qx[i] * qx[i]).sum::<f64>()
        };
        let mut es = Cmaes::new(&vec![1.0; n], &vec![1.0; n]);
        assert!(minimise(&mut es, ellipsoid, 1, 1e-8, 1_000).is_some(), "stopped at {:?} after {} steps", es.stop, es.steps);
    }

    #[test]
    fn rosenbrock_converges() {
        let rosenbrock = |x: &DVector<f64>| {
            (0..x.len() - 1)
                .map(|i| 100.0 * (x[i + 1] - x[i] * x[i]).powi(2) + (1.0 - x[i]).powi(2))
                .sum::<f64>()
        };
        let mut es = Cmaes::new(&[0.0; 10], &[0.5; 10]);
        assert!(minimise(&mut es, rosenbrock, 1, 1e-8, 3_000).is_some(), "stopped at {:?} after {} steps", es.stop, es.steps);
    }

    /// The mean a step would move to if it recombined candidates `picked`, in that order.
    fn recombined(es: &Cmaes, xs: &[DVector<f64>], picked: &[usize]) -> DVector<f64> {
        let mut mean = es.mean.clone();
        for (i, &k) in picked.iter().enumerate() {
            mean += (&xs[k] - &es.mean) * es.weights[i];
        }
        mean
    }

    #[test]
    fn mixed_step_recombines_by_rank() {
        let inf = f64::INFINITY;
        for (values, picked) in &[
            ([Some(-inf), Some(0.0), Some(1.0), Some(inf)], [0, 1]),
            ([Some(0.0), Some(inf), None, None], [0, 1]),
        ] {
            let mut es = Cmaes::new(&[0.3], &[0.7]);
            assert_eq!((es.lambda, es.mu), (4, 2));
            let mut rng = StdRng::seed_from_u64(5);
            let xs: Vec<DVector<f64>> = (0..4).map(|_| es.ask(&mut rng).unwrap().1).collect();
            let expected = recombined(&es, &xs, picked);
            for (k, &v) in values.iter().enumerate() {
                es.tell(k, v);
            }
            assert_eq!(es.updates, 1);
            assert!(close(es.mean[0], expected[0], 1e-12), "{:?}: {} vs {}", values, es.mean[0], expected[0]);
        }
    }

    #[test]
    fn too_few_non_missing_values_skip_the_update() {
        let mut es = Cmaes::new(&[0.3], &[0.7]);
        let before = state(&es);
        let histories = (es.best_history.len(), es.median_history.len());
        let mut rng = StdRng::seed_from_u64(5);
        step(&mut es, &mut rng, &[Some(1.0), None, None, None]);
        assert_eq!(state(&es), before);
        assert_eq!(es.steps, 1);
        assert_eq!((es.best_history.len(), es.median_history.len()), (histories.0 + 1, histories.1 + 1));
        assert_eq!(es.stop, None);
    }

    #[test]
    fn empty_step_stops() {
        let inf = f64::INFINITY;
        for values in &[[None, None, None, None], [Some(inf), Some(inf), Some(inf), Some(inf)]] {
            let mut es = Cmaes::new(&[0.3], &[0.7]);
            let before = state(&es);
            let mut rng = StdRng::seed_from_u64(5);
            step(&mut es, &mut rng, values);
            assert_eq!(es.stop, Some(TuningStop::EmptyStep), "{:?}", values);
            assert_eq!(state(&es), before, "no update was built for {:?}", values);
        }
        let mut es = Cmaes::new(&[0.3], &[0.7]);
        let mut rng = StdRng::seed_from_u64(5);
        step(&mut es, &mut rng, &[Some(-inf); 4]);
        assert_eq!(es.stop, None);
        assert_eq!(es.updates, 1);
    }

    #[test]
    #[cfg(debug_assertions)]
    #[should_panic]
    fn telling_twice_panics() {
        let mut es = Cmaes::new(&[0.3], &[0.7]);
        let mut rng = StdRng::seed_from_u64(5);
        let (k, _) = es.ask(&mut rng).unwrap();
        es.tell(k, Some(1.0));
        es.tell(k, Some(2.0));
    }

    /// Runs whole steps until a stopping rule fires or `max_steps`; returns the stop.
    fn run_until_stop(es: &mut Cmaes, mut f: impl FnMut(&DVector<f64>) -> f64, seed: u64, max_steps: usize) -> Option<TuningStop> {
        let mut rng = StdRng::seed_from_u64(seed);
        while es.steps < max_steps {
            for _ in 0..es.lambda {
                let (k, x) = es.ask(&mut rng)?;
                let value = f(&x);
                es.tell(k, Some(value));
            }
            if es.stop.is_some() {
                return es.stop;
            }
        }
        None
    }

    fn h(es: &Cmaes) -> usize {
        10 + (30.0 * es.n as f64 / es.lambda as f64).ceil() as usize
    }

    #[test]
    fn tolfun_fires_on_a_constant_function() {
        let mut es = Cmaes::new(&[1.0; 3], &[1.0; 3]);
        assert_eq!(run_until_stop(&mut es, |_| 1.0, 1, 5_000), Some(TuningStop::TolFun));
        assert!(es.steps >= h(&es), "stopped after {} steps, before h = {}", es.steps, h(&es));
    }

    #[test]
    fn tolx_fires_on_a_scaled_sphere() {
        let mut es = Cmaes::new(&[1.0; 3], &[1.0; 3]);
        let stop = run_until_stop(&mut es, |x| 1e30 * sphere(x), 1, 20_000);
        assert_eq!(stop, Some(TuningStop::TolX), "after {} steps", es.steps);
    }

    #[test]
    fn stagnation_fires_on_random_values() {
        let mut es = Cmaes::new(&[1.0; 3], &[1.0; 3]);
        let mut noise = StdRng::seed_from_u64(99);
        let stop = run_until_stop(&mut es, |_| noise.random_range(0.0..1.0), 1, 2_000);
        assert_eq!(stop, Some(TuningStop::Stagnation), "after {} steps", es.steps);
    }

    #[test]
    fn conditioncov_fires_on_ill_conditioned_c() {
        let mut es = Cmaes::new(&[1.0, 1.0], &[1.0, 5e-8]);
        let stop = run_until_stop(&mut es, sphere, 1, 100);
        assert_eq!(stop, Some(TuningStop::ConditionCov), "after {} steps", es.steps);
        assert_eq!(es.eigen_at, es.updates, "at the first eigendecomposition");
        assert_eq!(es.updates, 2);
    }

    #[test]
    fn stagnation_median_never_nan() {
        let inf = f64::INFINITY;
        assert_eq!(median(&[-inf, inf]), inf);
        assert_eq!(median(&[inf, -inf, -inf]), -inf);
        let mut es = Cmaes::new(&[0.3], &[0.7]);
        let mut rng = StdRng::seed_from_u64(5);
        for _ in 0..3 {
            step(&mut es, &mut rng, &[Some(-inf), Some(inf), Some(-inf), Some(inf)]);
        }
        assert!(es.best_history.iter().chain(&es.median_history).all(|v| !v.is_nan()));
        assert_eq!(es.median_history.back(), Some(&inf));
    }

    #[test]
    fn rollback_on_overflow() {
        // (a) A huge σ whose proposed growth overflows, with finite candidates.
        let mut es = Cmaes::new(&[0.0, 0.0], &[1e-3, 1e-3]);
        es.sigma = f64::MAX;
        es.ps = DVector::from_element(2, 10.0 * es.chi_n / 2f64.sqrt());
        let before = state(&es);
        let mut rng = StdRng::seed_from_u64(5);
        let values: Vec<Option<f64>> = (0..es.lambda).map(|k| Some(k as f64)).collect();
        let xs = step(&mut es, &mut rng, &values);
        assert!(xs.iter().all(|x| x.iter().all(|v| v.is_finite())), "precondition: finite candidates");
        assert_eq!(es.stop, Some(TuningStop::Numerical));
        assert_eq!(state(&es), before);
        assert!(no_nan(&es));

        // (b) Finite candidates and a finite proposed pc whose outer product overflows C.
        let mut es = Cmaes::new(&[0.0, 0.0], &[1.0, 1.0]);
        es.pc = DVector::from_element(2, 1e156);
        let before = state(&es);
        let mut rng = StdRng::seed_from_u64(5);
        let xs: Vec<DVector<f64>> = (0..es.lambda).map(|_| es.ask(&mut rng).unwrap().1).collect();
        assert!(xs.iter().all(|x| sphere(x).is_finite()), "precondition: finite values");
        for (k, x) in xs.iter().enumerate() {
            es.tell(k, Some(sphere(x)));
        }
        assert_eq!(es.stop, Some(TuningStop::Numerical));
        assert_eq!(state(&es), before);
        assert!(no_nan(&es));

        // (c) A proposed C with finite entries whose largest eigenvalue overflows, on a refresh.
        let mut es = Cmaes::new(&[0.0, 0.0], &[1.0, 1.0]);
        es.updates = 1;
        es.eigen_at = 0;
        let c = DMatrix::<f64>::from_row_slice(2, 2, &[1e308, 9e307, 9e307, 1e308]);
        let symmetrised = DMatrix::from_fn(2, 2, |i, j| 0.5 * c[(i, j)] + 0.5 * c[(j, i)]);
        assert!(symmetrised.iter().all(|v| v.is_finite()), "precondition: finite symmetrised C");
        let eigen = symmetrised.clone().try_symmetric_eigen(f64::EPSILON, 2000).expect("converges");
        assert!(eigen.eigenvalues.iter().any(|v| !v.is_finite()), "precondition: an infinite eigenvalue");
        assert!(eigen.eigenvalues.iter().any(|v| v.is_finite() && *v > 0.0), "precondition: a positive eigenvalue");
        let before = state(&es);
        let proposal = Proposal { mean: es.mean.clone(), sigma: es.sigma, ps: es.ps.clone(), pc: es.pc.clone(), c };
        assert_eq!(es.try_commit(proposal), Err(TuningStop::Numerical));
        assert_eq!(state(&es), before);
        assert_eq!(es.stop, None);
    }

    #[test]
    fn gamma_follows_dimension() {
        assert_eq!(gamma(10), 0.025);
        assert_eq!(gamma(200), 0.01);
        assert_eq!(gamma(50), 1.0 / 50.0);
    }

    /// Calls `track_trend` `times` times with `sigma` set first, asserting σ̄ strictly falls each time.
    fn fall(es: &mut Cmaes, times: usize) {
        for k in 0..times {
            es.sigma = 0.5;
            let before = es.sigma_bar;
            es.track_trend();
            assert!(es.sigma_bar < before, "call {}: σ̄ {} -> {}", k, before, es.sigma_bar);
            assert!(!es.prune_due, "call {}: due before any rise", k);
        }
    }

    #[test]
    fn trend_triggers_once_on_rise_after_250_falls() {
        let mut es = Cmaes::new(&[0.0; 10], &[1.0; 10]);
        assert_eq!(es.sigma_bar, 1.0);
        fall(&mut es, 300);
        es.sigma = 10.0;
        es.track_trend();
        assert!(es.prune_due);
        assert_eq!(es.falls, 0);
        es.prune_due = false;
        es.sigma = 20.0;
        es.track_trend();
        assert!(!es.prune_due, "a second rise without new falls must not trigger");

        let mut es = Cmaes::new(&[0.0; 10], &[1.0; 10]);
        fall(&mut es, 200);
        es.sigma = 10.0;
        es.track_trend();
        assert!(!es.prune_due, "200 falls are too few");

        let mut es = Cmaes::new(&[0.0; 10], &[1.0; 10]);
        fall(&mut es, 300);
        let bar = es.sigma_bar;
        es.sigma = bar;
        es.track_trend();
        assert_eq!(es.sigma_bar, bar, "σ = σ̄ leaves σ̄ exactly unchanged");
        assert_eq!(es.falls, 0, "an unchanged σ̄ resets the count");
        es.sigma = 10.0;
        es.track_trend();
        assert!(!es.prune_due, "the plateau reset the count");
    }

    #[test]
    fn committed_update_drives_the_trend() {
        for &(falls, due) in &[(250, true), (249, false)] {
            let mut es = Cmaes::new(&[1.0; 3], &[1.0; 3]);
            es.sigma_bar = 1e-9;
            es.falls = falls;
            let mut rng = StdRng::seed_from_u64(21);
            let values: Vec<Option<f64>> = (0..es.lambda).map(|k| Some(k as f64)).collect();
            step(&mut es, &mut rng, &values);
            assert_eq!(es.updates, 1, "precondition: the update committed");
            assert_eq!(es.prune_due, due, "falls {}", falls);
        }

        let mut es = Cmaes::new(&[1.0; 3], &[1.0; 3]);
        es.sigma_bar = 1e-9;
        es.falls = 250;
        let mut rng = StdRng::seed_from_u64(22);
        let (lambda, mu) = (es.lambda, es.mu);
        let mut asked = vec![es.ask(&mut rng).expect("not stopped").0];
        let snapshot = (es.prune_due, es.falls, es.sigma_bar);
        asked.extend((1..lambda).map(|_| es.ask(&mut rng).expect("not stopped").0));
        for (n, k) in asked.into_iter().enumerate() {
            es.tell(k, if n + 1 < mu { Some(n as f64) } else { None });
        }
        assert_eq!((es.steps, es.updates), (1, 0), "precondition: a skipped step");
        assert_eq!((es.prune_due, es.falls, es.sigma_bar), snapshot);
        assert_eq!(snapshot, (false, 250, 1e-9));
    }

    #[test]
    fn fresh_counts_updates() {
        let mut es = Cmaes::new(&[0.0; 3], &[1.0; 3]);
        assert_eq!((es.lambda, h(&es)), (7, 23));
        for &(fresh_from, updates, expected) in &[(0, 22, false), (0, 23, true), (5, 27, false), (5, 28, true)] {
            es.fresh_from = fresh_from;
            es.updates = updates;
            assert_eq!(es.fresh(), expected, "fresh_from {} updates {}", fresh_from, updates);
        }
    }

    #[test]
    fn attempt_due_follows_stop_and_cap() {
        use TuningStop::*;
        let cap = 100;
        let fresh = |stop: Option<TuningStop>, updates: usize, fresh_from: usize, prune_due: bool| {
            let mut es = Cmaes::new(&[0.0; 3], &[1.0; 3]);
            es.stop = stop;
            es.updates = updates;
            es.fresh_from = fresh_from;
            es.prune_due = prune_due;
            es
        };
        assert!(!fresh(None, 0, 0, false).attempt_due(cap));
        assert!(fresh(None, 0, 0, true).attempt_due(cap));
        for &stop in &[TolFun, TolX, Stagnation] {
            assert!(fresh(Some(stop), 23, 0, false).attempt_due(cap), "{:?} fresh", stop);
            assert!(!fresh(Some(stop), 22, 0, true).attempt_due(cap), "{:?} not fresh", stop);
            assert!(!fresh(Some(stop), 30, 10, true).attempt_due(cap), "{:?} not fresh since the removal", stop);
        }
        assert!(fresh(Some(ConditionCov), 23, 23, false).attempt_due(cap), "ConditionCov right after a removal");
        assert!(!fresh(Some(ConditionCov), 22, 0, true).attempt_due(cap), "ConditionCov before h updates");
        for &stop in &[Numerical, EmptyStep, Cap] {
            assert!(!fresh(Some(stop), 100, 0, true).attempt_due(cap), "{:?}", stop);
        }

        for es in &mut [fresh(None, 0, 0, true), fresh(Some(TolFun), 23, 0, false), fresh(Some(ConditionCov), 23, 0, false)] {
            assert!(es.attempt_due(cap));
            es.steps = cap;
            assert!(!es.attempt_due(cap), "the cap wins: {:?}", es.stop);
        }

        let mut es = fresh(None, 0, 0, true);
        let mut rng = StdRng::seed_from_u64(23);
        es.ask(&mut rng).expect("not stopped");
        assert!(!es.prune_due, "starting a step expires a due attempt");
        es.prune_due = true;
        assert!(!es.attempt_due(cap), "never mid-step");
    }

    /// The spec's candidate by brute force: argmin |s_ij| over prunable i and all j (ties: lowest i,
    /// then lowest j), on a fresh decomposition of `c`, and its shifted mean.
    fn brute_candidate(es: &Cmaes, prunable: &[bool]) -> Option<(usize, DVector<f64>)> {
        let (_, b, eigenvalues) = decompose(&es.c, es.n).ok()?;
        let d = eigenvalues.map(f64::sqrt);
        let mut best: Option<(f64, usize, usize)> = None;
        for i in (0..es.n).filter(|&i| prunable[i]) {
            for j in 0..es.n {
                let s = -es.mean[i] / (b[(i, j)] * d[j]);
                if s.is_finite() && best.is_none_or(|(a, _, _)| s.abs() < a) {
                    best = Some((s.abs(), i, j));
                }
            }
        }
        let (_, i, j) = best?;
        let s = -es.mean[i] / (b[(i, j)] * d[j]);
        let mut m = &es.mean + b.column(j) * (s * d[j]);
        m[i] = 0.0;
        Some((i, m))
    }

    #[test]
    fn candidate_is_the_prunable_argmin() {
        let mut es = Cmaes::new(&[0.4, -0.7, 0.2], &[1.0; 3]);
        es.c = DMatrix::from_row_slice(3, 3, &[1.0, 0.6, 0.2, 0.6, 2.0, -0.5, 0.2, -0.5, 0.5]);
        let before = es.clone();

        let all = [true; 3];
        let cand = es.prune_candidate(&all).expect("a candidate");
        let (i, m) = brute_candidate(&es, &all).expect("brute force");
        assert_eq!(cand.coordinate, i);
        assert!(cand.mean.iter().zip(m.iter()).all(|(a, b)| close(*a, *b, 1e-12)), "{} vs {}", cand.mean, m);
        assert_eq!(cand.mean[i], 0.0);
        assert_eq!(es, before, "choosing never changes the tuner");

        let mut restricted = all;
        restricted[i] = false;
        let cand = es.prune_candidate(&restricted).expect("a candidate");
        let (j, m) = brute_candidate(&es, &restricted).expect("brute force");
        assert_ne!(cand.coordinate, i);
        assert_eq!(cand.coordinate, j);
        assert!(cand.mean.iter().zip(m.iter()).all(|(a, b)| close(*a, *b, 1e-12)));

        es.c = DMatrix::from_diagonal(&DVector::from_column_slice(&[1.0, 4.0, 0.25]));
        let cand = es.prune_candidate(&all).expect("a candidate");
        let mut expected = es.mean.clone();
        expected[cand.coordinate] = 0.0;
        assert_eq!(cand.mean, expected, "on a diagonal C only the coordinate itself moves");

        assert_eq!(es.prune_candidate(&[false; 3]), None);
    }

    #[test]
    fn candidate_that_overflows_f32_is_none() {
        let mut es = Cmaes::new(&[3e38, 3e38, 0.0], &[1.0; 3]);
        es.c = DMatrix::from_row_slice(3, 3, &[1.0, -0.9, 0.0, -0.9, 1.0, 0.0, 0.0, 0.0, 1.0]);
        let mask = [true, false, false];
        let (_, m) = brute_candidate(&es, &mask).expect("brute force");
        assert!(m.iter().all(|v| v.is_finite()), "precondition: finite in f64: {}", m);
        assert!(m.iter().any(|v| !(*v as f32).is_finite()), "precondition: not finite as f32: {}", m);
        assert_eq!(es.prune_candidate(&mask), None);
    }

    #[test]
    fn remove_conditions_on_the_removed_weights() {
        let mut es = Cmaes::new(&[0.5, -0.3, 0.8, 0.1], &[1.0; 4]);
        let mut rng = StdRng::seed_from_u64(24);
        for _ in 0..3 {
            let xs: Vec<DVector<f64>> = (0..es.lambda).map(|_| es.ask(&mut rng).expect("not stopped").1).collect();
            for (k, x) in xs.iter().enumerate() {
                es.tell(k, Some(sphere(x)));
            }
        }
        es.c = DMatrix::from_row_slice(4, 4, &[
            2.0, 0.3, -0.2, 0.1,
            0.3, 1.5, 0.4, -0.3,
            -0.2, 0.4, 1.0, 0.2,
            0.1, -0.3, 0.2, 0.8,
        ]);
        let stale = &es.b * DMatrix::from_diagonal(&es.d.map(|v| v * v)) * es.b.transpose();
        assert!((stale - &es.c).amax() > 1e-3, "precondition: the tuner's B, D are stale");
        es.falls = 42;
        es.prune_due = true;
        es.fresh_from = 1;
        es.tol_x = 3e-9;
        es.stop = Some(TuningStop::TolFun);
        assert!(!es.best_history.is_empty() && es.pc.amax() > 0.0, "precondition: non-trivial state");
        let cand = es.prune_candidate(&[false, true, false, false]).expect("a candidate");
        assert_eq!(cand.coordinate, 1);

        let inverse = es.c.clone().try_inverse().expect("SPD");
        for removed in [1..2, 1..3] {
            let kept: Vec<usize> = (0..4).filter(|k| !removed.contains(k)).collect();
            let mut e = es.clone();
            e.remove(removed.clone(), &cand);
            let expected_c = inverse.select_rows(kept.iter()).select_columns(kept.iter()).try_inverse().expect("SPD");
            let scale = expected_c.amax();
            assert!((&e.c - &expected_c).amax() <= 1e-9 * scale, "{:?}: c {} vs {}", removed, e.c, expected_c);
            let rebuilt = &e.b * DMatrix::from_diagonal(&e.d.map(|v| v * v)) * e.b.transpose();
            assert!((rebuilt - &e.c).amax() <= 1e-9 * scale, "{:?}: B·D²·Bᵀ", removed);
            assert_eq!(e.mean, cand.mean.select_rows(kept.iter()));
            assert_eq!(e.ps, es.ps.select_rows(kept.iter()));
            assert_eq!(e.pc, DVector::zeros(kept.len()));
            assert_eq!(e.eigen_at, e.updates);
            assert!(e.best_history.is_empty() && e.median_history.is_empty());
            assert_eq!((e.falls, e.prune_due, e.fresh_from, e.stop), (0, false, e.updates, None));
            assert_eq!(
                (e.sigma, e.sigma_bar, e.steps, e.updates, e.tol_x),
                (es.sigma, es.sigma_bar, es.steps, es.updates, 3e-9)
            );
            let fresh = Cmaes::new(&vec![0.0; kept.len()], &vec![1.0; kept.len()]);
            assert_eq!(
                (e.n, e.lambda, e.mu, &e.weights, e.mueff, e.cs, e.ds, e.cc, e.c1, e.cmu, e.chi_n),
                (fresh.n, fresh.lambda, fresh.mu, &fresh.weights, fresh.mueff, fresh.cs, fresh.ds, fresh.cc, fresh.c1, fresh.cmu, fresh.chi_n)
            );
            let values: Vec<Option<f64>> = (0..e.lambda).map(|k| Some(k as f64)).collect();
            step(&mut e, &mut rng, &values);
            assert_eq!(e.updates, es.updates + 1, "{:?}: the first update at the new size committed", removed);
            assert!(no_nan(&e));
        }
    }

    #[test]
    fn remove_repairs_ill_conditioning() {
        let (a, b) = (1e14, 1.0);
        let c = DMatrix::from_row_slice(3, 3, &[
            0.5 * (a + b), 0.5 * (b - a), 0.0,
            0.5 * (b - a), 0.5 * (a + b), 0.0,
            0.0, 0.0, 1.0,
        ]);
        let r = 0.5_f64.sqrt();
        let mut es = Cmaes::new(&[0.3, 0.2, 0.1], &[1.0; 3]);
        es.c = c.clone();
        let analytical = PruneCandidate {
            coordinate: 1,
            mean: DVector::from_column_slice(&[0.3, 0.0, 0.1]),
            b: DMatrix::from_row_slice(3, 3, &[r, r, 0.0, -r, r, 0.0, 0.0, 0.0, 1.0]),
            d: DVector::from_column_slice(&[1e7, 1.0, 1.0]),
        };
        es.remove(1..2, &analytical);
        assert_eq!(es.stop, None);
        assert!(close(es.c[(0, 0)], 2.0 * a * b / (a + b), 1e-6), "variance {}", es.c[(0, 0)]);

        let mut es = Cmaes::new(&[0.3, 0.2, 0.1], &[1.0; 3]);
        es.c = c;
        let cand = es.prune_candidate(&[false, true, false]).expect("a candidate");
        es.remove(1..2, &cand);
        assert_eq!(es.stop, None);
        let eigenvalues = es.c.clone().symmetric_eigen().eigenvalues;
        let condition = eigenvalues.max() / eigenvalues.min();
        assert!(condition < 10.0, "condition {} ({})", condition, eigenvalues);
    }

    #[test]
    fn repeated_pruning_reaches_the_redundant_core() {
        let mut rng = StdRng::seed_from_u64(42);
        let a = DMatrix::<f64>::from_fn(4, 10, |_, _| rng.sample(StandardNormal));
        let x_star = DVector::<f64>::from_fn(10, |_, _| rng.sample(StandardNormal)) * 10.0;
        let y = &a * &x_star;
        let cost = |kept: &[usize], x: &DVector<f64>| {
            let mut full = DVector::zeros(10);
            for (k, &slot) in kept.iter().enumerate() {
                full[slot] = x[k];
            }
            1.0 + (&a * full - &y).norm_squared()
        };
        let cap = 50_000;
        for seed in 1..=5 {
            let mut es = Cmaes::new(&[0.0; 10], &[0.1; 10]);
            let mut kept: Vec<usize> = (0..10).collect();
            let mut rng = StdRng::seed_from_u64(seed);
            let mut best = f64::INFINITY;
            let mut stops = Vec::new();
            let mut ended_on_rejection = false;
            loop {
                if es.attempt_due(cap) {
                    match es.prune_candidate(&vec![true; es.n]) {
                        Some(cand) => {
                            let e = cost(&kept, &cand.mean);
                            if e <= best + 0.001 * best.abs() {
                                let i = cand.coordinate;
                                es.remove(i..i + 1, &cand);
                                kept.remove(i);
                                best = e;
                                continue;
                            }
                            if es.stop.is_some() {
                                ended_on_rejection = true;
                                break;
                            }
                            es.prune_due = false;
                        }
                        None if es.stop.is_some() => break,
                        None => es.prune_due = false,
                    }
                }
                if es.stop.is_some() || es.steps >= cap {
                    break;
                }
                for _ in 0..es.lambda {
                    let (k, x) = es.ask(&mut rng).expect("not stopped");
                    let value = cost(&kept, &x);
                    best = best.min(value);
                    es.tell(k, Some(value));
                }
                if let Some(stop) = es.stop {
                    stops.push((es.steps, es.n, stop));
                }
            }
            let report = format!("seed {}: n {} kept {:?} best {} stops {:?} steps {}", seed, es.n, kept, best, stops, es.steps);
            assert_eq!(es.n, 4, "{}", report);
            assert!(ended_on_rejection, "{}", report);
            assert!(best <= 1.0 + 1e-6, "{}", report);
        }
    }

    #[test]
    fn failed_reduction_stops_numerical() {
        let es = Cmaes::new(&[0.3, 0.2, 0.1], &[1.0; 3]);
        let zero_row = PruneCandidate {
            coordinate: 0,
            mean: es.mean.clone(),
            b: DMatrix::from_row_slice(3, 3, &[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            d: DVector::from_element(3, 1.0),
        };
        let a = zero_row.b.select_rows([1, 2].iter());
        let svd = a.try_svd_unordered(true, false, f64::EPSILON, 3000).expect("converges");
        assert!(svd.singular_values.iter().any(|&v| v == 0.0), "precondition: a zero singular value: {}", svd.singular_values);
        let zero_d = PruneCandidate { d: DVector::from_column_slice(&[1.0, 0.0, 1.0]), b: DMatrix::identity(3, 3), ..zero_row.clone() };
        for cand in &[zero_row, zero_d] {
            let mut e = es.clone();
            e.remove(0..1, cand);
            let mut expected = es.clone();
            expected.stop = Some(TuningStop::Numerical);
            assert_eq!(e, expected, "{:?}", cand);
        }
    }
}
