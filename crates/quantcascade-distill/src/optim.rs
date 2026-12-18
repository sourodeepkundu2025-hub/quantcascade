//! Deterministic AdamW optimizer with cosine learning-rate schedule and global L2 gradient clipping.

use quantcascade_core::cross_reranker::{CrossRerankerFp32, CrossRerankerGrads};
use quantcascade_core::types::ModelConfig;

/// Optimizer & schedule hyperparameters.
#[derive(Debug, Clone)]
pub struct AdamWConfig {
    pub lr: f32,
    pub min_lr: f32,
    pub beta1: f32,
    pub beta2: f32,
    pub eps: f32,
    pub weight_decay: f32,
    pub grad_clip_norm: f32,
    pub total_steps: usize,
    pub warmup_steps: usize,
}

impl Default for AdamWConfig {
    fn default() -> Self {
        Self {
            lr: 4e-3,
            min_lr: 2e-4,
            beta1: 0.9,
            beta2: 0.999,
            eps: 1e-8,
            weight_decay: 1e-4,
            grad_clip_norm: 2.0,
            total_steps: 200,
            warmup_steps: 10,
        }
    }
}

/// First and second moment buffers for deterministic AdamW updates.
#[derive(Debug, Clone)]
pub struct AdamW {
    pub cfg: AdamWConfig,
    pub step_num: usize,
    m_wq: Vec<f32>,
    v_wq: Vec<f32>,
    m_wk: Vec<f32>,
    v_wk: Vec<f32>,
    m_w1: Vec<f32>,
    v_w1: Vec<f32>,
    m_b1: Vec<f32>,
    v_b1: Vec<f32>,
    m_w2: Vec<f32>,
    v_w2: Vec<f32>,
    m_b2: Vec<f32>,
    v_b2: Vec<f32>,
    m_wout: Vec<f32>,
    v_wout: Vec<f32>,
    m_bout: f32,
    v_bout: f32,
}

impl AdamW {
    pub fn new(model_cfg: &ModelConfig, cfg: AdamWConfig) -> Self {
        let f_in = model_cfg.mlp_input_dim();
        Self {
            cfg,
            step_num: 0,
            m_wq: vec![0.0; model_cfg.proj_dim * model_cfg.token_dim],
            v_wq: vec![0.0; model_cfg.proj_dim * model_cfg.token_dim],
            m_wk: vec![0.0; model_cfg.proj_dim * model_cfg.token_dim],
            v_wk: vec![0.0; model_cfg.proj_dim * model_cfg.token_dim],
            m_w1: vec![0.0; model_cfg.mlp_hidden1 * f_in],
            v_w1: vec![0.0; model_cfg.mlp_hidden1 * f_in],
            m_b1: vec![0.0; model_cfg.mlp_hidden1],
            v_b1: vec![0.0; model_cfg.mlp_hidden1],
            m_w2: vec![0.0; model_cfg.mlp_hidden2 * model_cfg.mlp_hidden1],
            v_w2: vec![0.0; model_cfg.mlp_hidden2 * model_cfg.mlp_hidden1],
            m_b2: vec![0.0; model_cfg.mlp_hidden2],
            v_b2: vec![0.0; model_cfg.mlp_hidden2],
            m_wout: vec![0.0; model_cfg.mlp_hidden2],
            v_wout: vec![0.0; model_cfg.mlp_hidden2],
            m_bout: 0.0,
            v_bout: 0.0,
        }
    }

    /// Cosine decay schedule with optional linear warmup.
    pub fn current_lr(&self) -> f32 {
        let step = self.step_num.max(1);
        if self.cfg.warmup_steps > 0 && step <= self.cfg.warmup_steps {
            return self.cfg.lr * (step as f32) / (self.cfg.warmup_steps as f32);
        }
        let decay_steps = self
            .cfg
            .total_steps
            .saturating_sub(self.cfg.warmup_steps)
            .max(1);
        let prog = ((step.saturating_sub(self.cfg.warmup_steps)) as f32 / (decay_steps as f32))
            .clamp(0.0, 1.0);
        let cosine = 0.5 * (1.0 + (std::f32::consts::PI * prog).cos());
        self.cfg.min_lr + (self.cfg.lr - self.cfg.min_lr) * cosine
    }

    /// Clip gradients by global L2 norm and apply one deterministic AdamW parameter step.
    pub fn step(&mut self, model: &mut CrossRerankerFp32, grads: &mut CrossRerankerGrads) -> f32 {
        self.step_num += 1;
        let norm = grads.l2_norm();
        if self.cfg.grad_clip_norm > 0.0 && norm > self.cfg.grad_clip_norm {
            grads.scale(self.cfg.grad_clip_norm / (norm + 1e-8));
        }

        let lr = self.current_lr();
        let b1 = self.cfg.beta1;
        let b2 = self.cfg.beta2;
        let eps = self.cfg.eps;
        let wd = self.cfg.weight_decay;
        let t = self.step_num as i32;
        let bc1 = 1.0 - b1.powi(t);
        let bc2 = 1.0 - b2.powi(t);

        update_tensor(
            &mut model.w_q,
            &grads.w_q,
            &mut self.m_wq,
            &mut self.v_wq,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            wd,
        );
        update_tensor(
            &mut model.w_k,
            &grads.w_k,
            &mut self.m_wk,
            &mut self.v_wk,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            wd,
        );
        update_tensor(
            &mut model.w1,
            &grads.w1,
            &mut self.m_w1,
            &mut self.v_w1,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            wd,
        );
        update_tensor(
            &mut model.b1,
            &grads.b1,
            &mut self.m_b1,
            &mut self.v_b1,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            0.0,
        );
        update_tensor(
            &mut model.w2,
            &grads.w2,
            &mut self.m_w2,
            &mut self.v_w2,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            wd,
        );
        update_tensor(
            &mut model.b2,
            &grads.b2,
            &mut self.m_b2,
            &mut self.v_b2,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            0.0,
        );
        update_tensor(
            &mut model.w_out,
            &grads.w_out,
            &mut self.m_wout,
            &mut self.v_wout,
            lr,
            b1,
            b2,
            bc1,
            bc2,
            eps,
            wd,
        );

        // Scalar bias b_out (no weight decay)
        let g = grads.b_out;
        self.m_bout = b1 * self.m_bout + (1.0 - b1) * g;
        self.v_bout = b2 * self.v_bout + (1.0 - b2) * g * g;
        let m_hat = self.m_bout / bc1;
        let v_hat = self.v_bout / bc2;
        model.b_out -= lr * m_hat / (v_hat.sqrt() + eps);

        lr
    }
}

#[allow(clippy::too_many_arguments)]
fn update_tensor(
    params: &mut [f32],
    grads: &[f32],
    m: &mut [f32],
    v: &mut [f32],
    lr: f32,
    b1: f32,
    b2: f32,
    bc1: f32,
    bc2: f32,
    eps: f32,
    wd: f32,
) {
    let one_m_b1 = 1.0 - b1;
    let one_m_b2 = 1.0 - b2;
    let decay = 1.0 - lr * wd;
    for i in 0..params.len() {
        let g = grads[i];
        let mi = b1 * m[i] + one_m_b1 * g;
        let vi = b2 * v[i] + one_m_b2 * g * g;
        m[i] = mi;
        v[i] = vi;
        let m_hat = mi / bc1;
        let v_hat = vi / bc2;
        let decayed = if wd > 0.0 {
            params[i] * decay
        } else {
            params[i]
        };
        params[i] = decayed - lr * m_hat / (v_hat.sqrt() + eps);
    }
}
