   

import math
from typing import List, Optional, Tuple, Dict

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

                                                                   
from .model_core import (
    ReVisitCore,
    MultiModalEncoderFiLM,
    MultiModalDecoderStructured,
    StructuredODEFunc,
    PerBinHazardHead,
    TauNetwork,
)


class PerBinMMSEHead(nn.Module):
                                                                          

    def __init__(
        self,
        d_z: int,
        d_clinical: int,
        d_hidden: int = 128,
        time_bins: Optional[List[int]] = None,
        mmse_feature_index: int = -1,
    ):
        super().__init__()
        self.mmse_feature_index = mmse_feature_index
        self.register_buffer(
            'time_bin_tensor',
            torch.tensor(time_bins or [12, 24, 36, 48, 60], dtype=torch.float32),
            persistent=False,
        )
        self.time_scale = float(max(time_bins or [12, 24, 36, 48, 60]))
        self.mlp = nn.Sequential(
            nn.Linear(d_z + 2 * d_clinical + 3, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(d_hidden // 2, 1),
        )

    def _mmse_values(self, clinical: torch.Tensor) -> torch.Tensor:
        if 0 <= self.mmse_feature_index < clinical.shape[-1]:
            return clinical[:, self.mmse_feature_index:self.mmse_feature_index + 1]
        return clinical.new_zeros(clinical.shape[0], 1)

    def forward(
        self,
        z_at_bins: torch.Tensor,
        baseline_clinical: torch.Tensor,
        last_clinical: torch.Tensor,
        return_delta: bool = False,
    ) -> torch.Tensor:
        B, K, _ = z_at_bins.shape
        baseline_exp = baseline_clinical.unsqueeze(1).expand(B, K, -1)
        last_exp = last_clinical.unsqueeze(1).expand(B, K, -1)

        time_bins = self.time_bin_tensor.to(z_at_bins.device)
        if time_bins.numel() != K:
            time_bins = torch.linspace(1.0, float(K), K, device=z_at_bins.device)
        time_exp = (time_bins.view(1, K, 1) / max(self.time_scale, 1.0)).expand(B, K, 1)

        baseline_mmse = self._mmse_values(baseline_clinical).unsqueeze(1).expand(B, K, 1)
        last_mmse = self._mmse_values(last_clinical).unsqueeze(1).expand(B, K, 1)

        x = torch.cat([
            z_at_bins.detach(),
            baseline_exp,
            last_exp,
            time_exp,
            baseline_mmse,
            last_mmse,
        ], dim=-1)
        delta = self.mlp(x)
        if return_delta:
            return delta.squeeze(-1)
        return (last_mmse + delta).squeeze(-1)


                                                              
                
                                                              

class TauNetworkWithUncertainty(nn.Module):
       

    def __init__(
        self,
        d_z: int,
        d_clinical: int,
        d_hidden: int = 64,
        anchored: bool = False,
    ):
        super().__init__()
        self.anchored = bool(anchored)
                              
        self.net = nn.Sequential(
            nn.Linear(d_z + d_clinical, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.SiLU(),
        )
        self.alpha_head = nn.Sequential(
            nn.Linear(d_hidden, 1),
            nn.Softplus(),
        )
        self.beta_head = nn.Linear(d_hidden, 1)

                              
                                                       
        self.log_sigma_base = nn.Parameter(torch.tensor(-1.0))

    def forward(self, z_baseline: torch.Tensor, clinical: torch.Tensor):
           
        x = torch.cat([z_baseline, clinical], dim=-1)
        h = self.net(x)
        alpha = self.alpha_head(h).squeeze(-1) + 0.5
        beta = self.beta_head(h).squeeze(-1)
        if self.anchored:
            alpha = alpha.clamp(max=2.0)
            beta = torch.zeros_like(beta)
        return alpha, beta

    def compute_tau(self, z_baseline: torch.Tensor, clinical: torch.Tensor,
                    t: torch.Tensor):
           
        alpha, beta = self.forward(z_baseline, clinical)
        tau = alpha * t + beta
        return tau, alpha, beta

    def compute_tau_with_uncertainty(
        self, z_baseline: torch.Tensor, clinical: torch.Tensor,
        t_months: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
           
        alpha, beta = self.forward(z_baseline, clinical)
        tau_mean = alpha * t_months + beta
        sigma_base = self.log_sigma_base.exp()
        sigma = sigma_base * (t_months / 12.0).clamp(min=0.1).sqrt()
        return tau_mean, sigma, alpha, beta


class HistoryTransformerStateEncoder(nn.Module):
                                                                         

    def __init__(
        self,
        d_state: int,
        d_model: int = 256,
        nhead: int = 4,
        num_layers: int = 1,
        dim_feedforward: Optional[int] = None,
        dropout: float = 0.1,
        time_mode: str = "absolute",
        pooling: str = "mean",
        residual_max: float = 1.0,
    ):
        super().__init__()
        if d_model % nhead != 0:
            raise ValueError(f"history transformer d_model={d_model} must be divisible by nhead={nhead}")
        dim_feedforward = dim_feedforward or (2 * d_model)
        if time_mode not in {"absolute", "relative_landmark"}:
            raise ValueError(f"unsupported history time mode: {time_mode}")
        if pooling not in {"mean", "last_query"}:
            raise ValueError(f"unsupported history pooling: {pooling}")
        self.time_mode = time_mode
        self.pooling = pooling
        self.residual_max = float(residual_max)
        if not 0.0 <= self.residual_max <= 1.0:
            raise ValueError("history residual_max must be in [0, 1]")
        self.d_model = int(d_model)
        self.input_proj = nn.Linear(d_state, d_model)
        self.time_proj = nn.Sequential(
            nn.Linear(1, d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.output_norm = nn.LayerNorm(d_model)
        self.output_proj = nn.Linear(d_model, d_state)
                                                                             
                                                                           
                                                                             
                                                                      
        self.pool_query = nn.Linear(d_model, d_model, bias=False)
        self.pool_key = nn.Linear(d_model, d_model, bias=False)
                                                                           
                                                                             
        self.recency_log_scale = nn.Parameter(torch.tensor(0.0))
        self.fusion_gate = nn.Sequential(
            nn.Linear(2 * d_state, d_state),
            nn.Sigmoid(),
        )
                                                           
        nn.init.constant_(self.fusion_gate[0].bias, -2.0)

    def forward(
        self,
        z_sequence: torch.Tensor,
        time_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        landmark_time: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        B, T, _ = z_sequence.shape
        time_values = torch.stack(time_sequence, dim=1).to(device=z_sequence.device, dtype=z_sequence.dtype)

        if mask is None:
            valid = torch.ones(B, T, device=z_sequence.device, dtype=z_sequence.dtype)
            padding_mask = None
        else:
            valid = mask.to(device=z_sequence.device, dtype=z_sequence.dtype)
            padding_mask = valid <= 0

        if self.time_mode == "relative_landmark":
            if landmark_time is None:
                                                                         
                                                                               
                reference_time = self._last_valid(
                    time_values.unsqueeze(-1), valid
                ).squeeze(-1)
            else:
                reference_time = landmark_time.to(
                    device=z_sequence.device, dtype=z_sequence.dtype
                ).reshape(-1)
            encoded_time = time_values - reference_time.unsqueeze(1)
        else:
            reference_time = self._last_valid(
                time_values.unsqueeze(-1), valid
            ).squeeze(-1)
            encoded_time = time_values

        x = self.input_proj(z_sequence)
        x = x + self.time_proj((encoded_time / 60.0).unsqueeze(-1))

        h = self.encoder(x, src_key_padding_mask=padding_mask)
        if self.pooling == "last_query":
            h_last = self._last_valid(h, valid)
            query = self.pool_query(h_last).unsqueeze(1)
            key = self.pool_key(h)
            scores = (query * key).sum(dim=-1) / math.sqrt(self.d_model)
            recency = (
                reference_time.unsqueeze(1) - time_values
            ).clamp(min=0.0) / 60.0
            scores = scores - F.softplus(self.recency_log_scale) * recency
            scores = scores.masked_fill(valid <= 0, torch.finfo(scores.dtype).min)
            attention = torch.softmax(scores, dim=1)
            pooled = (attention.unsqueeze(-1) * h).sum(dim=1)
        else:
            valid_exp = valid.unsqueeze(-1)
            pooled = (h * valid_exp).sum(dim=1) / valid_exp.sum(dim=1).clamp(min=1.0)
        z_history = self.output_proj(self.output_norm(pooled))
        z_last = self._last_valid(z_sequence, valid)
        gate = (
            self.fusion_gate(torch.cat([z_last, z_history], dim=-1))
            * self.residual_max
        )
        return z_history, gate

    @staticmethod
    def _last_valid(z_sequence: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        B, T, D = z_sequence.shape
        positions = torch.arange(T, device=z_sequence.device, dtype=torch.long).unsqueeze(0).expand(B, T)
        neg_ones = torch.full((B, T), -1, device=z_sequence.device, dtype=torch.long)
        last_idx = torch.where(valid.long() > 0, positions, neg_ones).max(dim=1).values.clamp(min=0)
        return z_sequence.gather(1, last_idx.view(B, 1, 1).expand(B, 1, D)).squeeze(1)


class DirectHistoryHazardHead(nn.Module):
       

    def __init__(
        self,
        d_z: int,
        d_clinical: int,
        d_hidden: int = 128,
        time_bins: Optional[List[int]] = None,
    ):
        super().__init__()
        self.d_clinical = int(d_clinical)
        if self.d_clinical < 0:
            raise ValueError("d_clinical must be non-negative")
        bins = list(time_bins or [12, 24, 36, 48, 60])
        self.register_buffer(
            'time_bin_tensor',
            torch.tensor(bins, dtype=torch.float32),
            persistent=False,
        )
        self.time_scale = float(max(bins))
        self.mlp = nn.Sequential(
            nn.Linear(d_z + d_clinical + 1, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(d_hidden, d_hidden // 2),
            nn.SiLU(),
            nn.Dropout(0.2),
            nn.Linear(d_hidden // 2, 1),
        )

    def forward_logits(
        self,
        z_history: torch.Tensor,
        clinical: torch.Tensor,
    ) -> torch.Tensor:
        batch_size = z_history.shape[0]
        bins = self.time_bin_tensor.to(
            device=z_history.device, dtype=z_history.dtype
        )
        n_bins = int(bins.numel())
        z_expanded = z_history.unsqueeze(1).expand(batch_size, n_bins, -1)
        time_expanded = (
            bins.view(1, n_bins, 1) / max(self.time_scale, 1.0)
        ).expand(batch_size, n_bins, 1)
        inputs = [z_expanded]
        if self.d_clinical:
            if clinical is None or clinical.shape[-1] != self.d_clinical:
                actual = None if clinical is None else int(clinical.shape[-1])
                raise ValueError(
                    "Direct-hazard clinical width mismatch: "
                    f"expected {self.d_clinical}, got {actual}"
                )
            inputs.append(
                clinical.unsqueeze(1).expand(batch_size, n_bins, -1)
            )
        inputs.append(time_expanded)
        return self.mlp(torch.cat(inputs, dim=-1)).squeeze(-1)

    def forward(
        self,
        z_history: torch.Tensor,
        clinical: torch.Tensor,
    ) -> torch.Tensor:
        return torch.sigmoid(self.forward_logits(z_history, clinical))


class PatientAdaptiveODEGate(nn.Module):
       

    def __init__(
        self,
        d_state: int,
        n_covariates: int,
        n_bins: int,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_state + n_covariates, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, n_bins),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(
        self,
        history_state: torch.Tensor,
        temporal_covariates: torch.Tensor,
    ) -> torch.Tensor:
                                                                           
                                                                          
        return self.net(torch.cat([
            history_state.detach(), temporal_covariates
        ], dim=-1))


class CausalCognitiveTrendAdapter(nn.Module):
       

    def __init__(
        self,
        n_features: int,
        d_state: int,
        hidden_dim: int = 32,
    ):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(4 * n_features, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, d_state),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, trend_features: torch.Tensor) -> torch.Tensor:
        return self.net(trend_features)


                                                              
                                 
                                                              

class ReVisitAD(ReVisitCore):
       

    def __init__(
        self,
        d_mri_latent: int = 512,
        d_clinical_latent: int = 128,
        d_roi_latent: int = 64,
        d_clinical: int = 47,
        d_roi: int = 20,
        d_hidden_ode: int = 256,
        n_layers_ode: int = 3,
        d_hidden_risk: int = 128,
        d_hidden_tau: int = 64,
        time_bins: List[int] = [12, 24, 36, 48, 60],
        mri_shape: tuple = (91, 109, 91),
        dropout: float = 0.1,
        use_film: bool = True,
        film_hidden: int = 64,
        clinical_self_mask_prob: float = 0.25,
        clinical_self_mask_allowed=None,
        clinical_impute_allowed=None,
        clinical_film_mask=None,
        use_tau_uncertainty: bool = True,
        use_mmse_head: bool = False,
        mmse_feature_index: int = -1,
        use_history_transformer: bool = False,
        history_transformer_dim: int = 256,
        history_transformer_heads: int = 4,
        history_transformer_layers: int = 1,
        history_transformer_dropout: float = 0.1,
        history_transformer_affects_tau: bool = False,
        history_time_mode: str = "absolute",
        history_pooling: str = "mean",
        history_residual_max: float = 1.0,
        ode_start_from_raw_last: bool = False,
        legacy_history_tau_routing: bool = False,
        encode_valid_visits_only: bool = False,
        use_modality_availability_gating: bool = False,
        use_anchored_tau: bool = False,
        use_gated_history_ode_hazard: bool = False,
        hazard_fusion_mode: str = "logit",
        history_ode_gate_init: float = -2.5,
        use_last_clinical_context: bool = False,
        hazard_heads_use_clinical_context: bool = True,
        use_patient_adaptive_ode_gate: bool = False,
        adaptive_ode_gate_hidden: int = 32,
        adaptive_ode_gate_min: float = 0.02,
        adaptive_ode_gate_max: float = 0.25,
        use_causal_cognitive_trends: bool = False,
        causal_cognitive_trend_indices: Optional[List[int]] = None,
        causal_cognitive_trend_hidden: int = 32,
        use_per_bin_temperature: bool = False,
        strict_disable_mri_branch: bool = False,
        strict_disable_roi_branch: bool = False,
        strict_disable_clinical_branch: bool = False,
    ):
                                         
        super().__init__(
            d_mri_latent=d_mri_latent,
            d_clinical_latent=d_clinical_latent,
            d_roi_latent=d_roi_latent,
            d_clinical=d_clinical,
            d_roi=d_roi,
            d_hidden_ode=d_hidden_ode,
            n_layers_ode=n_layers_ode,
            d_hidden_risk=d_hidden_risk,
            d_hidden_tau=d_hidden_tau,
            time_bins=time_bins,
            mri_shape=mri_shape,
            dropout=dropout,
            use_film=use_film,
            film_hidden=film_hidden,
            clinical_self_mask_prob=clinical_self_mask_prob,
            clinical_self_mask_allowed=clinical_self_mask_allowed,
            clinical_impute_allowed=clinical_impute_allowed,
            clinical_film_mask=clinical_film_mask,
        )

        self.use_tau_uncertainty = use_tau_uncertainty
        self.use_mmse_head = use_mmse_head
        self.mmse_feature_index = mmse_feature_index
        self.use_history_transformer = use_history_transformer
        self.history_time_mode = str(history_time_mode)
        self.history_pooling = str(history_pooling)
        self.history_residual_max = float(history_residual_max)
        if not 0.0 <= self.history_residual_max <= 1.0:
            raise ValueError("history_residual_max must be in [0, 1]")
        self.ode_start_from_raw_last = bool(ode_start_from_raw_last)
                                                                             
                                                                   
                                                                       
                                                                         
                                                                             
                                                                              
        self.legacy_history_tau_routing = bool(legacy_history_tau_routing)
        self.encode_valid_visits_only = bool(encode_valid_visits_only)
        self.use_modality_availability_gating = bool(
            use_modality_availability_gating
        )
        self.use_anchored_tau = bool(use_anchored_tau)
        self.history_transformer_affects_tau = bool(
            use_history_transformer and history_transformer_affects_tau
        )
        self.use_gated_history_ode_hazard = bool(
            use_history_transformer and use_gated_history_ode_hazard
        )
        self.hazard_fusion_mode = str(hazard_fusion_mode)
        if self.hazard_fusion_mode not in {"logit", "survival_geometric"}:
            raise ValueError(
                "hazard fusion mode must be 'logit' or 'survival_geometric'"
            )
        self.history_ode_gate_init = float(history_ode_gate_init)
        self.use_last_clinical_context = bool(use_last_clinical_context)
        self.hazard_heads_use_clinical_context = bool(
            hazard_heads_use_clinical_context
        )
        hazard_clinical_dim = (
            self.d_clinical_input
            if self.hazard_heads_use_clinical_context else 0
        )
        if not self.hazard_heads_use_clinical_context:
                                                                              
                                                                          
                                                            
            self.hazard_head = PerBinHazardHead(
                d_z=self.d_state,
                d_clinical=0,
                d_hidden=d_hidden_risk,
            )
        self.use_patient_adaptive_ode_gate = bool(
            self.use_gated_history_ode_hazard and use_patient_adaptive_ode_gate
        )
        self.adaptive_ode_gate_hidden = int(adaptive_ode_gate_hidden)
        self.adaptive_ode_gate_min = float(adaptive_ode_gate_min)
        self.adaptive_ode_gate_max = float(adaptive_ode_gate_max)
        if not 0.0 <= self.adaptive_ode_gate_min < self.adaptive_ode_gate_max <= 1.0:
            raise ValueError(
                "adaptive ODE gate bounds must satisfy 0 <= min < max <= 1"
            )
        self.use_causal_cognitive_trends = bool(use_causal_cognitive_trends)
        self.causal_cognitive_trend_indices = [
            int(index) for index in (causal_cognitive_trend_indices or [])
        ]
        self.causal_cognitive_trend_hidden = int(causal_cognitive_trend_hidden)
        if self.use_causal_cognitive_trends:
            if not self.causal_cognitive_trend_indices:
                raise ValueError(
                    "causal cognitive trends require at least one feature index"
                )
            if any(
                index < 0 or index >= self.d_clinical
                for index in self.causal_cognitive_trend_indices
            ):
                raise ValueError(
                    "causal cognitive trend indices must index the selected "
                    f"clinical vector of size {self.d_clinical}"
                )
            if self.causal_cognitive_trend_hidden <= 0:
                raise ValueError("causal cognitive trend hidden size must be positive")
            self.causal_cognitive_trend_adapter = CausalCognitiveTrendAdapter(
                n_features=len(self.causal_cognitive_trend_indices),
                d_state=self.d_state,
                hidden_dim=self.causal_cognitive_trend_hidden,
            )
            self.causal_cognitive_trend_scale_logit = nn.Parameter(
                torch.tensor(-2.2)
            )
        else:
            self.causal_cognitive_trend_adapter = None
            self.register_parameter(
                "causal_cognitive_trend_scale_logit", None
            )
        self.use_per_bin_temperature = bool(use_per_bin_temperature)
                                                                              
                                                                          
                                                                             
                                                                            
        self.strict_disable_mri_branch = bool(strict_disable_mri_branch)
        self.strict_disable_roi_branch = bool(strict_disable_roi_branch)
        self.strict_disable_clinical_branch = bool(
            strict_disable_clinical_branch
        )
        if self.use_per_bin_temperature:
                                                                              
                                                                          
            self.temperature = nn.Parameter(torch.ones(len(time_bins)))

                 
        if use_tau_uncertainty:
            self.tau_network = TauNetworkWithUncertainty(
                d_z=self.d_state,
                d_clinical=self.d_clinical_input,
                d_hidden=d_hidden_tau,
                anchored=self.use_anchored_tau,
            )
        else:
                                                                         
                                                            
            self.tau_network.anchored = self.use_anchored_tau

        if use_mmse_head:
            self.mmse_head = PerBinMMSEHead(
                d_z=self.d_state,
                d_clinical=self.d_clinical_input,
                d_hidden=d_hidden_risk,
                time_bins=time_bins,
                mmse_feature_index=mmse_feature_index,
            )

        if use_history_transformer:
            self.history_transformer = HistoryTransformerStateEncoder(
                d_state=self.d_state,
                d_model=history_transformer_dim,
                nhead=history_transformer_heads,
                num_layers=history_transformer_layers,
                dropout=history_transformer_dropout,
                time_mode=self.history_time_mode,
                pooling=self.history_pooling,
                residual_max=self.history_residual_max,
            )
        else:
            self.history_transformer = None

        if self.use_gated_history_ode_hazard:
            self.direct_history_hazard_head = DirectHistoryHazardHead(
                d_z=self.d_state,
                d_clinical=hazard_clinical_dim,
                d_hidden=d_hidden_risk,
                time_bins=time_bins,
            )
            self.history_ode_gate_logits = nn.Parameter(torch.full(
                (len(time_bins),), self.history_ode_gate_init,
                dtype=torch.float32,
            ))
            if self.use_patient_adaptive_ode_gate:
                self.patient_adaptive_ode_gate = PatientAdaptiveODEGate(
                    d_state=self.d_state,
                    n_covariates=7,
                    n_bins=len(time_bins),
                    hidden_dim=self.adaptive_ode_gate_hidden,
                )
            else:
                self.patient_adaptive_ode_gate = None
        else:
            self.direct_history_hazard_head = None
            self.register_parameter('history_ode_gate_logits', None)
            self.patient_adaptive_ode_gate = None

    def encode_sequence(
        self,
        mri_sequence: List[torch.Tensor],
        clinical_sequence: List[torch.Tensor],
        roi_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        mri_available_sequence: Optional[torch.Tensor] = None,
        roi_available_sequence: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
           
        if self.use_modality_availability_gating and (
            mri_available_sequence is None or roi_available_sequence is None
        ):
            raise KeyError(
                "Availability-aware encoding requires both "
                "mri_available_sequence and roi_available_sequence"
            )
        if not (
            self.strict_disable_mri_branch
            or self.strict_disable_roi_branch
            or self.strict_disable_clinical_branch
            or self.use_modality_availability_gating
            or (self.encode_valid_visits_only and mask is not None)
        ):
            return super().encode_sequence(
                mri_sequence,
                clinical_sequence,
                roi_sequence,
                mask=mask,
                mri_available_sequence=mri_available_sequence,
                roi_available_sequence=roi_available_sequence,
            )

        n_visits = len(mri_sequence)
        batch_size = mri_sequence[0].shape[0]
        mri_bt = torch.stack(mri_sequence, dim=0).transpose(0, 1).contiguous()
        clinical_bt = (
            torch.stack(clinical_sequence, dim=0)
            .transpose(0, 1)
            .contiguous()
        )
        roi_bt = torch.stack(roi_sequence, dim=0).transpose(0, 1).contiguous()

        mri_flat = mri_bt.view(batch_size * n_visits, *mri_bt.shape[2:])
        clinical_flat = clinical_bt.view(batch_size * n_visits, -1)
        roi_flat = roi_bt.view(batch_size * n_visits, -1)

        def flatten_availability(sequence, reference):
            if sequence is None:
                return None
            if isinstance(sequence, (list, tuple)):
                sequence = torch.stack(sequence, dim=1)
            return sequence.to(
                device=reference.device, dtype=reference.dtype
            ).reshape(batch_size * n_visits)

        mri_available_flat = flatten_availability(
            mri_available_sequence, mri_flat
        ) if self.use_modality_availability_gating else None
        roi_available_flat = flatten_availability(
            roi_available_sequence, roi_flat
        ) if self.use_modality_availability_gating else None

        if self.encode_valid_visits_only and mask is not None:
            valid_flat = mask.to(device=mri_flat.device).reshape(-1) > 0
        else:
            valid_flat = torch.ones(
                batch_size * n_visits,
                device=mri_flat.device,
                dtype=torch.bool,
            )
        valid_index = valid_flat.nonzero(as_tuple=False).squeeze(1)
        if valid_index.numel() == 0:
            raise ValueError("temporal batch contains no valid visits")

        mri_valid = mri_flat.index_select(0, valid_index)
        clinical_valid = clinical_flat.index_select(0, valid_index)
        roi_valid = roi_flat.index_select(0, valid_index)
        mri_available_valid = (
            mri_available_flat.index_select(0, valid_index)
            if mri_available_flat is not None else None
        )
        roi_available_valid = (
            roi_available_flat.index_select(0, valid_index)
            if roi_available_flat is not None else None
        )

        if not (
            self.strict_disable_mri_branch
            or self.strict_disable_roi_branch
            or self.strict_disable_clinical_branch
        ):
            z_mri_valid, z_clinical_valid, z_roi_valid = self.encoder(
                mri_valid,
                clinical_valid,
                roi_valid,
                mri_available=mri_available_valid,
                roi_available=roi_available_valid,
            )
        else:
            if self.strict_disable_mri_branch:
                z_mri_valid = clinical_valid.new_zeros(
                    valid_index.numel(), self.d_mri_latent
                )
            else:
                z_mri_valid = self.encoder._encode_available(
                    self.encoder.mri_encoder,
                    mri_valid,
                    mri_available_valid,
                    self.d_mri_latent,
                )

            if self.strict_disable_clinical_branch:
                z_clinical_valid = clinical_valid.new_zeros(
                    valid_index.numel(), self.d_clinical_latent
                )
            else:
                clinical_for_encoder = clinical_valid
                if self.encoder.use_film:
                    film_mri = (
                        torch.zeros_like(z_mri_valid)
                        if self.strict_disable_mri_branch else z_mri_valid
                    )
                    film_roi = (
                        torch.zeros_like(roi_valid)
                        if self.strict_disable_roi_branch else roi_valid
                    )
                    if roi_available_valid is not None:
                        film_roi = film_roi * roi_available_valid.unsqueeze(1)
                    film_context = torch.cat([film_mri, film_roi], dim=-1)
                    clinical_for_encoder = self.encoder.clinical_film(
                        clinical_for_encoder, film_context
                    )
                z_clinical_valid = self.encoder.clinical_encoder(
                    clinical_for_encoder
                )

            if self.strict_disable_roi_branch:
                z_roi_valid = clinical_valid.new_zeros(
                    valid_index.numel(), self.d_roi_latent
                )
            else:
                z_roi_valid = self.encoder._encode_available(
                    self.encoder.roi_encoder,
                    roi_valid,
                    roi_available_valid,
                    self.d_roi_latent,
                )

        def scatter_valid(value: torch.Tensor, width: int) -> torch.Tensor:
            full = value.new_zeros(batch_size * n_visits, width)
            return full.index_copy(0, valid_index, value)

        z_mri = scatter_valid(z_mri_valid, self.d_mri_latent)
        z_clinical = scatter_valid(z_clinical_valid, self.d_clinical_latent)
        z_roi = scatter_valid(z_roi_valid, self.d_roi_latent)

        def split_visits(value: torch.Tensor) -> List[torch.Tensor]:
            return list(
                value.view(batch_size, n_visits, -1)
                .transpose(0, 1)
                .unbind(0)
            )

        return (
            split_visits(z_mri),
            split_visits(z_clinical),
            split_visits(z_roi),
        )

    def _make_clinical_inputs(
        self,
        clinical_sequence: List[torch.Tensor],
        clinical_observed_sequence: Optional[List[torch.Tensor]] = None,
        denoise: bool = False,
    ):
        if not self.strict_disable_clinical_branch:
            return super()._make_clinical_inputs(
                clinical_sequence,
                clinical_observed_sequence,
                denoise=denoise,
            )
        completed_sequence = [
            torch.zeros_like(clinical) for clinical in clinical_sequence
        ]
        input_sequence = [
            clinical.new_zeros(clinical.shape[0], self.d_clinical_input)
            for clinical in clinical_sequence
        ]
        return (
            completed_sequence,
            input_sequence,
            clinical_sequence[0].new_tensor(0.0),
        )

    def _baseline_clinical_input(self, batch) -> torch.Tensor:
        clinical_input = super()._baseline_clinical_input(batch)
        if self.strict_disable_clinical_branch:
            return torch.zeros_like(clinical_input)
        return clinical_input

    def _fuse_history_state(
        self,
        z_sequence: torch.Tensor,
        z_last: torch.Tensor,
        time_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor],
        landmark_time: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not self.use_history_transformer or self.history_transformer is None:
            return z_last, None, None
        z_history, gate = self.history_transformer(
            z_sequence,
            time_sequence,
            mask,
            landmark_time=landmark_time,
        )
        z_fused = z_last + gate * z_history
        z_fused = F.layer_norm(z_fused, [z_fused.shape[-1]])
        return z_fused, z_history, gate

    def history_transformer_parameters(self):
        if self.history_transformer is None:
            return []
        return list(self.history_transformer.parameters())

    def gated_history_ode_parameters(self):
        if not self.use_gated_history_ode_hazard:
            return []
        return (
            list(self.direct_history_hazard_head.parameters())
            + [self.history_ode_gate_logits]
            + (
                list(self.patient_adaptive_ode_gate.parameters())
                if self.patient_adaptive_ode_gate is not None else []
            )
        )

    def causal_cognitive_trend_parameters(self):
        if self.causal_cognitive_trend_adapter is None:
            return []
        return (
            list(self.causal_cognitive_trend_adapter.parameters())
            + [self.causal_cognitive_trend_scale_logit]
        )

    def _causal_cognitive_trend_features(
        self,
        batch: Dict,
        time_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
                                                                                  
        values = torch.stack(batch["clinical_sequence"], dim=1)
        times = torch.stack(time_sequence, dim=1).to(
            device=values.device, dtype=values.dtype
        )
        if mask is None:
            visit_valid = times >= 0
        else:
            visit_valid = mask.to(device=values.device) > 0

        index = torch.as_tensor(
            self.causal_cognitive_trend_indices,
            device=values.device,
            dtype=torch.long,
        )
        selected = values.index_select(2, index)
        selected = torch.nan_to_num(selected, nan=0.0, posinf=0.0, neginf=0.0)

        observed_sequence = batch.get("clinical_observed_sequence")
        if observed_sequence is None:
            observed = torch.ones_like(selected)
        else:
            observed = torch.stack(observed_sequence, dim=1).to(
                device=values.device, dtype=values.dtype
            ).index_select(2, index)
        valid = visit_valid.unsqueeze(-1) & (observed > 0.5)

        batch_size, n_visits, n_features = selected.shape
        positions = torch.arange(
            n_visits, device=values.device, dtype=torch.long
        ).view(1, n_visits, 1).expand(batch_size, n_visits, n_features)
        first_index = torch.where(
            valid, positions, torch.full_like(positions, n_visits)
        ).min(dim=1).values
        last_index = torch.where(
            valid, positions, torch.full_like(positions, -1)
        ).max(dim=1).values
        counts = valid.sum(dim=1)
        has_pair = (counts >= 2) & (last_index > first_index)
        safe_first = first_index.clamp(min=0, max=n_visits - 1)
        safe_last = last_index.clamp(min=0, max=n_visits - 1)

        first_value = selected.gather(
            1, safe_first.unsqueeze(1)
        ).squeeze(1)
        last_value = selected.gather(
            1, safe_last.unsqueeze(1)
        ).squeeze(1)
        expanded_times = times.unsqueeze(-1).expand(
            batch_size, n_visits, n_features
        )
        first_time = expanded_times.gather(
            1, safe_first.unsqueeze(1)
        ).squeeze(1)
        last_time = expanded_times.gather(
            1, safe_last.unsqueeze(1)
        ).squeeze(1)

        span_months = (last_time - first_time).clamp(min=0.0)
        has_pair = has_pair & (span_months >= 1.0)
        delta = torch.where(
            has_pair, last_value - first_value, torch.zeros_like(last_value)
        ).clamp(min=-5.0, max=5.0)
        annualized_slope = torch.where(
            has_pair,
            delta / (span_months / 12.0).clamp(min=0.25),
            torch.zeros_like(delta),
        ).clamp(min=-3.0, max=3.0)
        observed_span = torch.where(
            has_pair,
            (span_months / 60.0).clamp(max=1.0),
            torch.zeros_like(span_months),
        )
        observation_fraction = (
            counts.to(dtype=values.dtype)
            / visit_valid.sum(dim=1).clamp(min=1).to(
                dtype=values.dtype
            ).unsqueeze(1)
        ).clamp(0.0, 1.0)

        return torch.stack(
            [delta, annualized_slope, observed_span, observation_fraction],
            dim=-1,
        ).reshape(batch_size, 4 * n_features)

    def _apply_causal_cognitive_trends(
        self,
        z_state: torch.Tensor,
        batch: Dict,
        time_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor], Optional[torch.Tensor]]:
        if (
            self.causal_cognitive_trend_adapter is None
            or self.strict_disable_clinical_branch
        ):
            return z_state, None, None
        trend_features = self._causal_cognitive_trend_features(
            batch, time_sequence, mask
        )
        trend_residual = self.causal_cognitive_trend_adapter(trend_features)
        trend_scale = torch.sigmoid(
            self.causal_cognitive_trend_scale_logit
        )
        z_augmented = F.layer_norm(
            z_state + trend_scale * trend_residual,
            [z_state.shape[-1]],
        )
        return z_augmented, trend_features, trend_scale

    def _adaptive_gate_covariates(
        self,
        batch: Dict,
        time_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
                                                                          
        times = torch.stack(time_sequence, dim=1)
        if mask is None:
            valid = times >= 0
        else:
            valid = mask.to(device=times.device) > 0
        valid_float = valid.to(dtype=times.dtype)
        counts = valid_float.sum(dim=1).clamp(min=1.0)

        large = torch.full_like(times, float('inf'))
        small = torch.full_like(times, -float('inf'))
        first_time = torch.where(valid, times, large).min(dim=1).values
        last_time = torch.where(valid, times, small).max(dim=1).values
        span = (last_time - first_time).clamp(min=0.0)

        if times.shape[1] < 2:
                                                                              
                                                                          
                                                                    
            recent_gap = torch.zeros_like(last_time)
            gap_mean = torch.zeros_like(last_time)
            gap_std = torch.zeros_like(last_time)
        else:
            pair_valid = valid[:, 1:] & valid[:, :-1]
            gaps = (times[:, 1:] - times[:, :-1]).clamp(min=0.0)
            pair_float = pair_valid.to(dtype=times.dtype)
            gap_count = pair_float.sum(dim=1).clamp(min=1.0)
            gap_mean = (gaps * pair_float).sum(dim=1) / gap_count
            centered = (gaps - gap_mean.unsqueeze(1)) * pair_float
            gap_std = torch.sqrt(
                centered.square().sum(dim=1) / gap_count + 1e-8
            )
            positions = torch.arange(
                gaps.shape[1], device=times.device, dtype=torch.long
            ).unsqueeze(0).expand_as(gaps)
            last_pair_index = torch.where(
                pair_valid, positions, torch.full_like(positions, -1)
            ).max(dim=1).values
            recent_gap = torch.zeros_like(last_time)
            has_gap = last_pair_index >= 0
            if has_gap.any():
                recent_gap[has_gap] = gaps[has_gap].gather(
                    1, last_pair_index[has_gap].unsqueeze(1)
                ).squeeze(1)

        observed_sequence = batch.get('clinical_observed_sequence')
        if self.strict_disable_clinical_branch or observed_sequence is None:
            missing_fraction = torch.zeros_like(last_time)
        else:
            observed = torch.stack(observed_sequence, dim=1).to(
                device=times.device, dtype=times.dtype
            )
            observed_total = (
                observed * valid_float.unsqueeze(-1)
            ).sum(dim=(1, 2))
            possible = counts * observed.shape[-1]
            missing_fraction = 1.0 - observed_total / possible.clamp(min=1.0)

        landmark = batch.get('landmark_time')
        if landmark is None:
            landmark_gap = torch.zeros_like(last_time)
        else:
            landmark_gap = (
                landmark.to(device=times.device, dtype=times.dtype).reshape(-1)
                - last_time
            ).clamp(min=0.0)

        return torch.stack([
            counts / max(float(times.shape[1]), 1.0),
            span / 60.0,
            recent_gap / 12.0,
            gap_mean / 12.0,
            gap_std / 12.0,
            missing_fraction.clamp(0.0, 1.0),
            landmark_gap / 12.0,
        ], dim=1)

    def _stage3_clinical_context(
        self,
        z_clin_sequence: List[torch.Tensor],
        clinical_input_sequence: List[torch.Tensor],
        batch: Dict,
        mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor]:
                                                                               
        if self.strict_disable_clinical_branch:
            return (
                torch.zeros_like(z_clin_sequence[0]).detach(),
                torch.zeros_like(clinical_input_sequence[0]),
            )
        if not self.use_last_clinical_context:
            return z_clin_sequence[0].detach(), self._baseline_clinical_input(batch)

        z_clin_stack = torch.stack(z_clin_sequence, dim=1)
        clinical_stack = torch.stack(clinical_input_sequence, dim=1)
        if mask is None:
            return z_clin_stack[:, -1].detach(), clinical_stack[:, -1]
        return (
            self._get_last_valid_token(z_clin_stack, mask).detach(),
            self._get_last_valid_token(clinical_stack, mask),
        )

    def _combine_history_and_ode_hazards(
        self,
        z_history_state: torch.Tensor,
        z_at_bins: torch.Tensor,
        clinical_context: torch.Tensor,
        adaptive_gate_covariates: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
           
                                                                         
                                                                           
                                                            
        ode_logit = self.hazard_head.forward_logits(
            z_at_bins, clinical_context
        )
        ode_hazard_raw = torch.sigmoid(ode_logit)
        diagnostics = {
            'ode_hazard_raw': ode_hazard_raw,
        }

        if self.use_gated_history_ode_hazard:
            direct_logit = self.direct_history_hazard_head.forward_logits(
                z_history_state, clinical_context
            )
            global_gate = torch.sigmoid(
                self.history_ode_gate_logits
            ).view(1, -1)
            gate_delta = None
            if self.patient_adaptive_ode_gate is not None:
                if adaptive_gate_covariates is None:
                    raise RuntimeError(
                        "Adaptive ODE gate requires prediction-origin covariates"
                    )
                gate_delta = self.patient_adaptive_ode_gate(
                    z_history_state, adaptive_gate_covariates
                )
                gate = torch.sigmoid(
                    self.history_ode_gate_logits.view(1, -1) + gate_delta
                ).clamp(
                    min=self.adaptive_ode_gate_min,
                    max=self.adaptive_ode_gate_max,
                )
            else:
                gate = global_gate
            diagnostics.update({
                'direct_hazard_raw': torch.sigmoid(direct_logit),
                'history_ode_gate': gate.expand_as(direct_logit),
                'history_ode_gate_global': global_gate.expand_as(direct_logit),
                'history_ode_gate_delta': gate_delta,
            })
            temperature = self.temperature.clamp(min=0.1).view(1, -1)
            if self.hazard_fusion_mode == "survival_geometric":
                direct_hazard = torch.sigmoid(direct_logit / temperature)
                ode_hazard = torch.sigmoid(ode_logit / temperature)
                direct_log_survival = torch.log1p(
                    -direct_hazard.clamp(max=1.0 - 1e-6)
                )
                ode_log_survival = torch.log1p(
                    -ode_hazard.clamp(max=1.0 - 1e-6)
                )
                mixed_log_survival = (
                    direct_log_survival
                    + gate * (ode_log_survival - direct_log_survival)
                )
                hazard = -torch.expm1(mixed_log_survival)
            else:
                combined_logit = (
                    direct_logit + gate * (ode_logit - direct_logit)
                )
                hazard = torch.sigmoid(combined_logit / temperature)
        else:
            hazard = torch.sigmoid(
                ode_logit / self.temperature.clamp(min=0.1).view(1, -1)
            )
        return hazard, diagnostics

    def _history_tau_enabled(self) -> bool:
        return bool(
            self.history_transformer_affects_tau
            and self.use_history_transformer
            and self.history_transformer is not None
        )

    def _stage3_tau_state(
        self,
        z_last: torch.Tensor,
        z_last_raw: torch.Tensor,
        ode_initial_state: torch.Tensor,
    ) -> torch.Tensor:
                                                                            
        if self.legacy_history_tau_routing:
            return (
                z_last
                if self.history_transformer_affects_tau
                else z_last_raw
            )
        return ode_initial_state

    def _apply_history_tau_context(
        self,
        z_reference: torch.Tensor,
        z_history: Optional[torch.Tensor],
        history_gate: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if z_history is None or history_gate is None:
            return z_reference
        z_tau = z_reference + history_gate * z_history
        return F.layer_norm(z_tau, [z_tau.shape[-1]])

                                                                   

    def forward_stage2_tau(self, batch):
           
        mri_sequence = batch['mri_sequence']
        clinical_sequence = batch['clinical_sequence']
        _, clinical_input_sequence, _ = self._make_clinical_inputs(
            clinical_sequence, batch.get('clinical_observed_sequence', None),
            denoise=False,
        )
        roi_sequence = batch['roi_sequence']
        time_sequence = batch['time_sequence']
        mask = batch.get('mask_sequence', None)
        mri_available = (
            batch.get('mri_available_sequence')
            if self.use_modality_availability_gating else None
        )
        roi_available = (
            batch.get('roi_available_sequence')
            if self.use_modality_availability_gating else None
        )

        with torch.no_grad():
            z_mri_seq, z_clin_seq, z_roi_seq = self.encode_sequence(
                mri_sequence, clinical_input_sequence, roi_sequence, mask=mask,
                mri_available_sequence=mri_available,
                roi_available_sequence=roi_available,
            )
        z_mri_seq = [z.detach() for z in z_mri_seq]
        z_clin_seq = [z.detach() for z in z_clin_seq]
        z_roi_seq = [z.detach() for z in z_roi_seq]
        z_state_seq = [
            self._concat_state(z_mri_seq[t], z_clin_seq[t], z_roi_seq[t])
            for t in range(len(z_mri_seq))
        ]
        z_sequence = torch.stack(z_state_seq, dim=1)
        history_tau_enabled = self._history_tau_enabled()
        if history_tau_enabled:
            z_history, history_gate = self.history_transformer(
                z_sequence,
                time_sequence,
                mask,
                landmark_time=batch.get('landmark_time', None),
            )
        else:
            z_history, history_gate = None, None

                                                                             
        clinical_input = self._baseline_clinical_input(batch)

                                             
        ode_loss = self.compute_ode_loss(
            z_mri_seq, z_clin_seq, z_roi_seq, time_sequence, mask,
            use_tau=True, clinical_raw=clinical_input,
            mri_available_sequence=mri_available,
            roi_available_sequence=roi_available,
        )

                                        
        z_baseline = z_state_seq[0]
        z_baseline_tau = self._apply_history_tau_context(
            z_baseline, z_history, history_gate
        )
        alpha, beta = self.tau_network(z_baseline_tau, clinical_input)
        tau_reg = ((alpha - 1.0) ** 2).mean() + (beta ** 2).mean()

                                               
        tau_nll = torch.tensor(0.0, device=ode_loss.device, requires_grad=True)
        if self.use_tau_uncertainty:
            T = len(time_sequence)
            nll_terms = []
            for i in range(T - 1):
                t_i = time_sequence[i]
                t_j = time_sequence[i + 1]

                if mask is not None:
                    valid = (mask[:, i] > 0) & (mask[:, i + 1] > 0)
                    if not valid.any():
                        continue
                    dt_true = (t_j[valid] - t_i[valid])
                    z_i = z_state_seq[i][valid]
                    if history_tau_enabled:
                        z_i = self._apply_history_tau_context(
                            z_i, z_history[valid], history_gate[valid]
                        )
                    clin_i = clinical_input[valid]
                else:
                    dt_true = t_j - t_i
                    z_i = z_state_seq[i]
                    if history_tau_enabled:
                        z_i = self._apply_history_tau_context(
                            z_i, z_history, history_gate
                        )
                    clin_i = clinical_input

                if z_i.shape[0] == 0:
                    continue

                             
                tau_mean, sigma, _, _ = self.tau_network.compute_tau_with_uncertainty(
                    z_i, clin_i, dt_true,
                )
                sigma_clamped = sigma.clamp(min=0.1)
                                                 
                nll = 0.5 * ((dt_true - tau_mean) / sigma_clamped) ** 2 + sigma_clamped.log()
                nll_terms.append(nll.mean())

            if nll_terms:
                tau_nll = torch.stack(nll_terms).mean()

        return {
            'ode_loss': ode_loss,
            'tau_reg_loss': tau_reg,
            'tau_nll_loss': tau_nll,
            'alpha_mean': alpha.mean().item(),
            'alpha_std': alpha.std(unbiased=False).item(),
            'beta_mean': beta.mean().item(),
            'history_tau_enabled': history_tau_enabled,
            'sigma_base': self.tau_network.log_sigma_base.exp().item()
                if self.use_tau_uncertainty else 0.0,
        }

                                                                      

    def forward_stage3(self, batch):
        if not self.use_history_transformer:
            out = super().forward_stage3(batch)
        else:
            mri_sequence = batch['mri_sequence']
            clinical_sequence = batch['clinical_sequence']
            _, clinical_input_sequence, _ = self._make_clinical_inputs(
                clinical_sequence,
                batch.get('clinical_observed_sequence', None),
                denoise=False,
            )
            roi_sequence = batch['roi_sequence']
            time_sequence = batch['time_sequence']
            mask = batch.get('mask_sequence', None)
            mri_available = (
                batch.get('mri_available_sequence')
                if self.use_modality_availability_gating else None
            )
            roi_available = (
                batch.get('roi_available_sequence')
                if self.use_modality_availability_gating else None
            )

                                                                                      
            with torch.no_grad():
                z_mri_seq, z_clin_seq, z_roi_seq = self.encode_sequence(
                    mri_sequence, clinical_input_sequence, roi_sequence, mask=mask,
                    mri_available_sequence=mri_available,
                    roi_available_sequence=roi_available,
                )

            z_state_seq = [
                self._concat_state(zm, zc, zr)
                for zm, zc, zr in zip(z_mri_seq, z_clin_seq, z_roi_seq)
            ]
            z_sequence = torch.stack(z_state_seq, dim=1)
            z_last_raw = self._get_last_valid_token(z_sequence, mask)
            landmark_time = batch.get('landmark_time', None)
            z_last, z_history, history_gate = self._fuse_history_state(
                z_sequence,
                z_last_raw,
                time_sequence,
                mask,
                landmark_time=landmark_time,
            )
            z_last, cognitive_trend_features, cognitive_trend_scale = (
                self._apply_causal_cognitive_trends(
                    z_last, batch, time_sequence, mask
                )
            )

            clinical_condition_latent, clinical_input = (
                self._stage3_clinical_context(
                    z_clin_seq, clinical_input_sequence, batch, mask
                )
            )
            last_time = self._get_last_valid_time(time_sequence, mask)
            ode_initial_state = (
                z_last_raw if self.ode_start_from_raw_last else z_last
            )
                                                                          
                                                                          
            tau_state = self._stage3_tau_state(
                z_last, z_last_raw, ode_initial_state
            )

            z_at_bins = self._ode_extrapolate_to_bins(
                ode_initial_state,
                clinical_condition_latent,
                clinical_input,
                last_time,
                landmark_time=landmark_time,
                tau_state=tau_state,
            )

            adaptive_gate_covariates = (
                self._adaptive_gate_covariates(batch, time_sequence, mask)
                if self.patient_adaptive_ode_gate is not None else None
            )

            hazard, hazard_diagnostics = self._combine_history_and_ode_hazards(
                z_last, z_at_bins, clinical_input,
                adaptive_gate_covariates=adaptive_gate_covariates,
            )
            out = {
                'hazard': hazard,
                'z_last': z_last,
                'z_last_raw': z_last_raw,
                'ode_initial_state': ode_initial_state,
                'z_history': z_history,
                'history_gate': history_gate,
                'causal_cognitive_trend_features': cognitive_trend_features,
                'causal_cognitive_trend_scale': cognitive_trend_scale,
                'z_at_bins': z_at_bins,
                'stage3_clinical_context': clinical_input,
            }
            out.update(hazard_diagnostics)
        if self.use_mmse_head:
            _, clinical_input_sequence, _ = self._make_clinical_inputs(
                batch['clinical_sequence'],
                batch.get('clinical_observed_sequence', None),
                denoise=False,
            )
            baseline_input = clinical_input_sequence[0]
            mask = batch.get('mask_sequence', None)
            if mask is not None:
                clinical_stack = torch.stack(clinical_input_sequence, dim=1)
                last_input = self._get_last_valid_token(clinical_stack, mask)
            else:
                last_input = clinical_input_sequence[-1]
            if self.strict_disable_clinical_branch:
                baseline_input = torch.zeros_like(baseline_input)
                last_input = torch.zeros_like(last_input)
            mmse_delta = self.mmse_head(
                out['z_at_bins'],
                baseline_input,
                last_input,
                return_delta=True,
            )
            baseline_mmse = self.mmse_head._mmse_values(baseline_input).expand(-1, mmse_delta.shape[1])
            last_mmse = self.mmse_head._mmse_values(last_input).expand(-1, mmse_delta.shape[1])
            out['mmse_delta_pred'] = mmse_delta
                                                                           
                                                                           
                                               
            if batch.get('landmark_time', None) is not None:
                landmark_mmse = batch.get('mmse_baseline_gt', None)
                if landmark_mmse is not None:
                    landmark_mmse = landmark_mmse.to(
                        device=mmse_delta.device, dtype=mmse_delta.dtype
                    ).reshape(-1, 1)
                    out['mmse_pred'] = landmark_mmse + mmse_delta
                else:
                    out['mmse_pred'] = last_mmse + mmse_delta
            else:
                out['mmse_pred'] = baseline_mmse + mmse_delta
            out['mmse_pred_from_last'] = last_mmse + mmse_delta
        return out

                                                                  

    def _ode_extrapolate_to_bins(
        self,
        z_last: torch.Tensor,
        baseline_clin_latent: torch.Tensor,
        clinical_raw: torch.Tensor,
        last_time: Optional[torch.Tensor] = None,
        tau_offsets: Optional[torch.Tensor] = None,
        landmark_time: Optional[torch.Tensor] = None,
        tau_state: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
           
        from torchdiffeq import odeint

        device = z_last.device
        K = len(self.time_bins)

                            
        tau_context = z_last if tau_state is None else tau_state
        alpha, beta = self.tau_network(tau_context.detach(), clinical_raw)

        z_list = []
        for k, t_month in enumerate(self.time_bins):
            t_raw = torch.full((z_last.shape[0],), float(t_month), device=device)
            if landmark_time is not None:
                origin = landmark_time.to(device=device, dtype=t_raw.dtype).reshape(-1)
                if last_time is None:
                    gap_to_landmark = torch.zeros_like(origin)
                else:
                    gap_to_landmark = (
                        origin - last_time.to(device=device, dtype=t_raw.dtype).reshape(-1)
                    ).clamp(min=0.0)
                                                                          
                                                                            
                                                                    
                duration = gap_to_landmark + t_raw
                tau_t = alpha * duration + beta
            else:
                                                       
                tau_t = alpha * t_raw + beta        

                       
            if tau_offsets is not None:
                tau_t = tau_t + tau_offsets[:, k]

                                   
            if landmark_time is not None:
                dt_year = (tau_t / 12.0).clamp(0.05, 5.0)
            elif last_time is not None:
                dt_year = ((tau_t - last_time) / 12.0).clamp(0.05, 5.0)
            else:
                dt_year = (tau_t / 12.0).clamp(0.05, 5.0)

                      
            t_norm = torch.full((z_last.shape[0], 1), float(t_month) / 60.0, device=device)
            time_cond = self.time_embed(t_norm)
            condition = baseline_clin_latent + time_cond

                       
            z_in = F.layer_norm(z_last, [z_last.shape[-1]])
            dt_buckets = (dt_year * 10).round() / 10
            dt_buckets = dt_buckets.clamp(min=0.1)

            z_t = torch.zeros_like(z_last)
            for dt_val in dt_buckets.unique():
                idx = (dt_buckets == dt_val).nonzero(as_tuple=True)[0]
                self.ode_func.set_condition(condition[idx])
                t_span = torch.tensor([0.0, dt_val.item()], dtype=torch.float32, device=device)
                z_pred = odeint(
                    self.ode_func, z_in[idx], t_span,
                    method='euler', options={'step_size': 0.01}
                )[-1]
                z_t[idx] = z_pred

                    
            nan_mask = torch.isnan(z_t).any(dim=-1) | torch.isinf(z_t).any(dim=-1)
            if nan_mask.any():
                z_t[nan_mask] = z_in[nan_mask]

            z_list.append(z_t)

        self.ode_func.set_condition(None)
        return torch.stack(z_list, dim=1)                   

    def temperature_values(self):
        values = self.temperature.detach().cpu().reshape(-1).tolist()
        return values if self.use_per_bin_temperature else float(values[0])

    def calibrate_temperature(
        self,
        val_loader,
        device,
        max_iter: int = 50,
        l2_weight: float = 0.0,
        smooth_weight: float = 0.0,
    ):
                                                                                
        self.eval()
        original_requires_grad = {
            name: parameter.requires_grad
            for name, parameter in self.named_parameters()
        }
        for parameter in self.parameters():
            parameter.requires_grad = False

                                                                          
                                                      
        with torch.no_grad():
            self.temperature.fill_(1.0)

        all_logits = []
        all_events = []
        all_times = []
        all_weights = []
        with torch.no_grad():
            for batch in val_loader:
                batch = {
                    key: [
                        value.to(device) if isinstance(value, torch.Tensor) else value
                        for value in values
                    ] if isinstance(values, list)
                    else values.to(device) if isinstance(values, torch.Tensor)
                    else values
                    for key, values in batch.items()
                }
                outputs = self.forward_stage3(batch)
                all_logits.append(torch.logit(
                    outputs['hazard'].clamp(1e-6, 1 - 1e-6)
                ).detach())
                all_events.append(batch['event'].detach())
                all_times.append(batch['event_time'].detach())
                all_weights.append(batch.get(
                    'sample_weight',
                    torch.ones_like(batch['event_time'], dtype=torch.float32),
                ).detach())

        logits = torch.cat(all_logits)
        events = torch.cat(all_events)
        event_times = torch.cat(all_times)
        weights = torch.cat(all_weights).to(device=device, dtype=logits.dtype)
        n_temperature = len(self.time_bins) if self.use_per_bin_temperature else 1
        log_temperature = nn.Parameter(torch.zeros(n_temperature, device=device))
        optimizer = torch.optim.LBFGS(
            [log_temperature], lr=0.05, max_iter=max_iter,
            line_search_fn='strong_wolfe',
        )
        time_bins_tensor = torch.tensor(
            self.time_bins, dtype=torch.float32, device=device
        )

        def closure():
            optimizer.zero_grad()
            temperature = log_temperature.exp().clamp(min=0.1, max=10.0)
            scaled_hazard = torch.sigmoid(logits / temperature.view(1, -1))
            survival = torch.cumprod(
                1.0 - scaled_hazard.clamp(1e-6, 1 - 1e-6), dim=1
            )
            survival_prev = torch.cat([
                torch.ones(survival.shape[0], 1, device=device),
                survival[:, :-1],
            ], dim=1)
            per_sample_loss = torch.zeros_like(
                event_times, dtype=scaled_hazard.dtype
            )
            event_mask = events > 0
            if event_mask.any():
                event_bin = torch.bucketize(
                    event_times[event_mask], time_bins_tensor, right=False
                ).clamp(0, len(self.time_bins) - 1).long()
                hazard_at_event = scaled_hazard[event_mask].gather(
                    1, event_bin.unsqueeze(1)
                ).squeeze(1)
                survival_before = survival_prev[event_mask].gather(
                    1, event_bin.unsqueeze(1)
                ).squeeze(1)
                per_sample_loss[event_mask] = -torch.log(
                    (hazard_at_event * survival_before).clamp(min=1e-8)
                )
            censor_mask = ~event_mask
            if censor_mask.any():
                survival_with_origin = torch.cat([
                    torch.ones(survival.shape[0], 1, device=device), survival
                ], dim=1)
                completed_bins = torch.bucketize(
                    event_times[censor_mask], time_bins_tensor, right=True
                ).clamp(0, len(self.time_bins)).long()
                survival_at_censor = survival_with_origin[censor_mask].gather(
                    1, completed_bins.unsqueeze(1)
                ).squeeze(1)
                per_sample_loss[censor_mask] = -torch.log(
                    survival_at_censor.clamp(min=1e-8)
                )
            loss = (
                per_sample_loss * weights
            ).sum() / weights.sum().clamp(min=1e-8)
            if l2_weight > 0:
                loss = loss + float(l2_weight) * log_temperature.square().mean()
            if smooth_weight > 0 and log_temperature.numel() > 1:
                loss = loss + float(smooth_weight) * (
                    log_temperature[1:] - log_temperature[:-1]
                ).square().mean()
            loss.backward()
            return loss

        optimizer.step(closure)
        calibrated = log_temperature.detach().exp().clamp(min=0.1, max=10.0)
        with torch.no_grad():
            self.temperature.copy_(calibrated)
        for name, parameter in self.named_parameters():
            parameter.requires_grad = original_requires_grad.get(name, False)
        return self.temperature_values()

                                                                       

    def forward_stage3_mc(
        self,
        batch: Dict,
        n_mc: int = 20,
    ) -> Dict[str, torch.Tensor]:
           
        mri_sequence = batch['mri_sequence']
        clinical_sequence = batch['clinical_sequence']
        _, clinical_input_sequence, _ = self._make_clinical_inputs(
            clinical_sequence, batch.get('clinical_observed_sequence', None),
            denoise=False,
        )
        roi_sequence = batch['roi_sequence']
        time_sequence = batch['time_sequence']
        mask = batch.get('mask_sequence', None)
        mri_available = (
            batch.get('mri_available_sequence')
            if self.use_modality_availability_gating else None
        )
        roi_available = (
            batch.get('roi_available_sequence')
            if self.use_modality_availability_gating else None
        )

        device = mri_sequence[0].device
        K = len(self.time_bins)

                
        with torch.no_grad():
            z_mri_seq, z_clin_seq, z_roi_seq = self.encode_sequence(
                mri_sequence, clinical_input_sequence, roi_sequence, mask=mask,
                mri_available_sequence=mri_available,
                roi_available_sequence=roi_available,
            )

        z_state_seq = [
            self._concat_state(zm, zc, zr)
            for zm, zc, zr in zip(z_mri_seq, z_clin_seq, z_roi_seq)
        ]
        z_sequence = torch.stack(z_state_seq, dim=1)

        z_last_raw = self._get_last_valid_token(z_sequence, mask)
        landmark_time = batch.get('landmark_time', None)
        z_last, z_history, history_gate = self._fuse_history_state(
            z_sequence,
            z_last_raw,
            time_sequence,
            mask,
            landmark_time=landmark_time,
        )
        z_last, cognitive_trend_features, cognitive_trend_scale = (
            self._apply_causal_cognitive_trends(
                z_last, batch, time_sequence, mask
            )
        )
        clinical_condition_latent, clinical_input = (
            self._stage3_clinical_context(
                z_clin_seq, clinical_input_sequence, batch, mask
            )
        )
        last_time = self._get_last_valid_time(time_sequence, mask)
        ode_initial_state = (
            z_last_raw if self.ode_start_from_raw_last else z_last
        )
        tau_state = self._stage3_tau_state(
            z_last, z_last_raw, ode_initial_state
        )

        B = z_last.shape[0]

                   
        sigma_base = self.tau_network.log_sigma_base.exp() \
            if self.use_tau_uncertainty else torch.tensor(0.0, device=device)

               
        all_hazards = []
        last_hazard_diagnostics = {}
        adaptive_gate_covariates = (
            self._adaptive_gate_covariates(batch, time_sequence, mask)
            if self.patient_adaptive_ode_gate is not None else None
        )
        with torch.no_grad():
            for s in range(n_mc):
                if self.use_tau_uncertainty and s > 0:
                                                    
                    noise = torch.randn(B, K, device=device)
                    tau_offsets = torch.zeros(B, K, device=device)
                    for k, t_month in enumerate(self.time_bins):
                        sigma_k = sigma_base * math.sqrt(t_month / 12.0)
                        tau_offsets[:, k] = sigma_k * noise[:, k]
                else:
                    tau_offsets = None               

                z_at_bins = self._ode_extrapolate_to_bins(
                    ode_initial_state,
                    clinical_condition_latent,
                    clinical_input,
                    last_time,
                    tau_offsets=tau_offsets,
                    landmark_time=landmark_time,
                    tau_state=tau_state,
                )
                hazard, last_hazard_diagnostics = self._combine_history_and_ode_hazards(
                    z_last, z_at_bins, clinical_input,
                    adaptive_gate_covariates=adaptive_gate_covariates,
                )
                all_hazards.append(hazard)

        hazards_stack = torch.stack(all_hazards, dim=0)                
        hazard_mean = hazards_stack.mean(dim=0)                   
        hazard_std = hazards_stack.std(dim=0)                      

                 
        survival = torch.cumprod(1.0 - hazard_mean.clamp(1e-6, 1 - 1e-6), dim=1)
        risk = 1.0 - survival[:, -1]

                    
        conversion_time = self.predict_conversion_time(
            hazard_mean.cpu().numpy(), self.time_bins)
        rmst = self.compute_rmst(hazard_mean.cpu().numpy(), self.time_bins)

        return {
            'hazard_mean': hazard_mean,
            'hazard_std': hazard_std,
            'confidence': 1.0 / (1.0 + hazard_std),
            'hazard': hazard_mean,        
            'survival': survival,
            'risk': risk,
            'z_last': z_last,
            'z_last_raw': z_last_raw,
            'z_history': z_history,
            'history_gate': history_gate,
            'causal_cognitive_trend_features': cognitive_trend_features,
            'causal_cognitive_trend_scale': cognitive_trend_scale,
            'history_ode_gate': last_hazard_diagnostics.get(
                'history_ode_gate'
            ),
            'history_ode_gate_global': last_hazard_diagnostics.get(
                'history_ode_gate_global'
            ),
            'history_ode_gate_delta': last_hazard_diagnostics.get(
                'history_ode_gate_delta'
            ),
            'conversion_time': torch.tensor(conversion_time, device=device, dtype=torch.float32),
            'rmst': torch.tensor(rmst, device=device, dtype=torch.float32),
        }

                                                                   

    @staticmethod
    def predict_conversion_time(
        hazard: np.ndarray,
        time_bins: List[int],
        threshold: float = 0.5,
    ) -> np.ndarray:
           
        if hazard.ndim == 1:
            hazard = hazard[np.newaxis, :]

        B, K = hazard.shape
        times = np.array([0.0] + list(time_bins))

        h_clipped = np.clip(hazard, 1e-6, 1 - 1e-6)
        surv_steps = np.cumprod(1.0 - h_clipped, axis=1)
        surv = np.concatenate([np.ones((B, 1)), surv_steps], axis=1)

        max_time = float(time_bins[-1])
        t_convert = np.full(B, max_time + 12.0)            

        for i in range(B):
            for k in range(K):
                if surv[i, k] >= threshold and surv[i, k + 1] < threshold:
                    s_left, s_right = surv[i, k], surv[i, k + 1]
                    t_left, t_right = times[k], times[k + 1]
                    frac = (threshold - s_left) / (s_right - s_left + 1e-12)
                    t_convert[i] = t_left + frac * (t_right - t_left)
                    break
            else:
                if surv[i, -1] < threshold:
                    t_convert[i] = 0.0

        return t_convert

    @staticmethod
    def compute_rmst(
        hazard: np.ndarray,
        time_bins: List[int],
    ) -> np.ndarray:
           
        if hazard.ndim == 1:
            hazard = hazard[np.newaxis, :]

        B, K = hazard.shape
        times = np.array([0.0] + list(time_bins))

        h_clipped = np.clip(hazard, 1e-6, 1 - 1e-6)
        surv_steps = np.cumprod(1.0 - h_clipped, axis=1)
        surv = np.concatenate([np.ones((B, 1)), surv_steps], axis=1)

              
        rmst = np.trapz(surv, times, axis=1)
        return rmst

                                                                     

    def predict(self, batch, n_mc: int = 0):
           
        self.eval()
        with torch.no_grad():
            if n_mc > 0 and self.use_tau_uncertainty:
                return self.forward_stage3_mc(batch, n_mc=n_mc)
            else:
                return self.forward_stage3(batch)
