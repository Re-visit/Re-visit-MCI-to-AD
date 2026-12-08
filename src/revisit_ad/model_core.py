   

from typing import List, Tuple, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

                                                                
from .backbone import MRIEncoder3D, MRIDecoder3D
from .film import ClinicalFiLM


class _ClinicalFiLMMaskAdapter(nn.Module):
                                                                         

    def __init__(self, module: nn.Module, feature_mask):
        super().__init__()
        self.module = module
        mask = torch.as_tensor(feature_mask, dtype=torch.float32).view(1, -1)
        self.register_buffer('feature_mask', mask, persistent=False)

    def forward(self, clinical, context):
        modulated = self.module(clinical, context)
        mask = self.feature_mask.to(device=clinical.device, dtype=clinical.dtype)
        return mask * modulated + (1.0 - mask) * clinical

    def regularization_loss(self, *args, **kwargs):
        if hasattr(self.module, 'regularization_loss'):
            return self.module.regularization_loss(*args, **kwargs)
        return torch.tensor(0.0, device=self.feature_mask.device)

    def get_feature_importance(self):
        if not hasattr(self.module, 'get_feature_importance'):
            return None
        values = self.module.get_feature_importance()
        if values is None:
            return None
        return values * self.feature_mask.view(-1).detach().cpu().numpy()


def _make_clinical_film(d_clinical, d_context, d_hidden, feature_mask=None):
                                                                 
    kwargs = {
        'd_clinical': d_clinical,
        'd_context': d_context,
        'd_hidden': d_hidden,
    }
    if feature_mask is None:
        return ClinicalFiLM(**kwargs)

    try:
        return ClinicalFiLM(**kwargs, feature_mask=feature_mask)
    except TypeError as exc:
        if 'feature_mask' not in str(exc):
            raise
        module = ClinicalFiLM(**kwargs)
        if hasattr(module, 'set_feature_mask'):
            module.set_feature_mask(feature_mask)
            return module
        return _ClinicalFiLMMaskAdapter(module, feature_mask)


                                                              
                              
                                                              

class MultiModalEncoderFiLM(nn.Module):
       

    def __init__(
        self,
        d_mri_latent: int = 512,
        d_clinical_latent: int = 128,
        d_roi_latent: int = 64,
        d_clinical: int = 47,
        d_roi: int = 20,
        dropout: float = 0.1,
        use_film: bool = True,
        film_hidden: int = 64,
        clinical_film_mask=None,
    ):
        super().__init__()
        self.d_mri_latent = d_mri_latent
        self.d_clinical_latent = d_clinical_latent
        self.d_roi_latent = d_roi_latent
        self.d_clinical = d_clinical
        self.use_film = use_film and (ClinicalFiLM is not None)

        self.mri_encoder = MRIEncoder3D(
            d_latent=d_mri_latent,
            base_channels=32,
            dropout=dropout,
            use_residual=True,
        )

        if self.use_film:
            self.clinical_film = _make_clinical_film(
                d_clinical=d_clinical,
                d_context=d_mri_latent + d_roi,
                d_hidden=film_hidden,
                feature_mask=clinical_film_mask,
            )

        self.clinical_encoder = nn.Sequential(
            nn.Linear(d_clinical, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, d_clinical_latent),
            nn.LayerNorm(d_clinical_latent),
            nn.SiLU(),
        )

        self.roi_encoder = nn.Sequential(
            nn.Linear(d_roi, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_roi_latent),
            nn.LayerNorm(d_roi_latent),
            nn.SiLU(),
        )

    @staticmethod
    def _encode_available(module, values, available, width):
        if available is None:
            return module(values)
        available_index = (available.reshape(-1) > 0).nonzero(
            as_tuple=False
        ).squeeze(1)
        full = values.new_zeros(values.shape[0], width)
        if available_index.numel() == 0:
            return full
        encoded = module(values.index_select(0, available_index))
        return full.index_copy(0, available_index, encoded)

    def forward(
        self,
        mri,
        clinical,
        roi,
        mri_available: Optional[torch.Tensor] = None,
        roi_available: Optional[torch.Tensor] = None,
    ):
           
        if mri_available is not None:
            mri_available = mri_available.to(
                device=mri.device, dtype=mri.dtype
            ).reshape(-1, 1)
        if roi_available is not None:
            roi_available = roi_available.to(
                device=roi.device, dtype=roi.dtype
            ).reshape(-1, 1)

        z_mri = self._encode_available(
            self.mri_encoder, mri, mri_available, self.d_mri_latent
        )
        if self.use_film:
            roi_context = (
                roi if roi_available is None else roi * roi_available
            )
            context = torch.cat([z_mri, roi_context], dim=-1)
            clinical = self.clinical_film(clinical, context)
        z_clinical = self.clinical_encoder(clinical)
        z_roi = self._encode_available(
            self.roi_encoder, roi, roi_available, self.d_roi_latent
        )
        return z_mri, z_clinical, z_roi


class ClinicalDenoisingImputer(nn.Module):
                                                                                 

    def __init__(
        self,
        d_clinical: int,
        d_hidden: int = 128,
        dropout: float = 0.1,
        self_mask_prob: float = 0.25,
        self_mask_allowed=None,
        impute_allowed=None,
    ):
        super().__init__()
        self.d_clinical = d_clinical
        self.self_mask_prob = self_mask_prob
        self.set_feature_masks(self_mask_allowed, impute_allowed)
        self.net = nn.Sequential(
            nn.Linear(d_clinical * 2, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_hidden),
            nn.LayerNorm(d_hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_hidden, d_clinical),
        )

    def set_feature_masks(self, self_mask_allowed=None, impute_allowed=None):
        if self_mask_allowed is None:
            self_mask_allowed = torch.ones(self.d_clinical)
        if impute_allowed is None:
            impute_allowed = self_mask_allowed
        self_mask_allowed = torch.as_tensor(self_mask_allowed, dtype=torch.float32).view(1, -1)
        impute_allowed = torch.as_tensor(impute_allowed, dtype=torch.float32).view(1, -1)
        if self_mask_allowed.shape[1] != self.d_clinical:
            raise ValueError(
                f"self_mask_allowed length {self_mask_allowed.shape[1]} != d_clinical {self.d_clinical}"
            )
        if impute_allowed.shape[1] != self.d_clinical:
            raise ValueError(
                f"impute_allowed length {impute_allowed.shape[1]} != d_clinical {self.d_clinical}"
            )
        self.register_buffer("self_mask_allowed", self_mask_allowed, persistent=False)
        self.register_buffer("impute_allowed", impute_allowed, persistent=False)

    def forward(self, clinical, observed, denoise: bool = False):
        observed = observed.to(clinical.device).float()
        values = torch.nan_to_num(clinical, nan=0.0)
        self_mask_allowed = self.self_mask_allowed.to(device=clinical.device, dtype=clinical.dtype)
        impute_allowed = self.impute_allowed.to(device=clinical.device, dtype=clinical.dtype)
        loss_mask = torch.zeros_like(observed)
        input_observed = observed

        if denoise and self.self_mask_prob > 0:
            random_mask = (torch.rand_like(observed) < self.self_mask_prob).float()
            loss_mask = random_mask * observed * self_mask_allowed
                                                                                    
                                                                      
            if loss_mask.sum() < 1:
                loss_mask = observed * self_mask_allowed
            input_observed = observed * (1.0 - loss_mask)

        input_values = values * input_observed
        net_input = torch.cat([input_values, input_observed], dim=-1)
        if denoise:
            pred = self.net(net_input)
        else:
            was_training = self.net.training
            if was_training:
                self.net.eval()
            pred = self.net(net_input)
            if was_training:
                self.net.train()

                                                                           
                                                                            
                                                                            
                                                                         
        effective_observed = input_observed if denoise else observed
        imputed_completed = effective_observed * values + (1.0 - effective_observed) * pred
        completed = impute_allowed * imputed_completed + (1.0 - impute_allowed) * values

        if denoise and loss_mask.sum() > 0:
            denoise_loss = (((pred - values) ** 2) * loss_mask).sum() / loss_mask.sum().clamp(min=1.0)
        else:
            denoise_loss = values.new_tensor(0.0)
        return completed, pred, denoise_loss, effective_observed


                                                              
           
                                                              

class MultiModalDecoderStructured(nn.Module):
                                 

    def __init__(
        self,
        d_mri_latent: int = 512,
        d_clinical_latent: int = 128,
        d_clinical: int = 47,
        mri_shape: tuple = (91, 109, 91),
        dropout: float = 0.1,
    ):
        super().__init__()

        self.mri_decoder = MRIDecoder3D(
            d_latent=d_mri_latent,
            base_channels=32,
            output_shape=mri_shape,
            dropout=dropout,
            use_interpolate=True,
        )

        self.clinical_decoder = nn.Sequential(
            nn.Linear(d_clinical_latent, 256),
            nn.LayerNorm(256),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, d_clinical),
        )

    def forward(self, z_mri, z_clinical):
        mri_recon = self.mri_decoder(z_mri)
        clinical_recon = self.clinical_decoder(z_clinical)
        return mri_recon, clinical_recon


                                                              
                           
                                                              

class StructuredODEFunc(nn.Module):
       

    def __init__(
        self,
        d_mri: int,
        d_clinical: int,
        d_roi: int,
        d_hidden: int = 256,
        d_condition: int = 0,
        n_layers: int = 3,
    ):
        super().__init__()
        self.d_mri = d_mri
        self.d_clinical = d_clinical
        self.d_roi = d_roi
        self.d_condition = d_condition

        d_total = d_mri + d_clinical + d_roi + d_condition

        trunk_layers = [nn.Linear(d_total, d_hidden), nn.SiLU()]
        for _ in range(n_layers - 2):
            trunk_layers += [nn.LayerNorm(d_hidden), nn.Linear(d_hidden, d_hidden), nn.SiLU()]
        self.trunk = nn.Sequential(*trunk_layers)

        self.head_mri = nn.Linear(d_hidden, d_mri)
        self.head_clinical = nn.Linear(d_hidden, d_clinical)
        self.head_roi = nn.Linear(d_hidden, d_roi)

        self.condition = None

    def set_condition(self, condition):
        self.condition = condition

    def forward(self, t, z):
        if self.condition is not None:
            z_input = torch.cat([z, self.condition], dim=-1)
        else:
            z_input = torch.cat([
                z,
                torch.zeros(z.shape[0], self.d_condition, device=z.device, dtype=z.dtype)
            ], dim=-1)

        h = self.trunk(z_input)
        dz_mri = self.head_mri(h)
        dz_clinical = self.head_clinical(h)
        dz_roi = self.head_roi(h)

        return torch.tanh(torch.cat([dz_mri, dz_clinical, dz_roi], dim=-1))


                                                              
                     
                                                              

class TauNetwork(nn.Module):
       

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

    def forward(self, z_baseline, clinical):
           
        x = torch.cat([z_baseline, clinical], dim=-1)
        h = self.net(x)
        alpha = self.alpha_head(h).squeeze(-1) + 0.5
        beta = self.beta_head(h).squeeze(-1)
        if self.anchored:
            alpha = alpha.clamp(max=2.0)
                                                                          
                                                                        
                                                                
            beta = torch.zeros_like(beta)
        return alpha, beta

    def compute_tau(self, z_baseline, clinical, t):
           
        alpha, beta = self.forward(z_baseline, clinical)
        tau = alpha * t + beta
        return tau, alpha, beta


                                                              
                                         
                                                              

class PerBinHazardHead(nn.Module):
       

    def __init__(self, d_z: int, d_clinical: int, d_hidden: int = 128):
        super().__init__()
        self.d_clinical = int(d_clinical)
        if self.d_clinical < 0:
            raise ValueError("d_clinical must be non-negative")
        self.mlp = nn.Sequential(
            nn.Linear(d_z + self.d_clinical, d_hidden),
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
        z_at_bins: torch.Tensor,
        clinical: torch.Tensor,
    ) -> torch.Tensor:
                                                                              
        B, K, _ = z_at_bins.shape
        if self.d_clinical:
            if clinical is None or clinical.shape[-1] != self.d_clinical:
                actual = None if clinical is None else int(clinical.shape[-1])
                raise ValueError(
                    "Hazard-head clinical width mismatch: "
                    f"expected {self.d_clinical}, got {actual}"
                )
            clinical_exp = clinical.unsqueeze(1).expand(B, K, -1)
            x = torch.cat([z_at_bins, clinical_exp], dim=-1)
        else:
                                                                         
                                                                           
                                                                    
            x = z_at_bins
        return self.mlp(x).squeeze(-1)

    def forward(self, z_at_bins: torch.Tensor, clinical: torch.Tensor) -> torch.Tensor:
           
        return torch.sigmoid(self.forward_logits(z_at_bins, clinical))


                                                              
                                 
                                                              

class ReVisitCore(nn.Module):
       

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
    ):
        super().__init__()

        self.d_mri_latent = d_mri_latent
        self.d_clinical_latent = d_clinical_latent
        self.d_roi_latent = d_roi_latent
        self.d_clinical = d_clinical
        self.d_clinical_input = d_clinical * 2
        self.d_roi = d_roi
        self.time_bins = time_bins

                   
        self.d_state = d_mri_latent + d_clinical_latent + d_roi_latent

                     
        self.encoder = MultiModalEncoderFiLM(
            d_mri_latent=d_mri_latent,
            d_clinical_latent=d_clinical_latent,
            d_roi_latent=d_roi_latent,
            d_clinical=self.d_clinical_input,
            d_roi=d_roi,
            dropout=dropout,
            use_film=use_film,
            film_hidden=film_hidden,
            clinical_film_mask=clinical_film_mask,
        )

                                                                              
                                                                                       
        self.clinical_imputer = ClinicalDenoisingImputer(
            d_clinical=d_clinical,
            d_hidden=max(128, d_clinical * 2),
            dropout=dropout,
            self_mask_prob=clinical_self_mask_prob,
            self_mask_allowed=clinical_self_mask_allowed,
            impute_allowed=clinical_impute_allowed,
        )

             
        self.decoder = MultiModalDecoderStructured(
            d_mri_latent=d_mri_latent,
            d_clinical_latent=d_clinical_latent,
            d_clinical=d_clinical,
            mri_shape=mri_shape,
            dropout=dropout,
        )

                                                  
        self.ode_func = StructuredODEFunc(
            d_mri=d_mri_latent,
            d_clinical=d_clinical_latent,
            d_roi=d_roi_latent,
            d_hidden=d_hidden_ode,
            d_condition=d_clinical_latent,
            n_layers=n_layers_ode,
        )

                      
        self.tau_network = TauNetwork(
            d_z=self.d_state,
            d_clinical=self.d_clinical_input,
            d_hidden=d_hidden_tau,
        )

                                                                     
        self.hazard_head = PerBinHazardHead(
            d_z=self.d_state,
            d_clinical=self.d_clinical_input,
            d_hidden=d_hidden_risk,
        )

                                     
        self.temperature = nn.Parameter(torch.ones(1))

                                               
        self.time_embed = nn.Sequential(
            nn.Linear(1, d_clinical_latent),
            nn.Tanh(),
        )

                                                                            

    def _get_clinical_observed_sequence(
        self, clinical_sequence: List[torch.Tensor],
        clinical_observed_sequence: Optional[List[torch.Tensor]] = None,
    ) -> List[torch.Tensor]:
        if clinical_observed_sequence is None:
            return [torch.ones_like(c) for c in clinical_sequence]
        return [observed.to(clinical.device) for clinical, observed in zip(clinical_sequence, clinical_observed_sequence)]

    def _make_clinical_inputs(
        self,
        clinical_sequence: List[torch.Tensor],
        clinical_observed_sequence: Optional[List[torch.Tensor]] = None,
        denoise: bool = False,
    ):
        observed_sequence = self._get_clinical_observed_sequence(
            clinical_sequence, clinical_observed_sequence
        )
        completed_sequence = []
        input_sequence = []
        losses = []
        for clinical, observed in zip(clinical_sequence, observed_sequence):
            completed, _, denoise_loss, effective_observed = self.clinical_imputer(
                clinical, observed, denoise=denoise
            )
            completed_sequence.append(completed)
            input_sequence.append(torch.cat([completed, effective_observed], dim=-1))
            losses.append(denoise_loss)
        if losses:
            impute_loss = torch.stack(losses).mean()
        else:
            impute_loss = clinical_sequence[0].new_tensor(0.0)
        return completed_sequence, input_sequence, impute_loss

    def _baseline_clinical_input(self, batch) -> torch.Tensor:
        completed_sequence, input_sequence, _ = self._make_clinical_inputs(
            batch['clinical_sequence'], batch.get('clinical_observed_sequence', None),
            denoise=False,
        )
        return input_sequence[0]

    def encode_sequence(
        self,
        mri_sequence: List[torch.Tensor],
        clinical_sequence: List[torch.Tensor],
        roi_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None,
        mri_available_sequence: Optional[torch.Tensor] = None,
        roi_available_sequence: Optional[torch.Tensor] = None,
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
           
        T = len(mri_sequence)
        B = mri_sequence[0].shape[0]

        mri_bt = torch.stack(mri_sequence, dim=0).transpose(0, 1).contiguous()
        clinical_bt = torch.stack(clinical_sequence, dim=0).transpose(0, 1).contiguous()
        roi_bt = torch.stack(roi_sequence, dim=0).transpose(0, 1).contiguous()

        mri_available_flat = None
        roi_available_flat = None
        if mri_available_sequence is not None:
            mri_available_flat = mri_available_sequence.to(
                device=mri_bt.device, dtype=mri_bt.dtype
            ).reshape(B * T)
        if roi_available_sequence is not None:
            roi_available_flat = roi_available_sequence.to(
                device=roi_bt.device, dtype=roi_bt.dtype
            ).reshape(B * T)

        z_mri_cat, z_clin_cat, z_roi_cat = self.encoder(
            mri_bt.view(B * T, *mri_bt.shape[2:]),
            clinical_bt.view(B * T, -1),
            roi_bt.view(B * T, -1),
            mri_available=mri_available_flat,
            roi_available=roi_available_flat,
        )

        def _split(x):
            return list(x.view(B, T, -1).transpose(0, 1).unbind(0))

        return _split(z_mri_cat), _split(z_clin_cat), _split(z_roi_cat)

    def _concat_state(self, z_mri, z_clinical, z_roi):
        return torch.cat([z_mri, z_clinical, z_roi], dim=-1)

    def _split_state(self, z):
        d_m, d_c, d_r = self.d_mri_latent, self.d_clinical_latent, self.d_roi_latent
        return z[..., :d_m], z[..., d_m:d_m+d_c], z[..., d_m+d_c:]

    def _get_last_valid_token(self, z_sequence, mask):
        B, T, D = z_sequence.shape
        if mask is None:
            return z_sequence[:, -1, :]
        positions = torch.arange(T, device=z_sequence.device, dtype=torch.long)
        positions = positions.unsqueeze(0).expand(B, T)
        neg_ones = torch.full((B, T), -1, device=z_sequence.device, dtype=torch.long)
        valid_positions = torch.where(mask.long() > 0, positions, neg_ones)
        last_idx = valid_positions.max(dim=1).values.clamp(min=0)
        last_idx_exp = last_idx.view(B, 1, 1).expand(B, 1, D)
        return z_sequence.gather(1, last_idx_exp).squeeze(1)

    def _get_last_valid_time(self, time_sequence, mask):
                               
        T = len(time_sequence)
        B = time_sequence[0].shape[0]
        time_values = torch.stack(time_sequence, dim=1)          
        if mask is None:
            return time_values[:, -1]
        positions = torch.arange(T, device=mask.device, dtype=torch.long)
        positions = positions.unsqueeze(0).expand(B, T)
        neg_ones = torch.full((B, T), -1, device=mask.device, dtype=torch.long)
        valid_positions = torch.where(mask.long() > 0, positions, neg_ones)
        last_idx = valid_positions.max(dim=1).values.clamp(min=0)
        return time_values.gather(1, last_idx.unsqueeze(1)).squeeze(1)

                                                                             

    def compute_ode_loss(
        self,
        z_mri_seq, z_clinical_seq, z_roi_seq,
        time_sequence, mask=None, use_tau=False, clinical_raw=None,
        mri_available_sequence=None, roi_available_sequence=None,
    ):
           
        from torchdiffeq import odeint

        T = len(z_mri_seq)
        ode_losses = []

        baseline_clin = z_clinical_seq[0].detach()

        for i in range(T - 1):
            t_i = time_sequence[i]
            t_j = time_sequence[i + 1]

            z_i = self._concat_state(z_mri_seq[i], z_clinical_seq[i], z_roi_seq[i])
            z_j_target = self._concat_state(
                z_mri_seq[i + 1], z_clinical_seq[i + 1], z_roi_seq[i + 1]
            ).detach()

                                                                       
                                                                          
                                                                              
                                                                           
            state_observed = torch.ones_like(z_i)
            if mri_available_sequence is not None:
                mri_pair = (
                    (mri_available_sequence[:, i] > 0)
                    & (mri_available_sequence[:, i + 1] > 0)
                ).to(device=z_i.device, dtype=z_i.dtype).unsqueeze(1)
                state_observed[:, :self.d_mri_latent] = mri_pair
            if roi_available_sequence is not None:
                roi_pair = (
                    (roi_available_sequence[:, i] > 0)
                    & (roi_available_sequence[:, i + 1] > 0)
                ).to(device=z_i.device, dtype=z_i.dtype).unsqueeze(1)
                state_observed[:, -self.d_roi_latent:] = roi_pair

            if mask is not None:
                valid_mask = (mask[:, i] > 0) & (mask[:, i + 1] > 0)
                if not valid_mask.any():
                    continue
                z_i = z_i[valid_mask]
                z_j_target = z_j_target[valid_mask]
                state_observed = state_observed[valid_mask]
                dt_batch = t_j[valid_mask] - t_i[valid_mask]
                condition = baseline_clin[valid_mask]
            else:
                dt_batch = t_j - t_i
                condition = baseline_clin

            if z_i.shape[0] == 0:
                continue

                         
            dt_norm = (dt_batch / 60.0).unsqueeze(1)                
            time_cond = self.time_embed(dt_norm)                               
            full_condition = condition + time_cond

            self.ode_func.set_condition(full_condition)

                              
            if use_tau and clinical_raw is not None:
                if mask is not None:
                    clin_valid = clinical_raw[valid_mask]
                else:
                    clin_valid = clinical_raw
                tau_dt, _, _ = self.tau_network.compute_tau(z_i.detach(), clin_valid, dt_batch)
                dt_year = (tau_dt / 12.0).clamp(0.1, 3.0)
            else:
                dt_year = (dt_batch / 12.0).clamp(0.1, 3.0)

                    
            dt_buckets = (dt_year * 10).round() / 10
            losses_step = []
            for dt_val in dt_buckets.unique():
                idx = (dt_buckets == dt_val).nonzero(as_tuple=True)[0]
                self.ode_func.set_condition(full_condition[idx])
                t_span = torch.tensor(
                    [0.0, dt_val.item()], dtype=torch.float32, device=z_i.device
                )
                z_pred = odeint(
                    self.ode_func, z_i[idx], t_span,
                    method='euler', options={'step_size': 0.05}
                )[-1]
                observed = state_observed[idx]
                squared_error = (z_pred - z_j_target[idx]).square()
                losses_step.append(
                    (squared_error * observed).sum()
                    / observed.sum().clamp(min=1.0)
                )

            if losses_step:
                ode_losses.append(torch.stack(losses_step).mean())

        self.ode_func.set_condition(None)

        if ode_losses:
            return torch.stack(ode_losses).mean()
        return torch.tensor(0.0, device=z_mri_seq[0].device, requires_grad=True)

                                                                             

    def _ode_extrapolate_to_bins(
        self,
        z_last: torch.Tensor,
        baseline_clin_latent: torch.Tensor,
        clinical_raw: torch.Tensor,
        last_time: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
           
        from torchdiffeq import odeint

        device = z_last.device
        K = len(self.time_bins)

                            
        alpha, beta = self.tau_network(z_last.detach(), clinical_raw)

        z_list = []
        for t_month in self.time_bins:
                                
            t_raw = torch.full((z_last.shape[0],), float(t_month), device=device)
            tau_t = alpha * t_raw + beta        

                                   
            if last_time is not None:
                dt_year = ((tau_t - last_time) / 12.0).clamp(0.05, 5.0)
            else:
                dt_year = (tau_t / 12.0).clamp(0.05, 5.0)

                      
            t_norm = (torch.full((z_last.shape[0], 1), float(t_month) / 60.0, device=device))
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

                                                                           

    def compute_reconstruction_loss(
        self,
        z_mri_seq, z_clinical_seq,
        mri_sequence, clinical_sequence, mask=None,
        clinical_observed_sequence=None,
        mri_available_sequence=None,
    ):
        mri_losses = []
        clinical_losses = []
        T = len(z_mri_seq)

        for i in range(T):
            z_m = z_mri_seq[i]
            z_c = z_clinical_seq[i]
            mri_gt = mri_sequence[i]
            clin_gt = clinical_sequence[i]
            clin_obs = None
            if clinical_observed_sequence is not None:
                clin_obs = clinical_observed_sequence[i].to(clin_gt.device)
            mri_obs = None
            if mri_available_sequence is not None:
                mri_obs = mri_available_sequence[:, i].to(mri_gt.device) > 0

            if mask is not None:
                valid = mask[:, i] > 0
                if not valid.any():
                    continue
                z_m = z_m[valid]
                z_c = z_c[valid]
                mri_gt = mri_gt[valid]
                clin_gt = clin_gt[valid]
                if clin_obs is not None:
                    clin_obs = clin_obs[valid]
                if mri_obs is not None:
                    mri_obs = mri_obs[valid]

            if mri_obs is None:
                mri_recon = self.decoder.mri_decoder(z_m)
                mri_losses.append(F.mse_loss(mri_recon, mri_gt))
            elif mri_obs.any():
                                                                              
                                                                             
                                                                     
                mri_recon = self.decoder.mri_decoder(z_m[mri_obs])
                mri_losses.append(F.mse_loss(
                    mri_recon, mri_gt[mri_obs]
                ))
            clin_recon = self.decoder.clinical_decoder(z_c)
            if clin_obs is not None:
                denom = clin_obs.sum().clamp(min=1.0)
                clinical_losses.append((((clin_recon - clin_gt) ** 2) * clin_obs).sum() / denom)
            else:
                clinical_losses.append(F.mse_loss(clin_recon, clin_gt))

        device = z_mri_seq[0].device
        mri_loss = (torch.stack(mri_losses).mean() if mri_losses
                    else torch.tensor(0.0, device=device, requires_grad=True))
        clin_loss = (torch.stack(clinical_losses).mean() if clinical_losses
                     else torch.tensor(0.0, device=device, requires_grad=True))
        return mri_loss, clin_loss

                                                                             

    def forward_stage1(self, batch):
           
        mri_sequence = batch['mri_sequence']
        clinical_sequence = batch['clinical_sequence']
        _, clinical_input_sequence, clinical_impute_loss = self._make_clinical_inputs(
            clinical_sequence, batch.get('clinical_observed_sequence', None),
            denoise=True,
        )
        roi_sequence = batch['roi_sequence']
        time_sequence = batch['time_sequence']
        mask = batch.get('mask_sequence', None)
        availability_enabled = bool(getattr(
            self, 'use_modality_availability_gating', False
        ))
        mri_available = (
            batch.get('mri_available_sequence') if availability_enabled else None
        )
        roi_available = (
            batch.get('roi_available_sequence') if availability_enabled else None
        )

        z_mri_seq, z_clin_seq, z_roi_seq = self.encode_sequence(
            mri_sequence, clinical_input_sequence, roi_sequence, mask=mask,
            mri_available_sequence=mri_available,
            roi_available_sequence=roi_available,
        )

        ode_loss = self.compute_ode_loss(
            z_mri_seq, z_clin_seq, z_roi_seq, time_sequence, mask,
            mri_available_sequence=mri_available,
            roi_available_sequence=roi_available,
        )

        mri_recon_loss, clinical_recon_loss = self.compute_reconstruction_loss(
            z_mri_seq, z_clin_seq, mri_sequence, clinical_sequence, mask,
            batch.get('clinical_observed_sequence', None),
            mri_available_sequence=mri_available,
        )

        film_reg_loss = torch.tensor(0.0, device=mri_sequence[0].device)
        if hasattr(self.encoder, 'clinical_film') and self.encoder.use_film:
            film_reg_loss = self.encoder.clinical_film.regularization_loss(lambda_l1=1e-3)

        return {
            'ode_loss': ode_loss,
            'mri_recon_loss': mri_recon_loss,
            'clinical_recon_loss': clinical_recon_loss,
            'clinical_impute_loss': clinical_impute_loss,
            'film_reg_loss': film_reg_loss,
        }

                                                                           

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
        availability_enabled = bool(getattr(
            self, 'use_modality_availability_gating', False
        ))
        mri_available = (
            batch.get('mri_available_sequence') if availability_enabled else None
        )
        roi_available = (
            batch.get('roi_available_sequence') if availability_enabled else None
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

                                                                             
        clinical_input = self._baseline_clinical_input(batch)

                      
        ode_loss = self.compute_ode_loss(
            z_mri_seq, z_clin_seq, z_roi_seq, time_sequence, mask,
            use_tau=True, clinical_raw=clinical_input,
            mri_available_sequence=mri_available,
            roi_available_sequence=roi_available,
        )

                                                    
        z_baseline = self._concat_state(z_mri_seq[0], z_clin_seq[0], z_roi_seq[0])
        alpha, beta = self.tau_network(z_baseline.detach(), clinical_input)
        tau_reg = ((alpha - 1.0) ** 2).mean() + (beta ** 2).mean()

        return {
            'ode_loss': ode_loss,
            'tau_reg_loss': tau_reg,
            'alpha_mean': alpha.mean().item(),
            'beta_mean': beta.mean().item(),
        }

                                                                       

    def forward_stage3(self, batch):
           
        mri_sequence = batch['mri_sequence']
        clinical_sequence = batch['clinical_sequence']
        _, clinical_input_sequence, _ = self._make_clinical_inputs(
            clinical_sequence, batch.get('clinical_observed_sequence', None),
            denoise=False,
        )
        roi_sequence = batch['roi_sequence']
        time_sequence = batch['time_sequence']
        mask = batch.get('mask_sequence', None)
        availability_enabled = bool(getattr(
            self, 'use_modality_availability_gating', False
        ))
        mri_available = (
            batch.get('mri_available_sequence') if availability_enabled else None
        )
        roi_available = (
            batch.get('roi_available_sequence') if availability_enabled else None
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

                  
        z_last = self._get_last_valid_token(z_sequence, mask)                

                                                                     
        baseline_clin_latent = z_clin_seq[0].detach()
        clinical_input = self._baseline_clinical_input(batch)

                
        last_time = self._get_last_valid_time(time_sequence, mask)

                                        
        with torch.no_grad():
            z_at_bins = self._ode_extrapolate_to_bins(
                z_last, baseline_clin_latent, clinical_input, last_time
            )

                                 
        hazard = self.hazard_head(z_at_bins, clinical_input)

                             
                                                
        hazard_logit = torch.log(hazard.clamp(1e-6, 1 - 1e-6) / (1 - hazard.clamp(1e-6, 1 - 1e-6)))
        hazard = torch.sigmoid(hazard_logit / self.temperature.clamp(min=0.1))

        return {
            'hazard': hazard,
            'z_last': z_last,
            'z_at_bins': z_at_bins,
        }

                                                                           

    def predict(self, batch):
        self.eval()
        with torch.no_grad():
            return self.forward_stage3(batch)

                                                                              

    def calibrate_temperature(self, val_loader, device, max_iter=50):
           
        self.eval()

                
        for p in self.parameters():
            p.requires_grad = False
        self.temperature.requires_grad = True

        optimizer = torch.optim.LBFGS([self.temperature], lr=0.01, max_iter=max_iter)

        all_logits = []
        all_events = []
        all_times = []
        all_weights = []

        with torch.no_grad():
            for batch in val_loader:
                batch = {
                    k: [vi.to(device) if isinstance(vi, torch.Tensor) else vi for vi in v]
                    if isinstance(v, list)
                    else v.to(device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                outputs = self.forward_stage3(batch)
                hazard = outputs['hazard']
                logits = torch.log(hazard.clamp(1e-6, 1-1e-6) / (1 - hazard.clamp(1e-6, 1-1e-6)))
                all_logits.append(logits.detach())
                all_events.append(batch['event'].detach())
                all_times.append(batch['event_time'].detach())
                all_weights.append(
                    batch.get(
                        'sample_weight',
                        torch.ones_like(batch['event_time'], dtype=torch.float32),
                    ).detach()
                )

        all_logits = torch.cat(all_logits)
        all_events = torch.cat(all_events)
        all_times = torch.cat(all_times)
        all_weights = torch.cat(all_weights).to(device=device, dtype=torch.float32)

        time_bins_tensor = torch.tensor(self.time_bins, dtype=torch.float32, device=device)

        def closure():
            optimizer.zero_grad()
            scaled_hazard = torch.sigmoid(all_logits / self.temperature.clamp(min=0.1))
                       
            survival = torch.cumprod(1.0 - scaled_hazard.clamp(1e-6, 1-1e-6), dim=1)
            survival_prev = torch.cat([
                torch.ones(survival.shape[0], 1, device=device), survival[:, :-1]
            ], dim=1)

            event_mask = all_events > 0
            per_sample_loss = torch.zeros_like(
                all_times, dtype=scaled_hazard.dtype
            )
            if event_mask.any():
                bi = torch.bucketize(
                    all_times[event_mask], time_bins_tensor, right=False
                ).clamp(0, len(self.time_bins) - 1).long()
                h = scaled_hazard[event_mask].gather(1, bi.unsqueeze(1)).squeeze(1)
                s = survival_prev[event_mask].gather(1, bi.unsqueeze(1)).squeeze(1)
                per_sample_loss[event_mask] = -torch.log(
                    (h * s).clamp(min=1e-8)
                )

            censor_mask = ~event_mask
            if censor_mask.any():
                survival_with_origin = torch.cat([
                    torch.ones(survival.shape[0], 1, device=device), survival
                ], dim=1)
                completed_bins = torch.bucketize(
                    all_times[censor_mask], time_bins_tensor, right=True
                ).clamp(0, len(self.time_bins)).long()
                s = survival_with_origin[censor_mask].gather(
                    1, completed_bins.unsqueeze(1)
                ).squeeze(1)
                per_sample_loss[censor_mask] = -torch.log(s.clamp(min=1e-8))

            loss = (
                per_sample_loss * all_weights
            ).sum() / all_weights.sum().clamp(min=1e-8)
            loss.backward()
            return loss

        optimizer.step(closure)

                
        self.unfreeze_all()
        return self.temperature.item()

                                                                           

    def freeze_encoder_decoder(self):
        for p in self.clinical_imputer.parameters():
            p.requires_grad = False
        for p in self.encoder.parameters():
            p.requires_grad = False
        for p in self.decoder.parameters():
            p.requires_grad = False

    def freeze_ode(self):
        for p in self.ode_func.parameters():
            p.requires_grad = False
        for p in self.time_embed.parameters():
            p.requires_grad = False

    def freeze_tau(self):
        for p in self.tau_network.parameters():
            p.requires_grad = False

    def freeze_encoder_decoder_ode_tau(self):
        self.freeze_encoder_decoder()
        self.freeze_ode()
        self.freeze_tau()

    def unfreeze_all(self):
        for p in self.parameters():
            p.requires_grad = True

    def get_trainable_params(self):
        return [p for p in self.parameters() if p.requires_grad]
