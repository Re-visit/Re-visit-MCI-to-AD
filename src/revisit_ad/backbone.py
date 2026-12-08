   

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import List, Tuple, Optional


                                                              
                                                                
                                                              

class ResBlock3D(nn.Module):
               
    def __init__(self, channels, dropout=0.1):
        super().__init__()
        self.conv1 = nn.Conv3d(channels, channels, 3, padding=1)
        self.bn1 = nn.BatchNorm3d(channels)
        self.conv2 = nn.Conv3d(channels, channels, 3, padding=1)
        self.bn2 = nn.BatchNorm3d(channels)
        self.dropout = nn.Dropout3d(dropout)

    def forward(self, x):
        residual = x
        out = F.relu(self.bn1(self.conv1(x)), inplace=True)
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out += residual
        out = F.relu(out, inplace=True)
        return out


class MRIEncoder3D(nn.Module):
                                       

    def __init__(
        self,
        d_latent: int = 512,
        base_channels: int = 32,
        dropout: float = 0.1,
        use_residual: bool = True
    ):
        super().__init__()
        self.d_latent = d_latent
        self.use_residual = use_residual

        self.conv1 = nn.Sequential(
            nn.Conv3d(1, base_channels, kernel_size=7, stride=4, padding=3),
            nn.BatchNorm3d(base_channels),
            nn.ReLU(inplace=True),
        )
        if use_residual:
            self.res1 = ResBlock3D(base_channels, dropout)

        self.conv2 = nn.Sequential(
            nn.Conv3d(base_channels, base_channels * 2, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(base_channels * 2),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout)
        )
        if use_residual:
            self.res2 = ResBlock3D(base_channels * 2, dropout)

        self.conv3 = nn.Sequential(
            nn.Conv3d(base_channels * 2, base_channels * 4, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm3d(base_channels * 4),
            nn.ReLU(inplace=True),
            nn.Dropout3d(dropout)
        )
        if use_residual:
            self.res3 = ResBlock3D(base_channels * 4, dropout)

        self.global_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Linear(base_channels * 4, d_latent),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

    def forward(self, mri: torch.Tensor) -> torch.Tensor:
        if mri.dim() == 6:
            mri = mri.squeeze(1)
        x = self.conv1(mri)
        if self.use_residual:
            x = self.res1(x)
        x = self.conv2(x)
        if self.use_residual:
            x = self.res2(x)
        x = self.conv3(x)
        if self.use_residual:
            x = self.res3(x)
        x = self.global_pool(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)


                                                              
                                                                
                                                              

class MRIDecoder3D(nn.Module):
                                       

    def __init__(
        self,
        d_latent: int = 512,
        base_channels: int = 32,
        output_shape: tuple = (91, 109, 91),
        dropout: float = 0.1,
        use_interpolate: bool = True
    ):
        super().__init__()
        self.d_latent = d_latent
        self.output_shape = output_shape
        self.use_interpolate = use_interpolate

        self.fc = nn.Sequential(
            nn.Linear(d_latent, base_channels * 4 * 6 * 7 * 6),
            nn.ReLU(),
            nn.Dropout(dropout)
        )

        if use_interpolate:
            self.up1 = nn.Sequential(
                nn.Conv3d(base_channels * 4, base_channels * 2, 3, padding=1),
                nn.BatchNorm3d(base_channels * 2),
                nn.ReLU(inplace=True),
            )
            self.up2 = nn.Sequential(
                nn.Conv3d(base_channels * 2, base_channels, 3, padding=1),
                nn.BatchNorm3d(base_channels),
                nn.ReLU(inplace=True),
            )
            self.up3 = nn.Sequential(
                nn.Conv3d(base_channels, 1, 3, padding=1),
                nn.Tanh()
            )
        else:
            self.deconv1 = nn.Sequential(
                nn.ConvTranspose3d(base_channels * 4, base_channels * 2,
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm3d(base_channels * 2),
                nn.ReLU(inplace=True),
                nn.Dropout3d(dropout)
            )
            self.deconv2 = nn.Sequential(
                nn.ConvTranspose3d(base_channels * 2, base_channels,
                                   kernel_size=4, stride=2, padding=1),
                nn.BatchNorm3d(base_channels),
                nn.ReLU(inplace=True),
                nn.Dropout3d(dropout)
            )
            self.deconv3 = nn.Sequential(
                nn.ConvTranspose3d(base_channels, 1,
                                   kernel_size=4, stride=2, padding=1),
                nn.Tanh()
            )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        x = self.fc(z)
        x = x.view(x.size(0), -1, 6, 7, 6)
        if self.use_interpolate:
            x = F.interpolate(x, size=(12, 14, 12), mode='trilinear', align_corners=False)
            x = self.up1(x)
            x = F.interpolate(x, size=(24, 28, 24), mode='trilinear', align_corners=False)
            x = self.up2(x)
            x = F.interpolate(x, size=self.output_shape, mode='trilinear', align_corners=False)
            x = self.up3(x)
        else:
            x = self.deconv1(x)
            x = self.deconv2(x)
            x = self.deconv3(x)
            if x.shape[2:] != self.output_shape:
                x = F.interpolate(x, size=self.output_shape, mode='trilinear', align_corners=False)
        return x


                                                              
                                                          
                                                              

class RiskLNN(nn.Module):
                         

    def __init__(
        self,
        d_z: int,
        d_clinical: int,
        d_hidden: int = 64,
        time_bins: List[int] = [12, 24, 36, 48, 60]
    ):
        super().__init__()
        self.time_bins = time_bins
        self.n_bins = len(time_bins)

        self.feature_net = nn.Sequential(
            nn.Linear(d_z + d_clinical, d_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
            nn.Dropout(0.2),
        )
        self.hazard_head = nn.Linear(d_hidden, self.n_bins)

    def forward(self, z, clinical):
        x = torch.cat([z, clinical], dim=-1)
        h = self.feature_net(x)
        return torch.sigmoid(self.hazard_head(h))


class MultiModalEncoder(nn.Module):
       
    
    def __init__(
        self,
        d_mri_latent: int = 512,
        d_clinical_latent: int = 128,
        d_roi_latent: int = 64,
        d_combined: int = 512,
        d_clinical: int = 47,
        d_roi: int = 20,
        dropout: float = 0.1
    ):
        super().__init__()
        
        self.d_mri_latent = d_mri_latent
        self.d_clinical_latent = d_clinical_latent
        self.d_roi_latent = d_roi_latent
        self.d_combined = d_combined
        
                        
        self.mri_encoder = MRIEncoder3D(
            d_latent=d_mri_latent,
            base_channels=32,
            dropout=dropout,
            use_residual=True
        )
        
                                     
        self.clinical_encoder = nn.Sequential(
            nn.Linear(d_clinical, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, d_clinical_latent),
            nn.LayerNorm(d_clinical_latent),
            nn.ReLU()
        )
        
                                 
        self.roi_encoder = nn.Sequential(
            nn.Linear(d_roi, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, d_roi_latent),
            nn.LayerNorm(d_roi_latent),
            nn.ReLU()
        )
        
                
        total_dim = d_mri_latent + d_clinical_latent + d_roi_latent
        self.fusion = nn.Sequential(
            nn.Linear(total_dim, d_combined * 2),
            nn.LayerNorm(d_combined * 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_combined * 2, d_combined),
            nn.LayerNorm(d_combined),
            nn.ReLU()
        )
    
    def forward(self, mri, clinical, roi):
           
               
        z_mri = self.mri_encoder(mri)
        z_clinical = self.clinical_encoder(clinical)
        z_roi = self.roi_encoder(roi)
        
            
        z_concat = torch.cat([z_mri, z_clinical, z_roi], dim=-1)
        z_combined = self.fusion(z_concat)
        
        return z_combined, z_mri, z_clinical, z_roi


class MultiModalDecoder(nn.Module):
       
    
    def __init__(
        self,
        d_combined: int = 512,
        d_mri_latent: int = 512,
        d_clinical_latent: int = 128,
        mri_shape: tuple = (91, 109, 91),
        dropout: float = 0.1
    ):
        super().__init__()
        
                      
        self.extract_mri = nn.Sequential(
            nn.Linear(d_combined, d_combined),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_combined, d_mri_latent)
        )
        
        self.extract_clinical = nn.Sequential(
            nn.Linear(d_combined, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, d_clinical_latent)
        )
        
                        
        self.mri_decoder = MRIDecoder3D(
            d_latent=d_mri_latent,
            base_channels=32,
            output_shape=mri_shape,
            dropout=dropout,
            use_interpolate=True
        )
        
               
        self.clinical_decoder = nn.Sequential(
            nn.Linear(d_clinical_latent, 256),
            nn.LayerNorm(256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.LayerNorm(128),
            nn.ReLU(),
            nn.Linear(128, 47)
        )
    
    def forward(self, z_combined):
           
                 
        z_mri = self.extract_mri(z_combined)
        z_clinical = self.extract_clinical(z_combined)
        
            
        mri_recon = self.mri_decoder(z_mri)
        clinical_recon = self.clinical_decoder(z_clinical)
        
        return mri_recon, clinical_recon


class JointODEFunc(nn.Module):
       
    
    def __init__(
        self,
        d_z: int,
        d_hidden: int,
        n_layers: int = 3,
        use_attention: bool = False                             
    ):
        super().__init__()
        self.d_z = d_z
        
                          
        layers = []
        layers.append(nn.Linear(d_z, d_hidden))
        layers.append(nn.Tanh())
        
        for _ in range(n_layers - 2):
            layers.append(nn.Linear(d_hidden, d_hidden))
            layers.append(nn.Tanh())
        
        layers.append(nn.Linear(d_hidden, d_z))
        
        self.net = nn.Sequential(*layers)
    
    def forward(self, t, z):
           
        return self.net(z)


class MultimodalODE(nn.Module):
       
    
    def __init__(
        self,
        d_mri_latent: int = 512,
        d_clinical_latent: int = 128,
        d_roi_latent: int = 64,
        d_combined: int = 512,
        d_clinical: int = 47,
        d_roi: int = 20,
        d_hidden: int = 128,
        n_layers_ode: int = 3,
        time_bins: List[int] = [12, 24, 36, 48, 60],
        mri_shape: tuple = (91, 109, 91),
        dropout: float = 0.1,
        use_attention: bool = False
    ):
        super().__init__()
        
        self.d_mri_latent = d_mri_latent
        self.d_clinical_latent = d_clinical_latent
        self.d_roi_latent = d_roi_latent
        self.d_combined = d_combined
        self.d_clinical = d_clinical
        self.d_roi = d_roi
        self.time_bins = time_bins
        
                
        self.encoder = MultiModalEncoder(
            d_mri_latent=d_mri_latent,
            d_clinical_latent=d_clinical_latent,
            d_roi_latent=d_roi_latent,
            d_combined=d_combined,
            d_clinical=d_clinical,
            d_roi=d_roi,
            dropout=dropout
        )
        
                
        self.decoder = MultiModalDecoder(
            d_combined=d_combined,
            d_mri_latent=d_mri_latent,
            d_clinical_latent=d_clinical_latent,
            mri_shape=mri_shape,
            dropout=dropout
        )
        
                 
        self.ode_func = JointODEFunc(
            d_z=d_combined,
            d_hidden=d_hidden,
            n_layers=n_layers_ode,
            use_attention=use_attention
        )
        
                                            
        self.risk_lnn = RiskLNN(
            d_z=d_combined,
            d_clinical=0,             
            d_hidden=d_hidden // 2,
            time_bins=time_bins
        )
    
    def encode_sequence(
        self,
        mri_sequence: List[torch.Tensor],
        clinical_sequence: List[torch.Tensor],
        roi_sequence: List[torch.Tensor]
    ) -> Tuple[List[torch.Tensor], List[torch.Tensor], List[torch.Tensor], List[torch.Tensor]]:
           
        T = len(mri_sequence)
        B = mri_sequence[0].shape[0]
        
                                                                          
                                              
        mri_bt = torch.stack(mri_sequence, dim=0).transpose(0, 1).contiguous()                            
        clinical_bt = torch.stack(clinical_sequence, dim=0).transpose(0, 1).contiguous()              
        roi_bt = torch.stack(roi_sequence, dim=0).transpose(0, 1).contiguous()                    
        
        mri_cat = mri_bt.view(B * T, *mri_bt.shape[2:])                       
        clinical_cat = clinical_bt.view(B * T, -1)                     
        roi_cat = roi_bt.view(B * T, -1)                               
        
        z_combined_cat, z_mri_cat, z_clinical_cat, z_roi_cat = self.encoder(
            mri_cat, clinical_cat, roi_cat
        )
                                                             
        def _split(x):
            return list(x.view(B, T, -1).transpose(0, 1).unbind(0))
        
        return _split(z_combined_cat), _split(z_mri_cat), _split(z_clinical_cat), _split(z_roi_cat)
    
    def compute_ode_loss(
        self,
        z_combined_sequence: List[torch.Tensor],
        time_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
           
        from torchdiffeq import odeint
        
        ode_losses = []
        T = len(z_combined_sequence)
        
        for i in range(T - 1):
            t_i = time_sequence[i]         
            t_j = time_sequence[i + 1]        
            
            if mask is not None:
                valid_mask = (mask[:, i] > 0) & (mask[:, i + 1] > 0)
                if not valid_mask.any():
                    continue
                z_i = z_combined_sequence[i][valid_mask]                
                z_j_target = z_combined_sequence[i + 1][valid_mask].detach()        
                dt_batch = t_j[valid_mask] - t_i[valid_mask]
            else:
                z_i = z_combined_sequence[i]                            
                z_j_target = z_combined_sequence[i + 1].detach()        
                dt_batch = t_j - t_i
            
            if z_i.shape[0] == 0:
                continue
            
                                       
            dt_mean = torch.clamp(dt_batch / 12.0, 0.1, 2.0).mean().item()
            t_span = torch.tensor([0.0, dt_mean], dtype=torch.float32, device=z_i.device)
            z_traj = odeint(
                self.ode_func,
                z_i,
                t_span,
                method='euler',
                options={'step_size': 0.1}
            )                            
            z_pred = z_traj[-1]                         
            
            ode_losses.append(F.mse_loss(z_pred, z_j_target))
        
        if len(ode_losses) > 0:
            return torch.stack(ode_losses).mean()
        
        return torch.tensor(0.0, device=z_combined_sequence[0].device, requires_grad=True)
    
    def compute_reconstruction_loss(
        self,
        z_combined_sequence: List[torch.Tensor],
        mri_sequence: List[torch.Tensor],
        clinical_sequence: List[torch.Tensor],
        mask: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
           
        mri_losses = []
        clinical_losses = []
        T = len(z_combined_sequence)
        
        for i, (z_combined, mri, clinical) in enumerate(
            zip(z_combined_sequence, mri_sequence, clinical_sequence)
        ):
            if mask is not None:
                valid = mask[:, i] > 0
                if not valid.any():
                    continue
                z_combined = z_combined[valid]
                mri = mri[valid]
                clinical = clinical[valid]
            
            mri_recon, clinical_recon = self.decoder(z_combined)
            mri_losses.append(F.mse_loss(mri_recon, mri))
            clinical_losses.append(F.mse_loss(clinical_recon, clinical))
        
        device = z_combined_sequence[0].device
        mri_recon_loss = torch.stack(mri_losses).mean() if mri_losses else torch.tensor(0.0, device=device, requires_grad=True)
        clinical_recon_loss = torch.stack(clinical_losses).mean() if clinical_losses else torch.tensor(0.0, device=device, requires_grad=True)
        
        return mri_recon_loss, clinical_recon_loss
    
    def _get_last_valid_token(
        self,
        z_sequence: torch.Tensor,
        mask: Optional[torch.Tensor]
    ) -> torch.Tensor:
           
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
    
    def forward_stage1(self, batch):
           
        mri_sequence = batch['mri_sequence']
        clinical_sequence = batch['clinical_sequence']
        roi_sequence = batch['roi_sequence']
        time_sequence = batch['time_sequence']
        mask = batch.get('mask_sequence', None)          
        
                        
        z_combined_seq, z_mri_seq, z_clinical_seq, z_roi_seq = self.encode_sequence(
            mri_sequence, clinical_sequence, roi_sequence
        )
        
                                                    
        ode_loss = self.compute_ode_loss(z_combined_seq, time_sequence, mask)
        
                                 
        mri_recon_loss, clinical_recon_loss = self.compute_reconstruction_loss(
            z_combined_seq, mri_sequence, clinical_sequence, mask
        )
        
        return {
            'ode_loss': ode_loss,
            'mri_recon_loss': mri_recon_loss,
            'clinical_recon_loss': clinical_recon_loss,
            'z_baseline': z_combined_seq[0]
        }
    
    def forward_stage2(self, batch):
           
        mri_sequence = batch['mri_sequence']
        clinical_sequence = batch['clinical_sequence']
        roi_sequence = batch['roi_sequence']
        mask = batch.get('mask_sequence', None)          
        
                   
        z_combined_seq, _, _, _ = self.encode_sequence(
            mri_sequence, clinical_sequence, roi_sequence
        )                              
        
                                         
        z_sequence = torch.stack(z_combined_seq, dim=1)                      
        z_last = self._get_last_valid_token(z_sequence, mask)                   
        
        dummy_clinical = torch.zeros(z_last.shape[0], 0, device=z_last.device)
        hazard = self.risk_lnn(z_last, dummy_clinical)
        
        return {
            'hazard': hazard,
            'z_baseline': z_last
        }
    
    def predict_future_clinical(self, batch, future_time: float):                    
           
        from torchdiffeq import odeint
        
                    
        mri_baseline = batch['mri_sequence'][0]
        clinical_baseline = batch['clinical_sequence'][0]
        roi_baseline = batch['roi_sequence'][0]
        
        z_combined, _, _, _ = self.encoder(mri_baseline, clinical_baseline, roi_baseline)
        
                    
        t_span = torch.tensor([0.0, future_time / 60.0], dtype=torch.float32, device=z_combined.device)
        z_traj = odeint(self.ode_func, z_combined, t_span, method='euler', options={'step_size': 0.1})
        z_future = z_traj[-1]
        
                  
        _, clinical_future = self.decoder(z_future)
        
        return clinical_future
    
    def freeze_encoder_decoder(self):
                       
        for param in self.encoder.parameters():
            param.requires_grad = False
        for param in self.decoder.parameters():
            param.requires_grad = False
    
    def freeze_ode(self):
                   
        for param in self.ode_func.parameters():
            param.requires_grad = False
    
    def freeze_encoder_decoder_ode(self):
                           
        self.freeze_encoder_decoder()
        self.freeze_ode()
