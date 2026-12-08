   

import torch
import torch.nn as nn
import numpy as np
from typing import Optional


class ClinicalFiLM(nn.Module):
       

    def __init__(
        self,
        d_clinical: int,
        d_context: int,
        d_hidden: int = 64,
        init_gamma: float = 1.0,
        feature_mask: Optional[torch.Tensor] = None,
    ):
        super().__init__()
        self.d_clinical = d_clinical
        self.d_context  = d_context

                  
        self.trunk = nn.Sequential(
            nn.Linear(d_context, d_hidden),
            nn.ReLU(),
            nn.Linear(d_hidden, d_hidden),
            nn.ReLU(),
        )

                                                           
        self.gamma_head = nn.Linear(d_hidden, d_clinical)
        self.beta_head  = nn.Linear(d_hidden, d_clinical)

                                  
        nn.init.zeros_(self.gamma_head.weight)
        nn.init.constant_(self.gamma_head.bias, init_gamma)
        nn.init.zeros_(self.beta_head.weight)
        nn.init.zeros_(self.beta_head.bias)
        if feature_mask is None:
            self.register_buffer("feature_mask", None, persistent=False)
        else:
            self.set_feature_mask(feature_mask)

    def set_feature_mask(self, feature_mask) -> None:
                                                                       
        mask = torch.as_tensor(feature_mask, dtype=torch.float32).view(1, -1)
        if mask.shape[1] != self.d_clinical:
            raise ValueError(
                f"ClinicalFiLM feature_mask length {mask.shape[1]} != d_clinical {self.d_clinical}"
            )
        self.register_buffer("feature_mask", mask, persistent=False)

    def forward(
        self,
        clinical: torch.Tensor,
        context: torch.Tensor,
    ) -> torch.Tensor:
           
        h     = self.trunk(context)                                         
        gamma = torch.relu(self.gamma_head(h))                                    
        beta  = self.beta_head(h)                                             
        modulated = gamma * clinical + beta
        if self.feature_mask is None:
            return modulated
        mask = self.feature_mask.to(device=clinical.device, dtype=clinical.dtype)
        return mask * modulated + (1.0 - mask) * clinical

    def regularization_loss(self, lambda_l1: float = 1e-3) -> torch.Tensor:
           
        values = self.gamma_head.bias.abs()
        if self.feature_mask is not None:
            values = values * self.feature_mask.view(-1).to(values.device)
        return lambda_l1 * values.sum()

    def get_feature_importance(self) -> np.ndarray:
           
        with torch.no_grad():
            values = self.gamma_head.bias.abs()
            if self.feature_mask is not None:
                values = values * self.feature_mask.view(-1).to(values.device)
            return values.cpu().numpy()
