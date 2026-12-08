   

import torch
from torch.utils.data import Dataset
import numpy as np
from typing import List, Dict, Tuple, Optional
import logging

logger = logging.getLogger(__name__)

MMSE_FEATURE_INDEX = 3
DEFAULT_TIME_BINS = [12, 24, 36, 48, 60]


class TemporalMRIDataset(Dataset):
       
    
    def __init__(
        self,
        data: List[Dict],
        max_visits: int = 5,
        min_visits: int = 2,
        use_mri: bool = True,
        use_roi: bool = True,
        d_clinical: int = 47,
        d_roi: int = 20,
        mri_shape: tuple = (91, 109, 91),
        feature_indices: Optional[np.ndarray] = None,
    ):
           
        self.max_visits = max_visits
        self.min_visits = min_visits
        self.use_mri = use_mri
        self.use_roi = use_roi
        self.d_clinical = len(feature_indices) if feature_indices is not None else d_clinical
        self.d_clinical_raw = d_clinical
        self.d_roi = d_roi
        self.mri_shape = mri_shape
        self.feature_indices = feature_indices
        
                              
        self.data = []
        for patient in data:
            visits = patient['visits']
            if len(visits) >= min_visits:
                self.data.append(patient)
        
        logger.info(f"Created temporal dataset with {len(self.data)} patients")
        logger.info(f"  Min visits: {min_visits}, Max visits: {max_visits}")
        logger.info(f"  Use MRI: {use_mri}, Use ROI: {use_roi}")
        if feature_indices is not None:
            logger.info(f"  Feature subset: {len(feature_indices)} / {d_clinical}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        patient = self.data[idx]
        visits = patient['visits']
        
                
        visits = visits[:self.max_visits]
        n_visits = len(visits)
        
              
        mri_sequence = []
        roi_sequence = []
        clinical_sequence = []
        time_sequence = []
        mask_sequence = []
        clinical_observed_sequence = []
        mri_available_sequence = []
        roi_available_sequence = []
        
        for visit in visits:
                 
            if self.use_mri and 'mri_data' in visit:
                mri = torch.from_numpy(visit['mri_data']).float()
                if mri.dim() == 3:
                    mri = mri.unsqueeze(0)                
            else:
                mri = torch.zeros(1, *self.mri_shape)
            mri_sequence.append(mri)
            
                 
            if self.use_roi and 'roi_features' in visit:
                roi = torch.from_numpy(visit['roi_features']).float()
            else:
                roi = torch.zeros(self.d_roi)
            roi_sequence.append(roi)
            
                      
            if 'clinical_features' in visit:
                clinical = torch.from_numpy(visit['clinical_features']).float()
                if self.feature_indices is not None:
                    clinical = clinical[self.feature_indices]
            else:
                clinical = torch.zeros(self.d_clinical)
            clinical_sequence.append(clinical)
            
                                                                
            if 'clinical_mask' in visit and visit['clinical_mask'] is not None:
                obs = 1.0 - torch.from_numpy(np.array(visit['clinical_mask'], dtype=np.float32))
                if self.feature_indices is not None:
                    obs = obs[self.feature_indices]
            else:
                obs = torch.ones(self.d_clinical)
            clinical_observed_sequence.append(obs)
            
                                         
            mri_available_sequence.append(float(visit.get('mri_available', int('mri_data' in visit))))
            roi_available_sequence.append(float(visit.get('roi_available', int('roi_features' in visit))))
            
                      
            time = torch.tensor(visit['time'], dtype=torch.float32)
            time_sequence.append(time)
            
                            
            mask_sequence.append(1.0)
        
                                                       
        while len(mri_sequence) < self.max_visits:
            mri_sequence.append(torch.zeros_like(mri_sequence[0]))
            roi_sequence.append(torch.zeros_like(roi_sequence[0]))
            clinical_sequence.append(torch.zeros_like(clinical_sequence[0]))
            clinical_observed_sequence.append(torch.zeros(self.d_clinical))
            mri_available_sequence.append(0.0)
            roi_available_sequence.append(0.0)
            time_sequence.append(torch.tensor(-1.0))
            mask_sequence.append(0.0)
        
        return {
            'mri_sequence': mri_sequence,
            'roi_sequence': roi_sequence,
            'clinical_sequence': clinical_sequence,
            'clinical_observed_sequence': clinical_observed_sequence,
            'mri_available_sequence': torch.tensor(mri_available_sequence),
            'roi_available_sequence': torch.tensor(roi_available_sequence),
            'time_sequence': time_sequence,
            'mask_sequence': torch.tensor(mask_sequence),
            'n_visits': n_visits,
            'patient_id': patient.get('patient_id', idx)
        }


class TemporalSurvivalDataset(Dataset):
       
    
    def __init__(
        self,
        data: List[Dict],
        max_visits: int = 5,
        min_visits: int = 1,
        use_mri: bool = True,
        use_roi: bool = True,
        d_clinical: int = 47,
        d_roi: int = 20,
        mri_shape: tuple = (91, 109, 91),
        feature_indices: Optional[np.ndarray] = None,
        time_bins: Optional[List[float]] = None,
    ):
           
        self.max_visits = max_visits
        self.min_visits = min_visits
        self.use_mri = use_mri
        self.use_roi = use_roi
        self.d_clinical = len(feature_indices) if feature_indices is not None else d_clinical
        self.d_clinical_raw = d_clinical
        self.d_roi = d_roi
        self.mri_shape = mri_shape
        self.feature_indices = feature_indices
        self.time_bins = time_bins or DEFAULT_TIME_BINS
        
                        
        self.data = []
        for patient in data:
            visits = patient['visits']
            if len(visits) >= min_visits and 'event' in patient and 'event_time' in patient:
                self.data.append(patient)
        
        logger.info(f"Created survival dataset with {len(self.data)} patients")
        if feature_indices is not None:
            logger.info(f"  Feature subset: {len(feature_indices)} / {d_clinical}")
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        patient = self.data[idx]
        visits = patient['visits']
        
                
        visits = visits[:self.max_visits]
        n_visits = len(visits)
        
        mri_sequence = []
        roi_sequence = []
        clinical_sequence = []
        time_sequence = []
        mask_sequence = []
        clinical_observed_sequence = []
        mri_available_sequence = []
        roi_available_sequence = []
        
        for visit in visits:
                 
            if self.use_mri and 'mri_data' in visit:
                mri = torch.from_numpy(visit['mri_data']).float()
                if mri.dim() == 3:
                    mri = mri.unsqueeze(0)
            else:
                mri = torch.zeros(1, *self.mri_shape)
            mri_sequence.append(mri)
            
                 
            if self.use_roi and 'roi_features' in visit:
                roi = torch.from_numpy(visit['roi_features']).float()
            else:
                roi = torch.zeros(self.d_roi)
            roi_sequence.append(roi)
            
                      
            if 'clinical_features' in visit:
                clinical = torch.from_numpy(visit['clinical_features']).float()
                if self.feature_indices is not None:
                    clinical = clinical[self.feature_indices]
            else:
                clinical = torch.zeros(self.d_clinical)
            clinical_sequence.append(clinical)
            
                                                                
            if 'clinical_mask' in visit and visit['clinical_mask'] is not None:
                obs = 1.0 - torch.from_numpy(np.array(visit['clinical_mask'], dtype=np.float32))
                if self.feature_indices is not None:
                    obs = obs[self.feature_indices]
            else:
                obs = torch.ones(self.d_clinical)
            clinical_observed_sequence.append(obs)
            
                                         
            mri_available_sequence.append(float(visit.get('mri_available', int('mri_data' in visit))))
            roi_available_sequence.append(float(visit.get('roi_available', int('roi_features' in visit))))
            
                     
            time_sequence.append(torch.tensor(visit['time'], dtype=torch.float32))
            mask_sequence.append(1.0)
        
                                                         
        while len(mri_sequence) < self.max_visits:
            mri_sequence.append(torch.zeros_like(mri_sequence[0]))
            roi_sequence.append(torch.zeros_like(roi_sequence[0]))
            clinical_sequence.append(torch.zeros_like(clinical_sequence[0]))
            clinical_observed_sequence.append(torch.zeros(self.d_clinical))
            mri_available_sequence.append(0.0)
            roi_available_sequence.append(0.0)
            time_sequence.append(torch.tensor(-1.0))
            mask_sequence.append(0.0)
        
              
        event = torch.tensor(patient['event'], dtype=torch.long)
        event_time = torch.tensor(patient['event_time'], dtype=torch.float32)

                                                                             
                                                                             
                                                                              
        K = len(self.time_bins)
        mmse_gt = torch.full((K,), float('nan'))
        mmse_mask = torch.zeros(K)
        mmse_baseline = float('nan')
        tolerance = 3.0
        for visit in visits:
            if 'mmse_raw' in visit:
                mmse_val = float(visit['mmse_raw'])
            else:
                clin = visit.get('clinical_features', None)
                if clin is None or len(clin) <= MMSE_FEATURE_INDEX:
                    continue
                clin_mask = visit.get('clinical_mask', None)
                if (
                    clin_mask is not None
                    and len(clin_mask) > MMSE_FEATURE_INDEX
                    and float(clin_mask[MMSE_FEATURE_INDEX]) >= 0.5
                ):
                    continue
                mmse_val = float(clin[MMSE_FEATURE_INDEX])
            if not np.isfinite(mmse_val):
                continue
            t = float(visit['time'])
            if abs(t) <= tolerance and not np.isfinite(mmse_baseline):
                mmse_baseline = mmse_val
            for k, tb in enumerate(self.time_bins):
                if abs(t - float(tb)) <= tolerance and mmse_mask[k] == 0:
                    mmse_gt[k] = mmse_val
                    mmse_mask[k] = 1.0
                    break
        mmse_delta_gt = mmse_gt - mmse_baseline
        mmse_delta_mask = mmse_mask.clone()
        if not np.isfinite(mmse_baseline):
            mmse_baseline = 0.0
            mmse_delta_mask.zero_()
        mmse_gt = torch.nan_to_num(mmse_gt, nan=0.0)
        mmse_delta_gt = torch.nan_to_num(mmse_delta_gt, nan=0.0)
        
        return {
            'mri_sequence': mri_sequence,
            'roi_sequence': roi_sequence,
            'clinical_sequence': clinical_sequence,
            'clinical_observed_sequence': clinical_observed_sequence,
            'mri_available_sequence': torch.tensor(mri_available_sequence),
            'roi_available_sequence': torch.tensor(roi_available_sequence),
            'time_sequence': time_sequence,
            'mask_sequence': torch.tensor(mask_sequence),
            'event': event,
            'event_time': event_time,
            'mmse_gt': mmse_gt,
            'mmse_mask': mmse_mask,
            'mmse_delta_gt': mmse_delta_gt,
            'mmse_delta_mask': mmse_delta_mask,
            'mmse_baseline_gt': torch.tensor(mmse_baseline, dtype=torch.float32),
            'patient_id': patient.get('patient_id', idx)
        }


def collate_temporal_batch(batch):
       
    T = len(batch[0]['mri_sequence'])                       
    
    result = {
        'mri_sequence': [
            torch.stack([item['mri_sequence'][t] for item in batch]) for t in range(T)
        ],
        'roi_sequence': [
            torch.stack([item['roi_sequence'][t] for item in batch]) for t in range(T)
        ],
        'clinical_sequence': [
            torch.stack([item['clinical_sequence'][t] for item in batch]) for t in range(T)
        ],
        'time_sequence': [
            torch.stack([item['time_sequence'][t] for item in batch]) for t in range(T)
        ],
        'mask_sequence': torch.stack([item['mask_sequence'] for item in batch])          
    }
    
                                                                            
    if 'clinical_observed_sequence' in batch[0]:
        result['clinical_observed_sequence'] = [
            torch.stack([item['clinical_observed_sequence'][t] for item in batch]) for t in range(T)
        ]
    
                                                                               
    if 'mri_available_sequence' in batch[0]:
        result['mri_available_sequence'] = torch.stack(
            [item['mri_available_sequence'] for item in batch]
        )          
    if 'roi_available_sequence' in batch[0]:
        result['roi_available_sequence'] = torch.stack(
            [item['roi_available_sequence'] for item in batch]
        )          
    
    if 'event' in batch[0]:
        result['event'] = torch.stack([item['event'] for item in batch])
        result['event_time'] = torch.stack([item['event_time'] for item in batch])

    if 'mmse_gt' in batch[0]:
        result['mmse_gt'] = torch.stack([item['mmse_gt'] for item in batch])
        result['mmse_mask'] = torch.stack([item['mmse_mask'] for item in batch])
    if 'mmse_delta_gt' in batch[0]:
        result['mmse_delta_gt'] = torch.stack([item['mmse_delta_gt'] for item in batch])
        result['mmse_delta_mask'] = torch.stack([item['mmse_delta_mask'] for item in batch])
        result['mmse_baseline_gt'] = torch.stack([item['mmse_baseline_gt'] for item in batch])
    
    return result
