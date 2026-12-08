                                                                   

from .dataset import (
    TemporalMRIDataset,
    TemporalSurvivalDataset,
    collate_temporal_batch as _collate_temporal_batch,
)


def trim_collated_temporal_batch(result):
                                                                                
    mask = result.get("mask_sequence")
    if mask is None or mask.ndim != 2 or mask.shape[1] <= 1:
        return result
                                                                             
                                                                             
                                                               
    occupied = (mask > 0).any(dim=0).nonzero(as_tuple=False).flatten()
    keep = int(occupied[-1].item()) + 1 if occupied.numel() else 1
    keep = max(1, min(keep, int(mask.shape[1])))
    if keep == mask.shape[1]:
        return result

    for key in (
        "mri_sequence",
        "roi_sequence",
        "clinical_sequence",
        "clinical_observed_sequence",
        "time_sequence",
    ):
        value = result.get(key)
        if isinstance(value, list):
            result[key] = value[:keep]
    result["mask_sequence"] = mask[:, :keep]
    for key in ("mri_available_sequence", "roi_available_sequence"):
        value = result.get(key)
        if value is not None and value.ndim >= 2:
            result[key] = value[:, :keep]
    return result


def collate_temporal_batch(batch):
    return _collate_temporal_batch(batch)


def collate_temporal_batch_trimmed(batch):
    return trim_collated_temporal_batch(_collate_temporal_batch(batch))


__all__ = [
    "TemporalMRIDataset",
    "TemporalSurvivalDataset",
    "collate_temporal_batch",
    "collate_temporal_batch_trimmed",
    "trim_collated_temporal_batch",
]
