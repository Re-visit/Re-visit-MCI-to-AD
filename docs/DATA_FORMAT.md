# Input data contract

The repository does not redistribute ADNI or NACC data. Users must obtain the
datasets under their respective data-use agreements and create an aligned
Python pickle containing either a list of patient dictionaries or a dictionary
with participant-disjoint `train`, `val`, and `test` lists.

Each patient record has the following structure:

```python
{
    "patient_id": "subject-id",
    "event": 1,                 # 1=conversion, 0=right censored
    "event_time": 42.0,        # months from the patient's time origin
    "visits": [
        {
            "time": 0.0,       # months from the same time origin
            "mri_data": np.ndarray((91, 109, 91), dtype=np.float32),
            "roi_features": np.ndarray((20,), dtype=np.float32),
            "clinical_features": np.ndarray((79,), dtype=np.float32),
            "clinical_mask": np.ndarray((79,), dtype=np.float32),
            "mri_available": 1,
            "roi_available": 1,
        },
    ],
}
```

`clinical_mask` uses `1=missing` and `0=observed`. Missing MRI and ROI inputs
are represented by absent arrays or zero placeholders; the primary ReVisit-AD
configuration does not use modality-availability gating. The raw clinical
vector must follow the 79-channel aligned ADNI/NACC schema. ReVisit-AD selects the
37 channels listed in `src/revisit_ad/clinical_features.csv`.

Clinical features must be preprocessed according to this data contract before
training.

For rolling-landmark training, the loader creates eligible prediction records
using only visits visible at each landmark. The primary configuration retains
at most the 10 most recent visible visits and predicts conversion over a
60-month design horizon, with 36 months as the primary reporting horizon.

Do not commit source data, derived patient-level arrays, prediction bundles, or
trained checkpoints to a public repository unless the applicable data-use
agreement explicitly permits it.
