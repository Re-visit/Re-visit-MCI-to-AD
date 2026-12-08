   

from __future__ import annotations

import numpy as np


try:                                                                 
    from lifelines.utils import concordance_index as concordance_index
except ModuleNotFoundError:                                                       

    def concordance_index(event_times, predicted_scores, event_observed=None) -> float:
        times = np.asarray(event_times, dtype=float).reshape(-1)
        scores = np.asarray(predicted_scores, dtype=float).reshape(-1)
        if event_observed is None:
            events = np.ones_like(times, dtype=bool)
        else:
            events = np.asarray(event_observed).astype(bool).reshape(-1)

        valid = np.isfinite(times) & np.isfinite(scores) & np.isfinite(events.astype(float))
        times, scores, events = times[valid], scores[valid], events[valid]
        n = len(times)
        if n < 2:
            return float("nan")

        concordant = 0.0
        comparable = 0
        for i in range(n):
            for j in range(i + 1, n):
                if times[i] == times[j]:
                    continue
                if times[i] < times[j]:
                    early, late = i, j
                else:
                    early, late = j, i
                if not events[early]:
                    continue
                comparable += 1
                if scores[early] < scores[late]:
                    concordant += 1.0
                elif scores[early] == scores[late]:
                    concordant += 0.5
        return concordant / comparable if comparable else float("nan")


try:                                                         
    from sksurv.metrics import (
        cumulative_dynamic_auc as cumulative_dynamic_auc,
        brier_score as brier_score,
        concordance_index_ipcw as concordance_index_ipcw,
        integrated_brier_score as integrated_brier_score,
    )
    from sksurv.util import Surv as Surv
except ModuleNotFoundError:                    
    from sklearn.metrics import roc_auc_score

    class Surv:
        @staticmethod
        def from_arrays(event, time):
            return {
                "event": np.asarray(event).astype(bool).reshape(-1),
                "time": np.asarray(time, dtype=float).reshape(-1),
            }

    def _surv_event_time(surv):
        if isinstance(surv, dict):
            return surv["event"], surv["time"]
        return np.asarray(surv["event"]).astype(bool), np.asarray(surv["time"], dtype=float)

    def cumulative_dynamic_auc(survival_train, survival_test, estimate, times):
        events, event_times = _surv_event_time(survival_test)
        scores = np.asarray(estimate, dtype=float).reshape(-1)
        aucs = []
        for t in np.asarray(times, dtype=float).reshape(-1):
            y = events & (event_times <= t)
            if len(np.unique(y.astype(int))) < 2:
                aucs.append(np.nan)
            else:
                aucs.append(float(roc_auc_score(y.astype(int), scores)))
        aucs = np.asarray(aucs, dtype=float)
        return aucs, float(np.nanmean(aucs)) if np.isfinite(aucs).any() else float("nan")

    def brier_score(survival_train, survival_test, estimate, times):
        events, event_times = _surv_event_time(survival_test)
        estimates = np.asarray(estimate, dtype=float)
        times_arr = np.asarray(times, dtype=float).reshape(-1)
        if estimates.ndim == 1:
            estimates = estimates.reshape(-1, 1)
        if estimates.shape[1] != len(times_arr):
            estimates = np.repeat(estimates[:, :1], len(times_arr), axis=1)
        vals = []
        for j, t in enumerate(times_arr):
            survived = ~((events) & (event_times <= t))
            pred_surv = estimates[:, j]
            vals.append(float(np.mean((survived.astype(float) - pred_surv) ** 2)))
        return times_arr, np.asarray(vals, dtype=float)

    def integrated_brier_score(survival_train, survival_test, estimate, times):
        _, vals = brier_score(survival_train, survival_test, estimate, times)
        return float(np.nanmean(vals)) if vals.size else float("nan")

    def concordance_index_ipcw(survival_train, survival_test, estimate, tau=None):
        events, times = _surv_event_time(survival_test)
        c = concordance_index(times, -np.asarray(estimate, dtype=float), events)
        return c, 0, 0, 0, 0
