from scipy.stats import mannwhitneyu
from statsmodels.stats.multitest import multipletests
from meth_parser import Interval_infos, Meth_metrics
import warnings
import numpy as np


def DMRs(case, control, correction = 'fdr_bh', full_out = False ,keys = None, stat_thr = 0.05, meth_thr = 217, cov_thr = None, overlap_thr = 0.3):

    if keys is None:
        keys = list(case.parsing_res.keys())

    case_betas    = []
    control_betas = []
    case_covs     = []
    control_covs  = []
    pvalues       = []
    valid_keys    = []

    for key in keys:
        case_int    = case.parsing_res[key]
        control_int = control.parsing_res[key]

        if not (case_int.cg_only and control_int.cg_only):
            warnings.warn(
                f'Region {key} skipped: 1v1 representation supported only for CG context data.',
                RuntimeWarning
            )
            continue

        c_beta, c_cov, _, _ = case_int._get_whole_interval_signatures(entropy=False, thr=meth_thr, overlap_thr=overlap_thr)
        k_beta, k_cov, _, _ = control_int._get_whole_interval_signatures(entropy=False, thr=meth_thr, overlap_thr=overlap_thr)

        if np.isnan(c_beta) or np.isnan(k_beta):
            warnings.warn(
                f'Region {key} skipped: no column with sufficient coverage in case or control.',
                RuntimeWarning
            )
            continue

        if cov_thr is not None and min(c_cov, k_cov) < cov_thr:
            warnings.warn(
                f'Region {key} skipped: coverage below cov_thr in case or control.',
                RuntimeWarning
            )
            continue

        c_read_betas = case_int._get_read_betas(thr=meth_thr, overlap_thr=overlap_thr)
        k_read_betas = control_int._get_read_betas(thr=meth_thr, overlap_thr=overlap_thr)

        if len(c_read_betas) == 0 or len(k_read_betas) == 0:
            warnings.warn(
                f'Region {key} skipped: no covered reads in case or control.',
                RuntimeWarning
            )
            continue

        _, pval = mannwhitneyu(c_read_betas, k_read_betas)

        case_betas.append(c_beta)
        control_betas.append(k_beta)
        case_covs.append(c_cov)
        control_covs.append(k_cov)
        pvalues.append(pval)
        valid_keys.append(key)

    case_betas    = np.array(case_betas,    dtype=float)
    control_betas = np.array(control_betas, dtype=float)
    case_covs     = np.array(case_covs,     dtype=float)
    control_covs  = np.array(control_covs,  dtype=float)
    pvalues       = np.array(pvalues,       dtype=float)
    delta_betas = case_betas - control_betas
    
    if correction is not None:
        rejected, p_adj, _, _ = multipletests(pvalues, alpha=stat_thr, method=correction)
    else:
        rejected, p_adj = None, None

    if full_out:
        return delta_betas, case_betas, control_betas, case_covs, control_covs, valid_keys, rejected, p_adj, pvalues
    else:
        return delta_betas, case_covs, control_covs, valid_keys, rejected, p_adj, pvalues


#def cluster_reads 
    
