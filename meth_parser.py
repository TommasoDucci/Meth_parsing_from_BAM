import pysam
import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix, save_npz, vstack
from dataclasses import dataclass


def filter_by_overlap(meth_mat, overlap_thr=0.5):
    # tiene solo i reads che coprono almeno overlap_thr della lunghezza dell'intervallo
    cov_frac = np.sum(meth_mat != 0, axis=1) / meth_mat.shape[1]
    return meth_mat[cov_frac >= overlap_thr]


def compute_entropy(mat, thr):

    binary_mat = (mat >= thr) & (mat != 256)

    n_reads = binary_mat.shape[0]
    if n_reads < 2:
        return np.nan

    _, counts = np.unique(binary_mat, axis=0, return_counts=True)
    probs = counts / n_reads
    entr  = -np.sum(probs * np.log2(probs))

    window   = binary_mat.shape[1]
    max_entr = np.log2(2 ** window)

    normalized_entr = float(entr / max_entr)

    return normalized_entr


def compute_metrics(meth_mat, pos_arr, entropy=True, window=None, thr=217):

    mat_beta  = meth_mat.toarray()
    mat_beta[mat_beta == 256] = 0
    beta_sum  = mat_beta.sum(axis=0)
    del mat_beta
    covs_beta = meth_mat.getnnz(axis=0)
    betas     = np.where(covs_beta > 0, beta_sum / (covs_beta * 255), np.nan)
    pos_beta = pos_arr

    if entropy:
        entrs    = []
        pos_entr = []
        cov_entr = []
        n_cols   = meth_mat.shape[1]
        current  = 0

        while current + window <= n_cols:
            start = current
            end   = current + window

            mat = meth_mat[:, start:end].toarray()
            selected_idxs = (mat != 0).all(axis=1)
            mat = mat[selected_idxs, :]

            cov_entr.append(mat.shape[0])
            pos_entr.append(pos_arr[start])

            entr_val = compute_entropy(mat, thr)
            entrs.append(entr_val)

            current += window

        return (betas, covs_beta, pos_beta), (entrs, cov_entr, pos_entr)

    else:
        return (betas, covs_beta, pos_beta), None

#def compute_freqs(meth_mat, pos,window, thr):
#    meth_mat = meth_mat.toarray()
#    bynari_math = (meth_mat > thr) & (meth_mat != 256)



@dataclass
class Interval_infos:
    meth_fwd : object  # CSC sparse matrix (n_fwd_reads x n_C_positions), uint16
    meth_rev : object  # CSC sparse matrix (n_rev_reads x n_G_positions), uint16
    pos_fwd  : list    # C reference positions (column order for meth_fwd)
    pos_rev  : list    # G reference positions (column order for meth_rev)
    cg_only : bool

    def _get_metrics(self, aggregate = False, entropy=True, window=10, thr=217):

        if aggregate and not self.cg_only:
            raise ValueError("Cannot aggregate methylation calls outside CG dinucleotides")
        
        elif aggregate and self.cg_only:
            meth_mat = vstack([self.meth_fwd, self.meth_rev])
            metrics_beta, metrics_entr = compute_metrics(meth_mat, 
                                                    self.pos_fwd, entropy, window, thr)
            return [metrics_beta,metrics_entr],None
        
        elif not aggregate:
            metrics_beta_fwd, metrics_entr_fwd = compute_metrics(self.meth_fwd, 
                                                    self.pos_fwd, entropy, window, thr)
            metrics_beta_rev, metrics_entr_rev = compute_metrics(self.meth_rev, 
                                                    self.pos_rev, entropy, window, thr)
            
            return [metrics_beta_fwd, metrics_entr_fwd],[metrics_beta_rev, metrics_entr_rev]
    
    def _get_epi_freqs(self, aggregate = False, window=10, thr=217):
        
        if aggregate and not self.cg_only:
            raise ValueError("Cannot aggregate methylation calls outside CG dinucleotides")
        
        elif aggregate and self.cg_only:
            meth_mat = vstack([self.meth_fwd, self.meth_rev])
            epi_freqs = compute_freqs(meth_mat, self.pos_fwd,window, thr)
            return epi_freqs
        
        elif not aggregate:
            epi_freqs_fwd = compute_freqs(meth_mat, self.pos_fwd,window, thr)
            epi_freqs_rev = compute_freqs(meth_mat, self.pos_fwd,window, thr)
            
            return epi_freqs_fwd, epi_freqs_rev
    
    def _get_whole_interval_signatures(self, entropy = True, thr = 217, overlap_thr = 0.5):
        if not self.cg_only:
            raise ValueError('Aggregated statistics can be computed only for CG context data')
        meth_mat = np.concatenate([self.meth_fwd.toarray(), self.meth_rev.toarray()], axis=0)
        meth_mat = filter_by_overlap(meth_mat, overlap_thr)

        beta_matrix = meth_mat.copy()
        beta_matrix[beta_matrix == 256] = 0
        covs = np.sum(meth_mat != 0, axis=0)
        avg_betas = np.where(covs > 0, np.sum(beta_matrix, axis=0) / (covs * 255), np.nan)
        avg_beta = np.nanmean(avg_betas)
        cov = np.mean(covs)

        if entropy:
            entr = compute_entropy(meth_mat,thr)
            cov_entr = np.sum((meth_mat != 0).all(axis=1))

            return avg_beta,cov,entr,cov_entr
        else:
            return avg_beta,cov,None,None

    def _get_read_betas(self, thr = 217, overlap_thr = 0.5):
        # beta medio per read sull'intervallo, per test caso vs controllo a livello di regione
        if not self.cg_only:
            raise ValueError('Aggregated statistics can be computed only for CG context data')
        meth_mat = np.concatenate([self.meth_fwd.toarray(), self.meth_rev.toarray()], axis=0)  # (n_reads, n_pos)
        meth_mat = filter_by_overlap(meth_mat, overlap_thr)

        beta_matrix = meth_mat.copy().astype(float)
        beta_matrix[beta_matrix == 256] = 0
        read_cov   = np.sum(meth_mat != 0, axis=1)
        read_betas = np.where(read_cov > 0, beta_matrix.sum(axis=1) / (read_cov * 255), np.nan)

        return read_betas[~np.isnan(read_betas)]



def get_meth_metrics(segment, mod_pos_index):
    """
    Return 5mC probabilities for every position in mod_pos_index
    covered by this read.

    mod_pos_index : dict {ref_position -> column_index}

    Returns
    -------
    values   : list[int]  probabilities 0-255 (0 = implicit canonical)
    col_idxs : list[int]  matching column indices

    An entry is created for every covered position, including those
    with prob=0 (implicit canonical). The caller uses a separate
    coverage matrix to distinguish covered-but-canonical from not-covered.
    """
    try:
        mods = segment.modified_bases
    except Exception:
        mods = None
    if mods is None:
        return [], []

    # build query_pos -> explicit 5mC probability
    query_to_prob = {}
    for mod_k, mod_v in mods.items():
        if mod_k[2] == 'm':  # 5mC
            for qpos, prob in mod_v:
                query_to_prob[qpos] = prob

    values   = []
    col_idxs = []

    # single pass through aligned pairs — O(read_length) with O(1) dict lookups
    for qpos, rpos in segment.get_aligned_pairs():
        if qpos is None or rpos is None:
            continue  # insertion or deletion
        col_idx = mod_pos_index.get(rpos)
        if col_idx is None:
            continue  # outside region of interest
        values.append(query_to_prob.get(qpos, 256))  # considero gli zero impliciti 
        col_idxs.append(col_idx)                     #come overflow e mappo su 256

    return values, col_idxs

def get_meth_from_intervals(bam_path, reference_path, intervals, CG_only = True):
    """
    Build per-read methylation matrices for forward and reverse reads separately.

    Returns
    -------
    {interval_id: Interval_metrics}

    Values 1-255 are methylation probabilities; 256 = covered but canonical.
    Structural zeros (absent entries) = position not covered by the read.
    """
    bam_file  = pysam.AlignmentFile(bam_path, 'rb')
    reference = pysam.Fastafile(reference_path)

    results = {}

    for _, interval in intervals.iterrows():
        chrom = interval['chr']
        start = int(interval['start'])
        end   = int(interval['end'])

        seq = reference.fetch(chrom, start, end)

        if CG_only:
            fwd_mod_pos   = sorted(start + i for i, b in enumerate(seq)
                                   if b == 'C' and i + 1 < len(seq) and seq[i+1] == 'G')
            rev_mod_pos   = sorted(start + i for i, b in enumerate(seq)
                                   if b == 'G' and i > 0 and seq[i-1] == 'C')
        else:
            fwd_mod_pos   = sorted(start + i for i, b in enumerate(seq) 
                                   if (b == 'C'))
            rev_mod_pos   = sorted(start + i for i, b in enumerate(seq) 
                                   if (b == 'G'))

        fwd_pos_index = {pos: i for i, pos in enumerate(fwd_mod_pos)}
        rev_pos_index = {pos: i for i, pos in enumerate(rev_mod_pos)}

        n_col_fwd = len(fwd_mod_pos)
        n_col_rev = len(rev_mod_pos)

        meth_vals_fwd, meth_rows_fwd, meth_cols_fwd = [], [], []
        meth_vals_rev, meth_rows_rev, meth_cols_rev = [], [], []

        row_fwd = 0
        row_rev = 0

        for read in bam_file.fetch(chrom, start, end):
            if read.is_secondary or read.is_supplementary:
                continue

            if not read.is_reverse:
                vals, cols = get_meth_metrics(read, fwd_pos_index)
                if cols:
                    meth_vals_fwd.extend(vals)
                    meth_rows_fwd.extend([row_fwd] * len(cols))
                    meth_cols_fwd.extend(cols)
                row_fwd += 1
            else:
                vals, cols = get_meth_metrics(read, rev_pos_index)
                if cols:
                    meth_vals_rev.extend(vals)
                    meth_rows_rev.extend([row_rev] * len(cols))
                    meth_cols_rev.extend(cols)
                row_rev += 1

        meth_fwd = coo_matrix((meth_vals_fwd, (meth_rows_fwd, meth_cols_fwd)),
                              shape=(row_fwd, n_col_fwd), dtype=np.uint16).tocsc()
        meth_rev = coo_matrix((meth_vals_rev, (meth_rows_rev, meth_cols_rev)),
                              shape=(row_rev, n_col_rev), dtype=np.uint16).tocsc()

        interval_id = f"{chrom}_{start}_{end}"
        results[interval_id] = Interval_infos(
            meth_fwd = meth_fwd,
            meth_rev = meth_rev,
            pos_fwd  = fwd_mod_pos,
            pos_rev  = rev_mod_pos,
            cg_only = CG_only
        )

    bam_file.close()
    reference.close()

    return results


class Meth_metrics:
    def __init__(self, bam_path, reference_path, intervals=None):
        self.bam_path       = bam_path
        self.reference_path = reference_path
        self.intervals      = intervals
        self.parsing_res    = None  # {interval_id: Interval_metrics}

    def _parse_bam(self):
        self.parsing_res = get_meth_from_intervals(
            self.bam_path, self.reference_path, self.intervals
        )
    def _get_intervals_metrics(self,aggregate = False, entropy=True, window=10, thr=217):
        metrics = {}
        
        for interval_id,infos in self.parsing_res.items():
            metrics[interval_id] = infos._get_metrics(aggregate, entropy, window, thr)
        
        return metrics

    def _build_tables_from_metrics(self,metrics):

        tables_dict = {}
        for interval_id,metr in metrics.items():
            tables_dict[interval_id] = []
            for m in metr:
                if m is not None:
                    #(betas, covs_beta, pos_beta), (entrs, cov_entr, pos_entr)
                    beta_info, entr_info = m

                    betas_df = pd.DataFrame({'beta' : beta_info[0],
                                             'cov_beta' : beta_info[1],
                                             'pos_beta' : beta_info[2]
                                             })
                    
                    if entr_info is not None:
                        window = betas_df.shape[0] // len(entr_info[0])
                        entrs_df = pd.DataFrame({'entr' : np.repeat(entr_info[0],window),
                                            'cov_entr' : np.repeat(entr_info[1],window),
                                            'pos_entr' : np.repeat(entr_info[2],window)
                                            })
                        
                        tables_dict[interval_id].append(
                                            pd.concat([betas_df,entrs_df],axis=1))
                    
                    else:
                        tables_dict[interval_id].append(betas_df)

        return tables_dict