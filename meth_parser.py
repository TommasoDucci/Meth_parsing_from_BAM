import pysam
import numpy as np
import pandas as pd
import psutil
from scipy.sparse import coo_matrix, save_npz, vstack
from dataclasses import dataclass
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED


def filter_by_overlap(meth_mat, overlap_thr=0.3):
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
    # mods: 'm' -> meth_* = 5mC ; 'h' -> meth_* = 5hmC ; 'mh' -> meth_* = 5mC, hmeth_* = 5hmC
    # nel caso 'mh' le righe di meth_* e hmeth_* corrispondono alle stesse read
    mods     : str    = 'm'
    hmeth_fwd: object = None  # CSC (n_fwd_reads x n_C_positions), uint16, solo se mods == 'mh'
    hmeth_rev: object = None  # CSC (n_rev_reads x n_G_positions), uint16, solo se mods == 'mh'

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
    
    def _get_whole_interval_signatures(self, entropy = True, thr = 217, overlap_thr = 0.3):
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

    def _get_read_betas(self, thr = 217, overlap_thr = 0.3):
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



VALID_MODS = ('m', 'h', 'mh')


def _check_mods(mods):
    if mods not in VALID_MODS:
        raise ValueError(f"mods must be one of {VALID_MODS}, got {mods!r}")


def get_meth_metrics(segment, mod_pos_index, mods='m'):
    """
    Return modification probabilities (5mC 'm' and/or 5hmC 'h') for every
    position in mod_pos_index covered by this read.

    mod_pos_index : dict {ref_position -> column_index}
    mods          : 'm' (5mC), 'h' (5hmC) or 'mh' (both)

    Returns
    -------
    values   : list[int] if mods is a single code, else dict {code: list[int]}
               probabilities 1-255, 256 = covered but no explicit call (implicit canonical)
    col_idxs : list[int]  matching column indices (shared by all codes)
    """
    _check_mods(mods)
    codes = tuple(mods)

    try:
        mods_dict = segment.modified_bases
    except Exception:
        mods_dict = None
    if mods_dict is None:
        return ([] if len(codes) == 1 else {c: [] for c in codes}), []

    # build query_pos -> explicit probability, separately for each requested code
    query_to_prob = {c: {} for c in codes}
    for mod_k, mod_v in mods_dict.items():
        if mod_k[2] in query_to_prob:
            for qpos, prob in mod_v:
                query_to_prob[mod_k[2]][qpos] = prob

    values   = {c: [] for c in codes}
    col_idxs = []

    # single pass through aligned pairs — O(read_length) with O(1) dict lookups
    for qpos, rpos in segment.get_aligned_pairs():
        if qpos is None or rpos is None:
            continue  # insertion or deletion
        col_idx = mod_pos_index.get(rpos)
        if col_idx is None:
            continue  # outside region of interest
        for c in codes:
            values[c].append(query_to_prob[c].get(qpos, 256))  # zeri impliciti mappati su 256
        col_idxs.append(col_idx)

    if len(codes) == 1:
        return values[codes[0]], col_idxs
    return values, col_idxs

def get_meth_from_intervals(bam_path, reference_path, intervals, CG_only = True, mods = 'm'):
    """
    Build per-read methylation matrices for forward and reverse reads separately.

    Returns
    -------
    {interval_id: Interval_metrics}

    Values 1-255 are modification probabilities; 256 = covered but canonical.
    Structural zeros (absent entries) = position not covered by the read.

    mods : 'm' -> meth_* = 5mC ; 'h' -> meth_* = 5hmC ;
           'mh' -> meth_* = 5mC and hmeth_* = 5hmC (same rows = same reads)
    """
    _check_mods(mods)
    codes = tuple(mods)
    bam_file  = pysam.AlignmentFile(bam_path, 'rb')
    reference = pysam.Fastafile(reference_path)

    results = {}

    for _, interval in intervals.iterrows():
        chrom = _get_chrom(interval)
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

        vals_fwd = {c: [] for c in codes}
        vals_rev = {c: [] for c in codes}
        rows_fwd, cols_fwd = [], []
        rows_rev, cols_rev = [], []

        row_fwd = 0
        row_rev = 0

        for read in bam_file.fetch(chrom, start, end):
            if read.is_secondary or read.is_supplementary:
                continue

            if not read.is_reverse:
                vals, cols = get_meth_metrics(read, fwd_pos_index, mods)
                if cols:
                    vals = vals if len(codes) > 1 else {codes[0]: vals}
                    for c in codes:
                        vals_fwd[c].extend(vals[c])
                    rows_fwd.extend([row_fwd] * len(cols))
                    cols_fwd.extend(cols)
                row_fwd += 1
            else:
                vals, cols = get_meth_metrics(read, rev_pos_index, mods)
                if cols:
                    vals = vals if len(codes) > 1 else {codes[0]: vals}
                    for c in codes:
                        vals_rev[c].extend(vals[c])
                    rows_rev.extend([row_rev] * len(cols))
                    cols_rev.extend(cols)
                row_rev += 1

        mats_fwd = {c: coo_matrix((vals_fwd[c], (rows_fwd, cols_fwd)),
                                  shape=(row_fwd, n_col_fwd), dtype=np.uint16).tocsc()
                    for c in codes}
        mats_rev = {c: coo_matrix((vals_rev[c], (rows_rev, cols_rev)),
                                  shape=(row_rev, n_col_rev), dtype=np.uint16).tocsc()
                    for c in codes}

        interval_id = f"{chrom}_{start}_{end}"
        results[interval_id] = Interval_infos(
            meth_fwd  = mats_fwd[codes[0]],
            meth_rev  = mats_rev[codes[0]],
            pos_fwd   = fwd_mod_pos,
            pos_rev   = rev_mod_pos,
            cg_only   = CG_only,
            mods      = mods,
            hmeth_fwd = mats_fwd['h'] if mods == 'mh' else None,
            hmeth_rev = mats_rev['h'] if mods == 'mh' else None,
        )

    bam_file.close()
    reference.close()

    return results


class Meth_metrics:
    def __init__(self, bam_path, reference_path, intervals=None, CG_only=True, mods='m'):
        _check_mods(mods)
        self.bam_path       = bam_path
        self.reference_path = reference_path
        self.intervals      = intervals
        self.CG_only        = CG_only
        self.mods           = mods
        self.parsing_res    = None  # {interval_id: Interval_infos}

    def _parse_bam(self):
        self.parsing_res = get_meth_from_intervals(
            self.bam_path, self.reference_path, self.intervals,
            CG_only=self.CG_only, mods=self.mods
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


# ── parallelizzazione a chunk sul bed per funzioni che prendono (case, control) Meth_metrics ──
MAX_READS_PER_STRAND = 30  # limite empirico osservato per Nanopore su target adaptive sampling


def _get_chrom(row):
    try:
        return row['chr']
    except KeyError:
        return row['chrom']

def _n_cg_positions(reference_path, chrom, start, end, CG_only = True):
    ref = pysam.Fastafile(reference_path)
    seq = ref.fetch(chrom, start, end)
    ref.close()

    if CG_only:
        return sum(1 for i, b in enumerate(seq) if b == 'C' and i + 1 < len(seq) and seq[i + 1] == 'G')
    else:
        return sum(1 for i, b in enumerate(seq) if b == 'C')

def _make_chunks(intervals, reference_path, n_chunks, CG_only):
    # costo stimato per intervallo ~ n_posizioni_CG * n_reads_max (fwd+rev)
    costs = np.array([
        _n_cg_positions(reference_path, _get_chrom(row), int(row['start']), int(row['end']), CG_only)
        for _, row in intervals.iterrows()
    ]) * (2 * MAX_READS_PER_STRAND)

    order = np.argsort(costs)[::-1]  # dal più pesante al più leggero

    chunk_ids   = [[] for _ in range(n_chunks)]
    chunk_costs = np.zeros(n_chunks)

    for idx in order:
        target = np.argmin(chunk_costs)  # worker meno carico finora
        chunk_ids[target].append(idx)
        chunk_costs[target] += costs[idx]

    return [intervals.iloc[ids] for ids in chunk_ids if len(ids) > 0]


def parallelize_MethMetrics(fn, bam_path_case, bam_path_control, reference_path, intervals,
                             CG_only = True, n_workers=4, ram_thr=85, fn_kwargs=None, mods='m'):
    """Esegue fn(case, control) a chunk paralleli sul bed, accumulando i risultati grezzi per l'aggregate corrispondente."""

    if fn_kwargs is None:
        fn_kwargs = {}

    chunks  = _make_chunks(intervals, reference_path, n_workers, CG_only)
    results = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        pending = {}  # future -> (chunk_idx, 'case' | 'control')
        parsed  = {}  # chunk_idx -> {'case': parsing_res, 'control': parsing_res}

        for chunk_idx, chunk in enumerate(chunks):
            while psutil.virtual_memory().percent > ram_thr and pending:
                done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    _consume_future(fut, pending, parsed, fn, fn_kwargs, results)

            fut_case    = pool.submit(get_meth_from_intervals, bam_path_case, reference_path, chunk, CG_only, mods)
            fut_control = pool.submit(get_meth_from_intervals, bam_path_control, reference_path, chunk, CG_only, mods)
            pending[fut_case]    = (chunk_idx, 'case')
            pending[fut_control] = (chunk_idx, 'control')

        while pending:
            done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                _consume_future(fut, pending, parsed, fn, fn_kwargs, results)

    return results


def _consume_future(fut, pending, parsed, fn, fn_kwargs, results):
    chunk_idx, role = pending.pop(fut)
    parsing_res = fut.result()

    parsed.setdefault(chunk_idx, {})[role] = parsing_res

    if 'case' in parsed[chunk_idx] and 'control' in parsed[chunk_idx]:
        case_mm    = Meth_metrics(None, None)
        control_mm = Meth_metrics(None, None)
        case_mm.parsing_res    = parsed[chunk_idx]['case']
        control_mm.parsing_res = parsed[chunk_idx]['control']

        results.append(fn(case_mm, control_mm, **fn_kwargs))
        del parsed[chunk_idx]

def split_intervals(bed4,win_size,reference_path,CG_only = True):

    reference = pysam.Fastafile(reference_path)
    sliced = []
    for _, interval in bed4.iterrows():
        chrom = _get_chrom(interval)
        start = interval['start']
        end = interval['end']
        name = interval['name']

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
        chunks = []
        for p in range(0,max(len(fwd_mod_pos), len(rev_mod_pos)),win_size):
            chunk = sorted(fwd_mod_pos[p:p+win_size] + rev_mod_pos[p:p+win_size])
            chunks.append(chunk)

        starts = []
        ends = []
        for c in chunks:
            starts.append(c[0])
            ends.append(c[-1])

        labels = [str(name) + '_' + str(i) for i,c in enumerate(chunks)]

        sliced_interval = pd.DataFrame({'chrom' : [chrom] * len(starts),
                                        'start' : starts, 'end' : ends, 'name' : labels})
        sliced.append(sliced_interval)

    final_df = pd.concat(sliced, axis=0, ignore_index=True)

    return  final_df


def get_TMRS(annotated_bed, annotation_type, window=2000):
    # annotated_bed: path al file (output di `bedtools intersect -wa -wb` tra bed4 e GTF) oppure DataFrame gia' caricato
    cols = ['chr', 'start', 'end', 'names',
            'gtf_chr', 'source', 'feature', 'gtf_start', 'gtf_end',
            'score', 'strand', 'frame', 'attributes']
    if isinstance(annotated_bed, pd.DataFrame):
        annotated = annotated_bed.copy()
        annotated.columns = cols
    else:
        annotated = pd.read_csv(annotated_bed, sep='\t', header=None, names=cols)

    transcripts = annotated[annotated['feature'] == 'transcript'].copy()
    transcripts['canonical'] = transcripts['attributes'].str.contains('Ensembl_canonical')

    tss = np.where(transcripts['strand'] == '+', transcripts['gtf_start'], transcripts['gtf_end'])
    transcripts['tss'] = tss

    transcripts = transcripts.sort_values('canonical', ascending=False)
    transcripts = transcripts.drop_duplicates(subset='names', keep='first')

    if annotation_type == 'classic':
        starts = np.maximum(transcripts['tss'] - window,0)
        ends   = transcripts['tss'] + window 
    elif annotation_type == 'upstream':
        starts = np.maximum(transcripts['tss'] - window,0)
        ends   = transcripts['tss']
    elif annotation_type == 'downstream':
        starts = transcripts['tss']
        ends   = transcripts['tss'] + window

    tmrs = pd.DataFrame({'chrom' : transcripts['gtf_chr'].values,
                               'start' : starts.values,
                               'end'   : ends.values,
                               'name'  : transcripts['names'].values})

    return tmrs
