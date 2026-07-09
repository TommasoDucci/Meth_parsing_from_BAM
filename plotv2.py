import numpy as np
import psutil
import pysam
import matplotlib.pyplot as plt
from meth_parser import Interval_infos, Meth_metrics, filter_by_overlap, get_meth_from_intervals
from itertools import product
import warnings
from itertools import chain
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from meth_stats import DMRs


def binarize(mat, thr=217):
    # 1 = coperto e metilato, 0 = non coperto o non metilato
    return ((mat != 0) & (mat != 256) & (mat >= thr)).astype(np.uint8)


def compute_beta(mat):
    # 256 = valore 0 encodato per sparse matrix, lo riportiamo a 0
    mat_f = mat.copy().astype(float)
    mat_f[mat_f == 256] = 0
    cov   = (mat != 0).sum(axis=0)
    return np.where(cov > 0, mat_f.sum(axis=0) / (cov * 255), np.nan)


# ── epiallele frequency panel ─────────────────────────────────────────────
def epiallele_freqs(mat,thr):
    mat = mat[(mat != 0).all(axis = 1),:]
    binary = ((mat != 256) & (mat >= thr)).astype(np.uint8)
    obs_epi, counts = np.unique(binary, axis=0, return_counts=True)
    epialleles = list(product([0, 1], repeat=mat.shape[1]))

    ordered_counts = []
    for epi in epialleles:
        match = np.where((obs_epi == np.array(epi)).all(axis=1))[0]
        if len(match) > 0:
            ordered_counts.append(counts[match[0]])
        else:
            ordered_counts.append(0)
    
    cov = mat.shape[0]
    
    return ordered_counts, cov, epialleles

def scatter_reads(ax, binary, mat, positions, y_offset, meth_color, unmeth_color):
    # ordina le righe per pattern così read simili sono adiacenti
    order   = np.lexsort(binary.T[::-1])
    binary  = binary[order]
    covered = (mat[order] != 0)

    rows, cols = np.nonzero(covered)
    if len(rows) == 0:
        return mat.shape[0]

    is_meth = binary[rows, cols].astype(bool)
    ax.scatter(positions[cols[ is_meth]],  rows[ is_meth] + y_offset,
               c=meth_color,  s=6, marker='o', linewidths=0, zorder=2)
    ax.scatter(positions[cols[~is_meth]], rows[~is_meth] + y_offset,
               c=unmeth_color, s=3, marker='o', linewidths=0, zorder=2)
    return mat.shape[0]


def plot_methylation(case: Interval_infos, thr=217, figsize=(14, 6), title=None, plot_epifreq=False, n_epialleles=10, overlap_thr=0.5):

    fwd = case.meth_fwd.toarray()
    rev = case.meth_rev.toarray()
    pos_fwd = np.array(case.pos_fwd)
    pos_rev = np.array(case.pos_rev)

    fwd = filter_by_overlap(fwd, overlap_thr)
    rev = filter_by_overlap(rev, overlap_thr)

    bin_fwd = binarize(fwd, thr)
    bin_rev = binarize(rev, thr)

    if plot_epifreq:
        fig, (ax_reads, ax_beta, ax_epi) = plt.subplots(
            3, 1, figsize=figsize,
            gridspec_kw={'height_ratios': [3, 1, 2]}
        )
    else:
        fig, (ax_reads, ax_beta) = plt.subplots(
            2, 1, figsize=figsize,
            gridspec_kw={'height_ratios': [3, 1]}
        )

    # ── per-read panel ──────────────────────────────────────────────────────
    n_fwd = scatter_reads(ax_reads, bin_fwd, fwd, pos_fwd, 0,           '#1565C0', '#90CAF9')
    gap   = 2
    scatter_reads(ax_reads,         bin_rev, rev, pos_rev, n_fwd + gap, '#B71C1C', '#EF9A9A')

    if n_fwd > 0 and rev.shape[0] > 0:
        ax_reads.axhline(n_fwd + gap / 2, color='gray', lw=0.5, ls='--')

    ax_reads.set_ylabel('Reads')
    ax_reads.set_yticks([])
    ax_reads.invert_yaxis()
    if title:
        ax_reads.set_title(title)

    ax_reads.text(
        0.01, 0.01, f'n={n_fwd + rev.shape[0]}',
        transform=ax_reads.transAxes,
        fontsize=8, va='bottom', ha='left',
        bbox=dict(boxstyle='round', facecolor='white', alpha=0.6)
    )

    # ── beta panel ──────────────────────────────────────────────────────────
    beta_fwd = compute_beta(fwd)
    beta_rev = compute_beta(rev)

    if not np.all(np.isnan(beta_fwd)):
        ax_beta.plot(pos_fwd, beta_fwd, color='#1565C0', lw=1.5, label='fwd')
    if not np.all(np.isnan(beta_rev)):
        ax_beta.plot(pos_rev, beta_rev, color='#B71C1C', lw=1.5, label='rev')

    ax_beta.set_ylim(0, 1)
    ax_beta.set_ylabel('Beta')
    ax_beta.set_xlabel('Genomic position')
    ax_beta.ticklabel_format(useOffset=False, style='plain')
    ax_reads.ticklabel_format(useOffset=False, style='plain')
    ax_beta.legend(fontsize=8)

    # ── epiallele panel ──────────────────────────────────────────────────────
    if plot_epifreq and not case.cg_only:
        raise ValueError('Cannot compute aggregated entropy outside CG context')
    elif plot_epifreq:

        counts_fwd, cov_fwd, epialleles_fwd = epiallele_freqs(fwd, thr)
        counts_rev, cov_rev, epialleles_rev = epiallele_freqs(rev, thr)

        
        combined = np.array(counts_fwd) + np.array(counts_rev)
        total_cov = cov_fwd + cov_rev
        epialleles = epialleles_fwd
    

        freqs = combined / total_cov if total_cov > 0 else combined.astype(float)

        nonzero_idx = np.where(freqs > 0)[0]
        top_idx    = nonzero_idx[np.argsort(freqs[nonzero_idx])[::-1][:n_epialleles]]
        top_freqs  = freqs[top_idx]
        top_labels = [''.join(map(str, epialleles[i])) for i in top_idx]

        y_pos = np.arange(len(top_freqs))
        bars  = ax_epi.barh(y_pos, top_freqs, color="#C6F643", height=0.6)
        ax_epi.invert_yaxis()
        ax_epi.set_yticks([])
        ax_epi.set_xlabel('Frequency')
        ax_epi.set_ylabel('Epialleles')

        x_max = top_freqs[0] if len(top_freqs) > 0 else 1
        for bar, label in zip(bars, top_labels):
            ax_epi.text(
                x_max * 0.01, bar.get_y() + bar.get_height() / 2,
                label, va='center', ha='left', fontsize=7,
                color='black', fontfamily='monospace'
            )

    plt.tight_layout()
    return fig

def plot_1v1_methylation(case_metrics: Meth_metrics, control_metrics: Meth_metrics, filter_beta=None, filter_entr=None, keys=None,
                         labels=None, thr=217, figsize=(14, 6), title=None, plot_entropy=True, paginate=False, page_size=20, point_mask = None, overlap_thr = 0.5):

    if keys is None:
        keys = list(case_metrics.parsing_res.keys())
    if labels is None:
        labels = keys

    case_betas    = []
    control_betas = []
    case_entrs    = []
    control_entrs = []
    valid_labels  = []

    for key, label in zip(keys, labels):
        case    = case_metrics.parsing_res[key]
        control = control_metrics.parsing_res[key]

        if not (case.cg_only and control.cg_only):
            warnings.warn(
                f'Region {key} skipped: 1v1 representation supported only for CG context data.',
                RuntimeWarning
            )
            continue

        c_beta, _, c_entr, _ = case._get_whole_interval_signatures(entropy=plot_entropy, thr=thr, overlap_thr=overlap_thr)
        k_beta, _, k_entr, _ = control._get_whole_interval_signatures(entropy=plot_entropy, thr=thr, overlap_thr=overlap_thr)

        case_betas.append(c_beta)
        control_betas.append(k_beta)
        case_entrs.append(c_entr)
        control_entrs.append(k_entr)
        valid_labels.append(label)

    case_betas    = np.array(case_betas,    dtype=float)
    control_betas = np.array(control_betas, dtype=float)
    case_entrs    = np.array(case_entrs,    dtype=float)
    control_entrs = np.array(control_entrs, dtype=float)

    def _scatter_panel(ax, x_ctrl, y_case, color, ylabel, page, n_pages, point_mask=None):
        colors = np.full(len(x_ctrl), color, dtype=object)
        if point_mask is not None:
            diff = np.abs(x_ctrl - y_case)
            colors[diff <= point_mask] = 'grey'

        ax.scatter(x_ctrl, y_case, c=colors, s=60, zorder=3)
        ax.plot([0, 1], [0, 1], color='black', lw=1, ls='--', zorder=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
        ax.set_xlabel('Control beta' if ylabel == 'Case beta' else 'Control entropy')
        ax.set_ylabel(ylabel)
        page_title = f'{title} ({page}/{n_pages})' if title else f'Page {page}/{n_pages}'
        ax.set_title(page_title)
        

    def _plot_chunk(cb, kb, ce, ke, page, n_pages, point_mask):
        n_panels = 2 if plot_entropy else 1
        fig, axes = plt.subplots(n_panels, 1, figsize=figsize, squeeze=False)
        _scatter_panel(axes[0, 0], kb, cb, '#2E7D32', 'Case beta', page, n_pages, point_mask)
        if plot_entropy:
            _scatter_panel(axes[1, 0], ke, ce, '#6A1B9A', 'Case entropy', page, n_pages, point_mask)
        plt.tight_layout()
        return fig

    # ── paginazione ───────────────────────────────────────────────────────────
    n       = len(valid_labels)
    n_pages = max(1, int(np.ceil(n / page_size))) if paginate else 1
    figs    = []

    
    for p in range(n_pages):
        sl = slice(p * page_size, (p + 1) * page_size) if paginate else slice(None)
        fig = _plot_chunk(
                    case_betas[sl], control_betas[sl],
                    case_entrs[sl], control_entrs[sl],
                    p + 1, n_pages, point_mask
                )
        figs.append(fig)

    return figs if len(figs) > 1 else figs[0], case_betas, control_betas, case_entrs, control_entrs, valid_labels


def Deltabetas_vs_cov(case, control, keys = None, meth_thr = 217, overlap_thr = 0.5):

    if keys is None:
        keys = list(case.parsing_res.keys())

    case_betas    = []
    control_betas = []
    case_covs     = []
    control_covs  = []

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

        case_betas.append(c_beta)
        control_betas.append(k_beta)
        case_covs.append(c_cov)
        control_covs.append(k_cov)

    case_betas    = np.array(case_betas,    dtype=float)
    control_betas = np.array(control_betas, dtype=float)
    case_covs     = np.array(case_covs,     dtype=float)
    control_covs  = np.array(control_covs,  dtype=float)

    delta_betas = case_betas - control_betas
    cov = np.minimum(case_covs, control_covs)

    fig, ax = plt.subplots()
    ax.scatter(delta_betas, cov, c='blue', s=30, alpha=0.7)
    ax.set_xlabel('Delta beta (case - control)')
    ax.set_ylabel('Coverage')
    plt.close(fig)  # evita il display automatico in Jupyter, il chiamante decide quando mostrarla

    return fig, delta_betas, cov


# ── wrapper parallelo per il parsing a chunk + funzioni di plot ────────────
MAX_READS_PER_STRAND = 30  # limite empirico osservato per Nanopore su target adaptive sampling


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
        _n_cg_positions(reference_path, row['chr'], int(row['start']), int(row['end']), CG_only)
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


def parallel_plot(plot_fn, bam_path_case, bam_path_control, reference_path, intervals,
                  CG_only = True, n_workers=4, ram_thr=85, plot_fn_kwargs=None):
    """Esegue plot_fn a chunk paralleli sul bed, accumulando i risultati grezzi per l'aggregate_* corrispondente."""

    if plot_fn_kwargs is None:
        plot_fn_kwargs = {}

    chunks  = _make_chunks(intervals, reference_path, n_workers, CG_only)
    results = []

    with ProcessPoolExecutor(max_workers=n_workers) as pool:
        pending = {}  # future -> (chunk_idx, 'case' | 'control')
        parsed  = {}  # chunk_idx -> {'case': parsing_res, 'control': parsing_res}

        for chunk_idx, chunk in enumerate(chunks):
            while psutil.virtual_memory().percent > ram_thr and pending:
                done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
                for fut in done:
                    _consume_future(fut, pending, parsed, plot_fn, plot_fn_kwargs, results)

            fut_case    = pool.submit(get_meth_from_intervals, bam_path_case, reference_path, chunk, CG_only)
            fut_control = pool.submit(get_meth_from_intervals, bam_path_control, reference_path, chunk, CG_only)
            pending[fut_case]    = (chunk_idx, 'case')
            pending[fut_control] = (chunk_idx, 'control')

        while pending:
            done, _ = wait(pending.keys(), return_when=FIRST_COMPLETED)
            for fut in done:
                _consume_future(fut, pending, parsed, plot_fn, plot_fn_kwargs, results)

    return results


def _consume_future(fut, pending, parsed, plot_fn, plot_fn_kwargs, results):
    chunk_idx, role = pending.pop(fut)
    parsing_res = fut.result()

    parsed.setdefault(chunk_idx, {})[role] = parsing_res

    if 'case' in parsed[chunk_idx] and 'control' in parsed[chunk_idx]:
        case_mm    = Meth_metrics(None, None)
        control_mm = Meth_metrics(None, None)
        case_mm.parsing_res    = parsed[chunk_idx]['case']
        control_mm.parsing_res = parsed[chunk_idx]['control']

        results.append(plot_fn(case_mm, control_mm, **plot_fn_kwargs))
        del parsed[chunk_idx]


# ── funzioni di aggregate, una per ciascuna funzione di plot compatibile con parallel_plot ──
def aggregate_deltabetas_vs_cov(results):
    # results: lista di (fig, delta_betas, cov) prodotti da parallel_plot su Deltabetas_vs_cov
    delta_betas = np.concatenate([r[1] for r in results])
    cov         = np.concatenate([r[2] for r in results])

    fig, ax = plt.subplots()
    ax.scatter(delta_betas, cov, c='blue', s=30, alpha=0.7)
    ax.set_xlabel('Delta beta (case - control)')
    ax.set_ylabel('Coverage')

    return fig, delta_betas, cov


def aggregate_plot_1v1(results, plot_entropy=True):
    # results: lista di (fig, case_betas, control_betas, case_entrs, control_entrs, valid_labels)
    # prodotti da parallel_plot su plot_1v1_methylation; qui si ributtano le fig per chunk
    # e si rifà un'unica chiamata di plotting sui dati concatenati
    case_betas    = np.concatenate([r[1] for r in results])
    control_betas = np.concatenate([r[2] for r in results])
    case_entrs    = np.concatenate([r[3] for r in results])
    control_entrs = np.concatenate([r[4] for r in results])
    valid_labels  = list(chain.from_iterable(r[5] for r in results))

    def _scatter_panel(ax, x_ctrl, y_case, color, ylabel):
        ax.scatter(x_ctrl, y_case, c=color, s=60, zorder=3)
        ax.plot([0, 1], [0, 1], color='black', lw=1, ls='--', zorder=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel('Control beta' if ylabel == 'Case beta' else 'Control entropy')
        ax.set_ylabel(ylabel)

    n_panels = 2 if plot_entropy else 1
    fig, axes = plt.subplots(n_panels, 1, figsize=(14, 6), squeeze=False)
    _scatter_panel(axes[0, 0], control_betas, case_betas, '#2E7D32', 'Case beta')
    if plot_entropy:
        _scatter_panel(axes[1, 0], control_entrs, case_entrs, '#6A1B9A', 'Case entropy')
    plt.tight_layout()

    return fig, case_betas, control_betas, case_entrs, control_entrs, valid_labels
