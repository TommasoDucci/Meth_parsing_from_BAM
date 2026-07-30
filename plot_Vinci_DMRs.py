import argparse
import sys
sys.path.append('/leonardo_work/IscrC_KREIOS/tools/Private_Repos_and_Forks/tommaso/Meth_parsing_from_BAM')
from meth_stats import DMRs
from meth_parser import parallelize_MethMetrics, get_TMRS, split_intervals
from plotv2 import Deltabetas_vs_cov, aggregate_deltabetas_vs_cov, aggregate_DMRs
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bam_control", type=str)
    parser.add_argument("--bam_case", type=str)
    parser.add_argument("--ref", type = str)
    parser.add_argument("--bed", type = str)
    parser.add_argument("--annotated_bed", type = str)
    parser.add_argument("--cg_only", action = argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--n_workers", type = int, default=4)
    parser.add_argument("--ram_thr", type = int, default=85)
    parser.add_argument("--out_dir", type = str, default=None)
    parser.add_argument("--promoter_type", type = str, default='classic')

    return parser.parse_args()

args = parse_args()
os.makedirs(args.out_dir,exist_ok=True)


tmrs = get_TMRS(args.annotated_bed,annotation_type=args.promoter_type) 
bed = pd.read_csv(args.bed, sep = '\t', header=None)
#gene_names = bed.iloc[:,3].tolist()
#bed = bed.iloc[:,[0,1,2]]
bed.columns = ['chr', 'start', 'end', 'name']
bed_splitted = split_intervals(bed,100,args.ref)
gene_names = bed_splitted.iloc[:,3].tolist()


#########original bed##############
#
#res_Db_cov = parallelize_MethMetrics(Deltabetas_vs_cov, args.bam_case, args.bam_control, args.ref, intervals = bed,
#                                CG_only= args.cg_only, n_workers= args.n_workers, ram_thr=args.ram_thr, fn_kwargs=None)
#
#fig_Db_cov, delta_betas, cov = aggregate_deltabetas_vs_cov(res_Db_cov)
#
#with PdfPages(os.path.join(args.out_dir, 'deltabetas_vs_cov.pdf')) as pdf:
#    pdf.savefig(fig_Db_cov)
#plt.close(fig_Db_cov)
#
#res_DMRs = parallelize_MethMetrics(DMRs, args.bam_case, args.bam_control, args.ref, intervals = bed,
#                                CG_only= args.cg_only, n_workers= args.n_workers, ram_thr=args.ram_thr,
#                                fn_kwargs={'full_out': True, 'correction' : None})
#
#fig_DMRs, case_betas, control_betas, valid_keys, rejected, p_adj, pvalues = aggregate_DMRs(res_DMRs)
#
#with PdfPages(os.path.join(args.out_dir, 'DMRs.pdf')) as pdf:
#    pdf.savefig(fig_DMRs)
#plt.close(fig_DMRs)
#
#key_to_name = {f"{c}_{s}_{e}": n for c, s, e, n in zip(bed['chr'], bed['start'], bed['end'], bed['name'])}
#DMGenes = np.array([key_to_name[k] for k in valid_keys])[np.where(rejected)]
#case_name = args.bam_case.split('/')[-1].split('.')[0]
#control_name = args.bam_control.split('/')[-1].split('.')[0]
#
#delta_betas = control_betas - case_betas
#delta_betas_selected = delta_betas[np.where(rejected)]
#
#p_adj_selected = p_adj[np.where(rejected)]
#
#sort_idx = np.argsort(abs(delta_betas_selected))
#sort_idx = sort_idx[::-1]
#delta_betas_selected = delta_betas_selected[sort_idx]
#DMGenes = DMGenes[sort_idx]
#p_adj_selected = p_adj_selected[sort_idx]
#
#with open(os.path.join(args.out_dir, 'DMRs_passed.txt'), 'w') as f:
#    f.write(f'case = {case_name}, control = {control_name}, delta_beta = control - case, p adjusted\n')
#    for gene, db, p in zip(DMGenes, delta_betas_selected,p_adj_selected):
#        f.write(f'{gene}\t{db:.4f}\t{p:.4f}\n')
#
#
#
#
#
#####bed windowed####
#res_Db_cov = parallelize_MethMetrics(Deltabetas_vs_cov, args.bam_case, args.bam_control, args.ref, intervals = bed_splitted,
#                                CG_only= args.cg_only, n_workers= args.n_workers, ram_thr=args.ram_thr, fn_kwargs=None)
#
#fig_Db_cov, delta_betas, cov = aggregate_deltabetas_vs_cov(res_Db_cov)
#
#with PdfPages(os.path.join(args.out_dir, 'deltabetas_vs_cov_100win.pdf')) as pdf:
#    pdf.savefig(fig_Db_cov)
#plt.close(fig_Db_cov)
#
#res_DMRs = parallelize_MethMetrics(DMRs, args.bam_case, args.bam_control, args.ref, intervals = bed_splitted,
#                                CG_only= args.cg_only, n_workers= args.n_workers, ram_thr=args.ram_thr,
#                                fn_kwargs={'full_out': True, 'correction' : None})
#
#fig_DMRs, case_betas, control_betas, valid_keys, rejected, p_adj, pvalues = aggregate_DMRs(res_DMRs)
#
#with PdfPages(os.path.join(args.out_dir, 'DMRs_100win.pdf')) as pdf:
#    pdf.savefig(fig_DMRs)
#plt.close(fig_DMRs)
#
#key_to_name = {f"{c}_{s}_{e}": n for c, s, e, n in zip(bed_splitted['chrom'], bed_splitted['start'], bed_splitted['end'], bed_splitted['name'])}
#DMGenes = np.array([key_to_name[k] for k in valid_keys])[np.where(rejected)]
#case_name = args.bam_case.split('/')[-1].split('.')[0]
#control_name = args.bam_control.split('/')[-1].split('.')[0]
#
#delta_betas = control_betas - case_betas
#delta_betas_selected = delta_betas[np.where(rejected)]
#
#p_adj_selected = p_adj[np.where(rejected)]
#
#sort_idx = np.argsort(abs(delta_betas_selected))
#sort_idx = sort_idx[::-1]
#delta_betas_selected = delta_betas_selected[sort_idx]
#DMGenes = DMGenes[sort_idx]
#p_adj_selected = p_adj_selected[sort_idx]
#
#with open(os.path.join(args.out_dir, 'DMRs_passed_100win.txt'), 'w') as f:
#    f.write(f'case = {case_name}, control = {control_name}, delta_beta = control - case, p adjusted\n')
#    for gene, db, p in zip(DMGenes, delta_betas_selected,p_adj_selected):
#        f.write(f'{gene}\t{db:.4f}\t{p:.4f}\n')
#


###tmrs###
gene_names = tmrs['name']
res_Db_cov = parallelize_MethMetrics(Deltabetas_vs_cov, args.bam_case, args.bam_control, args.ref, intervals = tmrs,
                                CG_only= args.cg_only, n_workers= args.n_workers, ram_thr=args.ram_thr, fn_kwargs=None)

fig_Db_cov, delta_betas, cov = aggregate_deltabetas_vs_cov(res_Db_cov)

with PdfPages(os.path.join(args.out_dir, 'deltabetas_vs_cov_tmrs.pdf')) as pdf:
    pdf.savefig(fig_Db_cov)
plt.close(fig_Db_cov)

res_DMRs = parallelize_MethMetrics(DMRs, args.bam_case, args.bam_control, args.ref, intervals = tmrs,
                                CG_only= args.cg_only, n_workers= args.n_workers, ram_thr=args.ram_thr,
                                fn_kwargs={'full_out': True, 'correction' : None})

fig_DMRs, case_betas, control_betas, valid_keys, rejected, p_adj, pvalues = aggregate_DMRs(res_DMRs)

with PdfPages(os.path.join(args.out_dir, 'DMRs_tmrs.pdf')) as pdf:
    pdf.savefig(fig_DMRs)
plt.close(fig_DMRs)

key_to_name = {f"{c}_{s}_{e}": n for c, s, e, n in zip(tmrs['chrom'], tmrs['start'], tmrs['end'], tmrs['name'])}
DMGenes = np.array([key_to_name[k] for k in valid_keys])[np.where(rejected)]
case_name = args.bam_case.split('/')[-1].split('.')[0]
control_name = args.bam_control.split('/')[-1].split('.')[0]

delta_betas = control_betas - case_betas
delta_betas_selected = delta_betas[np.where(rejected)]

p_adj_selected = p_adj[np.where(rejected)]

sort_idx = np.argsort(abs(delta_betas_selected))
sort_idx = sort_idx[::-1]
delta_betas_selected = delta_betas_selected[sort_idx]
DMGenes = DMGenes[sort_idx]
p_adj_selected = p_adj_selected[sort_idx]

with open(os.path.join(args.out_dir, 'DMRs_passed_tmrs.txt'), 'w') as f:
    f.write(f'case = {case_name}, control = {control_name}, delta_beta = control - case, p adjusted\n')
    for gene, db, p in zip(DMGenes, delta_betas_selected,p_adj_selected):
        f.write(f'{gene}\t{db:.4f}\t{p:.4f}\n')

