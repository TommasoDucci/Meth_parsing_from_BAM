import argparse
import sys
sys.path.append('/leonardo_work/IscrC_KREIOS/tools/Private_Repos_and_Forks/tommaso/Meth_parsing_from_BAM')
from meth_parser import get_TMRS, Meth_metrics, split_intervals
from plotv2 import plot_methylation
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.pyplot as plt
import pandas as pd
import os
import numpy as np

def parse_args():
    parser = argparse.ArgumentParser()

    parser.add_argument("--bams", type=str, nargs='+')
    parser.add_argument("--ref", type = str)
    parser.add_argument("--annotated_bed", type = str)
    parser.add_argument("--genes_list_path", type = str, default=None)
    parser.add_argument("--genes_list", type = str, default=None, nargs='+')
    parser.add_argument("--cg_only", action = argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--out_dir", type = str, default=None)
    parser.add_argument("--win_size", type = int, default=None)
    parser.add_argument("--promoter_type", type = str, default=['classic'], nargs='+')

    return parser.parse_args()

def get_genes_list(genes_file):
    with open(genes_file) as f:
        gene_list = f.readlines()

    return ''.join(gene_list).split()

def interval_id_to_genename(tmrs):
    return {f"{r['chrom']}_{r['start']}_{r['end']}": r['name'] for _, r in tmrs.iterrows()}


args = parse_args()

 

if (args.genes_list_path is None) and (args.genes_list is None):
    raise ValueError('A gene list has to be provided either in the command line or through a txt file')

genes = get_genes_list(args.genes_list_path) if args.genes_list_path is not None else args.genes_list
bed = pd.read_csv(args.annotated_bed, sep = '\t', header=None)
genes_bed = bed.iloc[:,3]
bed_subset = bed[genes_bed.isin(genes)]

tmrs_dict = {}
id_to_gene = {}
for pt in args.promoter_type:
    tmrs = get_TMRS(bed_subset, annotation_type=pt)
    if args.win_size is not None:
        tmrs = split_intervals(tmrs,win_size=args.win_size,reference_path=args.ref)

    tmrs_dict[pt] = tmrs
    id_to_gene[pt] = interval_id_to_genename(tmrs)

for b in args.bams:
    sample_name = b.split('/')[-1].split('.')[0]
    for pt, tmrs in tmrs_dict.items():
        outdir = os.path.join(args.out_dir, sample_name, pt)
        os.makedirs(outdir, exist_ok=True)

        meth_metrics = Meth_metrics(b, args.ref, intervals=tmrs)
        meth_metrics._parse_bam()
        id_to_gene_map = id_to_gene[pt]

        if args.win_size is not None:
            # raggruppa le finestre per gene base ("NTRK2_0","NTRK2_1",... -> "NTRK2")
            pdfs = {}
            try:
                for interval_id, infos in meth_metrics.parsing_res.items():
                    window_name = id_to_gene_map[interval_id]
                    gene_name = window_name.rsplit('_', 1)[0]
    
                    if gene_name not in pdfs:
                        pdfs[gene_name] = PdfPages(os.path.join(outdir, gene_name + '.pdf'))
    
                    fig = plot_methylation(infos, title=window_name, plot_epifreq=True)
                    pdfs[gene_name].savefig(fig)
                    plt.close(fig)
            finally:
                for pdf in pdfs.values():
                    pdf.close()
        else:
            for interval_id, infos in meth_metrics.parsing_res.items():
                gene_name = id_to_gene_map[interval_id]
                fig = plot_methylation(infos, title=gene_name, plot_epifreq=False)

                with PdfPages(os.path.join(outdir, gene_name + '.pdf')) as pdf:
                    pdf.savefig(fig)
                    plt.close(fig)
