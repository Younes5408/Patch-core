"""Comparaison appariée B1 / vanilla, au seuil source de chaque banque."""
import argparse
import json
from pathlib import Path

import pandas as pd

from lightshift.eval.sp3 import image_table
from lightshift.eval.metrics import f1_at, fpr_at
from lightshift.eval.thresholds import conformal_threshold
from lightshift.eval.pilot import parse_condition


def compare(reference, candidate, output):
    tables = []
    for directory in (reference, candidate):
        scores = pd.read_parquet(directory / 'scores.parquet')
        scores = scores[scores.method == ('b1' if directory == candidate else 'vanilla')].copy()
        keys = ['category','condition','image_id','role','label','seed']
        ids = scores.set_index(keys).index.sort_values()
        if directory == reference:
            expected = ids
        elif not ids.is_unique or not ids.equals(expected):
            raise ValueError('Images ou découpage différents')
        image = image_table(scores).set_index(['category','condition'])
        calib = scores[(scores.role == 'calib') & (scores.condition == 'reference')]
        thresholds = calib.groupby('category').score.apply(lambda s: conformal_threshold(s, .1))
        rows = []
        for (cat, cond), group in scores[scores.role == 'test'].groupby(['category','condition']):
            t = thresholds[cat]
            rows.append(dict(category=cat, condition=cond, fpr=fpr_at(group.score,group.label,t),
                             tpr=(group.loc[group.label == 1,'score'] > t).mean(),
                             f1=f1_at(group.score,group.label,t)))
        source = pd.DataFrame(rows).set_index(['category','condition'])
        pixel = pd.DataFrame(json.loads((directory/'pixel_metrics.json').read_text()))
        pixel = pixel[pixel.method == scores.method.iloc[0]].set_index(['category','condition'])
        tables.append(image[['auroc','auroc_low','auroc_high']].join(source[['fpr','tpr','f1']]).join(
            pixel[['bank_size','pixel_auroc','au_pro']],validate='one_to_one'))
    baseline, b1 = tables
    if not baseline.bank_size.equals(b1.bank_size):
        raise ValueError('Budget mémoire différent')
    table = baseline.add_suffix('_vanilla').join(b1.add_suffix('_b1'),validate='one_to_one').reset_index()
    for metric in ('auroc','fpr','tpr','f1','pixel_auroc','au_pro'):
        table['delta_'+metric] = table[metric+'_b1'] - table[metric+'_vanilla']
    table['family'] = table.condition.map(lambda c: parse_condition(c)[0])
    table['augmentation'] = table.family.map(lambda f: 'reference' if f=='reference' else
                                            ('absente' if f=='shading' else 'presente'))
    output.mkdir(parents=True,exist_ok=True)
    table.to_csv(output/'comparaison.csv',index=False)
    table.groupby('augmentation')[[c for c in table if c.startswith('delta_')]].median().to_csv(
        output/'medianes.csv')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('reference','candidate','output'):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    compare(args.reference,args.candidate,args.output)
