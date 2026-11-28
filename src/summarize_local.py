"""Aggregate review-level risk and factor predictions by product category."""
import argparse
from pathlib import Path
import pandas as pd

# リスク判定と要因分類の対応を確認し、カテゴリ別の件数をCSVにまとめる。
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--risk',required=True,type=Path);p.add_argument('--reasons',required=True,type=Path)
    p.add_argument('--output-dir',required=True,type=Path,help='Aggregate table directory')
    a=p.parse_args()
    if a.output_dir.exists():raise FileExistsError('Output directory exists')
    risk=pd.read_csv(a.risk);reasons=pd.read_csv(a.reasons);keys=['review_id','category']
    for df in [risk,reasons]:
        if df[keys].isna().any().any() or df.duplicated(keys).any():raise ValueError('Invalid review/category keys')
    if not risk.risk_prediction.isin([0,1]).all():raise ValueError('Risk failures must be resolved before aggregation')
    if not reasons.reason_prediction.isin(range(1,6)).all():raise ValueError('Reason failures must be resolved before aggregation')
    expected=risk.loc[risk.risk_prediction.eq(1),keys]
    joined=expected.merge(reasons[keys],on=keys,how='outer',indicator=True,validate='one_to_one')
    if not joined['_merge'].eq('both').all():raise ValueError('Reason rows do not match risk-positive rows')
    category=risk.groupby(['category','risk_prediction']).size().rename('count').reset_index().rename(columns={'risk_prediction':'prediction'})
    reason=reasons.groupby(['category','reason_prediction']).size().rename('count').reset_index().rename(columns={'reason_prediction':'reason'})
    a.output_dir.mkdir(parents=True)
    category.to_csv(a.output_dir/'category_predictions.csv',index=False)
    reason.to_csv(a.output_dir/'category_reasons.csv',index=False)
    print('Category counts computed.')

if __name__=='__main__':main()
