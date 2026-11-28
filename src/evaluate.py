"""Compare LLM predictions with human annotations by review and category."""
import argparse
from pathlib import Path
import pandas as pd

# レビューIDとカテゴリで予測と人手評価を照合し、ラベルの組み合わせごとの件数を集計する。
def evaluate(predictions,gold,prediction_col,human_col,labels):
    keys=['review_id','category']
    for frame,col in [(predictions,prediction_col),(gold,human_col)]:
        if not set(keys+[col]).issubset(frame):raise ValueError(f'Missing keys or {col}')
        if frame[keys].isna().any().any() or frame.duplicated(keys).any():raise ValueError('Missing/duplicate review/category key')
    merged=gold[keys+[human_col]].merge(predictions[keys+[prediction_col]],on=keys,how='left',validate='one_to_one',indicator=True)
    if not merged['_merge'].eq('both').all():raise ValueError('Some human annotations have no prediction')
    for col in [human_col,prediction_col]:
        merged[col]=pd.to_numeric(merged[col],errors='raise')
        if not merged[col].isin(labels).all():raise ValueError(f'Invalid or missing labels in {col}')
    return merged.groupby([human_col,prediction_col]).size().rename('count').reset_index().rename(columns={human_col:'human_label',prediction_col:'prediction'})

# 予測と人手評価のCSVを読み込み、照合した結果を混同行列用の集計CSVとして保存する。
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--predictions',type=Path,required=True);p.add_argument('--gold',type=Path,required=True)
    p.add_argument('--prediction-col',default='risk_prediction');p.add_argument('--human-col',default='human_risk')
    p.add_argument('--labels',nargs='+',type=int,default=[0,1]);p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.output.exists():raise FileExistsError(a.output)
    counts=evaluate(pd.read_csv(a.predictions),pd.read_csv(a.gold),a.prediction_col,a.human_col,a.labels)
    a.output.parent.mkdir(parents=True,exist_ok=True);counts.to_csv(a.output,index=False)
    print(f'Evaluated {int(counts["count"].sum())} annotated observations; specify sampling scope in report.')

if __name__=='__main__':main()
