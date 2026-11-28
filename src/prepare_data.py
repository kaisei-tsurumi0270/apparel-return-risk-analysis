"""Stream review metadata and sample category-specific review sets."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import pandas as pd

# JSONLファイルを1行ずつ読み込み、読み取れたデータを順に返す。
def stream_jsonl(path):
    malformed=0
    with Path(path).open(encoding='utf-8') as f:
        for line in f:
            try:yield json.loads(line)
            except json.JSONDecodeError:malformed+=1
    if malformed:print(f'Skipped malformed JSON lines: {malformed}')

# 商品カテゴリに対応するレビューを抽出し、カテゴリごとに指定件数まで無作為に標本を選ぶ。
def prepare(meta_path,review_path,n=5000,seed=42):
    keywords={'Tops':'Tops','Bags':'Bag','Watches':'Watch'}
    product_categories={}
    for item in stream_jsonl(meta_path):
        cats=item.get('categories',[])
        if not isinstance(cats,list):continue
        matches=[name for name,word in keywords.items() if any(word.lower() in str(c).lower() for c in cats)]
        if matches:product_categories[item['parent_asin']]=matches
    reservoirs={cat:[] for cat in keywords};seen={cat:0 for cat in keywords}
    rngs={cat:random.Random(seed+i) for i,cat in enumerate(keywords)}
    for row in stream_jsonl(review_path):
        for cat in product_categories.get(row.get('parent_asin'),[]):
            # Review/category linking key.
            identity=json.dumps([row.get('user_id'),row.get('parent_asin'),row.get('timestamp'),row.get('asin')],ensure_ascii=False)
            review_id=hashlib.sha256(identity.encode()).hexdigest()
            text=row.get('text')
            if not isinstance(text,str) or not text.strip():continue
            entry={'review_id':review_id,'text':text,'category':cat}
            seen[cat]+=1;pool=reservoirs[cat]
            if len(pool)<n:pool.append(entry)
            else:
                j=rngs[cat].randrange(seen[cat])
                if j<n:pool[j]=entry
    df=pd.DataFrame([row for pool in reservoirs.values() for row in pool])
    if df.empty:raise ValueError('No matching reviews')
    if df.duplicated(['review_id','category']).any():
        raise ValueError('Duplicate sampled review/category keys; inspect source before proceeding')
    return df,{'seed':seed,'requested_per_category':n,'eligible_rows':seen,'sample_counts':df.category.value_counts().to_dict(),'algorithm':'streaming reservoir sampling'}

# 指定された元データから分析用レビューを抽出し、標本と抽出条件を保存する。
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--metadata',required=True,type=Path);p.add_argument('--reviews',required=True,type=Path)
    p.add_argument('--per-category',type=int,default=5000);p.add_argument('--seed',type=int,default=42)
    p.add_argument('--output',type=Path,default=Path('data/local/reviews.csv'))
    a=p.parse_args()
    if a.per_category<1:raise ValueError('per-category must be positive')
    if a.output.exists():raise FileExistsError(a.output)
    df,manifest=prepare(a.metadata,a.reviews,a.per_category,a.seed)
    a.output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.output,index=False)
    a.output.with_suffix('.manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps(manifest,indent=2))

if __name__=='__main__':main()
