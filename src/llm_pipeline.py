"""Detect return-risk signals, classify factors and extract risk expressions with an LLM."""
import argparse
import json
import os
from pathlib import Path
import re
import pandas as pd

RISK_INSTRUCTION='''You are an expert in analyzing e-commerce customer reviews.
Your task is to determine whether the following review suggests the customer returned,
intended to return, or was dissatisfied enough that a return was likely.
If the review indicates a clear or likely return, output 1.
If the review is neutral or satisfied, output 0.
Output ONLY one number: 0 or 1.'''
REASON_INSTRUCTION='''You are an expert in analyzing e-commerce product reviews.
Classify the main reason for product return into one of five categories.
1: Size / Fit issue
2: Color / Design issue
3: Quality or Damage issue
4: Material / Comfort issue
5: Other or Unclear
Output ONLY one number from 1 to 5.'''
TERMS_INSTRUCTION='''Analyze product reviews to identify reasons for possible return.
Extract key words or short phrases (1-3 words each) indicating dissatisfaction
or possible return risk. Output comma-separated English terms only.'''

# LLMの応答が許可された1桁のラベルであることを確認し、整数に変換する。
def parse_label(value,allowed):
    value=value.strip()
    if not re.fullmatch(r'\d',value) or int(value) not in allowed:
        raise ValueError('Unexpected model output; no class was assigned')
    return int(value)

# 処理の種類に応じた指示文と、商品カテゴリに対応する例からプロンプトを作成する。
def build_prompt(text,category,task,examples):
    instructions={'risk':RISK_INSTRUCTION,'reason':REASON_INSTRUCTION,'terms':TERMS_INSTRUCTION}
    examples_text='\n'.join(f'Review: {e["text"]}\nAnswer: {e["answer"]}' for e in examples if e.get('category') in [None,category])
    return f'{instructions[task]}\n\nExamples:\n{examples_text}\n\nReview: {text}\nAnswer:'

# 入力レビューに指定したLLM処理を実行し、予測結果・処理状況・設定情報を保存する。
def main():
    from openai import OpenAI
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
    p.add_argument('--examples',type=Path,required=True,help='Local JSON: list of {category,text,answer}')
    p.add_argument('--task',choices=['risk','reason','terms'],required=True)
    p.add_argument('--model',default='openai/gpt-oss-20b')
    a=p.parse_args()
    if a.output.exists():raise FileExistsError('Output file exists')
    df=pd.read_csv(a.input,keep_default_na=False)
    if not {'review_id','category','text'}.issubset(df):raise ValueError('Expected review_id, category, text')
    if df.duplicated(['review_id','category']).any():raise ValueError('Duplicate review/category key')
    if a.task!='risk':
        if 'risk_prediction' not in df:raise ValueError('Reason/terms stages require risk_prediction')
        df=df.loc[pd.to_numeric(df.risk_prediction,errors='coerce').eq(1)].copy()
    examples=json.loads(a.examples.read_text(encoding='utf-8'))
    for cat in df.category.unique():
        if not any(e.get('category') in [None,cat] for e in examples):raise ValueError(f'No examples for {cat}')
    client=OpenAI(base_url=os.environ.get('LOCAL_LLM_BASE_URL','http://127.0.0.1:1234/v1'),api_key=os.environ.get('LOCAL_LLM_API_KEY','not-needed'))
    values=[];statuses=[]
    for row in df.itertuples():
        try:
            response=client.chat.completions.create(model=a.model,messages=[{'role':'user','content':build_prompt(row.text,row.category,a.task,examples)}],temperature=0)
            value=response.choices[0].message.content or ''
            value=parse_label(value,{0,1} if a.task=='risk' else {1,2,3,4,5}) if a.task!='terms' else value.strip().replace('\n',' ')
            if value=='':raise ValueError('Empty response')
            values.append(value);statuses.append('ok')
        except Exception as exc:
            values.append(None);statuses.append(type(exc).__name__)
    column={'risk':'risk_prediction','reason':'reason_prediction','terms':'risk_terms'}[a.task]
    df[column]=values;df[f'{a.task}_status']=statuses
    a.output.parent.mkdir(parents=True,exist_ok=True);df.to_csv(a.output,index=False)
    a.output.with_suffix('.manifest.json').write_text(json.dumps({'task':a.task,'model':a.model,'temperature':0,'rows':len(df),'failed':sum(s!='ok' for s in statuses),'implementation':'strict label parsing'},indent=2),encoding='utf-8')
    print(f'Wrote {len(df)} local rows; failures={sum(s!="ok" for s in statuses)}')

if __name__=='__main__':main()
