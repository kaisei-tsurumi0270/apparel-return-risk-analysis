"""Category-level factor analysis, risk phrases and supplementary classification metrics."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
_available_fonts={f.name for f in font_manager.fontManager.ttflist}
_japanese_font=next((f for f in ["Yu Gothic","Meiryo","Noto Sans CJK JP","IPAexGothic","MS Gothic"] if f in _available_fonts),"sans-serif")
from scipy.stats import chi2_contingency

REASONS = {0:'リスクなし',1:'Size / Fit',2:'Color / Design',3:'Quality / Damage',4:'Material / Comfort',5:'Other / Unclear'}
DISPLAY_NAMES = {'Tops':'Tops','Bags':'Bags','Watches':'Watches','T-Shirts':'T-Shirts','Blouses & Button-Down Shirts':'Blouses','Blouses':'Blouses','Polos':'Polos','Tanks & Camis':'Tanks & Camis'}
CATEGORIES=['Tops','Bags','Watches']
plt.rcParams.update({'font.family':_japanese_font,'font.size':11,'axes.titlecolor':'black','axes.labelcolor':'black','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':120,'savefig.dpi':160})
COLORS=['#207A91','#D48A45','#5567A5','#67A78A','#A2A9B0']

# 集計CSVを読み込み、列構成・重複・欠損・件数の形式を確認する。
def load_counts(path, group_columns):
    df=pd.read_csv(path)
    expected=set(group_columns+['count'])
    if set(df.columns)!=expected or df.empty:
        raise ValueError(f'Expected columns {sorted(expected)} in {Path(path).name}')
    if df.isna().any().any() or df.duplicated(group_columns).any():
        raise ValueError('Missing values or duplicate group keys')
    count=pd.to_numeric(df['count'],errors='raise')
    if not np.isfinite(count).all() or (count<0).any() or (count%1!=0).any():
        raise ValueError('Counts must be nonnegative integers')
    df['count']=count.astype(int)
    return df

# カテゴリごとの判定件数から、リスクありの割合とWilsonの95%信頼区間を求める。
def prediction_summary(df, group='category'):
    if not df.prediction.isin([0,1]).all():
        raise ValueError('Prediction must be 0 or 1')
    table=df.pivot(index=group,columns='prediction',values='count').fillna(0).reindex(columns=[0,1],fill_value=0)
    result=table.rename(columns={0:'predicted_negative',1:'predicted_positive'})
    result['total']=result.sum(axis=1)
    if (result.total<=0).any():raise ValueError('Each group needs observations')
    result['positive_rate']=result.predicted_positive/result.total
    # Wilson confidence intervals describe sampled LLM labels, not true return outcomes.
    n=result.total; p=result.positive_rate; z=1.95996398454
    middle=(p+z*z/(2*n))/(1+z*z/n)
    half=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
    result['ci_low']=middle-half;result['ci_high']=middle+half
    return result

# カテゴリとリスク判定の関連を、カイ二乗検定とCramérのVで評価する。
def association_test(summary):
    observed=summary[['predicted_negative','predicted_positive']].to_numpy()
    chi2,p,dof,expected=chi2_contingency(observed)
    n=int(observed.sum())
    return {'n':n,'chi2':float(chi2),'dof':int(dof),'p':float(p),
            'cramers_v':float(np.sqrt(chi2/(n*min(observed.shape[0]-1,observed.shape[1]-1)))),
            'min_expected_count':float(expected.min())}

# 要因別の件数を、カテゴリを行、5種類の要因を列とする表に整える。
def reason_table(df, group='category'):
    if not df.reason.isin(range(1,6)).all():raise ValueError('Reason labels must be 1..5')
    return df.pivot(index=group,columns='reason',values='count').fillna(0).reindex(columns=range(1,6),fill_value=0).astype(int)

# 人手のラベルを行、LLMの予測を列とする混同行列を作成する。
def confusion_table(df, labels=tuple(range(6))):
    if not df.human_label.isin(labels).all() or not df.prediction.isin(labels).all():
        raise ValueError('Unexpected evaluation label')
    return df.pivot(index='human_label',columns='prediction',values='count').fillna(0).reindex(index=labels,columns=labels,fill_value=0).astype(int)

# 混同行列から、各分類の適合率・再現率・F1と該当件数を求める。
def metrics_from_confusion(cm):
    values=cm.to_numpy();tp=np.diag(values).astype(float)
    support=values.sum(axis=1); predicted=values.sum(axis=0)
    precision=np.divide(tp,predicted,out=np.full_like(tp,np.nan),where=predicted!=0)
    recall=np.divide(tp,support,out=np.full_like(tp,np.nan),where=support!=0)
    # Count-based F1 is defined as zero when there are observations but no TP.
    denom=support+predicted
    f1=np.divide(2*tp,denom,out=np.full_like(tp,np.nan),where=denom!=0)
    return pd.DataFrame({'precision':precision,'recall':recall,'f1':f1,'support':support,'predicted':predicted},index=cm.index)

# 保存先のフォルダを用意し、作成した図を白い背景で保存する。
def save_figure(fig, path):
    Path(path).parent.mkdir(parents=True,exist_ok=True)
    fig.canvas.draw()
    fig.savefig(path,bbox_inches=None,facecolor='white')
    return fig

# リスクありの割合を、分析件数と95%信頼区間を添えた棒グラフで示す。
def plot_rates(summary, title, path):
    fig,ax=plt.subplots(figsize=(9,5))
    fig.subplots_adjust(left=.14,right=.98,bottom=.18,top=.84)
    x=np.arange(len(summary));p=summary.positive_rate.to_numpy()*100
    error=np.vstack([p-summary.ci_low.to_numpy()*100,summary.ci_high.to_numpy()*100-p])
    ax.bar(x,p,color=COLORS[:len(summary)],width=.6,yerr=error,capsize=4)
    for i,(_,row) in enumerate(summary.iterrows()):ax.text(i,p[i]+error[1,i]+.7,f'{p[i]:.2f}%\n対象 {int(row.total):,}件',ha='center',fontsize=10)
    ax.set(xticks=x,xticklabels=[DISPLAY_NAMES.get(str(v),str(v)).replace('タンクトップ・キャミソール','タンクトップ・\nキャミソール') for v in summary.index],ylabel='リスクありと判定された割合（%）',title=title,ylim=(0,max(p)+10))
    ax.yaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
    return save_figure(fig,path)

# リスクありのレビューに占める各要因の割合を、積み上げ棒グラフで示す。
def plot_reasons(table, title, path):
    shares=table.div(table.sum(axis=1),axis=0)*100
    fig,ax=plt.subplots(figsize=(9,5),layout='constrained')
    left=np.zeros(len(shares))
    for label,color in zip(shares.columns,COLORS):
        vals=shares[label].to_numpy()
        ax.barh(np.arange(len(shares)),vals,left=left,label=REASONS[label],color=color)
        for y,value,start in zip(range(len(vals)),vals,left):
            if value>=7:ax.text(start+value/2,y,f'{value:.1f}%',ha='center',va='center',color='white',fontsize=9)
        left+=vals
    ax.set(yticks=np.arange(len(shares)),yticklabels=[DISPLAY_NAMES.get(str(x),str(x)) for x in shares.index],xlabel='リスクありのレビューに占める各要因の割合（%）',xlim=(0,100),title=title)
    ax.invert_yaxis();ax.legend(loc='upper center',bbox_to_anchor=(.5,-.18),ncol=3,frameon=False,fontsize=9)
    return save_figure(fig,path)

# 混同行列の件数を、色の濃さと数値で示す。
def plot_confusion(cm,path,zero_label='Label 0 (definition unconfirmed)',title='バッグの人手評価とLLMによる要因分類（100件）'):
    fig,ax=plt.subplots(figsize=(9,6.7),layout='constrained')
    ax.spines[['top','right']].set_visible(True)
    ax.imshow(cm.to_numpy(),cmap='Blues',vmin=0)
    labels=[zero_label if x==0 else f'{x}: {REASONS[x]}' for x in cm.index]
    for y in range(len(cm)):
        for x in range(len(cm.columns)):
            value=int(cm.iloc[y,x]);ax.text(x,y,str(value),ha='center',va='center',color='white' if value>cm.to_numpy().max()*.55 else '#172D3B')
    ax.set(xticks=range(len(labels)),xticklabels=labels,yticks=range(len(labels)),yticklabels=labels,xlabel='LLMの分類',ylabel='人手の分類',title=title)
    plt.setp(ax.get_xticklabels(),rotation=40,ha='right',fontsize=9)
    return save_figure(fig,path)

# 各カテゴリで出現回数が多いリスク表現の上位10件を横棒グラフで示す。
def plot_terms(df,path):
    fig,axes=plt.subplots(1,3,figsize=(13,5.5),layout='constrained')
    for ax,cat,color in zip(axes,CATEGORIES,COLORS):
        part=df[df.category.eq(cat)].sort_values(['count','term'],ascending=[False,True]).head(10)
        ax.barh(part.term,part['count'],color=color);ax.invert_yaxis();ax.set(title=DISPLAY_NAMES[cat],ylabel='抽出された表現',xlabel='表現の出現回数（回）')
    fig.suptitle('LLMが抽出した返品リスク表現の出現回数',fontsize=13)
    return save_figure(fig,path)

# 人手評価の集計表を読み込み、カテゴリ別の適合率と要因分類の評価指標を求める。
def paper_evaluation(data):
    risk=pd.read_csv(Path(data)/'paper_risk_validation.csv').set_index('category').reindex(CATEGORIES)
    if not (risk.true_positive+risk.false_positive==risk.evaluated_predicted_positive).all():raise ValueError('Risk evaluation totals disagree')
    risk['precision']=risk.true_positive/risk.evaluated_predicted_positive
    raw=load_counts(Path(data)/'paper_reason_confusion_counts.csv',['category','human_label','prediction'])
    matrices={cat:confusion_table(raw.loc[raw.category.eq(cat)].drop(columns='category'),labels=tuple(range(1,6))) for cat in CATEGORIES}
    metrics={cat:metrics_from_confusion(cm) for cat,cm in matrices.items()}
    rows=[]
    for cat,cm in matrices.items():
        n=int(cm.to_numpy().sum())
        if n!=int(risk.loc[cat,'true_positive']):raise ValueError('Reason evaluation must exclude false positives')
        m=metrics[cat]
        rows.append({'category':cat,'risk_precision':risk.loc[cat,'precision'],'reason_n':n,
                     'reason_accuracy':float(np.trace(cm)/n),'macro_precision':m.precision.mean(),
                     'macro_recall':m.recall.mean(),'macro_f1':m.f1.mean()})
    return risk,matrices,metrics,pd.DataFrame(rows).set_index('category')

# LLMがリスクありと判定したレビューについて、人手評価の件数を表で示す。
def plot_risk_confusions(risk,path):
    fig,axes=plt.subplots(1,3,figsize=(11,3),layout='constrained')
    for ax,cat in zip(axes,CATEGORIES):
        row=risk.loc[cat]
        ax.axis('off')
        table=ax.table(cellText=[[str(int(row.false_positive))],[str(int(row.true_positive))]],
            rowLabels=['人手：リスクなし','人手：リスクあり'],colLabels=['LLM：リスクあり'],
            cellLoc='center',rowLoc='center',bbox=[.42,.12,.52,.63])
        table.auto_set_font_size(False);table.set_fontsize(11)
        for (r,c),cell in table.get_celld().items():
            cell.set_edgecolor('#b8bec5')
            cell.set_facecolor('#f1f3f5' if r==0 or c==-1 else 'white')
        ax.set_title(f'{DISPLAY_NAMES[cat]}｜適合率 {row.precision:.0%}',color='black')
    fig.suptitle('リスクありと判定されたレビューの人手評価（各カテゴリ100件）',fontsize=13,color='black')
    return save_figure(fig,path)


# 3カテゴリの要因分類の混同行列を並べ、人手とLLMの分類の一致を示す。
def plot_paper_reason_confusions(matrices,path):
    fig,axes=plt.subplots(1,3,figsize=(12,4.8),layout='constrained')
    names=['S/F','C/D','Q/D','M/C','O/U']
    for ax,cat in zip(axes,CATEGORIES):
        cm=matrices[cat];values=cm.to_numpy();ax.imshow(values,cmap='Blues',vmin=0,vmax=55)
        for y in range(5):
            for x in range(5):
                v=int(values[y,x]);ax.text(x,y,str(v),ha='center',va='center',color='white' if v>28 else '#263746',fontsize=10)
        ax.set(xticks=range(5),xticklabels=names,yticks=range(5),yticklabels=names,xlabel='LLMの分類',ylabel='人手の分類',title=f'{DISPLAY_NAMES[cat]}｜{values.sum()}件')
    fig.suptitle('返品リスク要因の分類結果（人手とLLMの比較）',fontsize=14)
    fig.supxlabel('S/F: Size / Fit   C/D: Color / Design   Q/D: Quality / Damage   M/C: Material / Comfort   O/U: Other / Unclear',fontsize=9)
    return save_figure(fig,path)

# 集計データから各種の図と評価指標を作成し、分析結果を保存する。
def main():
    import argparse,json
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=Path(__file__).resolve().parents[1])
    args=parser.parse_args();root=args.root;data=root/'data/aggregates';fig=root/'figures';report=root/'reports';report.mkdir(exist_ok=True)
    category=prediction_summary(load_counts(data/'category_predictions.csv',['category','prediction'])).reindex(CATEGORIES)
    plot_rates(category,'商品カテゴリ別の返品リスク判定',fig/'category_risk.png')
    reasons=reason_table(load_counts(data/'category_reasons.csv',['category','reason'])).reindex(CATEGORIES)
    assert (reasons.sum(axis=1)==category.predicted_positive).all()
    plot_reasons(reasons,'商品カテゴリ別の返品リスク要因',fig/'category_reasons.png')
    tops=prediction_summary(load_counts(data/'tops_subcategory_predictions.csv',['sub_category','prediction']),'sub_category')
    plot_rates(tops,'トップス4分類の返品リスク判定',fig/'tops_risk.png')
    tops_reasons=reason_table(load_counts(data/'tops_subcategory_reasons.csv',['sub_category','reason']),'sub_category')
    assert (tops_reasons.sum(axis=1)==tops.predicted_positive).all()
    plot_reasons(tops_reasons,'トップス4分類の返品リスク要因',fig/'tops_reasons.png')
    cm=confusion_table(load_counts(data/'reason_confusion_counts.csv',['human_label','prediction']))
    provenance=json.loads((data/'provenance.json').read_text(encoding='utf-8'))
    zero='リスクなし' if provenance['human_label_0']=='no_return_risk' else 'Label 0 (unconfirmed)'
    plot_confusion(cm,fig/'reason_confusion.png',zero_label=zero)
    metrics=metrics_from_confusion(cm);metrics.to_csv(report/'reason_metrics.csv',float_format='%.6f')
    risk,matrices,paper_metrics,evaluation=paper_evaluation(data)
    plot_risk_confusions(risk,fig/'risk_confusions.png')
    plot_paper_reason_confusions(matrices,fig/'reason_confusions.png')
    evaluation.to_csv(report/'evaluation_summary.csv',float_format='%.6f')
    for cat,m in paper_metrics.items():m.to_csv(report/f'reason_metrics_{cat.lower()}.csv',float_format='%.6f')
    plot_terms(load_counts(data/'top_risk_terms.csv',['category','term']),fig/'risk_terms.png')
    summary={'primary':association_test(category),'tops':association_test(tops),'evaluation':{'n':int(cm.to_numpy().sum()),'agreement':float(np.trace(cm)/cm.to_numpy().sum()),'scope':'Bags; LLM-positive only; human reasons 0..5','human_label_0':provenance['human_label_0']}}
    summary['paper_evaluation']=evaluation.reset_index().to_dict(orient='records')
    (report/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    plt.close('all');print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__':main()
