import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats
pd.set_option('display.width',200)
a=pd.read_csv('../data/mast_full_traces.csv')
df=a[(a.labels_complete)&(~a.is_duplicate)].copy()
df['bench']=df.benchmark_from_key
df['U']=((df.FM_2_5+df.FM_3_2+df.FM_3_3)>0).astype(int)
df['loglen']=np.log(df.trace_chars)
print('analysed',len(df),'of',len(a),'| overall U',round(df.U.mean(),3),int(df.U.sum()))
print({k:round(df[k].mean(),3) for k in ['FM_2_5','FM_3_2','FM_3_3']})
def wil(k,n,z=1.96):
    p=k/n;d=1+z*z/n;c=(p+z*z/(2*n))/d;h=z*np.sqrt(p*(1-p)/n+z*z/(4*n*n))/d;return c-h,c+h
t=df.groupby('mas_name').agg(traces=('U','size'),U=('U','sum'))
t['share']=t.U/t.traces; t[['lo','hi']]=[wil(x,n) for x,n in zip(t.U,t.traces)]
print(t.sort_values('share',ascending=False).round(3).to_string())
print(pd.crosstab([df.bench,df.llm_name],df.mas_name).to_string())
df['cell']=df.bench+'|'+df.llm_name
mc=df.groupby('cell').mas_name.nunique(); cells=list(mc[mc>1].index)
m=df[df.cell.isin(cells)]
print('\nmatched',cells,len(m)); print(m.groupby(['cell','mas_name']).U.agg(['size','mean']).round(3).to_string())
for form in ['','+ loglen']:
    f=smf.logit(f'U ~ C(mas_name) + C(cell) {form}',data=m).fit(disp=0); r=smf.logit(f'U ~ C(cell) {form}',data=m).fit(disp=0)
    lr=2*(f.llf-r.llf); dd=f.df_model-r.df_model
    ci=np.exp(f.conf_int())
    print(f'\nH1 matched {form or "(no length)"}: LR={lr:.2f} df={dd:.0f} p={stats.chi2.sf(lr,dd):.3g}')
    for k in f.params.index:
        if 'mas_name' in k: print('  ',k,'OR=%.2f [%.2f, %.2f] p=%.3g'%(np.exp(f.params[k]),ci.loc[k,0],ci.loc[k,1],f.pvalues[k]))
# duplicates: label consistency
g=a[a.in_dup_group].copy(); g['U']=((g.FM_2_5+g.FM_3_2+g.FM_3_3)>0).astype(int)
key=g.dup_of_row.fillna(g.row)
agree=g.groupby(key).U.nunique().eq(1)
print('\nduplicate groups',len(agree),'U agrees within group:',int(agree.sum()))
df.to_csv('../data/mast_rq1_clean.csv',index=False)

# ---- save tables
f=smf.logit('U ~ C(mas_name) + C(cell)',data=m).fit(disp=0); r=smf.logit('U ~ C(cell)',data=m).fit(disp=0)
fl=smf.logit('U ~ C(mas_name) + C(cell) + loglen',data=m).fit(disp=0); rl=smf.logit('U ~ C(cell) + loglen',data=m).fit(disp=0)
def ortab(model):
    ci=np.exp(model.conf_int()); return pd.DataFrame({'odds_ratio':np.exp(model.params),'ci_low':ci[0],'ci_high':ci[1],'p':model.pvalues})
lrt=pd.DataFrame([
 {'model':'framework + benchmark-model cell','LR_chi2':2*(f.llf-r.llf),'df':2,'p':stats.chi2.sf(2*(f.llf-r.llf),2),'n':len(m)},
 {'model':'... + log trace length','LR_chi2':2*(fl.llf-rl.llf),'df':2,'p':stats.chi2.sf(2*(fl.llf-rl.llf),2),'n':len(m)}])
with pd.ExcelWriter('rq1_results.xlsx') as w:
    pd.DataFrame({'item':['traces in file','dropped: incomplete labels','dropped: duplicates','analysed','with unchallenged error (U=1)','share U=1','FM-2.5 share','FM-3.2 share','FM-3.3 share','duplicate groups','duplicate groups where U agrees'],
      'value':[len(a),int((~a.labels_complete).sum()),int((a.is_duplicate&a.labels_complete).sum()),len(df),int(df.U.sum()),round(df.U.mean(),3),round(df.FM_2_5.mean(),3),round(df.FM_3_2.mean(),3),round(df.FM_3_3.mean(),3),len(agree),int(agree.sum())]}).to_excel(w,'summary',index=False)
    t.sort_values('share',ascending=False).to_excel(w,'by_framework')
    df[[c for c in df if c.startswith('FM_')]].mean().rename('share').to_frame().to_excel(w,'all_14_modes')
    pd.crosstab([df.bench,df.llm_name],df.mas_name).to_excel(w,'design_cells')
    m.groupby(['cell','mas_name']).U.agg(traces='size',share='mean').to_excel(w,'matched_cells')
    lrt.to_excel(w,'H1_LR_tests',index=False)
    ortab(f).to_excel(w,'H1_model')
    ortab(fl).to_excel(w,'H1_model_length')
print('saved')
