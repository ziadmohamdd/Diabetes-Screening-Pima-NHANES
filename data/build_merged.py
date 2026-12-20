"""Build the Phase 2 dataset: Pima (768) stacked with NHANES 2005-06 and 2007-08 women aged 21+ who took the OGTT.

Run from the project folder:  .venv\\Scripts\\python.exe data\\build_merged.py
Writes data/merged_pima_nhanes.csv and prints an audit.
"""
from pathlib import Path
import hashlib
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
OUT = ROOT / 'merged_pima_nhanes.csv'

SHARED = ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'BMI', 'Age']
# Insulin is NOT shared: Pima measured it 2 h after the glucose load, NHANES fasting (medians 125 vs 8.8 uU/mL).
PIMA_ONLY = ['Insulin2h', 'DiabetesPedigreeFunction']
NHANES_ONLY = ['InsulinFasting', 'Waist', 'SystolicBP', 'TotalCholesterol', 'HDL', 'Triglycerides', 'FamilyHistory']
FEATURES = SHARED + PIMA_ONLY + NHANES_ONLY


def pima():
    d = pd.read_csv(ROOT / 'pima_indians_diabetes.csv').rename(columns={
        'preg': 'Pregnancies', 'plas': 'Glucose', 'pres': 'BloodPressure', 'skin': 'SkinThickness',
        'insu': 'Insulin2h', 'mass': 'BMI', 'pedi': 'DiabetesPedigreeFunction', 'age': 'Age', 'class': 'Outcome'})
    d['Outcome'] = d['Outcome'].map({'tested_negative': 0, 'tested_positive': 1}).astype(int)
    # 0 is the Pima missing-value code for these five; recode once here so both sources use NaN.
    for c in ['Glucose', 'BloodPressure', 'SkinThickness', 'Insulin2h', 'BMI']:
        d[c] = d[c].replace(0, np.nan)
    for c in NHANES_ONLY:
        d[c] = np.nan
    d['Source'], d['Cycle'], d['SEQN'] = 'Pima', 'Pima', np.nan
    return d


def nhanes(cycle, sfx):
    folder = ROOT / f'nhanes_{cycle.replace("-", "_")}'
    r = lambda f: pd.read_sas(folder / f'{f}_{sfx}.xpt', format='xport').set_index('SEQN')
    demo, bmx, bpx = r('DEMO'), r('BMX'), r('BPX')
    ogtt, glu, ghb, diq = r('OGTT'), r('GLU'), r('GHB'), r('DIQ')
    rhq, mcq, tc, hdl, tg = r('RHQ'), r('MCQ'), r('TCHOL'), r('HDL'), r('TRIGLY')

    d = demo[['RIAGENDR', 'RIDAGEYR', 'RIDEXPRG']].join(ogtt[['LBXGLT']], how='inner')
    d = d[(d.RIAGENDR == 2) & (d.RIDAGEYR >= 21) & d.LBXGLT.notna() & (d.RIDEXPRG != 1)]

    dia = bpx[[f'BPXDI{i}' for i in range(1, 5)]].replace(0, np.nan).mean(axis=1)   # 0 = not obtainable
    sys_ = bpx[[f'BPXSY{i}' for i in range(1, 5)]].mean(axis=1)
    preg = rhq['RHQ160'].where(rhq['RHQ160'] < 77)                                   # 77/99 refused / don't know
    preg = preg.where(~(rhq['RHQ131'] == 2), 0)                                     # never pregnant -> 0
    fam = mcq['MCQ300C'].map({1: 1.0, 2: 0.0})                                      # close relative had diabetes

    out = pd.DataFrame({
        'Pregnancies': preg, 'Glucose': d['LBXGLT'], 'BloodPressure': dia, 'SkinThickness': bmx['BMXTRI'],
        'Insulin2h': np.nan, 'InsulinFasting': glu['LBXIN'], 'BMI': bmx['BMXBMI'], 'Age': d['RIDAGEYR'], 'DiabetesPedigreeFunction': np.nan,
        'Waist': bmx['BMXWAIST'], 'SystolicBP': sys_, 'TotalCholesterol': tc['LBXTC'], 'HDL': hdl['LBDHDD'],
        'Triglycerides': tg['LBXTR'], 'FamilyHistory': fam,
        '_FPG': glu['LBXGLU'], '_HbA1c': ghb['LBXGH'], '_Diagnosed': diq['DIQ010']}).loc[d.index]
    # Outcome: fasting glucose >= 126 mg/dL, or HbA1c >= 6.5 %, or told by a doctor (ADA criteria).
    # These three are NOT features, so the label is not a function of the inputs.
    out['Outcome'] = ((out._FPG >= 126) | (out._HbA1c >= 6.5) | (out._Diagnosed == 1)).astype(int)
    out = out.drop(columns=['_FPG', '_HbA1c', '_Diagnosed'])
    out['Source'], out['Cycle'] = 'NHANES', cycle
    return out.reset_index()


def main():
    p = pima()
    n = pd.concat([nhanes('2005-2006', 'D'), nhanes('2007-2008', 'E')], ignore_index=True)
    m = pd.concat([p, n], ignore_index=True)[['Source', 'Cycle', 'SEQN'] + FEATURES + ['Outcome']]
    m.to_csv(OUT, index=False)

    print('rows by source/cycle:'); print(m.groupby(['Source', 'Cycle'])['Outcome'].agg(['size', 'sum', 'mean']).round(3))
    print('\nmissing share by source:'); print(m.groupby('Source')[FEATURES].apply(lambda g: g.isna().mean()).T.round(3))
    print('\nduplicate NHANES participants:', int(n.SEQN.duplicated().sum()))
    key = SHARED
    dup = m[key].round(1).duplicated(keep=False) & m[key].notna().all(axis=1)
    print(f'rows sharing all {len(key)} shared values with another row:', int(dup.sum()))
    print('\nmedians by source (shared features):'); print(m.groupby('Source')[SHARED].median().T.round(1))
    print('\nwrote', OUT.name, m.shape, hashlib.md5(OUT.read_bytes()).hexdigest())


if __name__ == '__main__':
    main()
