import argparse

import numpy as np
import pandas as pd
from tqdm import tqdm
import matplotlib.pyplot as plt
from utils import remove_outliers, norm, sample_local_gaussian, convert_categorical, unison_shuffled_copies, invert_categorical_norm
from scipy.stats import ttest_ind
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from scipy.stats import ttest_ind
from sklearn.linear_model import LinearRegression, ElasticNet
from sklearn.ensemble import RandomForestRegressor
#from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from scipy.stats import pearsonr
import numpy as np
import math

parser = argparse.ArgumentParser()

parser.add_argument('--pred_path', dest='pred_path', type=str, default=None)
parser.add_argument('--data_path', dest='data_path', type=str, default=None)
parser.add_argument('--drug_path', dest='drug_path', type=str, default=None)
parser.add_argument('--prot_path', dest='prot_path', type=str, default=None)

parser.add_argument('--cgan', action='store_true', default=False)
parser.add_argument('--dti', action='store_true', default=False)
parser.add_argument('--pk', action='store_true', default=False)

args = parser.parse_args()

def ttest_vs(res1, res2, name):
    tt_mse = ttest_ind(res1[:,0], res2[:,0])
    tt_rmse = ttest_ind(res1[:,1], res2[:,1])
    tt_mae = ttest_ind(res1[:,2], res2[:,2])
    tt_r2 = ttest_ind(res1[:,3], res2[:,3])
    tt_pcc = ttest_ind(res1[:,4], res2[:,4])

    print(name)
    print(tt_mse)
    print(tt_rmse)
    print(tt_mae)
    print(tt_r2)
    print(tt_pcc)

def print_res(res, name):
    mse, rmse, mae, r2, pcc = np.average(res[:,0]), \
    np.average(res[:,1]), \
    np.average(res[:,2]), \
    np.average(res[:,3]), \
    np.average(res[:,4])

    mse, rmse, mae, r2, pcc = round(mse,3), \
    round(rmse,3), \
    round(mae,3), \
    round(r2,3), \
    round(pcc,3)

    print(f"{i} Dataset - {name} Metrics:")
    print(f"MSE: {mse}")
    print(f"RMSE: {rmse}")
    print(f"MAE: {mae}")
    print(f"R2: {r2}")
    print(f"PCC: {pcc}\n")

model = LinearRegression()
def train_and_evaluate(X_train, y_train, X_val, y_val):
    # Initialize and train the linear regression model
    model.fit(X_train, y_train)

    # Predict on the validation set
    y_pred = model.predict(X_val)

    # Calculate evaluation metrics
    mse = mean_squared_error(y_val, y_pred)
    rmse = math.sqrt(mse)
    mae = mean_absolute_error(y_val, y_pred)
    r2 = r2_score(y_val, y_pred)
    # Calculate Pearson Correlation Coefficient
    pcc, _ = pearsonr(y_val, y_pred)
    
    return mse, rmse, mae, r2, pcc

def test(i, iter, fn, embedding, fembedding, xtra=False):
    t = ts[i]
    xs = fembedding
    ys = preds[i]

    # print(len(ys), len(t))

    syn_syn_res = []
    syn_real_res = []
    real_real_res = []
    real_real_xtra_res = []

    if xtra:
        vs = np.stack([d for k, d in preds.items() if k!=i], axis=1)
        xs = np.array([np.append(x, v) for x, v in zip(xs, vs)])

    for _ in tqdm(range(iter)):
        fr_X_train, fr_X_test, fr_y_train, fr_y_test = train_test_split(
            embedding[fts[i]],
            np.array(fpreds[i]), train_size=0.5)

        if args.dti:
            fr_X_train = fr_X_train[:50000]
            fr_y_train = fr_y_train[:50000]

            fr_X_test = fr_X_test[:50000]
            fr_y_test = fr_y_test[:50000]

        r_X_train_x, r_X_test_x, r_y_train, r_y_test = train_test_split(
            xs[t],
            np.array(ys)[t], test_size=0.5)
        
        X_train_x, X_test_x, y_train, y_test = train_test_split(
            xs[t == False],
            np.array(ys)[t == False], test_size=0.1)
        
        # print("syn:", len(X_train_x))
        
        r_X_train = r_X_train_x[:,:1792]
        r_X_test = r_X_test_x[:,:1792]
        X_train = X_train_x[:,:1792]
        X_test = X_test_x[:,:1792]

        r_X_train_x = np.append(r_X_train_x, X_train_x, axis=0)
        r_X_test_x = np.append(r_X_test_x, X_test_x, axis=0)
        r_y_train = np.append(r_y_train, y_train)
        r_y_test = np.append(r_y_test, y_test)

        X_train = np.append(X_train, fr_X_train, axis=0)
        X_test = np.append(X_test, fr_X_test, axis=0)
        y_train = np.append(y_train, fr_y_train)
        y_test = np.append(y_test, fr_y_test)

        syn_syn_res.append(fn(X_train, y_train, X_test, y_test))
        syn_real_res.append(fn(X_train, y_train, fr_X_test, fr_y_test))
        real_real_res.append(fn(fr_X_train, fr_y_train, fr_X_test, fr_y_test))
        real_real_xtra_res.append(fn(r_X_train_x, r_y_train, r_X_test_x, r_y_test))

    syn_syn_res = np.array(syn_syn_res)
    syn_real_res = np.array(syn_real_res)
    real_real_res = np.array(real_real_res)
    real_real_xtra_res = np.array(real_real_xtra_res)

    print_res(syn_syn_res, "syn-syn")
    print_res(syn_real_res, "syn-real")
    print_res(real_real_res, "real-real")
    print_res(real_real_xtra_res, "real-xtra")

    ttest_vs(syn_real_res, real_real_res, "syn-real vs real-real")
    ttest_vs(real_real_xtra_res, real_real_res, "real-xtra vs real-real")

cols = []
if args.dti:
    cols += ['BindingDB_Kd', 'BindingDB_IC50', 'BindingDB_Ki']

if args.pk:
    cols += [
        'Caco2_Wang',
        'Lipophilicity_AstraZeneca',
        'Solubility_AqSolDB',
        'HydrationFreeEnergy_FreeSolv',
        'PPBR_AZ',
        'VDss_Lombardo',
        'Half_Life_Obach',
        'Clearance_Hepatocyte_AZ',
        'Clearance_Microsome_AZ',
    ]

labels = ['Drug']
if args.dti:
    labels = ['Drug', 'Target']

gt = pd.read_csv(args.data_path).drop(labels=labels, axis=1)
f = pd.read_csv(args.data_path)
vlists = {
    col: f[col].values for col in cols
}
# vlists = {
#     k: norm(v) for k,v in vlists.items()
# }
inmask = remove_outliers([v for _,v in vlists.items()])
vlists = {
    k: v[inmask] for k,v in vlists.items()
}
drugs = f['Drug'][inmask]

if args.dti:
    targets = f['Target'][inmask]

filename = args.pred_path
vals = pd.read_csv(filename).values

smiles_vs = []
preds = {i:[] for i in range(len(cols))}
for v in tqdm(vals):
    v[-1] = [float(s) for s in v[-1].split("[")[1].split("]")[0].split(" ") if s != '']
    
    if args.dti:
        smiles_vs.append("{},{}".format(v[0], v[1]))
    else:
        smiles_vs.append(v[0])

    if args.pk:
        for i, val in enumerate(v[-1][:9]):
            preds[i].append(val)
    
    if args.dti:
        for i, val in enumerate(v[-1][-3:]):
            preds[i].append(val)

vlists = {
    k: norm(v) for k,v in vlists.items()
}

preds = {
    k: norm(np.array(v)) for k,v in preds.items()
}

fvlists = {
    i: v for i, (col,v) in zip(range(len(cols)), vlists.items())
}
smiles_vs = set(smiles_vs)

if args.dti:
    filtered_gt = [True if "{},{}".format(s,t) in smiles_vs else False for s,t in zip(drugs,targets)]
else:
    filtered_gt = [True if s in smiles_vs else False for s in drugs]

vlists = {
    i: v[filtered_gt] for i, (col,v) in zip(range(len(cols)), vlists.items())
}

print(len(cols))
fpreds = {i:[] for i in range(len(cols))}
fts = {i:[] for i in range(len(cols))}
print(fpreds, cols)
for i, p in fpreds.items():
    vs = np.array(fvlists[i])
    fts[i] = np.isnan(vs) == False
    fpreds[i] = list(vs[np.isnan(vs) == False])

print(fpreds[0][:10])

ts = {i:[] for i in range(len(cols))}
print(ts)
for i, p in preds.items():
    vs = vlists[i]
    ts[i] = np.isnan(vs) == False
    preds[i] = [cv if b else v for b, v, cv in zip(ts[i], p, vs)]

print(preds[0][:10])
print(len(preds[0]))
print(len(ts[0]))

# Load the embeddings
demb = np.load(args.drug_path)[inmask]
fdemb = demb[filtered_gt]

if args.dti:    
    for i in range(0,3):
        temb = np.load(args.prot_path)[inmask]
        cemb = np.concatenate((demb, temb), axis=-1)
        fcemb = cemb[filtered_gt]
        test(i, 10, train_and_evaluate, cemb, fcemb, xtra=False)

if args.pk:
    for i in range(0,9):
        test(i, 10, train_and_evaluate, demb, fdemb, xtra=False)