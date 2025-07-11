import pandas as pd
import numpy as np
import pickle
from tqdm import tqdm

class LoadDKI():
    def __init__(
        self,
        data_df,
        dti_dict
    ):
        self.df = data_df
        self.dti_dict = dti_dict

    def _drug_map(self, mapping_files):
        drug_map = {}
        nan = 0
        for f in mapping_files:
            f = pd.read_csv(f)
            for k,v in zip(f["SMILES"], f["CID"]):
                try:
                    drug_map[k] = int(v)
                except:
                    nan += 1

        for df in self.dti_dict.values():
            for k, v in zip(df["Drug"], df["Drug_ID"]):
                if k not in drug_map:
                    if pd.notna(v):
                        drug_map[k] = int(v)
                    else:
                        nan += 1
        return drug_map

    def get_drug_dki(self, mapping_files, drug_files, log_cols, cols):
        # create the mapping files for missing drugs
        drug_map = self._drug_map(mapping_files)
        
        # open up and load each of the drug files
        drug_property_map = {}
        for f in drug_files:
            f = pd.read_csv(f)
            for _,row in f.iterrows():
                drug_property_map[int(row["CID"])] = {
                    k: np.log(v) if k in log_cols else v
                    for k, v in row.items() if k in cols
                }

        # create the smiles property map
        smiles_property_map = {}
        for smiles, cid in drug_map.items():
            if cid in drug_property_map:
                smiles_property_map[smiles] = drug_property_map[cid]
        
        # Generate the drug dki data
        headers = smiles_property_map[smiles].keys()
        drug_list = self.df["Drug"].values

        df = {
            "Drug": drug_list,
        }
        for smile in tqdm(drug_list):
            if smile in smiles_property_map:
                for k,v in smiles_property_map[smile].items():
                    if k not in df:
                        df[k] = []
                    # TODO: Better handle bad values
                    if np.isfinite(v): 
                        df[k].append(v)
                    else:
                        df[k].append(0)
                        
            else:
                for k in headers:
                    df[k].append(0)
        return pd.DataFrame(data = df)
        
    def get_target_dki(self, target_file):
        prot_map = {}
        for _,v in self.dti_dict.items():
            for p_id, p in zip(v["Target_ID"], v["Target"]):
                prot_map[p_id] = p

        file = open(target_file, "rb")
        data = pickle.load(file)

        target_map = {}
        for p_id, emb in data.items():
            target_map[prot_map[p_id]] = emb

        return target_map