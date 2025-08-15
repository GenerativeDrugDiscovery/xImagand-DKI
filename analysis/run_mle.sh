python dti_pk_mle.py \
    --pred_path "/home/bhux/workplace/xImagand-DKI-Experimental/output/cgan/10_dict.csv" \
    --data_path "/home/bhux/workplace/xImagand-DKI-Experimental/data/xtended_dti_data_all.csv" \
    --drug_path "/home/bhux/workplace/xImagand-DKI-Experimental/data/xtended_dti_drug_emb_all_t5.npy" \
    --prot_path "/home/bhux/workplace/xImagand-DKI-Experimental/data/xtended_dti_prot_emb_all_prot_bert.npy" \
    --dti \
    2>&1 | tee dti_cgan.txt

# Compare between drug DKI for PK prediction
# python dti_pk_mle.py \
#     --pred_path "/home/bhux/workplace/xImagand-DKI-Experimental/output/pk_gaussian_d_dki/pk_800_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI-Experimental/data/xtended_data_all.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI-Experimental/data/xtended_emb_all_t5.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI-Experimental/data/xtended_dti_prot_emb_all_prot_bert.npy" \
#     --pk \
#     2>&1 | tee pk_gaussian_d_dki.txt

# Idea: Add in fingerprint embeddings too?
# python dti_pk_mle.py \ 
#     --pred_path "/home/bhux/research/xImagand-DKI-Experimental/output/pk_gaussian_d_dki/pk_650_dict.csv" \
#     --data_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_data_all.csv" \
#     --drug_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_emb_all_t5.npy" \
#     --prot_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_dti_prot_emb_all_prot_bert.npy" \
#     --pk \
#     2>&1 | tee pk_gaussian_d_dki.txt

# Compare between drug and prot dki for DTI prediction
# python dti_pk_mle.py \
#     --pred_path "/home/bhux/research/xImagand-DKI-Experimental/output/pk_gaussian_no_dki/pk_790_dict.csv" \
#     --data_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_data_all.csv" \
#     --drug_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_emb_all_t5.npy" \
#     --prot_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_dti_prot_emb_all_prot_bert.npy" \
#     --dti \
#     2>&1 | tee pk_gaussian_no_dki.txt

# python dti_pk_mle.py \
#     --pred_path "/home/bhux/research/xImagand-DKI-Experimental/output/pk_gaussian_d_dki/pk_650_dict.csv" \
#     --data_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_data_all.csv" \
#     --drug_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_emb_all_t5.npy" \
#     --prot_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_dti_prot_emb_all_prot_bert.npy" \
#     --pk \
#     2>&1 | tee pk_gaussian_d_dki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/pk_dti_none_dpdki/30_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_target_emb.npy" \
#     --dti \
#     --pk \
#     2>&1 | tee pk_dti_none_pddki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/pk_dti_ddki/200_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_target_emb.npy" \
#     --dti \
#     --pk \
#     2>&1 | tee pk_dti_ddki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/pk_dti_nodki/200_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_target_emb.npy" \
#     --dti \
#     --pk \
#     2>&1 | tee pk_dti_nodki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/dti_ddki/201_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__target_emb.npy" \
#     --dti \
#     2>&1 | tee dti_ddki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/dti_pdki/201_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__target_emb.npy" \
#     --dti \
#     2>&1 | tee dti_pdki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/dti_dpdki/201_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__target_emb.npy" \
#     --dti \
#     2>&1 | tee dti_dpdki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/dti_nodki/201_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk__target_emb.npy" \
#     --dti \
#     2>&1 | tee dti_nodki.txt


# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/pk_dti_power_ddki/200_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_target_emb.npy" \
#     --pk \
#     --dti \
#     2>&1 | tee pk_dti_power_ddki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/pk_dti_power_pdki/200_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_target_emb.npy" \
#     --pk \
#     --dti \
#     2>&1 | tee pk_dti_power_pdki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/pk_dti_power_dpdki/200_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_target_emb.npy" \
#     --pk \
#     --dti \
#     2>&1 | tee pk_dti_power_dpdki.txt

# python mle.py \
#     --pred_path "/home/bhux/workplace/output/xImagand-dki/pk_dti_power_nodki/200_dict.csv" \
#     --data_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_data.csv" \
#     --drug_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_drug_emb.npy" \
#     --prot_path "/home/bhux/workplace/xImagand-DKI/data/dti_BdB0Bi_pk_CgLaSBHvPZVoHhCZCZ_target_emb.npy" \
#     --pk \
#     --dti \
#     2>&1 | tee pk_dti_power_nodki.txt