python mle.py \
    --pred_path "/home/bhux/research/xImagand-DKI-Experimental/output/dti_pk_gaussian_dki/dti_test_200_dict.csv" \
    --data_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_dti_data_all.csv" \
    --drug_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_dti_drug_emb_all_t5.npy" \
    --prot_path "/home/bhux/research/xImagand-DKI-Experimental/data/xtended_dti_prot_emb_all_prot_bert.npy" \
    --pk 
    2>&1 | tee pk_dti_none_pddki.txt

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