# tsp python train.py \
#     --save_dir "./output/dti_gaussian_no_dki/" \
#     --num_epochs 50 \
#     --transform "gaussian" \
#     --embed_model "t5" \
#     --data_type "both" 

# tsp python train.py \
#     --save_dir "./output/dti_gaussian_p_dki/" \
#     --num_epochs 50 \
#     --transform "gaussian" \
#     --embed_model "t5" \
#     --data_type "dti" \
#     --use_target_dki 

tsp python train.py \
    --save_dir "./output/dti_gaussian_d_dki/" \
    --num_epochs 50 \
    --transform "gaussian" \
    --embed_model "t5" \
    --data_type "dti" \
    --use_drug_dki 

tsp python train.py \
    --save_dir "./output/dti_gaussian_dp_dki/" \
    --num_epochs 50 \
    --transform "gaussian" \
    --embed_model "t5" \
    --data_type "dti" \
    --use_drug_dki \
    --use_target_dki