tsp python train.py \
    --save_dir "./output/dti_pk_gaussian_dki/" \
    --num_epochs 300 \
    --transform "gaussian" \
    --embed_model "t5" \
    --data_type "both" \
    --use_drug_dki \
    --use_target_dki

# python train.py \
#     --save_dir "./output/pk_gaussian_no_dki/" \
#     --num_epochs 2500 \
#     --transform "gaussian" \
#     --embed_model "t5" \
#     --data_type "pk"

# python train.py \
#     --save_dir "./output/dti_gaussian_no_dki/" \
#     --num_epochs 100 \
#     --transform "gaussian" \
#     --embed_model "t5" \
#     --data_type "dti"