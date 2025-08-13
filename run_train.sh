#!/bin/bash

case "$1" in
    "pk")
        echo "Training PK..."
        tsp python train.py \
            --save_dir "./output/pk_gaussian_no_dki/" \
            --num_epochs 3000 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "pk" 

        tsp python train.py \
            --save_dir "./output/pk_gaussian_d_dki/" \
            --num_epochs 3000 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "pk" \
            --use_drug_dki 
        ;;
    "dti")
        echo "Training DTI..."
        tsp python train.py \
            --save_dir "./output/dti_gaussian_no_dki/" \
            --num_epochs 100 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "dti" 

        tsp python train.py \
            --save_dir "./output/dti_gaussian_p_dki/" \
            --num_epochs 100 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "dti" \
            --use_target_dki 

        tsp python train.py \
            --save_dir "./output/dti_gaussian_d_dki/" \
            --num_epochs 100 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "dti" \
            --use_drug_dki 

        tsp python train.py \
            --save_dir "./output/dti_gaussian_dp_dki/" \
            --num_epochs 100 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "dti" \
            --use_drug_dki \
            --use_target_dki
        ;;
    "both")
        echo "Training Both..."
        tsp python train.py \
            --save_dir "./output/both_gaussian_no_dki/" \
            --num_epochs 200 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "both" 

        tsp python train.py \
            --save_dir "./output/both_gaussian_p_dki/" \
            --num_epochs 200 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "both" \
            --use_target_dki 

        tsp python train.py \
            --save_dir "./output/both_gaussian_d_dki/" \
            --num_epochs 200 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "both" \
            --use_drug_dki 

        tsp python train.py \
            --save_dir "./output/both_gaussian_dp_dki/" \
            --num_epochs 200 \
            --transform "gaussian" \
            --embed_model "t5" \
            --data_type "both" \
            --use_drug_dki \
            --use_target_dki
        ;;
    *)
        echo "Usage: $0 {pk|dti|both}"
        exit 1
        ;;
esac
