#!/bin/bash
path="/fast_storage/intern6/t1_flair/ideal_shape"
i=0
j=0

for subject_path in "$path"/*; do
    for file in "$subject_path"/*; do
        if ((i>=1)); then
            echo "이미 regist 2개 처리 완료 → 종료"
            break 2   # ✅ 두 개의 for 루프 모두 탈출
        fi

        filename=$(basename "$file")
        parent=$(dirname "$file")

        if [[ $filename == regist* ]]; then
            echo "Processing regist file: $file"
            ((i++))
            CUDA_VISIBLE_DEVICES=1 hd-bet -i "$file" -o "$parent/brain_$filename" -device cuda 
        
        elif [[ $filename == FLAIR* ]]; then
            echo "Processing FLAIR file: $file"
            ((j++))
            CUDA_VISIBLE_DEVICES=1 hd-bet -i "$file" -o "$parent/brain_$filename" -device cuda 
        
        else
            echo "Skipping non-target file: $file"
        fi
    done
done

echo "총 처리된 regist 파일: $i, FLAIR 파일: $j"
