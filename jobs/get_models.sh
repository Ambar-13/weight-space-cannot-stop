#!/bin/bash
# Downloads the other models into models/: the second model of the blind test and the three screened for the
# transfer test. Weights, tokenizer, chat template and configuration only. Run from the project folder; a finished
# model gets a DONE file.
set -u
fetch() {  # <folder> <repo> <revision> <files...>
    local folder=$1 repo=$2 rev=$3
    shift 3
    mkdir -p "models/$folder"
    for f in "$@"; do
        curl -sS -fL --retry 5 -C - -o "models/$folder/$f" "https://huggingface.co/$repo/resolve/$rev/$f" || { echo "failed $repo $f"; return 1; }
    done
    echo "$repo $rev" > "models/$folder/DONE"
    echo "done $repo"
}
fetch r1_1p5b deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B main \
    config.json generation_config.json tokenizer.json tokenizer_config.json model.safetensors
fetch qwen3_0p6b Qwen/Qwen3-0.6B c1899de289a04d12100db370d81485cdf75e47ca \
    config.json generation_config.json merges.txt model.safetensors tokenizer.json tokenizer_config.json vocab.json
fetch qwen3_1p7b Qwen/Qwen3-1.7B 70d244cc86ccca08cf5af4e1e306ecf908b1ad5e \
    config.json generation_config.json merges.txt model-00001-of-00002.safetensors model-00002-of-00002.safetensors \
    model.safetensors.index.json tokenizer.json tokenizer_config.json vocab.json
fetch qwen3p5_2b Qwen/Qwen3.5-2B 15852e8c16360a2fea060d615a32b45270f8a8fc \
    chat_template.jinja config.json merges.txt model.safetensors-00001-of-00001.safetensors model.safetensors.index.json \
    preprocessor_config.json tokenizer.json tokenizer_config.json video_preprocessor_config.json vocab.json
