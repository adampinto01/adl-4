#!/bin/bash
# Run from the repo root on a Colab GPU runtime: !bash run_colab.sh
set -e
pip install -q transformers==4.52.4 peft==0.16.0 fire
if [ ! -d data/train ]; then
    wget -q https://utexas.box.com/shared/static/qubjm5isldqvyimfj9rsmbnvnbezwcv4.zip -O supertux_data.zip
    unzip -qn supertux_data.zip
fi
python -m homework.generate_qa generate
python -m homework.generate_captions generate
python -m homework.finetune train
python -m homework.finetune test vlm_model
python -m homework.clip train
python -m homework.clip test clip_model
