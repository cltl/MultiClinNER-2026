# MultiClinNER_2026

This repository contains the code and GPT annotations for the CLTL's submission (team LotusOrchid) to the NER subtask of the [MultiClinAI](https://temu.bsc.es/MultiClinAI/) shared task.

## Setup

### Download data

```
curl https://zenodo.org/records/18772832/files/MultiClinAI-training_data_v1.1-260225.zip?download=1 -o data/MultiClinAI-training_data_v1.1-260225.zip
curl https://zenodo.org/records/19098018/files/MultiClinAI-training+NER_test_bg_v1.2_260318.zip?download=1 -o data/MultiClinAI-training+NER_test_bg_v1.2_260318.zip  
cd data
unzip MultiClinAI*.zip
unzip ann_gpt.zip
```

### Python environment

This project uses [uv](https://docs.astral.sh/uv/).

Run scripts with:

```
uv run script.py
```

## Code

### Dataset extraction

Extract untokenized datasets from annotations:

```
uv run src/preprocess.py
```

(see `./dvc.yaml` for example calls)

Or extract all datasets with [DVC](https://doc.dvc.org/)

```
dvc repro
```

### Finetuning

The main script for finetuning is `./src/main.py`. See fitting configuration files in `./cfg/fitting*.yaml`, and `./scripts/finetune*.sh` for example calls.

### Training

The main script for training is `./src/main.py`. The main difference with finetuning is that we save a checkpoint at the end. See training configuration files in `./cfg/training*.yaml`, and `./scripts/train*.sh` for example calls.

### Predicting

The main script for predicting is `./src/predict.py`. See `./cfg/predict*.example` for configuration files, and `./scripts/predict*.sh` for example calls.

## Models

The finetuned models for the following systems are available on HuggingFace:

* 'all_xlmrb': xlm-roberta-base finetuned on all seven languages: <https://huggingface.co/CLTL-VUAmsterdam/multiClinNER26-xlmrb>
* 'med_nl': MedRoBERTa.nl finetuned on Dutch: <https://huggingface.co/CLTL-VUAmsterdam/multiClinNER26-medroberta.nl>

## Citation

If use the code or the models presented here, please cite:

```
@inproceedings{arnoult-etal-2026-lotusorchid,
    title = "{L}otus{O}rchid at {\#}{SMM}4{H}{--}{H}ea{RD} 2026: Fitting pretrained encoders for {D}utch medical data",
    author = "Arnoult, Sophie  and
      Chen, Shutao  and
      Vossen, Piek",
    editor = "Lopez-Garcia, Guillermo  and
      Gonzalez-Hernandez, Graciela",
    booktitle = "Proceedings of the 11th Social Media Mining for Health Research and Applications ({SMM}4{H}-{H}ea{RD} 2026) Workshop and Shared Tasks",
    month = jul,
    year = "2026",
    address = "San Diego, United States",
    publisher = "Association for Computational Linguistics",
    url = "https://aclanthology.org/2026.smm4h-1.23/",
    doi = "10.18653/v1/2026.smm4h-1.23",
    pages = "139--145",
    ISBN = "979-8-89176-432-3",
    abstract = "This paper presents our submission to MultiClinAI{'}s NER subtask for {\#}SMM4H-HeaRD 2026. We focus on the questions 1) which Language Model represents the clinical notes best and 2) which annotations can help training these models. To get answers for these questions, we follow a token-based classification approach with pretrained encoder language models, where we compare models that were pretrained on generic data against medical data, and on a single language, Dutch, against many languages. In addition, we present two data-augmented systems: one with data from the other languages of the workshop for multilingual training, and one with synthetic annotations."
}
```
